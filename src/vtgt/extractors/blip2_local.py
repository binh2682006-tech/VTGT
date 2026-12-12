"""BLIP-2 local feature extractor with unique-object cropping and relation dictionary caching."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import torch
import torch.nn.functional as F
from PIL import Image

from vtgt.schemas import ImageFeatureBundle, SceneGraphRecord


class VisualTextBackbone(Protocol):
    def encode_images(self, pil_images: list[Image.Image]) -> torch.Tensor: ...
    def encode_texts(self, texts: list[str]) -> torch.Tensor: ...


class HuggingFaceBlip2Backbone:
    """Wraps `Salesforce/blip2-itm-vit-g` (`Blip2ForImageTextRetrieval`) without loading an OPT LLM."""

    def __init__(self, model_id: str = "Salesforce/blip2-itm-vit-g", device: str = "cpu", batch_size: int = 32):
        from transformers import AutoProcessor, Blip2ForImageTextRetrieval

        self.device = torch.device(device)
        self.batch_size = max(1, int(batch_size))
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Blip2ForImageTextRetrieval.from_pretrained(model_id, torch_dtype=dtype).to(self.device)
        self.model.eval()
        self.dtype = dtype

    @torch.no_grad()
    def encode_images(self, pil_images: list[Image.Image]) -> torch.Tensor:
        if not pil_images:
            return torch.empty(0, 0)
        chunks: list[torch.Tensor] = []
        bs = max(1, int(getattr(self, "batch_size", 32)))
        for start in range(0, len(pil_images), bs):
            batch = pil_images[start : start + bs]
            raw_inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in raw_inputs.items()}
            if self.dtype == torch.float16 and "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
            vision_out = self.model.vision_model(pixel_values=inputs["pixel_values"])
            image_embeds = vision_out[0]
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=self.device)
            query_tokens = self.model.query_tokens.expand(image_embeds.shape[0], -1, -1)
            q_out = self.model.qformer(
                query_embeds=query_tokens, encoder_hidden_states=image_embeds, encoder_attention_mask=image_atts
            )
            proj = F.normalize(self.model.vision_projection(q_out[0]), dim=-1)
            chunks.append(F.normalize(proj.mean(dim=1).float(), dim=-1).cpu())
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        if not texts:
            return torch.empty(0, 0)
        chunks: list[torch.Tensor] = []
        bs = max(1, int(getattr(self, "batch_size", 32)))
        for start in range(0, len(texts), bs):
            batch = texts[start : start + bs]
            raw_inputs = self.processor(text=batch, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in raw_inputs.items()}
            text_embeds = self.model.embeddings(input_ids=inputs["input_ids"])
            q_out = self.model.qformer(
                query_embeds=text_embeds,
                query_length=0,
                attention_mask=inputs["attention_mask"],
            )
            cls_feat = self.model.text_projection(q_out[0][:, 0, :])
            chunks.append(F.normalize(cls_feat.float(), dim=-1).cpu())
        return torch.cat(chunks, dim=0)


class BLIP2LocalFeatureExtractor:
    """Encodes each unique object bounding box once per image and caches predicate text features."""

    def __init__(self, backbone: VisualTextBackbone, max_objects: int = 36, max_triplets: int = 25):
        self.backbone = backbone
        self.max_objects = max_objects
        self.max_triplets = max_triplets
        self._rel_cache: dict[str, torch.Tensor] = {}

    def _encode_relations(self, relations: list[str]) -> torch.Tensor:
        missing = [r for r in dict.fromkeys(relations) if r not in self._rel_cache]
        if missing:
            vecs = self.backbone.encode_texts(missing).detach().cpu().float()
            for r, v in zip(missing, vecs):
                self._rel_cache[r] = v
        return torch.stack([self._rel_cache[r] for r in relations], dim=0)

    def extract_bundle(self, image_path: Path, sg: SceneGraphRecord) -> ImageFeatureBundle:
        valid_sg = sg.ensure_valid(self.max_objects, self.max_triplets)
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            crops: list[Image.Image] = []
            norm_boxes: list[tuple[float, float, float, float]] = []
            for obj in valid_sg.objects:
                clamped = obj.bbox.clamp_to_image(w, h)
                crops.append(rgb.crop((int(clamped.x1), int(clamped.y1), max(int(clamped.x1) + 1, int(clamped.x2)), max(int(clamped.y1) + 1, int(clamped.y2)))))
                norm_boxes.append(clamped.to_normalized(w, h))

        obj_features = self.backbone.encode_images(crops).detach().cpu().float()
        obj_bboxes_norm = torch.tensor(norm_boxes, dtype=torch.float32)
        triplet_indices = torch.tensor([[t.subject_idx, t.object_idx] for t in valid_sg.triplets], dtype=torch.long)
        rel_features = self._encode_relations([t.relation for t in valid_sg.triplets])
        triplet_labels = [
            f"{valid_sg.objects[t.subject_idx].label} -> {t.relation} -> {valid_sg.objects[t.object_idx].label}"
            for t in valid_sg.triplets
        ]
        return ImageFeatureBundle(
            image_id=valid_sg.image_id,
            obj_features=obj_features,
            obj_bboxes_norm=obj_bboxes_norm,
            triplet_obj_indices=triplet_indices,
            rel_features=rel_features,
            global_features=None,
            triplet_labels=triplet_labels,
        )
