"""VTGTSearchEngine: index arbitrary image directories and search with triplet attention explanations."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from vtgt.data.feature_store import collate_feature_bundles
from vtgt.extractors.blip2_local import BLIP2LocalFeatureExtractor
from vtgt.extractors.resnet import ResNetVisualExtractor
from vtgt.extractors.scene_graph import SceneGraphGenerator
from vtgt.extractors.sentence_lm import SentenceLMEncoder
from vtgt.groq_pool.vlm_client import GroqTripletContextExtractor
from vtgt.models.vtgt_net import VTGTModel
from vtgt.schemas import ImageFeatureBundle, SceneGraphRecord


@dataclass
class SearchHit:
    image_id: str
    image_path: str
    score: float
    stage1_score: float
    top_triplets: list[tuple[str, float]]


def _rank_top_triplets(labels: list[str], beta: torch.Tensor, top_n: int = 3) -> list[tuple[str, float]]:
    if not labels:
        return []
    weights = beta.detach().cpu().flatten().tolist()[: len(labels)]
    pairs = sorted(zip(labels, weights), key=lambda kv: -kv[1])
    return [(lbl, float(w)) for lbl, w in pairs[:top_n]]


class VTGTSearchEngine:
    """Two-stage ResNet -> VTGT image search engine for custom image collections."""

    def __init__(
        self,
        model: VTGTModel,
        resnet_extractor: ResNetVisualExtractor,
        sg_generator: SceneGraphGenerator,
        local_extractor: BLIP2LocalFeatureExtractor,
        global_extractor: GroqTripletContextExtractor | None = None,
        lm_encoder: SentenceLMEncoder | None = None,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = torch.device(device)
        self.resnet_extractor = resnet_extractor
        self.sg_generator = sg_generator
        self.local_extractor = local_extractor
        self.global_extractor = global_extractor
        self.lm_encoder = lm_encoder
        self._index: dict | None = None

    def _build_bundle(self, image_id: str, image_path: Path) -> tuple[ImageFeatureBundle, SceneGraphRecord]:
        sg = self.sg_generator.generate(image_id, image_path)
        bundle = self.local_extractor.extract_bundle(image_path, sg)
        if self.model.cfg.use_graph_transform and self.model.cfg.feature_mode in {"full", "global_only"}:
            if self.global_extractor is None or self.lm_encoder is None:
                raise ValueError("Model requires global_features: supply global_extractor and lm_encoder.")
            contexts = asyncio.run(self.global_extractor.extract_for_image(image_path, sg))
            bundle.global_features = self.lm_encoder.encode_triplet_contexts(contexts)
        return bundle, sg

    @torch.no_grad()
    def _encode_single(self, bundle: ImageFeatureBundle) -> tuple[torch.Tensor, list[tuple[str, float]]]:
        batch = collate_feature_bundles([bundle]).to(self.device)
        z, beta = self.model(batch)
        top_t = _rank_top_triplets(bundle.triplet_labels, beta[0], top_n=3)
        return z[0].cpu(), top_t

    def index_images(self, image_paths: list[Path], index_path: Path) -> None:
        paths = [Path(p) for p in image_paths]
        if not paths:
            raise ValueError("No images provided for indexing.")
        resnet_embs = self.resnet_extractor.extract_paths(paths)
        vtgt_list: list[torch.Tensor] = []
        top_triplets_list: list[list[tuple[str, float]]] = []
        image_ids = [p.stem for p in paths]

        for img_id, p in zip(image_ids, paths):
            bundle, _ = self._build_bundle(img_id, p)
            z, top_t = self._encode_single(bundle)
            vtgt_list.append(z)
            top_triplets_list.append(top_t)

        payload = {
            "image_ids": image_ids,
            "image_paths": [str(p) for p in paths],
            "resnet_embeds": resnet_embs.cpu().float(),
            "vtgt_embeds": torch.stack(vtgt_list, dim=0).cpu().float(),
            "top_triplets": top_triplets_list,
        }
        index_path = Path(index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, index_path)
        self._index = payload

    def load_index(self, index_path: Path) -> None:
        self._index = torch.load(index_path, map_location="cpu", weights_only=False)

    def search(
        self,
        query_image: Path,
        top_k: int = 5,
        stage1_top_m: int = 100,
    ) -> tuple[list[SearchHit], list[tuple[str, float]]]:
        if self._index is None:
            raise RuntimeError("Index not loaded. Call load_index() or index_images() first.")
        query_image = Path(query_image)
        q_resnet = self.resnet_extractor.extract_paths([query_image])[0]
        q_bundle, _ = self._build_bundle(query_image.stem, query_image)
        q_vtgt, q_top_triplets = self._encode_single(q_bundle)

        g_resnet = F.normalize(self._index["resnet_embeds"].float(), p=2, dim=-1)
        g_vtgt = F.normalize(self._index["vtgt_embeds"].float(), p=2, dim=-1)
        s1_scores = g_resnet @ F.normalize(q_resnet.float(), p=2, dim=-1)
        s2_scores = g_vtgt @ F.normalize(q_vtgt.float(), p=2, dim=-1)

        n = len(self._index["image_ids"])
        m = min(max(1, stage1_top_m), n)
        cand_idx = torch.topk(s1_scores, k=m, largest=True).indices
        reranked = cand_idx[torch.argsort(s2_scores[cand_idx], descending=True)]

        hits: list[SearchHit] = []
        for idx in reranked[: min(top_k, len(reranked))].tolist():
            hits.append(
                SearchHit(
                    image_id=self._index["image_ids"][idx],
                    image_path=self._index["image_paths"][idx],
                    score=float(s2_scores[idx].item()),
                    stage1_score=float(s1_scores[idx].item()),
                    top_triplets=list(self._index["top_triplets"][idx]),
                )
            )
        return hits, q_top_triplets
