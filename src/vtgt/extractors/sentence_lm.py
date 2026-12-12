"""SentenceBERT / LM encoder for triplet global contexts (Eq. 3) and caption GT (Sec 5.3)."""
from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F


class TextEmbeddingBackbone(Protocol):
    def encode(self, texts: list[str]) -> torch.Tensor: ...


class SentenceTransformerBackbone:
    """Lazy-loads `sentence-transformers` model for caption & triplet context encoding."""

    def __init__(self, model_id: str = "sentence-transformers/all-mpnet-base-v2", device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_id, device=device)

    def encode(self, texts: list[str]) -> torch.Tensor:
        if not texts:
            return torch.empty(0, 0)
        vecs = self.model.encode(texts, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
        return vecs.detach().cpu().float()


class SentenceLMEncoder:
    """Encodes triplet contexts and multi-caption image ground truth (mean + L2 norm)."""

    def __init__(self, backbone: TextEmbeddingBackbone):
        self.backbone = backbone

    def encode_triplet_contexts(self, contexts: list[str]) -> torch.Tensor:
        if not contexts:
            return torch.empty(0, 0)
        vecs = self.backbone.encode(contexts).detach().cpu().float()
        return F.normalize(vecs, p=2, dim=-1)

    def encode_multi_captions(self, captions_per_image: list[list[str]]) -> torch.Tensor:
        if not captions_per_image:
            return torch.empty(0, 0)
        flat: list[str] = []
        counts: list[int] = []
        for caps in captions_per_image:
            cleaned = [c.strip() for c in caps if c and c.strip()] or ["an image"]
            counts.append(len(cleaned))
            flat.extend(cleaned)
        all_vecs = self.backbone.encode(flat).detach().cpu().float()
        all_vecs = F.normalize(all_vecs, p=2, dim=-1)
        out: list[torch.Tensor] = []
        offset = 0
        for cnt in counts:
            mean_v = all_vecs[offset : offset + cnt].mean(dim=0)
            out.append(F.normalize(mean_v, p=2, dim=-1))
            offset += cnt
        return torch.stack(out, dim=0)
