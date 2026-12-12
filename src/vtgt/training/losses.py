"""Cosine Triplet Margin Loss (paper Eq. 13)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineTripletMarginLoss(nn.Module):
    """L = mean(max(d(f(A), f(P)) - d(f(A), f(N)) + margin, 0)), d(u, v) = 1 - cos(u, v)."""

    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = float(margin)

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        d_ap = 1.0 - F.cosine_similarity(anchor, positive, dim=-1)
        d_an = 1.0 - F.cosine_similarity(anchor, negative, dim=-1)
        return torch.clamp(d_ap - d_an + self.margin, min=0.0).mean()
