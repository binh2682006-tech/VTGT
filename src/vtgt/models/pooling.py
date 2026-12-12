"""Graph-level pooling (paper Eq. 10-12 & Table 6 ablations: attention | max | avg | bbox)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphPooler(nn.Module):
    """Aggregates node embeddings [B, N, D] into L2-normalized graph embedding z [B, D] and weights beta [B, N]."""

    def __init__(self, in_dim: int = 64, pooling_type: str = "attention"):
        super().__init__()
        if pooling_type not in {"attention", "max", "avg", "bbox"}:
            raise ValueError(f"Unsupported pooling_type={pooling_type!r}")
        self.pooling_type = pooling_type
        if pooling_type == "attention":
            self.att_vec = nn.Linear(in_dim, 1, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        node_mask: torch.Tensor,
        union_areas: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # h: [B, N, D], node_mask: [B, N] bool
        mask_f = node_mask.to(h.dtype)
        denom = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

        if self.pooling_type == "attention":
            omega = self.att_vec(h).squeeze(-1)  # [B, N]
            omega = omega.masked_fill(~node_mask, -1e9)
            beta = torch.softmax(omega, dim=-1) * mask_f
            z = torch.bmm(beta.unsqueeze(1), h).squeeze(1)
        elif self.pooling_type == "bbox":
            if union_areas is None:
                raise ValueError("union_areas is required for pooling_type='bbox'")
            scores = union_areas.to(h.dtype).masked_fill(~node_mask, -1e9)
            beta = torch.softmax(scores, dim=-1) * mask_f
            z = torch.bmm(beta.unsqueeze(1), h).squeeze(1)
        elif self.pooling_type == "avg":
            beta = mask_f / denom
            z = torch.bmm(beta.unsqueeze(1), h).squeeze(1)
        else:  # max
            h_masked = h.masked_fill(~node_mask.unsqueeze(-1), -1e9)
            z = h_masked.max(dim=1).values
            beta = mask_f / denom

        return F.normalize(z, p=2, dim=-1), beta
