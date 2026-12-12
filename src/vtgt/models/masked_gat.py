"""Pure-PyTorch 2-layer Multi-Head Masked GAT with ELU activation (paper Algorithm 2 & Eq. 6-9)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadMaskedGATLayer(nn.Module):
    """Dense masked multi-head GAT layer: e_ij = ELU(a^T [W y_i || W y_j])."""

    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 4):
        super().__init__()
        if out_dim % num_heads != 0:
            raise ValueError(f"out_dim ({out_dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(num_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.empty(num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, in_dim], adj: [B, N, N] bool, node_mask: [B, N] bool
        bsz, n_nodes, _ = x.shape
        h = self.lin(x).view(bsz, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, Dh]

        src_score = (h * self.a_src.view(1, self.num_heads, 1, self.head_dim)).sum(dim=-1, keepdim=True)  # [B, H, N, 1]
        dst_score = (h * self.a_dst.view(1, self.num_heads, 1, self.head_dim)).sum(dim=-1).unsqueeze(-2)   # [B, H, 1, N]
        e = F.elu(src_score + dst_score)  # [B, H, N, N]

        mask_4d = adj.unsqueeze(1)  # [B, 1, N, N]
        e = e.masked_fill(~mask_4d, -1e9)
        alpha = torch.softmax(e, dim=-1)
        alpha = alpha * mask_4d.to(alpha.dtype)  # zero out fully-masked padding rows

        out = torch.matmul(alpha, h)  # [B, H, N, Dh]
        out = F.elu(out)
        out = out.transpose(1, 2).contiguous().view(bsz, n_nodes, self.num_heads * self.head_dim)
        return out * node_mask.unsqueeze(-1).to(out.dtype)


class HierarchicalMaskedGAT(nn.Module):
    """2-layer Multi-Head Masked GAT (in_dim -> 128 -> 64, ELU) per paper Sec 4.2.1 & 5.3."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.layer1 = MultiHeadMaskedGATLayer(in_dim, hidden_dim, num_heads=num_heads)
        self.layer2 = MultiHeadMaskedGATLayer(hidden_dim, out_dim, num_heads=num_heads)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        h = self.layer1(x, adj, node_mask)
        return self.layer2(h, adj, node_mask)
