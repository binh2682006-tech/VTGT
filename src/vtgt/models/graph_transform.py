"""Dynamic visual triplet-based graph transformation (paper Algorithm 1 & Eq. 5)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def build_similarity_adjacency(
    node_features: torch.Tensor,
    node_mask: torch.Tensor,
    link_ratio_pct: float = 20.0,
) -> torch.Tensor:
    """Build symmetric top-k% cosine similarity adjacency mask [B, T, T] with self-loops.

    For each graph with n valid triplets:
    - If n <= 1: only self-loop R(0, 0) = True.
    - If n >= 2: select top max(1, round(n*(n-1)/2 * k / 100)) unordered off-diagonal pairs
      and mirror them symmetrically, plus self-loops for all valid nodes.
    Padding rows and columns remain strictly False.
    """
    bsz, t_max, _ = node_features.shape
    device = node_features.device
    normed = F.normalize(node_features.float(), p=2, dim=-1)
    sim = torch.bmm(normed, normed.transpose(1, 2))  # [B, T, T]

    adj = torch.zeros(bsz, t_max, t_max, dtype=torch.bool, device=device)
    for b in range(bsz):
        valid_idx = torch.nonzero(node_mask[b], as_tuple=False).squeeze(-1)
        n = int(valid_idx.numel())
        if n == 0:
            continue
        adj[b, valid_idx, valid_idx] = True
        if n < 2:
            continue
        sub_sim = sim[b].index_select(0, valid_idx).index_select(1, valid_idx)  # [n, n]
        tri_u, tri_v = torch.triu_indices(n, n, offset=1, device=device)
        pair_scores = sub_sim[tri_u, tri_v]
        total_pairs = int(pair_scores.numel())
        k_pairs = max(1, min(total_pairs, int(round(total_pairs * (link_ratio_pct / 100.0)))))
        top_pos = torch.topk(pair_scores, k=k_pairs, largest=True).indices
        u_nodes = valid_idx[tri_u[top_pos]]
        v_nodes = valid_idx[tri_v[top_pos]]
        adj[b, u_nodes, v_nodes] = True
        adj[b, v_nodes, u_nodes] = True
    return adj
