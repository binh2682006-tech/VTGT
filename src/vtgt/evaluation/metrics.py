"""Exact nDCG@K and AP@K metrics matching Equations (14)-(17) and Table 2 monotonicity."""
from __future__ import annotations

import math
from typing import Sequence

import torch


def _to_float_list(values: Sequence[float] | Sequence[int] | torch.Tensor) -> list[float]:
    if isinstance(values, torch.Tensor):
        return [float(x) for x in values.detach().cpu().flatten().tolist()]
    return [float(x) for x in values]


def compute_dcg_at_k(rels: Sequence[float] | torch.Tensor, k: int) -> float:
    """DCG@K = sum_{i=1}^{min(K, len)} rel_i / log2(i + 1) (paper Eq. 14)."""
    vals = _to_float_list(rels)[: max(0, int(k))]
    return sum(r / math.log2(i + 2.0) for i, r in enumerate(vals))


def compute_ndcg_at_k(
    ranked_rels: Sequence[float] | torch.Tensor,
    candidate_pool_rels: Sequence[float] | torch.Tensor,
    k: int,
) -> float:
    """nDCG@K = DCG@K / IDCG@K (paper Eq. 15); returns 0.0 when IDCG@K == 0."""
    ideal = sorted(_to_float_list(candidate_pool_rels), reverse=True)
    idcg = compute_dcg_at_k(ideal, k)
    if idcg <= 0.0:
        return 0.0
    dcg = compute_dcg_at_k(ranked_rels, k)
    return dcg / idcg


def compute_ap_at_k(binary_rels: Sequence[int] | Sequence[float] | torch.Tensor, k: int) -> float:
    """AP@K = (1 / m) * sum_{i=1}^K P(i) * rel_i (paper Eq. 16), m = sum_{i=1}^K rel_i."""
    vals = [1 if x > 0.5 else 0 for x in _to_float_list(binary_rels)[: max(0, int(k))]]
    m = sum(vals)
    if m == 0:
        return 0.0
    hits = 0
    total_prec = 0.0
    for i, rel in enumerate(vals, start=1):
        if rel:
            hits += 1
            total_prec += hits / float(i)
    return total_prec / float(m)
