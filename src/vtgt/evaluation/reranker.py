"""Two-stage retrieval evaluator: Stage-1 ResNet-152 top-100 -> Stage-2 VTGT re-ranking (paper Sec 5.3)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vtgt.evaluation.metrics import compute_ap_at_k, compute_ndcg_at_k


@dataclass
class EvaluationReport:
    ndcg_at_k: dict[int, float]
    ndcg_cont_at_k: dict[int, float]
    map_at_k: dict[int, float]
    num_queries: int


class TwoStageEvaluator:
    """Evaluates image retrieval via ResNet-152 top-M selection and VTGT re-ranking."""

    def __init__(
        self,
        ks: tuple[int, ...] = (5, 10, 20, 30, 40, 50),
        stage1_top_m: int = 100,
        relevance_threshold: float = 0.5,
    ):
        self.ks = tuple(int(k) for k in ks)
        self.stage1_top_m = int(stage1_top_m)
        self.relevance_threshold = float(relevance_threshold)

    def evaluate(
        self,
        query_ids: list[str],
        query_resnet: torch.Tensor,
        query_vtgt: torch.Tensor,
        query_sbert: torch.Tensor,
        gallery_ids: list[str],
        gallery_resnet: torch.Tensor,
        gallery_vtgt: torch.Tensor,
        gallery_sbert: torch.Tensor,
    ) -> EvaluationReport:
        num_q = len(query_ids)
        if num_q == 0 or len(gallery_ids) == 0:
            zeros = {k: 0.0 for k in self.ks}
            return EvaluationReport(dict(zeros), dict(zeros), dict(zeros), 0)

        q_res = F.normalize(query_resnet.float(), p=2, dim=-1)
        g_res = F.normalize(gallery_resnet.float(), p=2, dim=-1)
        q_vtg = F.normalize(query_vtgt.float(), p=2, dim=-1)
        g_vtg = F.normalize(gallery_vtgt.float(), p=2, dim=-1)
        q_sbt = F.normalize(query_sbert.float(), p=2, dim=-1)
        g_sbt = F.normalize(gallery_sbert.float(), p=2, dim=-1)

        res_sim = q_res @ g_res.T      # [Q, G]
        vtg_sim = q_vtg @ g_vtg.T      # [Q, G]
        sbt_sim = q_sbt @ g_sbt.T      # [Q, G]

        ndcg_sums = {k: 0.0 for k in self.ks}
        ndcg_cont_sums = {k: 0.0 for k in self.ks}
        ap_sums = {k: 0.0 for k in self.ks}

        gallery_index = {gid: idx for idx, gid in enumerate(gallery_ids)}
        valid_queries = 0

        for qi, qid in enumerate(query_ids):
            scores_s1 = res_sim[qi].clone()
            self_idx = gallery_index.get(qid)
            if self_idx is not None:
                scores_s1[self_idx] = float("-inf")
            avail = len(gallery_ids) - (1 if self_idx is not None else 0)
            if avail <= 0:
                continue
            valid_queries += 1

            m = min(self.stage1_top_m, avail)
            cand_idx = torch.topk(scores_s1, k=m, largest=True).indices
            cand_vtg_scores = vtg_sim[qi, cand_idx]
            rerank_order = torch.argsort(cand_vtg_scores, descending=True)
            ranked_idx = cand_idx[rerank_order]

            pool_sbert = sbt_sim[qi, cand_idx]
            ranked_sbert = sbt_sim[qi, ranked_idx]

            pool_bin = (pool_sbert > self.relevance_threshold).float()
            ranked_bin = (ranked_sbert > self.relevance_threshold).float()
            pool_cont = pool_sbert.clamp(min=0.0)
            ranked_cont = ranked_sbert.clamp(min=0.0)

            for k in self.ks:
                ndcg_sums[k] += compute_ndcg_at_k(ranked_bin, pool_bin, k)
                ndcg_cont_sums[k] += compute_ndcg_at_k(ranked_cont, pool_cont, k)
                ap_sums[k] += compute_ap_at_k(ranked_bin, k)

        denom = float(max(1, valid_queries))
        return EvaluationReport(
            ndcg_at_k={k: ndcg_sums[k] / denom for k in self.ks},
            ndcg_cont_at_k={k: ndcg_cont_sums[k] / denom for k in self.ks},
            map_at_k={k: ap_sums[k] / denom for k in self.ks},
            num_queries=valid_queries,
        )
