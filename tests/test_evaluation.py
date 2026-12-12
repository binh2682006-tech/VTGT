import math
import torch
from vtgt.evaluation.metrics import compute_ap_at_k, compute_ndcg_at_k
from vtgt.evaluation.reranker import TwoStageEvaluator


def test_ap_and_ndcg_exact_formulas():
    # Top-4 binary rels: [1, 0, 1, 0] -> m=2 -> P(1)=1/1, P(3)=2/3 -> AP@4 = (1 + 2/3)/2 = 5/6
    assert math.isclose(compute_ap_at_k([1, 0, 1, 0], k=4), 5.0 / 6.0, rel_tol=1e-6)
    pool = [0.0, 1.0, 1.0, 0.0, 1.0]
    ranked = [1.0, 0.0, 1.0, 0.0, 1.0]
    dcg3 = 1.0 / math.log2(2) + 0.0 + 1.0 / math.log2(4)
    idcg3 = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    assert math.isclose(compute_ndcg_at_k(ranked, pool, k=3), dcg3 / idcg3, rel_tol=1e-6)


def test_zero_relevant_candidates_and_small_gallery_return_zero_without_nan():
    assert compute_ap_at_k([0, 0, 0], k=5) == 0.0
    assert compute_ndcg_at_k([0.0, 0.0], [0.0, 0.0], k=5) == 0.0

    ids = [f"q{i}" for i in range(6)]
    resnet = torch.eye(6)
    vtgt = torch.eye(6)
    sbert = torch.eye(6)  # all off-diagonal similarities = 0.0 <= 0.5 -> zero relevant items
    report = TwoStageEvaluator(ks=(5, 10), stage1_top_m=100, relevance_threshold=0.5).evaluate(
        ids, resnet, vtgt, sbert, ids, resnet, vtgt, sbert
    )
    assert report.ndcg_at_k[5] == 0.0 and report.map_at_k[5] == 0.0
    assert not any(math.isnan(v) for v in report.ndcg_cont_at_k.values())


def test_two_stage_reranker_improves_over_resnet_when_vtgt_matches_sbert():
    # 2 semantic clusters: {0..3} and {4..7}; ResNet is uniform noise, VTGT matches SBERT exactly
    ids = [f"img{i}" for i in range(8)]
    torch.manual_seed(0)
    resnet = torch.ones(8, 4) + 0.01 * torch.randn(8, 4)
    sbert = torch.tensor([[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 4)
    vtgt = sbert.clone()
    report = TwoStageEvaluator(ks=(3,), stage1_top_m=100, relevance_threshold=0.5).evaluate(
        ids, resnet, vtgt, sbert, ids, resnet, vtgt, sbert
    )
    assert math.isclose(report.ndcg_at_k[3], 1.0, rel_tol=1e-6)
    assert math.isclose(report.map_at_k[3], 1.0, rel_tol=1e-6)
