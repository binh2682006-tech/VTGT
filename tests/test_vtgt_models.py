import torch
import pytest
from vtgt.config import VTGTConfig
from vtgt.schemas import ImageFeatureBundle
from vtgt.data.feature_store import collate_feature_bundles
from vtgt.models.local_encoder import TripletLocalEncoder
from vtgt.models.graph_transform import build_similarity_adjacency
from vtgt.models.vtgt_net import VTGTModel


def test_gru_local_encoder_captures_asymmetry_unlike_avg():
    torch.manual_seed(0)
    x_s, x_r, x_o = torch.randn(2, 4, 16), torch.randn(2, 4, 12), torch.randn(2, 4, 16)
    gru = TripletLocalEncoder(16, 12, d_local=32, encoder_type="gru")
    avg = TripletLocalEncoder(16, 12, d_local=32, encoder_type="avg")
    assert not torch.allclose(gru(x_s, x_r, x_o), gru(x_o, x_r, x_s), atol=1e-4)
    assert torch.allclose(avg(x_s, x_r, x_o), avg(x_o, x_r, x_s), atol=1e-6)


def test_top_20_percent_adjacency_is_symmetric_and_respects_mask():
    feats = torch.tensor([[[1.0, 0.0], [0.95, 0.31], [0.0, 1.0], [-1.0, 0.0], [0.5, 0.5]]])
    mask = torch.tensor([[True, True, True, True, False]])  # n=4 -> M=12 off-diag -> 20% = 2 directed edges (1 symmetric pair)
    adj = build_similarity_adjacency(feats, mask, link_ratio_pct=20.0)
    assert torch.equal(adj, adj.transpose(1, 2))
    assert not adj[0, 4].any() and not adj[0, :, 4].any()
    assert adj[0, 0, 1] and adj[0, 1, 0]  # closest pair linked
    assert adj[0, 0, 0] and adj[0, 3, 3]  # self-loops preserved


@pytest.mark.parametrize("overrides", [
    {},
    {"use_graph_transform": False},
    {"use_graph_transform": False, "directed_scene_graph": True},
    {"local_encoder_type": "avg"},
    {"local_encoder_type": "mlp"},
    {"feature_mode": "local_only"},
    {"feature_mode": "global_only"},
    {"pooling_type": "max"},
    {"pooling_type": "avg"},
    {"pooling_type": "bbox"},
])
def test_single_triplet_and_padded_batch_produce_finite_embeddings(overrides):
    cfg = VTGTConfig(**overrides)
    b_single = ImageFeatureBundle("s1", torch.randn(1, 16), torch.tensor([[0.1, 0.1, 0.5, 0.5]]), torch.tensor([[0, 0]]), torch.randn(1, 12), torch.randn(1, 24))
    b_multi = ImageFeatureBundle("s2", torch.randn(6, 16), torch.rand(6, 4), torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]), torch.randn(5, 12), torch.randn(5, 24))
    batch = collate_feature_bundles([b_single, b_multi])
    model = VTGTModel(cfg, d_img=16, d_txt=12, d_global=24)
    z, beta = model(batch)
    assert z.shape == (2, 64)
    assert torch.isfinite(z).all() and torch.isfinite(beta).all()
    assert torch.allclose(z.norm(dim=-1), torch.ones(2), atol=1e-5)
    z.sum().backward()
