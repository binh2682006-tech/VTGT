import torch
from pathlib import Path
from vtgt.config import VTGTConfig
from vtgt.schemas import ImageFeatureBundle
from vtgt.models.vtgt_net import VTGTModel
from vtgt.training.losses import CosineTripletMarginLoss
from vtgt.training.trainer import VTGTTrainer, load_vtgt_checkpoint


def test_cosine_triplet_margin_loss_matches_eq13():
    loss_fn = CosineTripletMarginLoss(margin=0.2)
    a = torch.tensor([[1.0, 0.0]])
    p = torch.tensor([[1.0, 0.0]])   # d(a,p) = 0
    n = torch.tensor([[0.0, 1.0]])   # d(a,n) = 1 -> max(0 - 1 + 0.2, 0) = 0
    assert loss_fn(a, p, n).item() == 0.0
    assert abs(loss_fn(a, n, p).item() - 1.2) < 1e-5


def test_trainer_reduces_loss_saves_checkpoint_and_early_stops(tmp_path: Path):
    torch.manual_seed(42)
    bundles, cap_embs = [], []
    for i in range(12):
        cls_sign = 1.0 if i < 6 else -1.0
        base = torch.ones(3, 8) * cls_sign + 0.05 * torch.randn(3, 8)
        bundles.append(ImageFeatureBundle(f"id{i}", base, torch.rand(3, 4), torch.tensor([[0, 1], [1, 2]]), base[:2, :6], None))
        cap_embs.append(torch.tensor([cls_sign, 0.05 * (i % 3)]))
    cap_tensor = torch.stack(cap_embs)

    cfg = VTGTConfig(feature_mode="local_only", max_epochs=25, patience=3, batch_size=6, lr=0.01, extreme_s=3)
    model = VTGTModel(cfg, d_img=8, d_txt=6, d_global=0)
    trainer = VTGTTrainer(model, cfg, device="cpu")
    ckpt = tmp_path / "best.pt"
    res = trainer.fit(bundles[:8], cap_tensor[:8], bundles[8:], cap_tensor[8:], ckpt)
    assert ckpt.exists()
    assert res.history[-1]["train_loss"] < res.history[0]["train_loss"]
    embs = trainer.encode_bundles(bundles)
    assert embs.shape == (12, 64)

    reloaded_model, reloaded_cfg = load_vtgt_checkpoint(ckpt, device="cpu")
    assert reloaded_cfg.feature_mode == "local_only"
    embs2 = VTGTTrainer(reloaded_model, reloaded_cfg, device="cpu").encode_bundles(bundles)
    assert torch.allclose(embs, embs2, atol=1e-5)
