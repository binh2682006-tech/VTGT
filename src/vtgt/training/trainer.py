"""VTGTTrainer: Adam (lr=1e-3, wd=5e-3), 100 epochs, early stopping patience 10 (paper Sec 5.3)."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import torch

from vtgt.config import VTGTConfig
from vtgt.data.feature_store import collate_feature_bundles
from vtgt.data.sampler import ExtremeTripletSampler
from vtgt.models.vtgt_net import VTGTModel
from vtgt.schemas import ImageFeatureBundle
from vtgt.training.losses import CosineTripletMarginLoss


@dataclass
class TrainResult:
    best_val_loss: float
    best_epoch: int
    epochs_ran: int
    checkpoint_path: Path
    history: list[dict[str, float]] = field(default_factory=list)


def save_vtgt_checkpoint(model: VTGTModel, cfg: VTGTConfig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": cfg.to_dict(),
            "d_img": model.d_img,
            "d_txt": model.d_txt,
            "d_global": model.d_global,
        },
        path,
    )


def load_vtgt_checkpoint(path: Path, device: str = "cpu") -> tuple[VTGTModel, VTGTConfig]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = VTGTConfig.from_dict(payload["config"])
    model = VTGTModel(cfg, d_img=int(payload["d_img"]), d_txt=int(payload["d_txt"]), d_global=int(payload["d_global"]))
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, cfg


class VTGTTrainer:
    """Trains VTGTModel with ExtremeTripletSampler and CosineTripletMarginLoss."""

    def __init__(self, model: VTGTModel, cfg: VTGTConfig, device: str = "cpu"):
        self.model = model
        self.cfg = cfg
        self.device = torch.device(device)
        self.model.to(self.device)
        self.loss_fn = CosineTripletMarginLoss(margin=cfg.margin_lambda)

    def _run_epoch(
        self,
        bundles: list[ImageFeatureBundle],
        sampler: ExtremeTripletSampler,
        optimizer: torch.optim.Optimizer | None,
        gen: torch.Generator,
    ) -> float:
        is_train = optimizer is not None
        self.model.train(is_train)
        n = len(bundles)
        order = torch.randperm(n, generator=gen) if is_train else torch.arange(n)
        bs = max(1, min(self.cfg.batch_size, n))
        total_loss = 0.0
        total_items = 0

        ctx = torch.enable_grad() if is_train else torch.no_grad()
        with ctx:
            for start in range(0, n, bs):
                a_idx = order[start : start + bs]
                p_idx, n_idx = sampler.sample_pos_neg_indices(a_idx)
                batch_a = collate_feature_bundles([bundles[int(i)] for i in a_idx]).to(self.device)
                batch_p = collate_feature_bundles([bundles[int(i)] for i in p_idx]).to(self.device)
                batch_n = collate_feature_bundles([bundles[int(i)] for i in n_idx]).to(self.device)

                z_a, _ = self.model(batch_a)
                z_p, _ = self.model(batch_p)
                z_n, _ = self.model(batch_n)
                loss = self.loss_fn(z_a, z_p, z_n)

                if optimizer is not None:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                count = int(a_idx.numel())
                total_loss += float(loss.item()) * count
                total_items += count
        return total_loss / max(1, total_items)

    def fit(
        self,
        train_bundles: list[ImageFeatureBundle],
        train_caption_embs: torch.Tensor,
        val_bundles: list[ImageFeatureBundle],
        val_caption_embs: torch.Tensor,
        checkpoint_path: Path,
    ) -> TrainResult:
        train_sampler = ExtremeTripletSampler(train_caption_embs, s=self.cfg.extreme_s, seed=self.cfg.seed)
        val_sampler = ExtremeTripletSampler(val_caption_embs, s=self.cfg.extreme_s, seed=self.cfg.seed + 1)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        gen = torch.Generator().manual_seed(self.cfg.seed)

        best_val = float("inf")
        best_epoch = 0
        best_state = copy.deepcopy(self.model.state_dict())
        no_improve = 0
        history: list[dict[str, float]] = []
        checkpoint_path = Path(checkpoint_path)

        for epoch in range(1, self.cfg.max_epochs + 1):
            train_loss = self._run_epoch(train_bundles, train_sampler, optimizer, gen)
            val_sampler.reseed(self.cfg.seed + 1)
            val_loss = self._run_epoch(val_bundles, val_sampler, None, gen)
            history.append({"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss})

            if val_loss < best_val - 1e-8:
                best_val = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                save_vtgt_checkpoint(self.model, self.cfg, checkpoint_path)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.cfg.patience:
                    break

        self.model.load_state_dict(best_state)
        if not checkpoint_path.exists():
            save_vtgt_checkpoint(self.model, self.cfg, checkpoint_path)
        return TrainResult(best_val, best_epoch, len(history), checkpoint_path, history)

    @torch.no_grad()
    def encode_bundles(self, bundles: list[ImageFeatureBundle], batch_size: int = 64) -> torch.Tensor:
        if not bundles:
            return torch.empty(0, self.cfg.gat_out_dim)
        self.model.eval()
        out: list[torch.Tensor] = []
        bs = max(1, batch_size)
        for start in range(0, len(bundles), bs):
            batch = collate_feature_bundles(bundles[start : start + bs]).to(self.device)
            z, _ = self.model(batch)
            out.append(z.cpu())
        return torch.cat(out, dim=0)
