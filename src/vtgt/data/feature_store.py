"""Offline feature store (one .pt file per image) and padded batch collation."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from vtgt.schemas import ImageFeatureBundle

_SAFE = re.compile(r"[^A-Za-z0-9_.-]")


def _safe_name(image_id: str) -> str:
    """Filesystem-safe, collision-free file stem for an arbitrary image id."""
    stem = _SAFE.sub("_", image_id)[:80]
    digest = hashlib.sha1(image_id.encode("utf-8")).hexdigest()[:10]
    return f"{stem}-{digest}"


def _atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class FeatureStore:
    """Disk-backed store of ImageFeatureBundle objects and named embedding matrices."""

    def __init__(self, root_dir: Path):
        self.root = Path(root_dir)
        self.bundle_dir = self.root / "bundles"
        self.emb_dir = self.root / "embeddings"
        self.bundle_dir.mkdir(parents=True, exist_ok=True)
        self.emb_dir.mkdir(parents=True, exist_ok=True)

    def _bundle_path(self, image_id: str) -> Path:
        return self.bundle_dir / f"{_safe_name(image_id)}.pt"

    def save_bundle(self, bundle: ImageFeatureBundle) -> None:
        payload = {
            "image_id": bundle.image_id,
            "obj_features": bundle.obj_features.detach().cpu().float(),
            "obj_bboxes_norm": bundle.obj_bboxes_norm.detach().cpu().float(),
            "triplet_obj_indices": bundle.triplet_obj_indices.detach().cpu().long(),
            "rel_features": bundle.rel_features.detach().cpu().float(),
            "global_features": None if bundle.global_features is None else bundle.global_features.detach().cpu().float(),
            "triplet_labels": list(bundle.triplet_labels),
        }
        _atomic_save(payload, self._bundle_path(bundle.image_id))

    def has_bundle(self, image_id: str) -> bool:
        return self._bundle_path(image_id).exists()

    def load_bundle(self, image_id: str) -> ImageFeatureBundle:
        d = torch.load(self._bundle_path(image_id), map_location="cpu", weights_only=False)
        return ImageFeatureBundle(
            d["image_id"], d["obj_features"], d["obj_bboxes_norm"], d["triplet_obj_indices"],
            d["rel_features"], d.get("global_features"), list(d.get("triplet_labels", [])),
        )

    def set_global_features(self, image_id: str, global_features: torch.Tensor) -> None:
        b = self.load_bundle(image_id)
        if global_features.shape[0] != b.triplet_obj_indices.shape[0]:
            raise ValueError(f"{image_id}: global features rows {global_features.shape[0]} != |T| {b.triplet_obj_indices.shape[0]}")
        b.global_features = global_features
        self.save_bundle(b)

    def save_embeddings(self, name: str, ids: list[str], tensor: torch.Tensor) -> None:
        if len(ids) != tensor.shape[0]:
            raise ValueError("ids and tensor rows differ")
        _atomic_save({"ids": list(ids), "tensor": tensor.detach().cpu().float()}, self.emb_dir / f"{name}.pt")

    def load_embeddings(self, name: str) -> tuple[list[str], torch.Tensor]:
        d = torch.load(self.emb_dir / f"{name}.pt", map_location="cpu", weights_only=False)
        return list(d["ids"]), d["tensor"]

    def has_embeddings(self, name: str) -> bool:
        return (self.emb_dir / f"{name}.pt").exists()


@dataclass
class PaddedGraphBatch:
    image_ids: list[str]
    obj_features: torch.Tensor          # [B, V_max, d_img]
    obj_bboxes_norm: torch.Tensor       # [B, V_max, 4]
    obj_mask: torch.Tensor              # [B, V_max] bool
    triplet_obj_indices: torch.Tensor   # [B, T_max, 2] long (padding -> 0)
    rel_features: torch.Tensor          # [B, T_max, d_txt]
    global_features: Optional[torch.Tensor]  # [B, T_max, d_global] or None
    triplet_mask: torch.Tensor          # [B, T_max] bool

    def to(self, device: torch.device | str) -> "PaddedGraphBatch":
        mv = lambda t: None if t is None else t.to(device)  # noqa: E731
        return PaddedGraphBatch(
            self.image_ids, mv(self.obj_features), mv(self.obj_bboxes_norm), mv(self.obj_mask),
            mv(self.triplet_obj_indices), mv(self.rel_features), mv(self.global_features), mv(self.triplet_mask),
        )


def collate_feature_bundles(bundles: list[ImageFeatureBundle]) -> PaddedGraphBatch:
    if not bundles:
        raise ValueError("cannot collate an empty list of bundles")
    B = len(bundles)
    v_max = max(int(b.obj_features.shape[0]) for b in bundles)
    t_max = max(int(b.triplet_obj_indices.shape[0]) for b in bundles)
    d_img = int(bundles[0].obj_features.shape[1])
    d_txt = int(bundles[0].rel_features.shape[1])
    has_global = all(b.global_features is not None for b in bundles)
    d_glob = int(bundles[0].global_features.shape[1]) if has_global else 0

    obj = torch.zeros(B, v_max, d_img)
    boxes = torch.zeros(B, v_max, 4)
    obj_mask = torch.zeros(B, v_max, dtype=torch.bool)
    tidx = torch.zeros(B, t_max, 2, dtype=torch.long)
    rel = torch.zeros(B, t_max, d_txt)
    glob = torch.zeros(B, t_max, d_glob) if has_global else None
    tmask = torch.zeros(B, t_max, dtype=torch.bool)

    for i, b in enumerate(bundles):
        v, t = int(b.obj_features.shape[0]), int(b.triplet_obj_indices.shape[0])
        if t > 0 and int(b.triplet_obj_indices.max()) >= v:
            raise ValueError(f"{b.image_id}: triplet index out of range for {v} objects")
        obj[i, :v] = b.obj_features.float()
        boxes[i, :v] = b.obj_bboxes_norm.float()
        obj_mask[i, :v] = True
        tidx[i, :t] = b.triplet_obj_indices.long()
        rel[i, :t] = b.rel_features.float()
        if glob is not None:
            glob[i, :t] = b.global_features.float()
        tmask[i, :t] = True
    return PaddedGraphBatch([b.image_id for b in bundles], obj, boxes, obj_mask, tidx, rel, glob, tmask)
