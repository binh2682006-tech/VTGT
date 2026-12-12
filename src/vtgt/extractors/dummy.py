"""Lightweight deterministic offline backbones for smoke tests, demos, and CI."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from vtgt.schemas import BoundingBox, ObjectNode, SceneGraphRecord, VisualTriplet


def _hash_vec(text: str, dim: int) -> torch.Tensor:
    raw = hashlib.sha256(text.encode("utf-8")).digest()
    vals = [(raw[i % len(raw)] / 127.5) - 1.0 for i in range(dim)]
    return F.normalize(torch.tensor(vals, dtype=torch.float32), p=2, dim=-1)


class DummyResNetBackbone(nn.Module):
    """Fast 32-D color-histogram + spatial-pool stand-in for ResNet-152."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, H, W] -> 4x2 grid RGB averages (24-D) + global stats (8-D) = 32-D
        grid = F.adaptive_avg_pool2d(x, (2, 4)).flatten(1)  # 24-D
        g_mean = x.mean(dim=(-2, -1))
        g_std = x.std(dim=(-2, -1))
        g_max = x.amax(dim=(-2, -1))[:, :2]
        return torch.cat([grid, g_mean, g_std, g_max], dim=-1)


class DummyVisualTextBackbone:
    """Deterministic 32-D image crop & 16-D relation text embeddings (zero downloads)."""

    def __init__(self, d_img: int = 32, d_txt: int = 16):
        self.d_img = d_img
        self.d_txt = d_txt

    def encode_images(self, pil_images: list[Image.Image]) -> torch.Tensor:
        rows = []
        for im in pil_images:
            arr = np.asarray(im.convert("RGB").resize((8, 8)), dtype=np.float32) / 255.0
            mean_rgb = arr.mean(axis=(0, 1))
            std_rgb = arr.std(axis=(0, 1))
            quads = arr.reshape(2, 4, 2, 4, 3).mean(axis=(1, 3)).reshape(-1)  # 12-D
            feat = np.concatenate([mean_rgb, std_rgb, quads])  # 18-D
            if len(feat) < self.d_img:
                feat = np.pad(feat, (0, self.d_img - len(feat)), mode="wrap")
            rows.append(F.normalize(torch.tensor(feat[: self.d_img], dtype=torch.float32), p=2, dim=-1))
        return torch.stack(rows, dim=0)

    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        return torch.stack([_hash_vec(t, self.d_txt) for t in texts], dim=0)


class DummyTextLMBackbone:
    """Deterministic 24-D bag-of-words hashed sentence encoder."""

    def __init__(self, dim: int = 24):
        self.dim = dim

    def encode(self, texts: list[str]) -> torch.Tensor:
        rows = []
        for t in texts:
            words = [w.strip(".,!?").lower() for w in t.split() if w.strip(".,!?")] or ["empty"]
            v = torch.stack([_hash_vec(w, self.dim) for w in words], dim=0).mean(dim=0)
            rows.append(F.normalize(v, p=2, dim=-1))
        return torch.stack(rows, dim=0)


class DummySceneGraphBackend:
    """Generates a deterministic 4-object, 4-triplet scene graph from quadrant colors."""

    _RELATIONS = ("near", "above", "left_of", "has")

    def generate(self, image_id: str, image_path: Path) -> SceneGraphRecord:
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            arr = np.asarray(rgb.resize((4, 4)), dtype=np.float32)
        hw, hh = max(1, w // 2), max(1, h // 2)
        quads = [
            (BoundingBox(0, 0, hw, hh), arr[:2, :2].mean(axis=(0, 1))),
            (BoundingBox(hw, 0, w, hh), arr[:2, 2:].mean(axis=(0, 1))),
            (BoundingBox(0, hh, hw, h), arr[2:, :2].mean(axis=(0, 1))),
            (BoundingBox(hw, hh, w, h), arr[2:, 2:].mean(axis=(0, 1))),
        ]
        objects = []
        for i, (box, mean_c) in enumerate(quads):
            dom = ("red", "green", "blue")[int(np.argmax(mean_c))]
            objects.append(ObjectNode(f"{dom}_region_{i}", box, score=1.0 - 0.05 * i))
        triplets = [
            VisualTriplet(0, self._RELATIONS[0], 1, 0.95),
            VisualTriplet(0, self._RELATIONS[1], 2, 0.90),
            VisualTriplet(1, self._RELATIONS[2], 3, 0.85),
            VisualTriplet(2, self._RELATIONS[3], 3, 0.80),
        ]
        return SceneGraphRecord(str(image_id), w, h, objects, triplets).ensure_valid()
