"""Stage-1 ResNet-152 visual feature extractor (paper Sec 5.3 & 5.4.1)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


def _default_transform() -> Callable[[Image.Image], torch.Tensor]:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def _build_resnet152_backbone() -> nn.Module:
    from torchvision.models import ResNet152_Weights, resnet152

    model = resnet152(weights=ResNet152_Weights.IMAGENET1K_V2)
    model.fc = nn.Identity()  # Last hidden layer (2048-D) per paper Sec 5.4.1
    return model


class ResNetVisualExtractor:
    """Extracts L2-normalized ResNet-152 embeddings for Stage-1 top-100 retrieval."""

    def __init__(self, device: str = "cpu", backbone: nn.Module | None = None):
        self.device = torch.device(device)
        self.backbone = (backbone if backbone is not None else _build_resnet152_backbone()).to(self.device)
        self.backbone.eval()
        self.transform = _default_transform()

    @torch.no_grad()
    def extract_paths(self, image_paths: list[Path], batch_size: int = 32) -> torch.Tensor:
        if not image_paths:
            return torch.empty(0, 0)
        chunks: list[torch.Tensor] = []
        for start in range(0, len(image_paths), max(1, batch_size)):
            batch_paths = image_paths[start : start + batch_size]
            imgs = []
            for p in batch_paths:
                with Image.open(p) as im:
                    imgs.append(self.transform(im.convert("RGB")))
            x = torch.stack(imgs, dim=0).to(self.device)
            feats = self.backbone(x)
            if feats.ndim > 2:
                feats = feats.flatten(1)
            chunks.append(F.normalize(feats.float(), p=2, dim=-1).cpu())
        return torch.cat(chunks, dim=0)
