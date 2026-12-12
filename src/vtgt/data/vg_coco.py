"""VG-COCO manifest construction (paper Sec 5.1) and JSONL manifest IO."""
from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

_ALPHA_WORD = re.compile(r"[A-Za-z]+")


@dataclass
class ManifestRecord:
    image_id: str
    image_path: str
    captions: list[str] = field(default_factory=list)
    split: str = "train"


def is_valid_caption(text: str) -> bool:
    """Builder rule for "ambiguous or incomplete" captions (paper Sec 5.1).

    A caption is kept iff it has >= 3 alphabetic words and >= 15 non-whitespace characters.
    """
    if not isinstance(text, str):
        return False
    words = [w for w in text.split() if _ALPHA_WORD.search(w)]
    non_ws = len("".join(text.split()))
    return len(words) >= 3 and non_ws >= 15


def split_counts(n: int, ratios: tuple[float, float, float] = (0.7, 0.2, 0.1)) -> tuple[int, int, int]:
    """Deterministic 7:2:1 counts; every split gets >= 1 item when n >= 3."""
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    if n >= 3:
        n_train = min(max(n_train, 1), n - 2)
        n_val = min(max(n_val, 1), n - n_train - 1)
    else:
        n_train, n_val = min(n_train, n), 0
    return n_train, n_val, n - n_train - n_val


def assign_splits(image_ids: list[str], seed: int = 42) -> dict[str, str]:
    ids = sorted(image_ids)
    random.Random(seed).shuffle(ids)
    n_train, n_val, _ = split_counts(len(ids))
    out: dict[str, str] = {}
    for i, image_id in enumerate(ids):
        out[image_id] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return out


def _find_image(image_roots: list[Path], vg_id: str) -> Path | None:
    for root in image_roots:
        for ext in (".jpg", ".jpeg", ".png"):
            p = Path(root) / f"{vg_id}{ext}"
            if p.exists():
                return p
    return None


def merge_vg_and_coco(
    vg_image_data_json: Path,
    coco_caption_jsons: list[Path],
    image_roots: list[Path],
    seed: int = 42,
) -> list[ManifestRecord]:
    """Join Visual Genome images with MS-COCO captions through `coco_id`.

    Images without a COCO match, without a file on disk, or without any valid caption are excluded.
    """
    with open(vg_image_data_json, "r", encoding="utf-8") as fh:
        vg_images = json.load(fh)

    captions_by_coco: dict[int, list[str]] = {}
    for cap_path in coco_caption_jsons:
        with open(cap_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        for ann in data.get("annotations", []):
            captions_by_coco.setdefault(int(ann["image_id"]), []).append(str(ann["caption"]).strip())

    kept: dict[str, ManifestRecord] = {}
    for item in vg_images:
        coco_id = item.get("coco_id")
        if coco_id is None:
            continue
        caps = [c for c in captions_by_coco.get(int(coco_id), []) if is_valid_caption(c)]
        if not caps:
            continue
        vg_id = str(item.get("image_id", item.get("id")))
        path = _find_image(image_roots, vg_id)
        if path is None:
            continue
        kept[vg_id] = ManifestRecord(vg_id, str(path), caps)

    splits = assign_splits(list(kept), seed=seed)
    records = sorted(kept.values(), key=lambda r: (len(r.image_id), r.image_id))
    for r in records:
        r.split = splits[r.image_id]
    return records


def save_manifest(records: Iterable[ManifestRecord], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


def load_manifest(path: Path, split: str | None = None) -> list[ManifestRecord]:
    out: list[ManifestRecord] = []
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = ManifestRecord(**json.loads(line))
            if split is None or rec.split == split:
                out.append(rec)
    return out
