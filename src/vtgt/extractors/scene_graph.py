"""Pluggable Scene Graph Generation backends (Precomputed, EGTR Adapter, Groq VLM SGG)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Protocol

import httpx
from PIL import Image

from vtgt.groq_pool.key_pool import GroqKeyPool
from vtgt.groq_pool.prompts import _extract_json_dict
from vtgt.groq_pool.vlm_client import encode_image_to_data_url, post_chat_completion
from vtgt.schemas import BoundingBox, ObjectNode, SceneGraphRecord, VisualTriplet


class SceneGraphGenerator(Protocol):
    def generate(self, image_id: str, image_path: Path) -> SceneGraphRecord: ...


def _image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as im:
        return im.size


def _parse_vg_or_standard_record(image_id: str, data: dict[str, Any], width: int, height: int) -> SceneGraphRecord:
    """Supports both our standard schema and Visual Genome scene_graphs.json schema."""
    if "relationships" in data and "triplets" not in data:
        # Native Visual Genome scene_graphs.json format
        obj_map: dict[int, int] = {}
        objects: list[ObjectNode] = []
        for o in data.get("objects", []):
            names = o.get("names") or [o.get("name", "object")]
            x, y, w, h = float(o.get("x", 0)), float(o.get("y", 0)), float(o.get("w", 1)), float(o.get("h", 1))
            obj_map[int(o["object_id"])] = len(objects)
            objects.append(ObjectNode(str(names[0]), BoundingBox(x, y, x + w, y + h), float(o.get("score", 1.0))))
        triplets: list[VisualTriplet] = []
        for r in data.get("relationships", []):
            s_id = int(r["subject_id"]) if "subject_id" in r else int(r["subject"]["object_id"])
            o_id = int(r["object_id"]) if "object_id" in r else int(r["object"]["object_id"])
            if s_id in obj_map and o_id in obj_map:
                triplets.append(VisualTriplet(obj_map[s_id], str(r.get("predicate", "near")), obj_map[o_id], float(r.get("score", 1.0))))
        return SceneGraphRecord(image_id, width, height, objects, triplets)

    rec = SceneGraphRecord.from_dict(data, image_id=image_id)
    if rec.width <= 1 or rec.height <= 1:
        rec.width, rec.height = width, height
    return rec


class PrecomputedSceneGraphBackend:
    """Loads pre-extracted scene graphs (EGTR JSON export or VG scene_graphs.json)."""

    def __init__(self, json_path: Path, max_objects: int = 36, max_triplets: int = 25):
        self.max_objects = max_objects
        self.max_triplets = max_triplets
        with open(json_path, "r", encoding="utf-8-sig") as fh:
            raw = json.load(fh)
        if isinstance(raw, list):
            self._index = {str(item.get("image_id")): item for item in raw if "image_id" in item}
        elif isinstance(raw, dict):
            self._index = {str(k): v for k, v in raw.items()}
        else:
            raise ValueError(f"Unsupported scene graph JSON root type in {json_path}")

    def generate(self, image_id: str, image_path: Path) -> SceneGraphRecord:
        w, h = _image_size(image_path)
        entry = self._index.get(str(image_id))
        if entry is None:
            return SceneGraphRecord(str(image_id), w, h, [], []).ensure_valid(self.max_objects, self.max_triplets)
        return _parse_vg_or_standard_record(str(image_id), entry, w, h).ensure_valid(self.max_objects, self.max_triplets)


class EGTRAdapterBackend:
    """Reads per-image JSON files exported by an isolated `naver-ai/egtr` inference environment."""

    def __init__(self, predictions_dir: Path, max_objects: int = 36, max_triplets: int = 25):
        self.predictions_dir = Path(predictions_dir)
        self.max_objects = max_objects
        self.max_triplets = max_triplets

    def generate(self, image_id: str, image_path: Path) -> SceneGraphRecord:
        w, h = _image_size(image_path)
        pred_file = self.predictions_dir / f"{image_id}.json"
        if not pred_file.exists():
            return SceneGraphRecord(str(image_id), w, h, [], []).ensure_valid(self.max_objects, self.max_triplets)
        with open(pred_file, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        return _parse_vg_or_standard_record(str(image_id), data, w, h).ensure_valid(self.max_objects, self.max_triplets)


class GroqVLMSceneGraphBackend:
    """Zero-local-checkpoint SGG backend using the 3-key Groq VLM pool for application mode."""

    def __init__(
        self,
        key_pool: GroqKeyPool,
        model: str = "meta-llama/llama-4-scout-17b-16e-instruct",
        max_objects: int = 36,
        max_triplets: int = 25,
        max_image_side: int = 768,
        jpeg_quality: int = 85,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.key_pool = key_pool
        self.model = model
        self.max_objects = max_objects
        self.max_triplets = max_triplets
        self.max_image_side = max_image_side
        self.jpeg_quality = jpeg_quality
        self.timeout = timeout
        self._transport = transport

    async def agenerate(self, image_id: str, image_path: Path) -> SceneGraphRecord:
        w, h = _image_size(image_path)
        data_url, _ = encode_image_to_data_url(image_path, self.max_image_side, self.jpeg_quality)
        prompt = (
            f"Detect up to {min(16, self.max_objects)} salient objects and up to {self.max_triplets} "
            "visual subject-relation-object triplets in this image. Bounding boxes must be normalized "
            "[x1, y1, x2, y2] in integers from 0 to 100.\n"
            "Return ONLY valid JSON: "
            "{\"objects\": [{\"label\": \"man\", \"bbox\": [10, 20, 50, 90]}], "
            "\"triplets\": [{\"subject_idx\": 0, \"relation\": \"riding\", \"object_idx\": 1}]}"
        )
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
            try:
                raw = await post_chat_completion(client, self.key_pool, payload)
                parsed = _extract_json_dict(raw) or {}
            except Exception:
                parsed = {}

        objects: list[ObjectNode] = []
        for o in parsed.get("objects", []):
            try:
                x1, y1, x2, y2 = [float(v) for v in o["bbox"]]
                # Convert normalized [0..100] coordinates to pixel space when appropriate
                if max(x1, y1, x2, y2) <= 100.0 and (w > 100 or h > 100):
                    x1, x2 = x1 * w / 100.0, x2 * w / 100.0
                    y1, y2 = y1 * h / 100.0, y2 * h / 100.0
                objects.append(ObjectNode(str(o["label"]), BoundingBox(x1, y1, x2, y2), float(o.get("score", 1.0))))
            except (KeyError, TypeError, ValueError):
                continue

        triplets: list[VisualTriplet] = []
        for t in parsed.get("triplets", []):
            try:
                triplets.append(
                    VisualTriplet(int(t["subject_idx"]), str(t["relation"]), int(t["object_idx"]), float(t.get("score", 1.0)))
                )
            except (KeyError, TypeError, ValueError):
                continue

        return SceneGraphRecord(str(image_id), w, h, objects, triplets).ensure_valid(self.max_objects, self.max_triplets)

    def generate(self, image_id: str, image_path: Path) -> SceneGraphRecord:
        return asyncio.run(self.agenerate(image_id, image_path))
