"""Core data schemas shared by every VTGT tier."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:  # pragma: no cover
    import torch


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned box in absolute pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def clamp_to_image(self, width: int, height: int) -> "BoundingBox":
        """Order corners, clip into the image and guarantee at least a 1x1 pixel box."""
        width, height = max(1, int(width)), max(1, int(height))

        def _axis(a: float, b: float, limit: int) -> tuple[float, float]:
            lo, hi = sorted((float(a), float(b)))
            lo = min(max(lo, 0.0), limit - 1.0)
            hi = min(max(hi, 0.0), float(limit))
            if hi - lo < 1.0:
                hi = min(lo + 1.0, float(limit))
                lo = hi - 1.0
            return lo, hi

        x1, x2 = _axis(self.x1, self.x2, width)
        y1, y2 = _axis(self.y1, self.y2, height)
        return BoundingBox(x1, y1, x2, y2)

    def to_normalized(self, width: int, height: int) -> tuple[float, float, float, float]:
        b = self.clamp_to_image(width, height)
        w, h = float(max(1, width)), float(max(1, height))
        return (b.x1 / w, b.y1 / h, b.x2 / w, b.y2 / h)

    def union(self, other: "BoundingBox") -> "BoundingBox":
        return BoundingBox(min(self.x1, other.x1), min(self.y1, other.y1), max(self.x2, other.x2), max(self.y2, other.y2))

    def to_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass
class ObjectNode:
    label: str
    bbox: BoundingBox
    score: float = 1.0


@dataclass
class VisualTriplet:
    """subject -> relation -> object, with indices into SceneGraphRecord.objects."""

    subject_idx: int
    relation: str
    object_idx: int
    score: float = 1.0


@dataclass
class SceneGraphRecord:
    image_id: str
    width: int
    height: int
    objects: list[ObjectNode] = field(default_factory=list)
    triplets: list[VisualTriplet] = field(default_factory=list)

    def triplet_labels(self) -> list[tuple[str, str, str]]:
        return [(self.objects[t.subject_idx].label, t.relation, self.objects[t.object_idx].label) for t in self.triplets]

    def ensure_valid(self, max_objects: int = 36, max_triplets: int = 25) -> "SceneGraphRecord":
        """Return a copy with <= max_objects objects, <= max_triplets triplets and at least one of each.

        Objects are ranked by score (top max_objects kept, indices remapped); triplets pointing at
        pruned or invalid objects are dropped; the top max_triplets triplets by score are kept.
        An empty object list gets a whole-image "scene" object; an empty triplet list gets a
        (top_object, "contains", top_object) self-triplet so every image has 1 <= |T|.
        """
        n = len(self.objects)
        order = sorted(range(n), key=lambda i: (-float(self.objects[i].score), i))[:max_objects]
        remap = {old: new for new, old in enumerate(order)}
        objects = [
            ObjectNode(self.objects[i].label, self.objects[i].bbox.clamp_to_image(self.width, self.height), self.objects[i].score)
            for i in order
        ]
        if not objects:
            objects = [ObjectNode("scene", BoundingBox(0, 0, max(1, self.width), max(1, self.height)), 1.0)]
            remap = {}

        triplets = [
            VisualTriplet(remap[t.subject_idx], t.relation, remap[t.object_idx], t.score)
            for t in self.triplets
            if t.subject_idx in remap and t.object_idx in remap and str(t.relation).strip()
        ]
        triplets = sorted(enumerate(triplets), key=lambda it: (-float(it[1].score), it[0]))
        triplets = [t for _, t in triplets][:max_triplets]
        if not triplets:
            triplets = [VisualTriplet(0, "contains", 0, 1.0)]
        return SceneGraphRecord(self.image_id, self.width, self.height, objects, triplets)

    # ------------------------------------------------------------ (de)serialize
    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "width": self.width,
            "height": self.height,
            "objects": [{"label": o.label, "bbox": o.bbox.to_list(), "score": o.score} for o in self.objects],
            "triplets": [
                {"subject_idx": t.subject_idx, "relation": t.relation, "object_idx": t.object_idx, "score": t.score}
                for t in self.triplets
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], image_id: str | None = None) -> "SceneGraphRecord":
        objects = [
            ObjectNode(str(o["label"]), BoundingBox(*[float(v) for v in o["bbox"]]), float(o.get("score", 1.0)))
            for o in data.get("objects", [])
        ]
        triplets = [
            VisualTriplet(int(t["subject_idx"]), str(t["relation"]), int(t["object_idx"]), float(t.get("score", 1.0)))
            for t in data.get("triplets", [])
        ]
        return cls(str(image_id if image_id is not None else data.get("image_id", "")), int(data.get("width", 1)), int(data.get("height", 1)), objects, triplets)


@dataclass
class ImageFeatureBundle:
    """Offline features of one image (stored in the FeatureStore).

    obj_features:        [V, d_img]  one embedding per unique object crop
    obj_bboxes_norm:     [V, 4]      boxes normalized to [0, 1]
    triplet_obj_indices: [T, 2]      (subject_idx, object_idx), long
    rel_features:        [T, d_txt]  relation (predicate) text embeddings
    global_features:     [T, d_global] or None  LM-encoded LLM context per triplet
    """

    image_id: str
    obj_features: "torch.Tensor"
    obj_bboxes_norm: "torch.Tensor"
    triplet_obj_indices: "torch.Tensor"
    rel_features: "torch.Tensor"
    global_features: Optional["torch.Tensor"] = None
    triplet_labels: list[str] = field(default_factory=list)
