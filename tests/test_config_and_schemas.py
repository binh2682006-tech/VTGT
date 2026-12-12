import pytest
from pathlib import Path
from vtgt.config import VTGTConfig
from vtgt.schemas import BoundingBox, ObjectNode, VisualTriplet, SceneGraphRecord


def test_default_config_and_3_groq_key_resolution():
    cfg = VTGTConfig.from_yaml(Path("configs/default.yaml"))
    assert (cfg.max_objects, cfg.max_triplets, cfg.link_ratio_pct) == (36, 25, 20.0)
    assert (cfg.gat_hidden_dim, cfg.gat_out_dim, cfg.extreme_s) == (128, 64, 20)
    env = {"GROQ_API_KEY_1": "k1", "GROQ_API_KEY_2": "k2", "GROQ_API_KEY_3": "k3"}
    assert cfg.resolve_groq_api_keys(env) == ["k1", "k2", "k3"]


def test_comma_separated_groq_keys_fallback_and_empty_entries_dropped():
    cfg = VTGTConfig()
    assert cfg.resolve_groq_api_keys({"GROQ_API_KEYS": "a, b,,c "}) == ["a", "b", "c"]
    assert cfg.resolve_groq_api_keys({"GROQ_API_KEY_1": "x", "GROQ_API_KEY_2": "", "GROQ_API_KEY_3": "x"}) == ["x"]


def test_degenerate_bbox_clamps_to_valid_non_empty_crop():
    box = BoundingBox(x1=120.0, y1=-5.0, x2=100.0, y2=500.0)
    clamped = box.clamp_to_image(width=200, height=100)
    assert 0.0 <= clamped.x1 < clamped.x2 <= 200.0
    assert 0.0 <= clamped.y1 < clamped.y2 <= 100.0
    assert clamped.area() >= 1.0


def test_bbox_fully_outside_image_still_yields_one_pixel_crop():
    clamped = BoundingBox(500.0, 500.0, 600.0, 600.0).clamp_to_image(width=50, height=40)
    assert 0.0 <= clamped.x1 < clamped.x2 <= 50.0
    assert 0.0 <= clamped.y1 < clamped.y2 <= 40.0
    assert clamped.area() >= 1.0


def test_empty_and_oversized_scene_graph_clamping():
    empty = SceneGraphRecord("img1", 100, 100, objects=[], triplets=[]).ensure_valid()
    assert len(empty.objects) == 1 and len(empty.triplets) == 1
    assert empty.triplets[0].relation == "contains"

    objs = [ObjectNode(f"o{i}", BoundingBox(0, 0, 10, 10), score=float(i)) for i in range(50)]
    trips = [VisualTriplet(49, "near", 48 - (i % 10), score=float(i)) for i in range(40)]
    valid = SceneGraphRecord("img2", 100, 100, objs, trips).ensure_valid(36, 25)
    assert len(valid.objects) == 36 and len(valid.triplets) == 25
    assert all(0 <= t.subject_idx < 36 and 0 <= t.object_idx < 36 for t in valid.triplets)
    # remapped indices still point at the same labels
    assert all(valid.objects[t.subject_idx].label == "o49" for t in valid.triplets)


def test_objects_without_triplets_get_fallback_triplet_on_top_object():
    objs = [ObjectNode("dog", BoundingBox(0, 0, 10, 10), score=0.2), ObjectNode("cat", BoundingBox(0, 0, 5, 5), score=0.9)]
    rec = SceneGraphRecord("img3", 20, 20, objs, []).ensure_valid()
    assert len(rec.triplets) == 1
    t = rec.triplets[0]
    assert rec.objects[t.subject_idx].label == "cat" and t.relation == "contains"
