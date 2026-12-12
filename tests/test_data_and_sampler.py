import json
import torch
from pathlib import Path
from PIL import Image
from vtgt.schemas import ImageFeatureBundle
from vtgt.data.vg_coco import is_valid_caption, merge_vg_and_coco, save_manifest, load_manifest
from vtgt.data.feature_store import FeatureStore, collate_feature_bundles
from vtgt.data.sampler import ExtremeTripletSampler


def test_caption_filtering_rule():
    assert not is_valid_caption("a dog")
    assert not is_valid_caption("123 456 789 00000000")
    assert is_valid_caption("A person riding a skateboard down the street.")


def test_feature_store_roundtrip_and_padded_collation(tmp_path: Path):
    store = FeatureStore(tmp_path)
    b1 = ImageFeatureBundle("i1", torch.randn(3, 16), torch.rand(3, 4), torch.tensor([[0, 1], [1, 2]]), torch.randn(2, 8), torch.randn(2, 12))
    b2 = ImageFeatureBundle("i2", torch.randn(5, 16), torch.rand(5, 4), torch.tensor([[0, 4]]), torch.randn(1, 8), torch.randn(1, 12))
    store.save_bundle(b1)
    assert store.has_bundle("i1")
    batch = collate_feature_bundles([store.load_bundle("i1"), b2])
    assert batch.obj_features.shape == (2, 5, 16)
    assert batch.triplet_mask.tolist() == [[True, True], [True, False]]
    assert batch.obj_mask.tolist() == [[True, True, True, False, False], [True] * 5]
    assert torch.equal(batch.obj_features[0, :3], b1.obj_features)


def test_collation_drops_global_when_any_bundle_lacks_it():
    b1 = ImageFeatureBundle("i1", torch.randn(2, 4), torch.rand(2, 4), torch.tensor([[0, 1]]), torch.randn(1, 3), torch.randn(1, 5))
    b2 = ImageFeatureBundle("i2", torch.randn(2, 4), torch.rand(2, 4), torch.tensor([[1, 0]]), torch.randn(1, 3), None)
    assert collate_feature_bundles([b1, b2]).global_features is None


def test_feature_store_embeddings_roundtrip_and_unsafe_image_ids(tmp_path: Path):
    store = FeatureStore(tmp_path)
    b = ImageFeatureBundle("COCO/val:42", torch.randn(1, 4), torch.rand(1, 4), torch.tensor([[0, 0]]), torch.randn(1, 3), None)
    store.save_bundle(b)
    assert store.has_bundle("COCO/val:42") and store.load_bundle("COCO/val:42").image_id == "COCO/val:42"
    store.save_embeddings("resnet", ["a", "b"], torch.eye(2))
    ids, t = store.load_embeddings("resnet")
    assert ids == ["a", "b"] and torch.equal(t, torch.eye(2))


def test_extreme_triplet_sampler_selects_top_and_bottom_s():
    angles = torch.linspace(0, 3.14159, steps=10)
    embs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    sampler = ExtremeTripletSampler(embs, s=2, seed=7)
    pos, neg = sampler.sample_pos_neg_indices(torch.tensor([0]))
    assert pos.item() in {1, 2}
    assert neg.item() in {8, 9}


def test_extreme_sampler_never_returns_anchor_on_tiny_sets():
    sampler = ExtremeTripletSampler(torch.randn(2, 3), s=20, seed=0)
    pos, neg = sampler.sample_pos_neg_indices(torch.tensor([0, 1]))
    assert pos.tolist() == [1, 0] and neg.tolist() == [1, 0]


def test_extreme_sampler_chunked_matches_exact_neighbors():
    torch.manual_seed(123)
    embs = torch.randn(15, 8)
    s_full = ExtremeTripletSampler(embs, s=3, seed=5, chunk_size=100)
    s_chunk = ExtremeTripletSampler(embs, s=3, seed=5, chunk_size=4)
    assert torch.equal(s_full.top_idx, s_chunk.top_idx)
    assert torch.equal(s_full.bottom_idx, s_chunk.bottom_idx)


def test_merge_vg_and_coco_filters_captions_and_splits_7_2_1(tmp_path: Path):
    img_root = tmp_path / "VG_100K"
    img_root.mkdir()
    vg = []
    caps = {"images": [], "annotations": []}
    for i in range(20):
        Image.new("RGB", (8, 8)).save(img_root / f"{i}.jpg")
        vg.append({"image_id": i, "coco_id": 1000 + i, "width": 8, "height": 8})
        caps["images"].append({"id": 1000 + i})
        text = "bad" if i == 0 else f"A photo of object number {i} on a table."
        caps["annotations"].append({"image_id": 1000 + i, "caption": text})
    vg.append({"image_id": 99, "coco_id": None})  # no COCO match -> excluded
    (tmp_path / "image_data.json").write_text(json.dumps(vg))
    (tmp_path / "captions.json").write_text(json.dumps(caps))

    recs = merge_vg_and_coco(tmp_path / "image_data.json", [tmp_path / "captions.json"], [img_root], seed=42)
    assert len(recs) == 19  # image 0 has only an invalid caption
    splits = [r.split for r in recs]
    assert (splits.count("train"), splits.count("val"), splits.count("test")) == (13, 4, 2)
    again = merge_vg_and_coco(tmp_path / "image_data.json", [tmp_path / "captions.json"], [img_root], seed=42)
    assert [r.split for r in again] == splits

    save_manifest(recs, tmp_path / "manifest.jsonl")
    assert len(load_manifest(tmp_path / "manifest.jsonl", split="val")) == 4
