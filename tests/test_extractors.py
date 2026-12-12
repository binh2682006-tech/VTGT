import json
import httpx
import torch
import torch.nn as nn
from PIL import Image
from pathlib import Path

from vtgt.schemas import BoundingBox, ObjectNode, VisualTriplet, SceneGraphRecord
from vtgt.groq_pool.key_pool import GroqKeyPool
from vtgt.extractors.resnet import ResNetVisualExtractor
from vtgt.extractors.blip2_local import BLIP2LocalFeatureExtractor
from vtgt.extractors.scene_graph import PrecomputedSceneGraphBackend, EGTRAdapterBackend, GroqVLMSceneGraphBackend
from vtgt.extractors.sentence_lm import SentenceLMEncoder
from vtgt.extractors.dummy import DummyVisualTextBackbone, DummySceneGraphBackend, DummyTextLMBackbone


class FakeVisTxtBackbone:
    def __init__(self):
        self.image_calls = 0
        self.text_calls = 0

    def encode_images(self, imgs):
        self.image_calls += len(imgs)
        return torch.ones(len(imgs), 16)

    def encode_texts(self, texts):
        self.text_calls += len(texts)
        return torch.ones(len(texts), 12) * 2.0


def test_unique_object_encoding_and_relation_cache_with_degenerate_bbox(tmp_path: Path):
    img_path = tmp_path / "t.jpg"
    Image.new("RGB", (100, 80), color="blue").save(img_path)
    sg = SceneGraphRecord(
        "t", 100, 80,
        objects=[ObjectNode("man", BoundingBox(90, 70, 50, 200)), ObjectNode("kite", BoundingBox(10, 10, 30, 30))],
        triplets=[VisualTriplet(0, "flying", 1), VisualTriplet(1, "flying", 0), VisualTriplet(0, "holding", 1)],
    )
    fake = FakeVisTxtBackbone()
    ext = BLIP2LocalFeatureExtractor(fake)
    bundle = ext.extract_bundle(img_path, sg)
    assert fake.image_calls == 2  # 2 unique objects, NOT 2*3=6 crops
    assert fake.text_calls == 2   # "flying" cached on reuse
    assert bundle.obj_features.shape == (2, 16)
    assert bundle.rel_features.shape == (3, 12)
    assert bundle.triplet_labels == ["man -> flying -> kite", "kite -> flying -> man", "man -> holding -> kite"]


def test_precomputed_sg_egtr_adapter_and_multi_caption_l2_mean(tmp_path: Path):
    sg_json = tmp_path / "sg.json"
    sg_json.write_text(json.dumps({
        "img1": {"width": 100, "height": 100, "objects": [{"label": "dog", "bbox": [0, 0, 50, 50], "score": 0.9}], "triplets": []}
    }))
    img_path = tmp_path / "img1.jpg"
    Image.new("RGB", (100, 100)).save(img_path)
    rec = PrecomputedSceneGraphBackend(sg_json).generate("img1", img_path)
    assert len(rec.objects) == 1 and len(rec.triplets) == 1  # fallback synthesized for empty triplets

    egtr_dir = tmp_path / "egtr_preds"
    egtr_dir.mkdir()
    (egtr_dir / "img1.json").write_text(json.dumps({
        "objects": [{"label": "dog", "bbox": [0, 0, 50, 50], "score": 0.9}, {"label": "ball", "bbox": [60, 60, 80, 80], "score": 0.8}],
        "triplets": [{"subject_idx": 0, "relation": "chasing", "object_idx": 1, "score": 0.7}],
    }))
    egtr_rec = EGTRAdapterBackend(egtr_dir).generate("img1", img_path)
    assert len(egtr_rec.objects) == 2 and egtr_rec.triplets[0].relation == "chasing"

    class FakeLM:
        def encode(self, texts):
            return torch.tensor([[1.0, 0.0] if "a" in t else [0.0, 1.0] for t in texts])

    out = SentenceLMEncoder(FakeLM()).encode_multi_captions([["a", "b"]])
    assert torch.allclose(out.norm(dim=-1), torch.ones(1), atol=1e-5)

    def vlm_sg_handler(request: httpx.Request) -> httpx.Response:
        payload = json.dumps({
            "objects": [{"label": "person", "bbox": [10, 10, 80, 90]}, {"label": "bike", "bbox": [15, 40, 85, 95]}],
            "triplets": [{"subject_idx": 0, "relation": "riding", "object_idx": 1}],
        })
        return httpx.Response(200, json={"choices": [{"message": {"content": payload}}]})

    vlm_sg = GroqVLMSceneGraphBackend(GroqKeyPool(["k1"]), transport=httpx.MockTransport(vlm_sg_handler)).generate("img1", img_path)
    assert len(vlm_sg.objects) == 2 and vlm_sg.triplets[0].relation == "riding"


def test_resnet_extractor_and_dummy_backends(tmp_path: Path):
    p1, p2 = tmp_path / "r1.jpg", tmp_path / "r2.jpg"
    Image.new("RGB", (64, 64), color="red").save(p1)
    Image.new("RGB", (64, 64), color="green").save(p2)

    class TinyConv(nn.Module):
        def forward(self, x):
            return x.mean(dim=(-2, -1))  # [B, 3]

    ext = ResNetVisualExtractor(device="cpu", backbone=TinyConv())
    embs = ext.extract_paths([p1, p2], batch_size=2)
    assert embs.shape == (2, 3)
    assert torch.allclose(embs.norm(dim=-1), torch.ones(2), atol=1e-5)

    sg = DummySceneGraphBackend().generate("r1", p1)
    assert 1 <= len(sg.objects) <= 36 and 1 <= len(sg.triplets) <= 25
    b = BLIP2LocalFeatureExtractor(DummyVisualTextBackbone()).extract_bundle(p1, sg)
    assert b.obj_features.shape[1] == 32 and b.rel_features.shape[1] == 16
    assert SentenceLMEncoder(DummyTextLMBackbone()).encode_triplet_contexts(["hello world"]).shape == (1, 24)
