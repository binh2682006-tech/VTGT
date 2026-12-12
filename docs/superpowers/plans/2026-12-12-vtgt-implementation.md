# VTGT (Visual Triplet-based Graph Transformation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pure-PyTorch, Windows-compatible VTGT framework reproducing the ESWA 2025 paper (including all 4 ablation axes and 2-stage re-ranking benchmarks) and providing a real-world image indexing/retrieval engine powered by a 3-key Groq VLM load balancer.

**Architecture:** Three decoupled tiers communicating via disk-backed schemas: (1) Offline Extraction & 3-Key Async Groq VLM Pool (`GroqKeyPool` + SQLite WAL cache + unique-object BLIP-2 `FeatureStore`), (2) Dynamic Masked-Tensor PyTorch VTGT Engine (`GRU` local encoder + dynamic top-`k%` cosine adjacency + 2-layer Multi-Head `ELU` GAT + Attention Pooling + Extreme Triplet Loss), and (3) Dual-Mode 2-Stage Re-ranking Evaluator & Custom Image Search CLI (`vtgt`).

**Tech Stack:** Python >= 3.10, PyTorch >= 2.1, Torchvision, Transformers (`Blip2ForImageTextRetrieval`), Sentence-Transformers, `httpx` (async Groq OpenAI-compatible client), PyYAML, SQLite3 (`sqlite3` stdlib), Pytest.

**Spec:** `docs/superpowers/specs/2026-12-12-vtgt-design.md`

## Global Constraints

- Platform: Windows 11 compatible; pure PyTorch dense masked tensor GNN (`|V| <= 36`, `|T| <= 25`), NO `torch-scatter`, `torch-sparse`, or Cython extensions.
- Paper-pinned hyperparameters: `max_objects = 36`, `max_triplets = 25`, `link_ratio_pct = 20.0`, GAT hidden dim `128`, GAT output dim `64`, activation `ELU`, extreme sampling `s = 20`, Adam `lr = 0.001`, `weight_decay = 0.005`, `max_epochs = 100`, `early_stopping_patience = 10`, Stage-1 ResNet-152 candidates `M = 100`, SentenceBERT relevance threshold `> 0.5`.
- Builder-pinned defaults (configurable via `VTGTConfig` / YAML): `d_local = 128`, `d_global_proj = 128`, `num_heads = 4`, `margin_lambda = 0.2`, `batch_size = 64`, Groq model `meta-llama/llama-4-scout-17b-16e-instruct`, image resize max side `768px` JPEG quality `85`, `gallery_scope = "test"`.
- Multi-key Groq API: Load up to 3 keys (`GROQ_API_KEY_1..3` or `GROQ_API_KEYS`), batch all triplets of one image into a single indexed CoT request, commit every completed image immediately to SQLite WAL cache, and fall back to `"In the image, {subject} {relation} {object}."` on safety filter refusal.
- All unit and integration tests under `tests/` MUST run offline without downloading multi-gigabyte HuggingFace weights or making live network calls to Groq.

## Review Focus

1. **Duplicate triplet labels within one image** (e.g., two distinct `"man -> wearing -> shirt"` instances with different bounding boxes): VLM prompt/response must map descriptions by stringified integer index (`"0"`, `"1"`) so duplicate labels keep distinct contexts (pinned in Task 3).
2. **Groq HTTP 429 rate limit on 1–2 keys or content-filter refusal on an image**: `GroqKeyPool` places the 429 key on `Retry-After` cooldown and immediately fails over to a healthy key; safety-filtered responses fall back to templated descriptions with `is_fallback=True` without failing the batch (pinned in Task 3).
3. **Images yielding `0` or `1` visual triplets (`|T| = 0` or `|T| = 1`) mixed with multi-triplet images in a padded batch**: `SceneGraphRecord.ensure_valid` synthesizes a scene self-triplet for `|T| = 0`, and `VTGTModel` outputs finite, L2-unit embeddings (`!isnan`, `||z||_2 == 1`) when `|T| = 1` (pinned in Task 1 and Task 5).
4. **Degenerate or out-of-bounds bounding boxes (`x2 <= x1`, negative coordinates, or coords exceeding image size)**: `BoundingBox.clamp_to_image(width, height)` guarantees `0 <= x1 < x2 <= width` and at least `1x1` pixel area so PIL crops and `bbox` pooling never crash or divide by zero (pinned in Task 1 and Task 4).
5. **Evaluation queries with zero relevant candidates (`m = 0`, `IDCG@K = 0`) or galleries smaller than 100 images**: `compute_ap_at_k`, `compute_ndcg_at_k`, and `TwoStageEvaluator` return `0.0` without `NaN`/`ZeroDivisionError` and clamp `M = min(100, len(gallery) - 1)` (pinned in Task 7).

---

### Task 1: Project Scaffolding, Configuration & Core Schemas

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `configs/default.yaml`
- Create: `configs/ablations/table3_no_trans.yaml`
- Create: `configs/ablations/table4_local_mlp.yaml`
- Create: `configs/ablations/table5_local_only.yaml`
- Create: `configs/ablations/table6_bbox_pool.yaml`
- Create: `src/vtgt/__init__.py`
- Create: `src/vtgt/config.py`
- Create: `src/vtgt/schemas.py`
- Test: `tests/test_config_and_schemas.py`

**Interfaces:**
- Consumes: None (foundation task).
- Produces:
  - `vtgt.config.VTGTConfig` dataclass with `from_yaml(path: Path) -> VTGTConfig` and `resolve_groq_api_keys(env: Mapping[str, str] | None = None) -> list[str]` (`max_objects=36`, `max_triplets=25`, `d_local=128`, `d_global_proj=128`, `gat_hidden_dim=128`, `gat_out_dim=64`, `num_heads=4`, `link_ratio_pct=20.0`, `use_graph_transform=True`, `local_encoder_type="gru"`, `feature_mode="full"`, `pooling_type="attention"`, `extreme_s=20`, `margin_lambda=0.2`, `lr=0.001`, `weight_decay=0.005`, `max_epochs=100`, `patience=10`, `batch_size=64`, `stage1_top_m=100`, `relevance_threshold=0.5`, `gallery_scope="test"`, `groq_model="meta-llama/llama-4-scout-17b-16e-instruct"`, `max_image_side=768`).
  - `vtgt.schemas.BoundingBox(x1: float, y1: float, x2: float, y2: float)` with `clamp_to_image(width: int, height: int) -> BoundingBox`, `to_normalized(width: int, height: int) -> tuple[float, float, float, float]`, `union(other: BoundingBox) -> BoundingBox`, `area() -> float`.
  - `vtgt.schemas.ObjectNode(label: str, bbox: BoundingBox, score: float = 1.0)`
  - `vtgt.schemas.VisualTriplet(subject_idx: int, relation: str, object_idx: int, score: float = 1.0)`
  - `vtgt.schemas.SceneGraphRecord(image_id: str, width: int, height: int, objects: list[ObjectNode], triplets: list[VisualTriplet])` with `ensure_valid(max_objects: int = 36, max_triplets: int = 25) -> SceneGraphRecord` (sorts/truncates to top-36 objects while remapping/filtering triplets, truncates to top-25 triplets, and synthesizes fallback `"scene"` object / `"contains"` triplet when empty).
  - `vtgt.schemas.ImageFeatureBundle` dataclass holding `image_id: str`, `obj_features: torch.Tensor` (`[V, d_img]`), `obj_bboxes_norm: torch.Tensor` (`[V, 4]`), `triplet_obj_indices: torch.Tensor` (`[T, 2]`, `torch.long`), `rel_features: torch.Tensor` (`[T, d_txt]`), `global_features: torch.Tensor | None` (`[T, d_global] | None`).

- [ ] **Step 1: Initialize repository and write failing schema & config tests**

Initialize git (`git init`) if `.git` is absent, create `pyproject.toml` (editable `src` layout, entry point `vtgt = "vtgt.cli:main"`), `.gitignore`, `.env.example`, `configs/default.yaml`, and write `tests/test_config_and_schemas.py`:

```python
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

def test_degenerate_bbox_clamps_to_valid_non_empty_crop():
    box = BoundingBox(x1=120.0, y1=-5.0, x2=100.0, y2=500.0)
    clamped = box.clamp_to_image(width=200, height=100)
    assert 0.0 <= clamped.x1 < clamped.x2 <= 200.0
    assert 0.0 <= clamped.y1 < clamped.y2 <= 100.0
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pip install -e ".[dev]"; pytest tests/test_config_and_schemas.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vtgt.config'`

- [ ] **Step 3: Implement `src/vtgt/config.py` and `src/vtgt/schemas.py`**

Implement `VTGTConfig` (supporting `GROQ_API_KEYS` comma-separated fallback as well as `GROQ_API_KEY_1..3` and deduplicating empty strings) and the schema classes in `src/vtgt/schemas.py`. In `ensure_valid`, keep top `max_objects` by descending `score`, build an old-to-new object index map, drop triplets pointing to pruned objects, keep top `max_triplets` by descending `score`, and synthesize the fallback `"scene"` object / `(0, "contains", 0)` triplet if either list is empty.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config_and_schemas.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```powershell
git add pyproject.toml .gitignore .env.example configs/default.yaml src/vtgt/__init__.py src/vtgt/config.py src/vtgt/schemas.py tests/test_config_and_schemas.py
git commit -m "feat: add project scaffold, VTGTConfig, and scene graph schemas"
```

---

### Task 2: Manifest Data Pipeline, Offline `FeatureStore` & Extreme Triplet Sampler

**Files:**
- Create: `src/vtgt/data/__init__.py`
- Create: `src/vtgt/data/vg_coco.py`
- Create: `src/vtgt/data/feature_store.py`
- Create: `src/vtgt/data/sampler.py`
- Test: `tests/test_data_and_sampler.py`

**Interfaces:**
- Consumes: `ImageFeatureBundle` from `vtgt.schemas`.
- Produces:
  - `vtgt.data.vg_coco.ManifestRecord(image_id: str, image_path: str, captions: list[str], split: str)`
  - `vtgt.data.vg_coco.is_valid_caption(text: str) -> bool` (`>= 3` alphabetic words and `>= 15` non-whitespace chars).
  - `vtgt.data.vg_coco.merge_vg_and_coco(vg_image_data_json: Path, coco_caption_jsons: list[Path], image_roots: list[Path], seed: int = 42) -> list[ManifestRecord]` (deterministic `7:2:1` split into `"train"`, `"val"`, `"test"`).
  - `vtgt.data.vg_coco.save_manifest(records: Iterable[ManifestRecord], path: Path) -> None` and `load_manifest(path: Path, split: str | None = None) -> list[ManifestRecord]`.
  - `vtgt.data.feature_store.FeatureStore(root_dir: Path)` with `save_bundle(bundle: ImageFeatureBundle) -> None`, `load_bundle(image_id: str) -> ImageFeatureBundle`, `has_bundle(image_id: str) -> bool`, `save_embeddings(name: str, ids: list[str], tensor: torch.Tensor) -> None`, `load_embeddings(name: str) -> tuple[list[str], torch.Tensor]`.
  - `vtgt.data.feature_store.PaddedGraphBatch` dataclass (`image_ids: list[str]`, `obj_features: Tensor[B, V_max, d_img]`, `obj_bboxes_norm: Tensor[B, V_max, 4]`, `obj_mask: BoolTensor[B, V_max]`, `triplet_obj_indices: LongTensor[B, T_max, 2]`, `rel_features: Tensor[B, T_max, d_txt]`, `global_features: Tensor[B, T_max, d_glob] | None`, `triplet_mask: BoolTensor[B, T_max]`) and `collate_feature_bundles(bundles: list[ImageFeatureBundle]) -> PaddedGraphBatch`.
  - `vtgt.data.sampler.ExtremeTripletSampler(caption_embeddings: torch.Tensor, s: int = 20, seed: int = 42)` with `sample_pos_neg_indices(anchor_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`.

- [ ] **Step 1: Write failing tests for VG-COCO filtering, padded batch collation, and extreme sampling**

```python
import torch
from pathlib import Path
from vtgt.schemas import ImageFeatureBundle
from vtgt.data.vg_coco import is_valid_caption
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

def test_extreme_triplet_sampler_selects_top_and_bottom_s():
    angles = torch.linspace(0, 3.14159, steps=10)
    embs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    sampler = ExtremeTripletSampler(embs, s=2, seed=7)
    pos, neg = sampler.sample_pos_neg_indices(torch.tensor([0]))
    assert pos.item() in {1, 2}
    assert neg.item() in {8, 9}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data_and_sampler.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vtgt.data'`

- [ ] **Step 3: Implement `vg_coco.py`, `feature_store.py`, and `sampler.py`**

Implement atomic temporary-file renames in `FeatureStore.save_bundle` so interrupted runs never leave corrupt `.pt` files. In `ExtremeTripletSampler`, L2-normalize `caption_embeddings`, mask self-similarity diagonal, clamp `s_eff = max(1, min(s, (N - 1) // 2))`, and precompute top-`s_eff` and bottom-`s_eff` neighbor index tables `[N, s_eff]`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_data_and_sampler.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```powershell
git add src/vtgt/data tests/test_data_and_sampler.py
git commit -m "feat: add VG-COCO manifest pipeline, FeatureStore, and ExtremeTripletSampler"
```

---

### Task 3: 3-Key Groq API Pool, Persistent SQLite Cache & CoT VLM Context Client

**Files:**
- Create: `src/vtgt/groq_pool/__init__.py`
- Create: `src/vtgt/groq_pool/key_pool.py`
- Create: `src/vtgt/groq_pool/cache.py`
- Create: `src/vtgt/groq_pool/prompts.py`
- Create: `src/vtgt/groq_pool/vlm_client.py`
- Test: `tests/test_groq_pool.py`

**Interfaces:**
- Consumes: `SceneGraphRecord` from `vtgt.schemas`, `VTGTConfig` from `vtgt.config`.
- Produces:
  - `vtgt.groq_pool.key_pool.GroqKeyPool(api_keys: list[str], clock: Callable[[], float] = time.monotonic)` with `acquire_slot() -> AsyncContextManager[KeyLease]`, `mark_rate_limited(key_id: int, retry_after_sec: float) -> None`, `update_headers(key_id: int, headers: Mapping[str, str]) -> None`.
  - `vtgt.groq_pool.cache.GroqContextCache(sqlite_path: Path)` with `get(cache_key: str) -> list[str] | None` and `put(cache_key: str, image_id: str, contexts: list[str], is_fallback: bool) -> None`.
  - `vtgt.groq_pool.prompts.build_cot_triplet_prompt(sg: SceneGraphRecord) -> str` (includes the paper's `"man has racket"` 2–3 sentence CoT example and enumerates triplets with `[idx]` and normalized bbox hints) and `parse_triplet_contexts(raw_text: str, sg: SceneGraphRecord) -> tuple[list[str], bool]` (returns `(contexts_len_T, had_fallback)`).
  - `vtgt.groq_pool.vlm_client.encode_image_to_data_url(image_path: Path, max_side: int = 768, quality: int = 85) -> tuple[str, str]` (returns `(data_url, image_sha256)`).
  - `vtgt.groq_pool.vlm_client.GroqTripletContextExtractor(key_pool: GroqKeyPool, cache: GroqContextCache, model: str = "meta-llama/llama-4-scout-17b-16e-instruct", transport: httpx.AsyncBaseTransport | None = None)` with `async extract_for_image(image_path: Path, sg: SceneGraphRecord) -> list[str]` and `async extract_batch(items: list[tuple[Path, SceneGraphRecord]], concurrency: int = 6) -> dict[str, list[str]]`.

- [ ] **Step 1: Write failing tests for duplicate triplet index mapping, 3-key 429 failover, safety-filter fallback, and SQLite cache hit**

```python
import json
import httpx
import pytest
from PIL import Image
from pathlib import Path
from vtgt.schemas import BoundingBox, ObjectNode, VisualTriplet, SceneGraphRecord
from vtgt.groq_pool.key_pool import GroqKeyPool
from vtgt.groq_pool.cache import GroqContextCache
from vtgt.groq_pool.prompts import build_cot_triplet_prompt, parse_triplet_contexts
from vtgt.groq_pool.vlm_client import GroqTripletContextExtractor

def _two_duplicate_label_sg() -> SceneGraphRecord:
    objs = [
        ObjectNode("man", BoundingBox(0, 0, 40, 90)),
        ObjectNode("shirt", BoundingBox(5, 20, 35, 60)),
        ObjectNode("man", BoundingBox(50, 0, 90, 90)),
        ObjectNode("shirt", BoundingBox(55, 20, 85, 60)),
    ]
    trips = [VisualTriplet(0, "wearing", 1), VisualTriplet(2, "wearing", 3)]
    return SceneGraphRecord("dup_img", 100, 100, objs, trips)

def test_duplicate_triplet_labels_preserve_distinct_indexed_contexts():
    sg = _two_duplicate_label_sg()
    prompt = build_cot_triplet_prompt(sg)
    assert "[0]" in prompt and "[1]" in prompt
    raw = json.dumps({"contexts": {"0": "Man on left wears red shirt.", "1": "Man on right wears blue shirt."}})
    ctxs, had_fb = parse_triplet_contexts(raw, sg)
    assert not had_fb
    assert ctxs == ["Man on left wears red shirt.", "Man on right wears blue shirt."]

@pytest.mark.asyncio
async def test_key_pool_failover_on_429_and_safety_refusal_fallback(tmp_path: Path):
    img_a, img_b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    Image.new("RGB", (1200, 900), color="white").save(img_a)
    Image.new("RGB", (64, 64), color="black").save(img_b)
    sg_a = _two_duplicate_label_sg()
    sg_b = SceneGraphRecord("refused_img", 64, 64, [ObjectNode("person", BoundingBox(0, 0, 50, 50))], [VisualTriplet(0, "near", 0)])

    seen_auths: list[str] = []
    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers["Authorization"]
        seen_auths.append(auth)
        if auth == "Bearer key1":
            return httpx.Response(429, headers={"Retry-After": "30"}, json={"error": {"message": "rate limit"}})
        body = json.loads(request.content.decode())
        prompt_txt = body["messages"][0]["content"][0]["text"]
        if "dup_img" in prompt_txt or "[1]" in prompt_txt:
            content = json.dumps({"contexts": {"0": "Left red shirt.", "1": "Right blue shirt."}})
        else:
            content = "I cannot fulfill this request due to content safety policy."
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    pool = GroqKeyPool(["key1", "key2", "key3"])
    cache = GroqContextCache(tmp_path / "cache.sqlite")
    extractor = GroqTripletContextExtractor(pool, cache, transport=httpx.MockTransport(handler))

    res_a = await extractor.extract_for_image(img_a, sg_a)
    assert res_a == ["Left red shirt.", "Right blue shirt."]
    assert "Bearer key1" in seen_auths and any(k in seen_auths for k in ("Bearer key2", "Bearer key3"))

    call_count_before = len(seen_auths)
    assert await extractor.extract_for_image(img_a, sg_a) == res_a
    assert len(seen_auths) == call_count_before  # served from SQLite cache

    res_b = await extractor.extract_for_image(img_b, sg_b)
    assert res_b == ["In the image, person near person."]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_groq_pool.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vtgt.groq_pool'`

- [ ] **Step 3: Implement `key_pool.py`, `cache.py`, `prompts.py`, and `vlm_client.py`**

Use `https://api.groq.com/openai/v1/chat/completions` via `httpx.AsyncClient`. In `parse_triplet_contexts`, extract JSON object even if wrapped in markdown fences, fall back to numbered line regex `^\s*\[?(\d+)\]?[:.\-]\s*(.+)` if JSON parsing fails, and fill any missing or refusal triplet slots with `"In the image, {subj} {rel} {obj}."`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_groq_pool.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```powershell
git add src/vtgt/groq_pool tests/test_groq_pool.py
git commit -m "feat: add 3-key Groq load balancer, SQLite cache, and CoT VLM client"
```

---

### Task 4: Modular Offline Feature Extractors (ResNet-152, SGG Backends, Unique-Object BLIP-2, SentenceLM)

**Files:**
- Create: `src/vtgt/extractors/__init__.py`
- Create: `src/vtgt/extractors/resnet.py`
- Create: `src/vtgt/extractors/scene_graph.py`
- Create: `src/vtgt/extractors/blip2_local.py`
- Create: `src/vtgt/extractors/sentence_lm.py`
- Test: `tests/test_extractors.py`

**Interfaces:**
- Consumes: `BoundingBox`, `ObjectNode`, `VisualTriplet`, `SceneGraphRecord`, `ImageFeatureBundle` from `vtgt.schemas`; `GroqKeyPool` from `vtgt.groq_pool.key_pool`.
- Produces:
  - `vtgt.extractors.resnet.ResNetVisualExtractor(device: str = "cpu", backbone: nn.Module | None = None)` with `extract_paths(image_paths: list[Path], batch_size: int = 32) -> torch.Tensor` (`[N, D_vis]`, L2-normalized).
  - `vtgt.extractors.scene_graph.SceneGraphGenerator` protocol (`generate(image_id: str, image_path: Path) -> SceneGraphRecord`), implemented by `PrecomputedSceneGraphBackend(json_path: Path, max_objects: int = 36, max_triplets: int = 25)`, `EGTRAdapterBackend(predictions_dir: Path, max_objects: int = 36, max_triplets: int = 25)`, and `GroqVLMSceneGraphBackend(key_pool: GroqKeyPool, model: str = "meta-llama/llama-4-scout-17b-16e-instruct", transport: httpx.AsyncBaseTransport | None = None)`.
  - `vtgt.extractors.blip2_local.VisualTextBackbone` protocol (`encode_images(pil_images: list[Image.Image]) -> torch.Tensor`, `encode_texts(texts: list[str]) -> torch.Tensor`), `HuggingFaceBlip2Backbone(model_id: str = "Salesforce/blip2-itm-vit-g", device: str = "cpu")`, and `BLIP2LocalFeatureExtractor(backbone: VisualTextBackbone)` with `extract_bundle(image_path: Path, sg: SceneGraphRecord) -> ImageFeatureBundle` (encodes each object bbox crop once, caches predicate embeddings by string).
  - `vtgt.extractors.sentence_lm.TextEmbeddingBackbone` protocol (`encode(texts: list[str]) -> torch.Tensor`), `SentenceTransformerBackbone(model_id: str = "sentence-transformers/all-mpnet-base-v2", device: str = "cpu")`, and `SentenceLMEncoder(backbone: TextEmbeddingBackbone)` with `encode_triplet_contexts(contexts: list[str]) -> torch.Tensor` (`[T, D_lm]`) and `encode_multi_captions(captions_per_image: list[list[str]]) -> torch.Tensor` (`[N, D_lm]`, per-image mean + L2-normalized).

- [ ] **Step 1: Write failing tests for unique-object cropping, relation caching, degenerate bbox crops, precomputed SGG, and multi-caption pooling**

```python
import httpx
import json
import torch
from PIL import Image
from pathlib import Path
from vtgt.schemas import BoundingBox, ObjectNode, VisualTriplet, SceneGraphRecord
from vtgt.groq_pool.key_pool import GroqKeyPool
from vtgt.extractors.blip2_local import BLIP2LocalFeatureExtractor
from vtgt.extractors.scene_graph import PrecomputedSceneGraphBackend, GroqVLMSceneGraphBackend
from vtgt.extractors.sentence_lm import SentenceLMEncoder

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

def test_precomputed_sg_and_multi_caption_l2_mean(tmp_path: Path):
    sg_json = tmp_path / "sg.json"
    sg_json.write_text(json.dumps({
        "img1": {"width": 100, "height": 100, "objects": [{"label": "dog", "bbox": [0, 0, 50, 50], "score": 0.9}], "triplets": []}
    }))
    img_path = tmp_path / "img1.jpg"
    Image.new("RGB", (100, 100)).save(img_path)
    rec = PrecomputedSceneGraphBackend(sg_json).generate("img1", img_path)
    assert len(rec.objects) == 1 and len(rec.triplets) == 1  # fallback synthesized for empty triplets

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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_extractors.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vtgt.extractors'`

- [ ] **Step 3: Implement `resnet.py`, `scene_graph.py`, `blip2_local.py`, and `sentence_lm.py`**

Lazy-import `transformers`, `torchvision.models.resnet152`, and `sentence_transformers` inside default backbone constructors so tests and lightweight modes start instantaneously. Always clamp every `BoundingBox` with `clamp_to_image(img.width, img.height)` before `img.crop(...)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_extractors.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```powershell
git add src/vtgt/extractors tests/test_extractors.py
git commit -m "feat: add modular ResNet, SGG, unique-object BLIP-2, and SentenceLM extractors"
```

---

### Task 5: Core VTGT Neural Modules (Local Encoders, Dynamic Graph Transform, Masked GAT, Pooling & `VTGTModel`)

**Files:**
- Create: `src/vtgt/models/__init__.py`
- Create: `src/vtgt/models/local_encoder.py`
- Create: `src/vtgt/models/graph_transform.py`
- Create: `src/vtgt/models/masked_gat.py`
- Create: `src/vtgt/models/pooling.py`
- Create: `src/vtgt/models/vtgt_net.py`
- Test: `tests/test_vtgt_models.py`

**Interfaces:**
- Consumes: `VTGTConfig` from `vtgt.config`, `PaddedGraphBatch` from `vtgt.data.feature_store`.
- Produces:
  - `vtgt.models.local_encoder.TripletLocalEncoder(d_img: int, d_txt: int, d_local: int = 128, encoder_type: str = "gru")` (`forward(x_s: Tensor[B, T, d_img], x_r: Tensor[B, T, d_txt], x_o: Tensor[B, T, d_img]) -> Tensor[B, T, d_local]`).
  - `vtgt.models.graph_transform.build_similarity_adjacency(node_features: Tensor[B, T, D], node_mask: BoolTensor[B, T], link_ratio_pct: float = 20.0) -> BoolTensor[B, T, T]` (top-`k%` off-diagonal symmetric cosine links + diagonal self-loops for valid nodes; padding rows/cols strictly `False`).
  - `vtgt.models.masked_gat.MultiHeadMaskedGATLayer(in_dim: int, out_dim: int, num_heads: int = 4)` and `HierarchicalMaskedGAT(in_dim: int, hidden_dim: int = 128, out_dim: int = 64, num_heads: int = 4)` (`forward(x: Tensor[B, N, in_dim], adj: BoolTensor[B, N, N], node_mask: BoolTensor[B, N]) -> Tensor[B, N, out_dim]`, using `F.elu` per Eq. 6–9).
  - `vtgt.models.pooling.GraphPooler(in_dim: int = 64, pooling_type: str = "attention")` (`forward(h: Tensor[B, N, D], node_mask: BoolTensor[B, N], union_areas: Tensor[B, N] | None = None) -> tuple[Tensor[B, D], Tensor[B, N]]`, returning L2-normalized `(z, beta_weights)`).
  - `vtgt.models.vtgt_net.VTGTModel(cfg: VTGTConfig, d_img: int, d_txt: int, d_global: int = 0)` (`forward(batch: PaddedGraphBatch) -> tuple[Tensor[B, 64], Tensor[B, N]]`).

- [ ] **Step 1: Write failing tests for GRU asymmetry, top-k% adjacency, single-triplet padded batch stability, and all 4 ablation modes**

```python
import torch
import pytest
from vtgt.config import VTGTConfig
from vtgt.schemas import ImageFeatureBundle
from vtgt.data.feature_store import collate_feature_bundles
from vtgt.models.local_encoder import TripletLocalEncoder
from vtgt.models.graph_transform import build_similarity_adjacency
from vtgt.models.vtgt_net import VTGTModel

def test_gru_local_encoder_captures_asymmetry_unlike_avg():
    torch.manual_seed(0)
    x_s, x_r, x_o = torch.randn(2, 4, 16), torch.randn(2, 4, 12), torch.randn(2, 4, 16)
    gru = TripletLocalEncoder(16, 12, d_local=32, encoder_type="gru")
    avg = TripletLocalEncoder(16, 12, d_local=32, encoder_type="avg")
    assert not torch.allclose(gru(x_s, x_r, x_o), gru(x_o, x_r, x_s), atol=1e-4)
    assert torch.allclose(avg(x_s, x_r, x_o), avg(x_o, x_r, x_s), atol=1e-6)

def test_top_20_percent_adjacency_is_symmetric_and_respects_mask():
    feats = torch.tensor([[[1.0, 0.0], [0.95, 0.31], [0.0, 1.0], [-1.0, 0.0], [0.5, 0.5]]])
    mask = torch.tensor([[True, True, True, True, False]])  # n=4 -> M=12 off-diag -> 20% = round(2.4)=2 directed edges (1 symmetric pair)
    adj = build_similarity_adjacency(feats, mask, link_ratio_pct=20.0)
    assert torch.equal(adj, adj.transpose(1, 2))
    assert not adj[0, 4].any() and not adj[0, :, 4].any()
    assert adj[0, 0, 1] and adj[0, 1, 0]  # closest pair linked
    assert adj[0, 0, 0] and adj[0, 3, 3]  # self-loops preserved

@pytest.mark.parametrize("overrides", [
    {},
    {"use_graph_transform": False},
    {"local_encoder_type": "mlp"},
    {"feature_mode": "local_only"},
    {"feature_mode": "global_only"},
    {"pooling_type": "max"},
    {"pooling_type": "avg"},
    {"pooling_type": "bbox"},
])
def test_single_triplet_and_padded_batch_produce_finite_embeddings(overrides):
    cfg = VTGTConfig(**overrides)
    b_single = ImageFeatureBundle("s1", torch.randn(1, 16), torch.tensor([[0.1, 0.1, 0.5, 0.5]]), torch.tensor([[0, 0]]), torch.randn(1, 12), torch.randn(1, 24))
    b_multi = ImageFeatureBundle("s2", torch.randn(6, 16), torch.rand(6, 4), torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]), torch.randn(5, 12), torch.randn(5, 24))
    batch = collate_feature_bundles([b_single, b_multi])
    model = VTGTModel(cfg, d_img=16, d_txt=12, d_global=24)
    z, beta = model(batch)
    assert z.shape == (2, 64)
    assert torch.isfinite(z).all() and torch.isfinite(beta).all()
    assert torch.allclose(z.norm(dim=-1), torch.ones(2), atol=1e-5)
    z.sum().backward()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_vtgt_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vtgt.models'`

- [ ] **Step 3: Implement `local_encoder.py`, `graph_transform.py`, `masked_gat.py`, `pooling.py`, and `vtgt_net.py`**

In `MultiHeadMaskedGATLayer`, assert `out_dim % num_heads == 0`, compute per-head linear projection `h_proj: [B, H, N, D_h]`, decomposed additive attention `e_ij = ELU( (a_src * h_i).sum(-1, keepdim=True) + (a_dst * h_j).sum(-1).unsqueeze(-2) )` (mathematically identical to $a^T [W y_i \parallel W y_j]$ with $O(N)$ memory instead of $O(N^2 D_h)$!), fill `~adj` with `-1e9` before `softmax(dim=-1)`, zero out padded rows `~node_mask`, and apply `F.elu`. For `bbox` pooling, compute union normalized box areas from `obj_bboxes_norm` indexed by `triplet_obj_indices` (or `obj_bboxes_norm` directly when `use_graph_transform=False`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_vtgt_models.py -v`
Expected: PASS (10 passed)

- [ ] **Step 5: Commit**

```powershell
git add src/vtgt/models tests/test_vtgt_models.py
git commit -m "feat: implement GRU local encoder, dynamic top-k% graph transform, masked GAT, and VTGTModel"
```

---

### Task 6: Cosine Triplet Margin Loss & Training Engine

**Files:**
- Create: `src/vtgt/training/__init__.py`
- Create: `src/vtgt/training/losses.py`
- Create: `src/vtgt/training/trainer.py`
- Test: `tests/test_training.py`

**Interfaces:**
- Consumes: `VTGTConfig` from `vtgt.config`, `ImageFeatureBundle` from `vtgt.schemas`, `collate_feature_bundles` from `vtgt.data.feature_store`, `ExtremeTripletSampler` from `vtgt.data.sampler`, `VTGTModel` from `vtgt.models.vtgt_net`.
- Produces:
  - `vtgt.training.losses.CosineTripletMarginLoss(margin: float = 0.2)` (`forward(anchor: Tensor[B, D], positive: Tensor[B, D], negative: Tensor[B, D]) -> Tensor` computing `mean(clamp(d(A,P) - d(A,N) + margin, min=0.0))` where `d(u,v) = 1 - cosine_similarity(u, v)`).
  - `vtgt.training.trainer.TrainResult(best_val_loss: float, best_epoch: int, epochs_ran: int, checkpoint_path: Path, history: list[dict[str, float]])`
  - `vtgt.training.trainer.VTGTTrainer(model: VTGTModel, cfg: VTGTConfig, device: str = "cpu")` with `fit(train_bundles: list[ImageFeatureBundle], train_caption_embs: Tensor, val_bundles: list[ImageFeatureBundle], val_caption_embs: Tensor, checkpoint_path: Path) -> TrainResult` and `encode_bundles(bundles: list[ImageFeatureBundle], batch_size: int = 64) -> Tensor[N, 64]`.

- [ ] **Step 1: Write failing tests for Eq. 13 triplet loss reduction and trainer convergence + early stopping**

```python
import torch
from pathlib import Path
from vtgt.config import VTGTConfig
from vtgt.schemas import ImageFeatureBundle
from vtgt.models.vtgt_net import VTGTModel
from vtgt.training.losses import CosineTripletMarginLoss
from vtgt.training.trainer import VTGTTrainer

def test_cosine_triplet_margin_loss_matches_eq13():
    loss_fn = CosineTripletMarginLoss(margin=0.2)
    a = torch.tensor([[1.0, 0.0]])
    p = torch.tensor([[1.0, 0.0]])   # d(a,p) = 0
    n = torch.tensor([[0.0, 1.0]])   # d(a,n) = 1 -> max(0 - 1 + 0.2, 0) = 0
    assert loss_fn(a, p, n).item() == 0.0
    assert abs(loss_fn(a, n, p).item() - 1.2) < 1e-5

def test_trainer_reduces_loss_saves_checkpoint_and_early_stops(tmp_path: Path):
    torch.manual_seed(42)
    bundles, cap_embs = [], []
    for i in range(12):
        cls_sign = 1.0 if i < 6 else -1.0
        base = torch.ones(3, 8) * cls_sign + 0.05 * torch.randn(3, 8)
        bundles.append(ImageFeatureBundle(f"id{i}", base, torch.rand(3, 4), torch.tensor([[0, 1], [1, 2]]), base[:2, :6], None))
        cap_embs.append(torch.tensor([cls_sign, 0.05 * (i % 3)]))
    cap_tensor = torch.stack(cap_embs)

    cfg = VTGTConfig(feature_mode="local_only", max_epochs=25, patience=3, batch_size=6, lr=0.01, extreme_s=3)
    model = VTGTModel(cfg, d_img=8, d_txt=6, d_global=0)
    trainer = VTGTTrainer(model, cfg, device="cpu")
    ckpt = tmp_path / "best.pt"
    res = trainer.fit(bundles[:8], cap_tensor[:8], bundles[8:], cap_tensor[8:], ckpt)
    assert ckpt.exists()
    assert res.history[-1]["train_loss"] < res.history[0]["train_loss"]
    embs = trainer.encode_bundles(bundles)
    assert embs.shape == (12, 64)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_training.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vtgt.training'`

- [ ] **Step 3: Implement `losses.py` and `trainer.py`**

Configure `torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)`. Save `{"model_state": ..., "config": asdict(cfg), "d_img": ..., "d_txt": ..., "d_global": ...}` whenever validation loss improves, reload best weights at end of `fit`, and stop after `cfg.patience` consecutive non-improving epochs.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_training.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```powershell
git add src/vtgt/training tests/test_training.py
git commit -m "feat: add CosineTripletMarginLoss and VTGTTrainer with early stopping"
```

---

### Task 7: Evaluation Metrics (`nDCG@K`, `mAP@K`) & 2-Stage Re-ranking Engine

**Files:**
- Create: `src/vtgt/evaluation/__init__.py`
- Create: `src/vtgt/evaluation/metrics.py`
- Create: `src/vtgt/evaluation/reranker.py`
- Test: `tests/test_evaluation.py`

**Interfaces:**
- Consumes: `VTGTConfig` from `vtgt.config`.
- Produces:
  - `vtgt.evaluation.metrics.compute_ap_at_k(binary_rels: Sequence[int] | torch.Tensor, k: int) -> float` (Eq. 16 with $m = \sum_{i=1}^K \text{rel}_i$; returns `0.0` when $m == 0$).
  - `vtgt.evaluation.metrics.compute_ndcg_at_k(ranked_rels: Sequence[float] | torch.Tensor, candidate_pool_rels: Sequence[float] | torch.Tensor, k: int) -> float` (Eq. 14–15 where `IDCG@K` sorts `candidate_pool_rels` descending; returns `0.0` when `IDCG@K == 0`).
  - `vtgt.evaluation.reranker.EvaluationReport(ndcg_at_k: dict[int, float], ndcg_cont_at_k: dict[int, float], map_at_k: dict[int, float], num_queries: int)`
  - `vtgt.evaluation.reranker.TwoStageEvaluator(ks: tuple[int, ...] = (5, 10, 20, 30, 40, 50), stage1_top_m: int = 100, relevance_threshold: float = 0.5)` with `evaluate(query_ids: list[str], query_resnet: Tensor, query_vtgt: Tensor, query_sbert: Tensor, gallery_ids: list[str], gallery_resnet: Tensor, gallery_vtgt: Tensor, gallery_sbert: Tensor) -> EvaluationReport`.

- [ ] **Step 1: Write failing tests for Eq. 14–17 math, Table-2 monotonic behavior, zero-relevant candidates, and small gallery clamping**

```python
import math
import torch
from vtgt.evaluation.metrics import compute_ap_at_k, compute_ndcg_at_k
from vtgt.evaluation.reranker import TwoStageEvaluator

def test_ap_and_ndcg_exact_formulas():
    # Top-4 binary rels: [1, 0, 1, 0] -> m=2 -> P(1)=1/1, P(3)=2/3 -> AP@4 = (1 + 2/3)/2 = 5/6
    assert math.isclose(compute_ap_at_k([1, 0, 1, 0], k=4), 5.0 / 6.0, rel_tol=1e-6)
    pool = [0.0, 1.0, 1.0, 0.0, 1.0]
    ranked = [1.0, 0.0, 1.0, 0.0, 1.0]
    dcg3 = 1.0 / math.log2(2) + 0.0 + 1.0 / math.log2(4)
    idcg3 = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    assert math.isclose(compute_ndcg_at_k(ranked, pool, k=3), dcg3 / idcg3, rel_tol=1e-6)

def test_zero_relevant_candidates_and_small_gallery_return_zero_without_nan():
    assert compute_ap_at_k([0, 0, 0], k=5) == 0.0
    assert compute_ndcg_at_k([0.0, 0.0], [0.0, 0.0], k=5) == 0.0

    ids = [f"q{i}" for i in range(6)]
    resnet = torch.eye(6)
    vtgt = torch.eye(6)
    sbert = torch.eye(6)  # all off-diagonal similarities = 0.0 <= 0.5 -> zero relevant items!
    report = TwoStageEvaluator(ks=(5, 10), stage1_top_m=100, relevance_threshold=0.5).evaluate(
        ids, resnet, vtgt, sbert, ids, resnet, vtgt, sbert
    )
    assert report.ndcg_at_k[5] == 0.0 and report.map_at_k[5] == 0.0
    assert not any(math.isnan(v) for v in report.ndcg_cont_at_k.values())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_evaluation.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vtgt.evaluation'`

- [ ] **Step 3: Implement `metrics.py` and `reranker.py`**

In `TwoStageEvaluator.evaluate`, exclude self-matches whenever `gallery_ids[j] == query_ids[i]`, clamp `M = min(self.stage1_top_m, num_available_candidates)`, select Stage-1 top-`M` via `ResNet` cosine similarity, re-sort those `M` items descending by `VTGT` cosine similarity, and compute `nDCG@K`, `nDCG_cont@K` (`rel = clamp(sbert_cos, min=0.0)`), and `mAP@K` across all queries.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_evaluation.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```powershell
git add src/vtgt/evaluation tests/test_evaluation.py
git commit -m "feat: implement nDCG@K, mAP@K, and TwoStageEvaluator re-ranking pipeline"
```

---

### Task 8: Application Image Search Engine & Unified `vtgt` CLI

**Files:**
- Create: `src/vtgt/application/__init__.py`
- Create: `src/vtgt/application/search_engine.py`
- Create: `src/vtgt/cli.py`
- Test: `tests/test_application_and_cli.py`

**Interfaces:**
- Consumes: All earlier modules (`VTGTConfig`, `SceneGraphRecord`, `FeatureStore`, extractors, `GroqTripletContextExtractor`, `VTGTModel`, `VTGTTrainer`, `TwoStageEvaluator`).
- Produces:
  - `vtgt.application.search_engine.SearchHit(image_id: str, image_path: str, score: float, stage1_score: float, top_triplets: list[tuple[str, float]])`
  - `vtgt.application.search_engine.VTGTSearchEngine` with `index_images(image_paths: list[Path], index_path: Path) -> None`, `load_index(index_path: Path) -> None`, and `search(query_image: Path, top_k: int = 5, stage1_top_m: int = 100) -> tuple[list[SearchHit], list[tuple[str, float]]]` (returns `(hits, query_top_triplets)` ranked by `beta_i` attention weights).
  - `vtgt.cli.main(argv: list[str] | None = None) -> int` exposing subcommands: `prepare-vg-coco`, `create-demo-dataset`, `extract-local`, `extract-global`, `train`, `evaluate`, `index`, `search`.

- [ ] **Step 1: Write failing end-to-end integration test for CLI workflow and `VTGTSearchEngine` explainable retrieval**

```python
import json
from PIL import Image
from pathlib import Path
from vtgt.cli import main as cli_main

def test_end_to_end_cli_demo_train_eval_index_and_search(tmp_path: Path, capsys):
    work = tmp_path / "run"
    assert cli_main(["create-demo-dataset", "--output-dir", str(work), "--num-images", "12"]) == 0
    assert cli_main(["extract-local", "--work-dir", str(work), "--backbone", "dummy"]) == 0
    assert cli_main([
        "train", "--work-dir", str(work),
        "--feature-mode", "local_only", "--epochs", "4", "--batch-size", "4",
    ]) == 0
    assert (work / "checkpoints" / "best_vtgt.pt").exists()

    assert cli_main(["evaluate", "--work-dir", str(work), "--feature-mode", "local_only"]) == 0
    eval_json = json.loads((work / "eval_report.json").read_text())
    assert "ndcg_at_k" in eval_json and "map_at_k" in eval_json

    idx_path = work / "app_index.pt"
    img_dir = work / "images"
    query_img = next(img_dir.glob("*.jpg"))
    assert cli_main([
        "index", "--image-dir", str(img_dir), "--checkpoint", str(work / "checkpoints" / "best_vtgt.pt"),
        "--index-path", str(idx_path), "--backbone", "dummy",
    ]) == 0
    assert cli_main([
        "search", "--query-image", str(query_img), "--checkpoint", str(work / "checkpoints" / "best_vtgt.pt"),
        "--index-path", str(idx_path), "--top-k", "3", "--backbone", "dummy",
    ]) == 0
    captured = capsys.readouterr().out
    assert "Top Triplets" in captured or "score" in captured.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_application_and_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vtgt.application'`

- [ ] **Step 3: Implement `search_engine.py` and `cli.py`**

Include a deterministic synthetic `DummyBackbone` option (`--backbone dummy`) alongside `--backbone pretrained` so anyone can smoke-test the entire pipeline in 2 seconds before running full pretrained BLIP-2 / ResNet-152 / 3-key Groq extraction. Format human-readable triplet strings `"subject -> relation -> object"` paired with `beta_i` attention weights in `VTGTSearchEngine.search`.

- [ ] **Step 4: Run full test suite to verify everything passes**

Run: `pytest -v`
Expected: PASS (all test files green)

- [ ] **Step 5: Commit**

```powershell
git add src/vtgt/application src/vtgt/cli.py tests/test_application_and_cli.py
git commit -m "feat: add VTGTSearchEngine application mode and unified vtgt CLI"
```
