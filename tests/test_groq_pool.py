import json
import time
import httpx
import pytest
from PIL import Image
from pathlib import Path
from vtgt.schemas import BoundingBox, ObjectNode, VisualTriplet, SceneGraphRecord
from vtgt.groq_pool.key_pool import GroqKeyPool, AllKeysExhaustedError
from vtgt.groq_pool.cache import GroqContextCache
from vtgt.groq_pool.prompts import build_cot_triplet_prompt, parse_triplet_contexts
from vtgt.groq_pool.vlm_client import GroqTripletContextExtractor, encode_image_to_data_url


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
    assert "man has racket" in prompt  # paper Fig. 4 CoT example
    raw = json.dumps({"contexts": {"0": "Man on left wears red shirt.", "1": "Man on right wears blue shirt."}})
    ctxs, had_fb = parse_triplet_contexts(raw, sg)
    assert not had_fb
    assert ctxs == ["Man on left wears red shirt.", "Man on right wears blue shirt."]


def test_parse_accepts_markdown_fenced_json_and_fills_missing_slots():
    sg = _two_duplicate_label_sg()
    raw = "Sure!\n```json\n{\"contexts\": {\"1\": \"Right man in blue.\"}}\n```"
    ctxs, had_fb = parse_triplet_contexts(raw, sg)
    assert had_fb
    assert ctxs == ["In the image, man wearing shirt.", "Right man in blue."]


def test_parse_numbered_lines_fallback():
    sg = _two_duplicate_label_sg()
    ctxs, had_fb = parse_triplet_contexts("[0]: Left man, red shirt.\n[1]: Right man, blue shirt.", sg)
    assert not had_fb and ctxs == ["Left man, red shirt.", "Right man, blue shirt."]


def test_image_downscaled_to_max_side_before_encoding(tmp_path: Path):
    p = tmp_path / "big.png"
    Image.new("RGB", (2000, 1000), color="red").save(p)
    url, sha = encode_image_to_data_url(p, max_side=768, quality=85)
    assert url.startswith("data:image/jpeg;base64,") and len(sha) == 64
    import base64, io
    img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert max(img.size) == 768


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


@pytest.mark.asyncio
async def test_cache_survives_new_extractor_instance(tmp_path: Path):
    img = tmp_path / "c.jpg"
    Image.new("RGB", (32, 32)).save(img)
    sg = _two_duplicate_label_sg()
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"contexts": {"0": "A.", "1": "B."}})}}]})

    db = tmp_path / "cache.sqlite"
    e1 = GroqTripletContextExtractor(GroqKeyPool(["k"]), GroqContextCache(db), transport=httpx.MockTransport(handler))
    assert await e1.extract_for_image(img, sg) == ["A.", "B."]
    e2 = GroqTripletContextExtractor(GroqKeyPool(["k"]), GroqContextCache(db), transport=httpx.MockTransport(handler))
    assert await e2.extract_for_image(img, sg) == ["A.", "B."]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_pool_waits_for_earliest_cooldown_when_all_keys_limited():
    now = [100.0]
    pool = GroqKeyPool(["a", "b"], clock=lambda: now[0])
    pool.mark_rate_limited(0, 5.0)
    pool.mark_rate_limited(1, 2.0)
    assert pool.seconds_until_available() == pytest.approx(2.0)
    now[0] = 102.5
    async with pool.acquire_slot() as lease:
        assert lease.key_id == 1 and lease.api_key == "b"


def test_pool_rejects_empty_key_list():
    with pytest.raises(AllKeysExhaustedError):
        GroqKeyPool([])


def test_update_headers_prefers_key_with_more_remaining_tokens():
    pool = GroqKeyPool(["a", "b", "c"])
    pool.update_headers(0, {"x-ratelimit-remaining-tokens": "10", "x-ratelimit-remaining-requests": "5"})
    pool.update_headers(1, {"x-ratelimit-remaining-tokens": "9000", "x-ratelimit-remaining-requests": "5"})
    pool.update_headers(2, {"x-ratelimit-remaining-tokens": "500", "x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "7.5s"})
    assert pool.pick_key_id() == 1


@pytest.mark.asyncio
async def test_transient_http_error_is_not_cached_as_fallback(tmp_path: Path):
    img = tmp_path / "net.jpg"
    Image.new("RGB", (32, 32)).save(img)
    sg = _two_duplicate_label_sg()
    db = tmp_path / "cache.sqlite"
    mode = {"ok": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if not mode["ok"]:
            return httpx.Response(503, json={"error": {"message": "service unavailable"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"contexts": {"0": "Real 0.", "1": "Real 1."}})}}]})

    ext = GroqTripletContextExtractor(GroqKeyPool(["k"]), GroqContextCache(db), max_attempts=1, transport=httpx.MockTransport(handler))
    fb = await ext.extract_for_image(img, sg)
    assert fb == ["In the image, man wearing shirt.", "In the image, man wearing shirt."]

    mode["ok"] = True
    recovered = await ext.extract_for_image(img, sg)
    assert recovered == ["Real 0.", "Real 1."]

