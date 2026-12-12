"""Async Groq VLM client with image downsizing, 3-key failover, and SQLite caching."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from vtgt.groq_pool.cache import GroqContextCache
from vtgt.groq_pool.key_pool import GroqKeyPool, parse_reset_seconds
from vtgt.groq_pool.prompts import build_cot_triplet_prompt, fallback_triplet_text, parse_triplet_contexts
from vtgt.schemas import SceneGraphRecord

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


def encode_image_to_data_url(image_path: Path, max_side: int = 768, quality: int = 85) -> tuple[str, str]:
    """Resize longest side <= max_side, encode JPEG base64 data URL, and return (data_url, sha256)."""
    raw_bytes = Path(image_path).read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", sha256


async def post_chat_completion(
    client: httpx.AsyncClient,
    key_pool: GroqKeyPool,
    payload: dict[str, Any],
    max_attempts: int | None = None,
) -> str:
    """Send a chat completion request across the GroqKeyPool, failing over immediately on HTTP 429."""
    attempts = max_attempts if max_attempts is not None else max(3, key_pool.num_keys * 2)
    last_err: Exception | None = None
    for _ in range(attempts):
        async with key_pool.acquire_slot() as lease:
            try:
                resp = await client.post(
                    GROQ_CHAT_URL,
                    headers={"Authorization": f"Bearer {lease.api_key}", "Content-Type": "application/json"},
                    json=payload,
                )
            except httpx.HTTPError as exc:
                last_err = exc
                continue
            key_pool.update_headers(lease.key_id, resp.headers)
            if resp.status_code == 429:
                retry_after = parse_reset_seconds(resp.headers.get("retry-after"), default=10.0)
                key_pool.mark_rate_limited(lease.key_id, retry_after)
                last_err = RuntimeError(f"Groq HTTP 429 on key #{lease.key_id}")
                continue
            if 500 <= resp.status_code < 600:
                last_err = RuntimeError(f"Groq HTTP {resp.status_code}")
                continue
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"])
    if last_err is not None:
        raise last_err
    raise RuntimeError("Groq chat completion failed without a response.")


def _cache_key(image_sha256: str, prompt: str, sg: SceneGraphRecord, model: str) -> str:
    triplets_sig = json.dumps(sg.triplet_labels(), ensure_ascii=False)
    raw = f"{model}|{image_sha256}|{hashlib.sha256(prompt.encode()).hexdigest()}|{hashlib.sha256(triplets_sig.encode()).hexdigest()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class GroqTripletContextExtractor:
    """Batched per-image VLM context generator backed by 3-key GroqKeyPool + SQLite cache."""

    def __init__(
        self,
        key_pool: GroqKeyPool,
        cache: GroqContextCache,
        model: str = "meta-llama/llama-4-scout-17b-16e-instruct",
        max_image_side: int = 768,
        jpeg_quality: int = 85,
        max_attempts: int = 2,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.key_pool = key_pool
        self.cache = cache
        self.model = model
        self.max_image_side = max_image_side
        self.jpeg_quality = jpeg_quality
        self.max_attempts = max_attempts
        self.timeout = timeout
        self._transport = transport

    async def _call_once(self, client: httpx.AsyncClient, data_url: str, prompt: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.2,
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
        return await post_chat_completion(
            client, self.key_pool, payload, max_attempts=max(self.max_attempts + self.key_pool.num_keys, 3)
        )

    async def extract_for_image(
        self, image_path: Path, sg: SceneGraphRecord, client: httpx.AsyncClient | None = None
    ) -> list[str]:
        prompt = build_cot_triplet_prompt(sg)
        data_url, sha256 = encode_image_to_data_url(image_path, self.max_image_side, self.jpeg_quality)
        ck = _cache_key(sha256, prompt, sg, self.model)
        cached = self.cache.get(ck)
        if cached is not None and len(cached) == len(sg.triplets):
            return cached

        owns_client = client is None
        http_client = client or httpx.AsyncClient(timeout=self.timeout, transport=self._transport)
        try:
            contexts: list[str] | None = None
            had_fallback = True
            for _ in range(max(1, self.max_attempts)):
                try:
                    raw = await self._call_once(http_client, data_url, prompt)
                    contexts, had_fallback = parse_triplet_contexts(raw, sg)
                    if not had_fallback:
                        break
                except Exception:
                    continue
            if contexts is None:
                # Transient HTTP/network/auth failure: return template fallback WITHOUT poisoning SQLite cache
                return [
                    fallback_triplet_text(sg.objects[t.subject_idx].label, t.relation, sg.objects[t.object_idx].label)
                    for t in sg.triplets
                ]
            self.cache.put(ck, sg.image_id, contexts, is_fallback=had_fallback)
            return contexts
        finally:
            if owns_client:
                await http_client.aclose()

    async def extract_batch(
        self, items: list[tuple[Path, SceneGraphRecord]], concurrency: int = 6
    ) -> dict[str, list[str]]:
        sem = asyncio.Semaphore(max(1, concurrency))
        results: dict[str, list[str]] = {}
        async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
            async def _run(path: Path, sg: SceneGraphRecord) -> None:
                async with sem:
                    results[sg.image_id] = await self.extract_for_image(path, sg, client=client)

            await asyncio.gather(*(_run(p, sg) for p, sg in items))
        return results
