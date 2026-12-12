"""Async load balancer across up to 3 Groq API keys with header tracking & 429 cooldowns."""
from __future__ import annotations

import asyncio
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Mapping

_DURATION_RE = re.compile(r"(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?")


class AllKeysExhaustedError(RuntimeError):
    """Raised when no Groq API keys are configured."""


@dataclass
class KeyLease:
    key_id: int
    api_key: str


@dataclass
class _KeySlot:
    key_id: int
    api_key: str
    in_flight: int = 0
    remaining_requests: int = 10_000
    remaining_tokens: int = 100_000
    cooldown_until: float = 0.0


def parse_reset_seconds(value: str | None, default: float = 5.0) -> float:
    """Parse HTTP Retry-After or Groq x-ratelimit-reset-* strings (e.g. '7.5s', '1m2s', '30')."""
    if not value:
        return default
    raw = value.strip().lower()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    m = _DURATION_RE.fullmatch(raw)
    if m and any(m.groups()):
        mins = float(m.group(1) or 0.0)
        secs = float(m.group(2) or 0.0)
        ms = float(m.group(3) or 0.0)
        return max(0.0, mins * 60.0 + secs + ms / 1000.0)
    return default


class GroqKeyPool:
    """Selects the healthiest available Groq API key and manages per-key 429 cooldowns."""

    def __init__(self, api_keys: list[str], clock: Callable[[], float] = time.monotonic):
        cleaned = [k.strip() for k in api_keys if k and k.strip()]
        if not cleaned:
            raise AllKeysExhaustedError("At least one Groq API key is required.")
        self._clock = clock
        self._slots = [_KeySlot(i, k) for i, k in enumerate(cleaned)]
        self._lock = asyncio.Lock()

    @property
    def num_keys(self) -> int:
        return len(self._slots)

    def _ready_slots(self, now: float) -> list[_KeySlot]:
        return [s for s in self._slots if s.cooldown_until <= now]

    def pick_key_id(self) -> int | None:
        now = self._clock()
        ready = self._ready_slots(now)
        if not ready:
            return None
        # Prefer least in_flight, then highest remaining_tokens, then remaining_requests, then key_id
        best = min(ready, key=lambda s: (s.in_flight, -s.remaining_tokens, -s.remaining_requests, s.key_id))
        return best.key_id

    def seconds_until_available(self) -> float:
        now = self._clock()
        if self._ready_slots(now):
            return 0.0
        earliest = min(s.cooldown_until for s in self._slots)
        return max(0.0, earliest - now)

    def mark_rate_limited(self, key_id: int, retry_after_sec: float = 10.0) -> None:
        slot = self._slots[key_id]
        slot.cooldown_until = max(slot.cooldown_until, self._clock() + max(0.0, float(retry_after_sec)))

    def update_headers(self, key_id: int, headers: Mapping[str, str]) -> None:
        slot = self._slots[key_id]
        lowered = {k.lower(): v for k, v in headers.items()}
        if "x-ratelimit-remaining-requests" in lowered:
            try:
                slot.remaining_requests = int(lowered["x-ratelimit-remaining-requests"])
            except ValueError:
                pass
        if "x-ratelimit-remaining-tokens" in lowered:
            try:
                slot.remaining_tokens = int(lowered["x-ratelimit-remaining-tokens"])
            except ValueError:
                pass
        if slot.remaining_requests <= 0:
            reset = parse_reset_seconds(lowered.get("x-ratelimit-reset-requests"), default=5.0)
            self.mark_rate_limited(key_id, reset)
        elif slot.remaining_tokens <= 0:
            reset = parse_reset_seconds(lowered.get("x-ratelimit-reset-tokens"), default=5.0)
            self.mark_rate_limited(key_id, reset)

    @asynccontextmanager
    async def acquire_slot(self) -> AsyncIterator[KeyLease]:
        while True:
            async with self._lock:
                key_id = self.pick_key_id()
                if key_id is not None:
                    slot = self._slots[key_id]
                    slot.in_flight += 1
                    lease = KeyLease(key_id=slot.key_id, api_key=slot.api_key)
                    break
                wait = self.seconds_until_available()
            await asyncio.sleep(max(0.01, wait))
        try:
            yield lease
        finally:
            async with self._lock:
                self._slots[lease.key_id].in_flight = max(0, self._slots[lease.key_id].in_flight - 1)
