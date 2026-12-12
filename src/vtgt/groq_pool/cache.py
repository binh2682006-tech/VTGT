"""SQLite WAL persistent cache for VLM triplet context responses."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class GroqContextCache:
    """Commits every completed image immediately so interrupted runs never lose API calls."""

    def __init__(self, sqlite_path: Path):
        self.sqlite_path = Path(sqlite_path)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.sqlite_path), timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS triplet_contexts (
                cache_key TEXT PRIMARY KEY,
                image_id TEXT NOT NULL,
                contexts_json TEXT NOT NULL,
                is_fallback INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(self, cache_key: str) -> list[str] | None:
        row = self._conn.execute(
            "SELECT contexts_json FROM triplet_contexts WHERE cache_key = ?", (cache_key,)
        ).fetchone()
        if row is None:
            return None
        return [str(x) for x in json.loads(row[0])]

    def put(self, cache_key: str, image_id: str, contexts: list[str], is_fallback: bool) -> None:
        self._conn.execute(
            """
            INSERT INTO triplet_contexts (cache_key, image_id, contexts_json, is_fallback, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                contexts_json = excluded.contexts_json,
                is_fallback = excluded.is_fallback,
                updated_at = excluded.updated_at
            """,
            (cache_key, image_id, json.dumps(list(contexts), ensure_ascii=False), int(bool(is_fallback)), time.time()),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
