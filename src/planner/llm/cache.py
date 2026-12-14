"""SQLite-backed LLM response cache preserving original tokens and latency."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from planner.llm.config import ModelConfig


@dataclass
class CachedLLMRecord:
    text: str
    model_id: str
    step: str
    input_tokens: int
    output_tokens: int
    latency_ms: int


def make_cache_key(
    model: ModelConfig,
    step: str,
    prompt_version: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    json_schema: dict[str, Any] | None = None,
) -> str:
    """Compute deterministic SHA-256 key over model endpoint, prompt version, and inputs."""
    payload = {
        "model_id": model.id,
        "model": model.model,
        "base_url": model.base_url.rstrip("/"),
        "step": step,
        "prompt_version": prompt_version,
        "messages": messages,
        "max_tokens": max_tokens,
        "response_format": model.response_format,
        "extra_body": model.extra_body,
        "json_schema": json_schema,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class LLMCache:
    """Thread-safe SQLite cache storing completions plus original usage and latency."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                key TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                step TEXT NOT NULL,
                text TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                latency_ms INTEGER NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(self, key: str) -> CachedLLMRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT text, model_id, step, input_tokens, output_tokens, latency_ms
                FROM llm_cache WHERE key = ?
                """,
                (key,),
            ).fetchone()
        if row is None:
            return None
        return CachedLLMRecord(
            text=str(row[0]),
            model_id=str(row[1]),
            step=str(row[2]),
            input_tokens=int(row[3]),
            output_tokens=int(row[4]),
            latency_ms=int(row[5]),
        )

    def put(self, key: str, rec: CachedLLMRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache
                (key, model_id, step, text, input_tokens, output_tokens, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    rec.model_id,
                    rec.step,
                    rec.text,
                    rec.input_tokens,
                    rec.output_tokens,
                    rec.latency_ms,
                    time.time(),
                ),
            )
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()
