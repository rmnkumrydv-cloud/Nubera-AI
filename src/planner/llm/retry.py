"""Retry classification and jittered exponential backoff helpers."""

from __future__ import annotations

import random

RETRYABLE_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})
NON_RETRYABLE_4XX = frozenset({401, 403, 404, 422})


def parse_retry_after(headers: dict[str, str]) -> float | None:
    """Parse numeric Retry-After header in seconds if present."""
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        return None


def compute_backoff_s(
    attempt: int,
    base: float = 0.5,
    cap: float = 8.0,
    retry_after: float | None = None,
) -> float:
    """Compute jittered exponential backoff or Retry-After delay with slight jitter."""
    if retry_after is not None:
        return max(0.05, retry_after * random.uniform(1.0, 1.15))
    raw = float(min(cap, base * (2 ** max(0, attempt))))
    return float(max(0.05, raw * random.uniform(0.5, 1.5)))
