"""Retry policy, backoff calculation, and error mapping helpers."""

from __future__ import annotations

import random

import httpx

from compliance_planner_client.errors import (
    BudgetExceededError,
    InvalidRequestError,
    PlannerError,
    RateLimitedError,
    ServerError,
    TimeoutError,
)

RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})


def parse_retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        return None


def backoff_delay(
    attempt: int,
    *,
    base: float = 0.25,
    cap: float = 5.0,
    retry_after: float | None = None,
) -> float:
    if retry_after is not None:
        return float(max(0.01, retry_after))
    raw = float(min(cap, base * (2 ** max(0, attempt))))
    return float(max(0.01, raw * random.uniform(0.5, 1.5)))


def map_http_error(resp: httpx.Response) -> PlannerError:
    """Convert a non-2xx HTTP response into a typed PlannerError."""
    status = resp.status_code
    err_type: str | None = None
    msg = resp.text[:400]
    try:
        payload = resp.json()
        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            err_obj = payload["error"]
            err_type = str(err_obj.get("type", "")) or None
            msg = str(err_obj.get("message", msg))
    except Exception:
        pass

    if status == 402 or err_type in {"budget_exceeded", "budget_exhausted"}:
        return BudgetExceededError(msg, status_code=status, error_type=err_type)
    if status == 429 or err_type == "rate_limited":
        return RateLimitedError(
            msg,
            retry_after=parse_retry_after(resp.headers),
            status_code=status,
            error_type=err_type,
        )
    if status == 504 or err_type in {"timeout", "upstream_timeout"}:
        return TimeoutError(msg, status_code=status, error_type=err_type)
    server_types = {"upstream_error", "internal_error", "overloaded", "service_unavailable"}
    if status >= 500 or err_type in server_types:
        return ServerError(msg, status_code=status, error_type=err_type)
    return InvalidRequestError(msg, status_code=status, error_type=err_type)
