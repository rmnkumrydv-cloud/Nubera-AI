"""Structured JSON logging for requests and LLM calls."""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

_CONFIGURED = False


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog JSON logging once."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def bind_request_id(request_id: str) -> None:
    """Bind request_id into structlog contextvars for the current async task."""
    structlog.contextvars.bind_contextvars(request_id=request_id)


def clear_request_context() -> None:
    """Clear structlog contextvars after a request finishes."""
    structlog.contextvars.clear_contextvars()


def log_llm_call(
    *,
    request_id: str,
    model: str,
    step: str,
    attempt: int,
    status: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
    latency_ms: int = 0,
    fallback_used: bool = False,
    cache_hit: bool = False,
    detail: str = "",
) -> None:
    """Emit structured JSON log entry for a single LLM call attempt."""
    if not _CONFIGURED:
        configure_logging()
    logger = structlog.get_logger("planner.llm")
    payload: dict[str, Any] = {
        "request_id": request_id,
        "model": model,
        "step": step,
        "attempt": attempt,
        "status": status,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
        "latency_ms": latency_ms,
        "fallback_used": fallback_used,
        "cache_hit": cache_hit,
    }
    if detail:
        payload["detail"] = detail[:200]
    logger.info("llm_call", **payload)
