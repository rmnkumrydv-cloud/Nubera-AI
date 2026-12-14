"""Optional, sampled LangSmith tracing that never fails a request."""

from __future__ import annotations

import logging
import os
import random
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)


def is_tracing_enabled(langsmith_tracing: bool, langsmith_api_key: str) -> bool:
    """Tracing activates only when explicitly enabled AND an API key is configured."""
    return bool(langsmith_tracing and langsmith_api_key.strip())


def should_sample(sample_rate: float) -> bool:
    """Decide whether to trace a request based on TRACE_SAMPLE_RATE."""
    if sample_rate <= 0.0:
        return False
    if sample_rate >= 1.0:
        return True
    return random.random() < sample_rate


def infer_ls_provider(api: str, base_url: str) -> str:
    """Infer LangSmith provider metadata without exposing credentials."""
    if "groq" in base_url.lower():
        return "groq"
    if api == "anthropic":
        return "anthropic"
    return "openai"


@contextmanager
def request_tracing_context(
    *,
    enabled: bool,
    project_name: str = "compliance-planner",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[None]:
    """Context manager wrapping langsmith.tracing_context safely."""
    if not enabled:
        yield
        return
    try:
        import langsmith as ls

        with ls.tracing_context(
            enabled=True,
            project_name=project_name,
            tags=tags or [],
            metadata=metadata or {},
        ):
            yield
    except Exception as exc:
        logger.debug("LangSmith tracing_context skipped due to error: %s", exc)
        yield


@contextmanager
def trace_block(
    name: str,
    run_type: str = "chain",
    inputs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> Iterator[Any]:
    """Create a nested LangSmith run tree span when tracing is active; no-op otherwise."""
    if os.environ.get("LANGSMITH_TRACING", "").lower() != "true" or not os.environ.get(
        "LANGSMITH_API_KEY", ""
    ).strip():
        yield None
        return
    try:
        from langsmith.run_helpers import trace

        with trace(
            name=name,
            run_type=run_type,  # type: ignore[arg-type]
            inputs=inputs or {},
            metadata=metadata or {},
            tags=tags or [],
        ) as run_tree:
            yield run_tree
    except Exception as exc:
        logger.debug("LangSmith trace span '%s' skipped: %s", name, exc)
        yield None


def attach_llm_usage(
    run_tree: Any,
    provider: str,
    model_name: str,
    input_tokens: int,
    output_tokens: int,
) -> None:
    """Attach provider, model, and token usage metadata onto current LangSmith LLM run."""
    if run_tree is None:
        return
    try:
        run_tree.add_metadata({"ls_provider": provider, "ls_model_name": model_name})
        run_tree.set(
            usage_metadata={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }
        )
    except Exception as exc:
        logger.debug("LangSmith attach_llm_usage skipped: %s", exc)
