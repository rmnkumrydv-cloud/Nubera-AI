"""Unit tests for Gate G7 structured logging and safe optional LangSmith tracing."""

from __future__ import annotations

import json

import pytest

from planner.observe.logging import bind_request_id, clear_request_context, log_llm_call
from planner.observe.tracing import (
    attach_llm_usage,
    infer_ls_provider,
    is_tracing_enabled,
    request_tracing_context,
    should_sample,
    trace_block,
)


def test_provider_inference_and_tracing_gates() -> None:
    assert infer_ls_provider("openai", "https://api.groq.com/openai/v1") == "groq"
    assert infer_ls_provider("anthropic", "https://api.anthropic.com") == "anthropic"
    assert infer_ls_provider("openai", "https://api.openai.com/v1") == "openai"

    assert is_tracing_enabled(False, "ls-key") is False
    assert is_tracing_enabled(True, "") is False
    assert is_tracing_enabled(True, "ls-key") is True
    assert should_sample(0.0) is False
    assert should_sample(1.0) is True


def test_structlog_json_output_contains_llm_fields(capsys: pytest.CaptureFixture[str]) -> None:
    bind_request_id("req-obs-1")
    try:
        log_llm_call(
            request_id="req-obs-1",
            model="groq-oss-20b",
            step="draft",
            attempt=1,
            status="ok",
            input_tokens=3000,
            output_tokens=450,
            cost_usd=0.000672,
            latency_ms=420,
            fallback_used=False,
            cache_hit=False,
        )
    finally:
        clear_request_context()

    out = capsys.readouterr().out.strip().splitlines()[-1]
    record = json.loads(out)
    assert record["request_id"] == "req-obs-1"
    assert record["model"] == "groq-oss-20b"
    assert record["step"] == "draft"
    assert record["attempt"] == 1
    assert record["status"] == "ok"
    assert record["input_tokens"] == 3000
    assert record["output_tokens"] == 450
    assert record["cost_usd"] == pytest.approx(0.000672)
    assert record["latency_ms"] == 420
    assert record["fallback_used"] is False


def test_tracing_never_fails_request_when_disabled_or_broken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    with (
        request_tracing_context(enabled=False),
        trace_block("plan_request", run_type="chain") as span,
    ):
        assert span is None

    # Even if langsmith raises inside attach_llm_usage or trace_block, no exception escapes
    class BrokenRun:
        def add_metadata(self, *_args: object) -> None:
            raise RuntimeError("boom")

        def set(self, **_kwargs: object) -> None:
            raise RuntimeError("boom")

    attach_llm_usage(BrokenRun(), provider="groq", model_name="m", input_tokens=1, output_tokens=1)
