"""Unit & contract tests for Gate G3 model config, token estimation, and LLM adapters."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest
import respx

from planner.llm.adapters import AnthropicMessagesAdapter, OpenAIChatAdapter
from planner.llm.adapters.openai_chat import _enforce_strict_schema
from planner.llm.config import load_models_config, resolve_selected_steps
from planner.llm.tokens import estimate_messages_tokens, parse_json_payload
from planner.llm.types import LLMResult
from planner.pipeline.verify import VerifyVerdicts
from planner.schemas import Analysis, Draft
from tests.fakes.fake_llm import FakeLLMState, create_fake_llm_app


async def _call_configured_model(
    model_cfg,
    client: httpx.AsyncClient,
    messages: list[dict[str, str]],
) -> LLMResult:
    """Shared pipeline caller used identically regardless of provider/YAML."""
    adapter = (
        OpenAIChatAdapter(client)
        if model_cfg.api == "openai"
        else AnthropicMessagesAdapter(client)
    )
    return await adapter.complete(
        model=model_cfg,
        messages=messages,
        max_tokens=model_cfg.max_tokens_for_step("analyze"),
        timeout_s=model_cfg.timeout_s,
    )


@pytest.mark.asyncio
async def test_both_adapters_against_fake_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_OA_KEY", "test-oa-key")
    monkeypatch.setenv("FAKE_AN_KEY", "test-an-key")

    fake_state = FakeLLMState()
    fake_app = create_fake_llm_app(fake_state)
    transport = httpx.ASGITransport(app=fake_app)

    yaml_text = """
models:
  - id: oa-fast
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_OA_KEY
    model: fast-oa
    price_per_million_tokens: {input: 0.1, output: 0.2}
    limits: {requests_per_minute: 60, tokens_per_minute: 100000}
  - id: an-smart
    api: anthropic
    base_url: http://fake-llm
    api_key_env: FAKE_AN_KEY
    model: claude-fake
    price_per_million_tokens: {input: 1.0, output: 5.0}
    limits: {requests_per_minute: 60, tokens_per_minute: 100000}
"""
    tmp_cfg = Path("data/state/test_g3_both.yaml")
    tmp_cfg.parent.mkdir(parents=True, exist_ok=True)
    tmp_cfg.write_text(yaml_text, encoding="utf-8")
    try:
        runtime = load_models_config(tmp_cfg)
        assert set(runtime.active_models.keys()) == {"oa-fast", "an-smart"}
        assert runtime.judge_model_id == "an-smart"  # highest output price

        msgs = [
            {"role": "system", "content": "Extract actors and queries in JSON."},
            {"role": "user", "content": "Retail client Python API"},
        ]
        async with httpx.AsyncClient(transport=transport) as client:
            res_oa = await _call_configured_model(runtime.active_models["oa-fast"], client, msgs)
            res_an = await _call_configured_model(runtime.active_models["an-smart"], client, msgs)

        assert res_oa.input_tokens > 0 and res_oa.output_tokens > 0
        assert res_an.input_tokens > 0 and res_an.output_tokens > 0
        assert "actors" in parse_json_payload(res_oa.text)
        assert "actors" in parse_json_payload(res_an.text)
        assert "x-ratelimit-remaining-tokens" in res_oa.headers
    finally:
        tmp_cfg.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_anthropic_messages_contract() -> None:
    """Verify exact HTTP request shape & documented Anthropic Messages API response replay."""
    recorded_request: dict[str, object] = {}

    with respx.mock(assert_all_called=True) as mock:
        def handler(request: httpx.Request) -> httpx.Response:
            recorded_request["url"] = str(request.url)
            recorded_request["headers"] = dict(request.headers)
            recorded_request["body"] = json.loads(request.content.decode("utf-8"))
            # Replay documented Anthropic Messages API response format
            return httpx.Response(
                200,
                json={
                    "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-20250514",
                    "content": [{"type": "text", "text": '"plan": [], "ok": true}'}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 42, "output_tokens": 11},
                },
            )

        mock.post("https://api.anthropic.com/v1/messages").mock(side_effect=handler)

        import os

        from planner.llm.config import ModelConfig, PricePerMillionTokens, RateLimits

        os.environ["TEST_ANTHROPIC_CONTRACT_KEY"] = "sk-ant-test-123"
        try:
            mcfg = ModelConfig(
                id="claude-contract",
                api="anthropic",
                base_url="https://api.anthropic.com",
                api_key_env="TEST_ANTHROPIC_CONTRACT_KEY",
                model="claude-sonnet-4-20250514",
                price_per_million_tokens=PricePerMillionTokens(input=3.0, output=15.0),
                limits=RateLimits(requests_per_minute=50, tokens_per_minute=40000),
            )
            async with httpx.AsyncClient() as client:
                adapter = AnthropicMessagesAdapter(client)
                res = await adapter.complete(
                    model=mcfg,
                    messages=[
                        {"role": "system", "content": "Be strict JSON."},
                        {"role": "user", "content": "Check rule."},
                    ],
                    max_tokens=512,
                    timeout_s=10.0,
                )
        finally:
            os.environ.pop("TEST_ANTHROPIC_CONTRACT_KEY", None)

    assert recorded_request["url"] == "https://api.anthropic.com/v1/messages"
    hdrs = recorded_request["headers"]
    assert isinstance(hdrs, dict)
    assert hdrs["x-api-key"] == "sk-ant-test-123"
    assert hdrs["anthropic-version"] == "2023-06-01"
    body = recorded_request["body"]
    assert isinstance(body, dict)
    assert body["system"] == "Be strict JSON."
    assert body["max_tokens"] == 512
    assert body["messages"] == [
        {"role": "user", "content": "Check rule."},
        {"role": "assistant", "content": "{"},
    ]
    assert res.input_tokens == 42
    assert res.output_tokens == 11
    assert json.loads(res.text) == {"plan": [], "ok": True}


@pytest.mark.asyncio
async def test_config_swap_and_reviewer_minimal_yaml_with_stale_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("REV_KEY", "rev-secret")
    fake_app = create_fake_llm_app()
    transport = httpx.ASGITransport(app=fake_app)

    # Reviewer YAML: ONLY `models:` list, brand-new IDs, one with response_format: none
    reviewer_models = tmp_path / "models.yaml"
    reviewer_models.write_text(
        """
models:
  - id: rev-cheap
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: REV_KEY
    model: rev-model-a
    price_per_million_tokens: {input: 0.1, output: 0.2}
    limits: {requests_per_minute: 60, tokens_per_minute: 100000}
    response_format: none
  - id: rev-strong
    api: anthropic
    base_url: http://fake-llm
    api_key_env: REV_KEY
    model: rev-model-b
    price_per_million_tokens: {input: 1.0, output: 4.0}
    limits: {requests_per_minute: 60, tokens_per_minute: 100000}
""",
        encoding="utf-8",
    )

    # Stale selected.yaml referring to old Groq IDs
    stale_selected = tmp_path / "selected.yaml"
    stale_selected.write_text(
        """
steps:
  analyze: {model: groq-llama-8b, fallbacks: [groq-oss-20b]}
  draft:   {model: groq-oss-20b, fallbacks: [groq-oss-120b]}
  verify:  {model: groq-llama-8b, fallbacks: []}
""",
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        runtime = load_models_config(reviewer_models)
        resolved = resolve_selected_steps(runtime, stale_selected)

    assert runtime.steps == ["analyze", "draft", "verify"]
    assert runtime.judge_model_id == "rev-strong"
    assert "unknown/inactive model 'groq-llama-8b'" in caplog.text
    for step in ("analyze", "draft", "verify"):
        assert resolved[step].model == "rev-strong"
        assert resolved[step].fallbacks == ["rev-cheap"]

    # Both new reviewer models serve requests via the exact same code
    msgs = [{"role": "user", "content": "Check actors and queries"}]
    async with httpx.AsyncClient(transport=transport) as client:
        r1 = await _call_configured_model(runtime.active_models["rev-cheap"], client, msgs)
        r2 = await _call_configured_model(runtime.active_models["rev-strong"], client, msgs)
    assert parse_json_payload(r1.text)["actors"]
    assert parse_json_payload(r2.text)["actors"]


def test_token_estimation_and_json_extraction() -> None:
    est = estimate_messages_tokens(
        [{"role": "user", "content": "Hello world compliance test"}], margin=1.15
    )
    assert est >= 10
    wrapped = 'Sure! Here is your JSON:\n```json\n{"a": 1, "b": {"c": 2}}\n```\nThanks.'
    assert parse_json_payload(wrapped) == {"a": 1, "b": {"c": 2}}


def test_enforce_strict_schema_sets_additional_properties_and_required() -> None:
    def _walk_objects(node: object) -> list[dict[str, object]]:
        found: list[dict[str, object]] = []
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                found.append(node)
            for val in node.values():
                found.extend(_walk_objects(val))
        elif isinstance(node, list):
            for item in node:
                found.extend(_walk_objects(item))
        return found

    for model_cls in (Analysis, Draft, VerifyVerdicts):
        strict_schema = _enforce_strict_schema(model_cls.model_json_schema())
        obj_nodes = _walk_objects(strict_schema)
        assert obj_nodes
        for obj in obj_nodes:
            assert obj.get("additionalProperties") is False
            if "properties" in obj:
                props = obj["properties"]
                assert isinstance(props, dict)
                assert set(obj.get("required") or []) >= set(props.keys())
