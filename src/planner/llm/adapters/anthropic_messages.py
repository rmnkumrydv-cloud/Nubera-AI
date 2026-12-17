"""Thin httpx adapter for the Anthropic Messages API."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from planner.llm.config import ModelConfig
from planner.llm.types import LLMHTTPError, LLMResult

ANTHROPIC_VERSION = "2023-06-01"


class AnthropicMessagesAdapter:
    """Calls POST {base_url}/v1/messages (or /messages if base_url ends with /v1)."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def complete(
        self,
        model: ModelConfig,
        messages: list[dict[str, str]],
        max_tokens: int,
        timeout_s: float,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        override_response_format: str | None = None,
        include_temperature: bool = True,
        token_param_name: str = "max_tokens",
    ) -> LLMResult:
        del json_schema, schema_name, token_param_name  # JSON enforced via '{' prefill/prompt
        base = model.base_url.rstrip("/")
        url = f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"
        api_key = model.resolve_api_key()
        headers = {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

        system_parts: list[str] = []
        convo: list[dict[str, str]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_parts.append(content)
            else:
                convo.append({"role": role, "content": content})

        rf_mode = override_response_format or model.response_format
        prefill_brace = False
        if rf_mode != "none" and (not convo or convo[-1]["role"] != "assistant"):
            convo.append({"role": "assistant", "content": "{"})
            prefill_brace = True

        body: dict[str, Any] = {
            "model": model.model,
            "max_tokens": max_tokens,
            "messages": convo,
        }
        if include_temperature:
            body["temperature"] = 0
        if system_parts:
            body["system"] = "\n\n".join(system_parts)

        if model.extra_body:
            body.update(model.extra_body)

        t0 = time.perf_counter()
        resp = await asyncio.wait_for(
            self._client.post(
                url,
                headers=headers,
                json=body,
                timeout=httpx.Timeout(timeout_s, connect=5.0),
            ),
            timeout=timeout_s,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}

        if resp.status_code >= 400:
            raise LLMHTTPError(
                status_code=resp.status_code,
                message=resp.text[:400],
                headers=resp_headers,
                body=resp.text,
            )

        data = resp.json()
        content_blocks = data.get("content") or []
        raw_text = ""
        for block in content_blocks:
            if isinstance(block, dict) and block.get("type") == "text":
                raw_text += str(block.get("text", ""))

        if prefill_brace and raw_text and not raw_text.lstrip().startswith("{"):
            raw_text = "{" + raw_text

        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))

        return LLMResult(
            text=raw_text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model_id=model.id,
            latency_ms=latency_ms,
            headers=resp_headers,
        )
