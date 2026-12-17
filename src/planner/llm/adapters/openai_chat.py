"""Thin httpx adapter for OpenAI-compatible Chat Completions endpoints."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from planner.llm.config import ModelConfig
from planner.llm.types import LLMHTTPError, LLMResult


def _enforce_strict_schema(node: Any) -> Any:
    """Recursively ensure additionalProperties=False on all object nodes for strict json_schema."""
    if isinstance(node, dict):
        out = {k: _enforce_strict_schema(v) for k, v in node.items()}
        if out.get("type") == "object" or "properties" in out:
            out.setdefault("additionalProperties", False)
            if "properties" in out:
                out["required"] = list(out["properties"].keys())
        return out
    if isinstance(node, list):
        return [_enforce_strict_schema(item) for item in node]
    return node


class OpenAIChatAdapter:
    """Calls POST {base_url}/chat/completions without third-party LLM SDK wrappers."""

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
        url = f"{model.base_url.rstrip('/')}/chat/completions"
        api_key = model.resolve_api_key()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        body: dict[str, Any] = {
            "model": model.model,
            "messages": messages,
            token_param_name: max_tokens,
        }
        if include_temperature:
            body["temperature"] = 0

        rf_mode = override_response_format or model.response_format
        if rf_mode == "json_schema" and json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": _enforce_strict_schema(json_schema),
                },
            }
        elif rf_mode in {"json_object", "json_schema"}:
            body["response_format"] = {"type": "json_object"}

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
        choices = data.get("choices") or []
        text = ""
        if choices:
            msg = choices[0].get("message") or {}
            text = msg.get("content") or ""
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))

        return LLMResult(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model_id=model.id,
            latency_ms=latency_ms,
            headers=resp_headers,
        )
