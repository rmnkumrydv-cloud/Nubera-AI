"""Shared LLM adapter result and HTTP error types."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LLMResult:
    """Normalized completion result returned by all provider adapters."""

    text: str
    input_tokens: int
    output_tokens: int
    model_id: str
    latency_ms: int
    headers: dict[str, str] = field(default_factory=dict)


class LLMHTTPError(Exception):
    """Error raised when an upstream LLM provider returns a non-2xx status."""

    def __init__(
        self,
        status_code: int,
        message: str,
        headers: dict[str, str] | None = None,
        body: str = "",
    ) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message
        self.headers = headers or {}
        self.body = body
