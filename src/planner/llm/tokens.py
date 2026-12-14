"""Token estimation and JSON extraction helpers."""

from __future__ import annotations

import json
import math
from typing import Any

import tiktoken

_ENC: tiktoken.Encoding | None = None
_ENC_FAILED = False


def _get_encoding() -> tiktoken.Encoding | None:
    global _ENC, _ENC_FAILED
    if _ENC is None and not _ENC_FAILED:
        try:
            _ENC = tiktoken.get_encoding("o200k_base")
        except Exception:
            _ENC_FAILED = True
    return _ENC


def count_text_tokens(text: str) -> int:
    """Count tokens using tiktoken o200k_base with offline length fallback."""
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return max(1, (len(text) + 3) // 4)


def estimate_messages_tokens(
    messages: list[dict[str, str]],
    margin: float = 1.15,
) -> int:
    """Estimate prompt input tokens: (sum(tokens + 8 per message)) * safety margin."""
    base = 0
    for msg in messages:
        content = msg.get("content", "")
        base += count_text_tokens(content) + 8
    return max(1, math.ceil(base * margin))


def extract_json_block(text: str) -> str:
    """Extract the first balanced JSON object from raw LLM text (for response_format=none)."""
    stripped = text.strip()
    if not stripped:
        return stripped

    # Fast path if already valid JSON object
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            json.loads(stripped)
            return stripped
        except json.JSONDecodeError:
            pass

    start = stripped.find("{")
    if start == -1:
        return stripped

    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(stripped)):
        ch = stripped[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return stripped[start : idx + 1]
    return stripped[start:]


def parse_json_payload(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM completion."""
    candidate = extract_json_block(text)
    data = json.loads(candidate)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object at top level")
    return data
