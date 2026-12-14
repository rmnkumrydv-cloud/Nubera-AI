"""Fake OpenAI + Anthropic LLM server with fault injection and RPM/TPM enforcement."""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse


@dataclass
class FakeModelRule:
    """Behavior and rate-limit configuration for a model in the fake server."""

    mode: str = "ok"  # ok | slow:<s> | 429:<ra> | 500 | bad_json | fail_n:<n> | reject_rf
    rpm: int = 1000
    tpm: int = 1_000_000


class FakeLLMState:
    """In-memory state, request logs, and sliding 60s limit trackers."""

    def __init__(self) -> None:
        self.rules: dict[str, FakeModelRule] = {}
        self.call_counts: dict[str, int] = {}
        self.fail_remaining: dict[str, int] = {}
        self.window_calls: dict[str, deque[tuple[float, int]]] = {}
        self.max_rpm_observed: dict[str, int] = {}
        self.max_tpm_observed: dict[str, int] = {}
        self.lock = asyncio.Lock()

    def reset(self) -> None:
        self.call_counts.clear()
        self.fail_remaining.clear()
        self.window_calls.clear()
        self.max_rpm_observed.clear()
        self.max_tpm_observed.clear()

    def set_rule(
        self, model_name: str, mode: str = "ok", rpm: int = 1000, tpm: int = 1_000_000
    ) -> None:
        self.rules[model_name] = FakeModelRule(mode=mode, rpm=rpm, tpm=tpm)
        if mode.startswith("fail_n:"):
            self.fail_remaining[model_name] = int(mode.split(":", 1)[1])


def _default_json_for_prompt(prompt_text: str) -> dict[str, Any]:
    low = prompt_text.lower()
    if "check these claim-quote pairs" in low or "supports | partial | no" in low:
        ids = re.findall(r'- id:\s*"([^"]+)"', prompt_text) or ["c0"]
        return {
            "verdicts": [
                {"id": pid, "verdict": "SUPPORTS", "reason": "Quote states rule."}
                for pid in ids
            ]
        }
    if "key point" in low and "covered" in low:
        return {"covered": True, "reason": "Key point explicitly stated."}
    if "actors" in low and ("queries" in low or "families" in low):
        # Pick tailored queries from the scenario text when present
        queries = [
            "retail algo API static IP two factor authentication",
            "tech savvy retail client undertaking TOPS 10 orders per second",
        ]
        families = ["algo"]
        if "research analyst" in low or "hidden" in low:
            queries.append("black box algo Research Analyst empanelment broker server")
            families.append("ra")
        if "shared" in low or "fintech" in low:
            queries.append("open APIs unique vendor client API key algo provider")
        return {
            "actors": ["stockbroker", "retail client"],
            "activities": ["api algo trading"],
            "facts_given": ["scenario facts"],
            "facts_missing": ["exact order per second volume"],
            "queries": queries,
            "families": families,
        }

    # Draft step: extract real chunk_ids and verbatim snippets from NUMBERED SOURCES if present
    src_blocks = re.findall(
        r"\[(D\d{2}-p\d{2}-c\d{2})\]\s+([^\n]+)\n([^\n]+)",
        prompt_text,
    )
    if src_blocks:
        c1_id, _, c1_text = src_blocks[0]
        words1 = c1_text.strip().split()
        q1 = " ".join(words1[: min(8, len(words1))])
        plan_items = [
            {
                "step": "Follow mandatory regulatory controls for retail algo / API access",
                "why": f"Required by the cited source ({c1_id}).",
                "citations": [{"chunk_id": c1_id, "quote": q1}],
            }
        ]
        na_items = []
        if len(src_blocks) > 1:
            c2_id, _, c2_text = src_blocks[1]
            words2 = c2_text.strip().split()
            q2 = " ".join(words2[: min(8, len(words2))])
            na_items.append(
                {
                    "what": "Operating outside the permitted API/hosting or static IP rules",
                    "alternative": (
                        "Use compliant empanelment, unique keys, and broker-hosted setup."
                    ),
                    "citations": [{"chunk_id": c2_id, "quote": q2}],
                }
            )
        return {
            "plan": plan_items,
            "not_allowed": na_items,
            "open_questions": [
                {
                    "question": "Are external referenced cyber circular controls satisfied?",
                    "why_unclear": (
                        "Referenced cyber circular details are not provided in the corpus."
                    ),
                }
            ],
        }

    return {
        "plan": [
            {
                "step": "Whitelist static IP and enforce OAuth + 2FA",
                "why": "Required by NSE/SEBI retail algo rules.",
                "citations": [{"chunk_id": "D03-p02-c01", "quote": "static IP"}],
            }
        ],
        "not_allowed": [],
        "open_questions": [],
    }


def create_fake_llm_app(state: FakeLLMState | None = None) -> FastAPI:
    """Create a FastAPI fake server supporting both OpenAI and Anthropic formats."""
    app = FastAPI(title="Fake LLM Server")
    st = state or FakeLLMState()
    app.state.fake_state = st

    async def _handle_call(
        request: Request,
        model_name: str,
        prompt_text: str,
        est_tokens: int,
        has_response_format: bool,
        is_anthropic: bool,
    ) -> Response:
        header_mode = request.headers.get("x-fake-mode")
        rule = st.rules.get(model_name, FakeModelRule())
        mode = header_mode or rule.mode

        # Infer mode embedded directly in model name if no explicit rule/header
        for prefix in ("slow:", "429:", "fail_n:", "prob_429:"):
            if model_name.startswith(prefix):
                mode = model_name
        if model_name in {"500", "bad_json", "reject_rf"}:
            mode = model_name

        now = time.monotonic()
        async with st.lock:
            st.call_counts[model_name] = st.call_counts.get(model_name, 0) + 1
            dq = st.window_calls.setdefault(model_name, deque())
            while dq and now - dq[0][0] >= 60.0:
                dq.popleft()

            cur_rpm = len(dq) + 1
            cur_tpm = sum(tok for _, tok in dq) + est_tokens
            st.max_rpm_observed[model_name] = max(st.max_rpm_observed.get(model_name, 0), cur_rpm)
            st.max_tpm_observed[model_name] = max(st.max_tpm_observed.get(model_name, 0), cur_tpm)

            if cur_rpm > rule.rpm or cur_tpm > rule.tpm:
                msg = f"Fake server limit exceeded (rpm={cur_rpm}, tpm={cur_tpm})"
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": "1"},
                    content={"error": {"message": msg}},
                )
            dq.append((now, est_tokens))

            if mode.startswith("fail_n:"):
                if model_name not in st.fail_remaining:
                    st.fail_remaining[model_name] = int(mode.split(":", 1)[1])
                if st.fail_remaining[model_name] > 0:
                    st.fail_remaining[model_name] -= 1
                    return JSONResponse(
                        status_code=500, content={"error": "Injected transient 500"}
                    )

        if mode == "500":
            return JSONResponse(status_code=500, content={"error": "Injected 500"})
        if mode.startswith("prob_429:"):
            prob = float(mode.split(":", 1)[1])
            if random.random() < prob:
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": "0.1"},
                    content={"error": "Injected probabilistic 429"},
                )
        if mode.startswith("429:"):
            ra = mode.split(":", 1)[1]
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": ra},
                content={"error": "Injected rate limit"},
            )
        if mode == "reject_rf" and has_response_format:
            return JSONResponse(status_code=400, content={"error": "response_format not supported"})
        if mode.startswith("slow:"):
            await asyncio.sleep(float(mode.split(":", 1)[1]))

        if mode == "bad_json":
            text = "NOT VALID JSON {{{oops"
        else:
            payload_obj = _default_json_for_prompt(prompt_text)
            text = json.dumps(payload_obj)

        in_tok = max(10, est_tokens // 2)
        out_tok = max(10, len(text) // 4)
        remaining_tpm = max(0, rule.tpm - cur_tpm)

        if is_anthropic:
            # Strip leading '{' if assistant prefill was sent
            body_text = text[1:] if text.startswith("{") else text
            return JSONResponse(
                status_code=200,
                headers={"x-ratelimit-remaining-tokens": str(remaining_tpm)},
                content={
                    "id": "msg_fake_01",
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": [{"type": "text", "text": body_text}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
                },
            )

        return JSONResponse(
            status_code=200,
            headers={"x-ratelimit-remaining-tokens": str(remaining_tpm)},
            content={
                "id": "chatcmpl_fake_01",
                "object": "chat.completion",
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                },
            },
        )

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    async def openai_chat(request: Request) -> Response:
        body = await request.json()
        model_name = str(body.get("model", "fake-model"))
        messages = body.get("messages", [])
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
        est_tokens = max(20, len(prompt_text) // 4 + int(body.get("max_tokens", 100)) // 4)
        return await _handle_call(
            request=request,
            model_name=model_name,
            prompt_text=prompt_text,
            est_tokens=est_tokens,
            has_response_format="response_format" in body,
            is_anthropic=False,
        )

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Response:
        if not request.headers.get("x-api-key") or not request.headers.get("anthropic-version"):
            return JSONResponse(status_code=401, content={"error": "Missing Anthropic headers"})
        body = await request.json()
        model_name = str(body.get("model", "fake-claude"))
        messages = body.get("messages", [])
        system_txt = str(body.get("system", ""))
        prompt_text = system_txt + "\n" + "\n".join(str(m.get("content", "")) for m in messages)
        est_tokens = max(20, len(prompt_text) // 4 + int(body.get("max_tokens", 100)) // 4)
        return await _handle_call(
            request=request,
            model_name=model_name,
            prompt_text=prompt_text,
            est_tokens=est_tokens,
            has_response_format=False,
            is_anthropic=True,
        )

    @app.get("/_fake/stats")
    async def stats() -> dict[str, Any]:
        return {
            "call_counts": dict(st.call_counts),
            "max_rpm_observed": dict(st.max_rpm_observed),
            "max_tpm_observed": dict(st.max_tpm_observed),
        }

    @app.post("/_fake/reset")
    async def reset() -> dict[str, bool]:
        st.reset()
        return {"ok": True}

    @app.post("/_fake/configure")
    async def configure(request: Request) -> dict[str, bool]:
        payload = await request.json()
        st.set_rule(
            model_name=str(payload["model"]),
            mode=str(payload.get("mode", "ok")),
            rpm=int(payload.get("rpm", 1000)),
            tpm=int(payload.get("tpm", 1_000_000)),
        )
        return {"ok": True}

    return app


app = create_fake_llm_app()
