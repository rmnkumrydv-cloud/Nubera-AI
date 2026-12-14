"""Fixed-model LLM evaluator for keypoint coverage and claim support."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from planner.evals.dataset import KeyPoint
from planner.llm.router import LLMRouter
from planner.pipeline.context import RequestContext
from planner.schemas import Draft, PlanResponse

_KEYPOINT_PROMPT = Path(__file__).parent / "prompts" / "judge_keypoint.md"
_SUPPORT_PROMPT = Path(__file__).parent / "prompts" / "judge_support.md"
JUDGE_PROMPT_VERSION = "eval_v1"


class KeyPointJudgment(BaseModel):
    covered: bool
    reason: str = ""


class SupportVerdict(BaseModel):
    id: str
    verdict: Literal["SUPPORTS", "PARTIAL", "NO"]
    reason: str = ""


class SupportJudgmentBatch(BaseModel):
    verdicts: list[SupportVerdict]


def _section_text(response: PlanResponse, section: str) -> str:
    if section == "plan":
        return "\n".join(f"- {p.step}: {p.why}" for p in response.plan)
    if section == "not_allowed":
        return "\n".join(f"- {n.what} -> {n.alternative}" for n in response.not_allowed)
    return "\n".join(f"- {q.question}: {q.why_unclear}" for q in response.open_questions)


def _section_citations(response: PlanResponse, section: str) -> set[str]:
    if section == "plan":
        return {c.document for p in response.plan for c in p.citations}
    if section == "not_allowed":
        return {c.document for n in response.not_allowed for c in n.citations}
    return set()


async def judge_keypoint(
    *,
    response: PlanResponse,
    key_point: KeyPoint,
    router: LLMRouter,
    judge_ctx: RequestContext,
    judge_model_id: str,
) -> tuple[bool, int]:
    """Return (covered_and_cited, original_cost_micro_usd)."""
    target_text = _section_text(response, key_point.section)
    if not target_text.strip():
        return False, 0

    # Check expected document citation presence when key point expects citations
    if key_point.citations:
        expected_docs = {c.document for c in key_point.citations}
        actual_docs = _section_citations(response, key_point.section)
        if not (expected_docs & actual_docs):
            return False, 0

    sys_prompt = _KEYPOINT_PROMPT.read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": (
                f"Target section ({key_point.section}) content:\n{target_text}\n\n"
                f"Key point to check:\n{key_point.text}"
            ),
        },
    ]
    res = await router.call(
        step="judge_keypoint",
        messages=messages,
        budget_ctx=judge_ctx.budget,
        candidates=[judge_model_id],
        deadline=judge_ctx.deadline,
        response_model=KeyPointJudgment,
        json_schema=KeyPointJudgment.model_json_schema(),
        schema_name="keypoint_judgment",
        prompt_version=JUDGE_PROMPT_VERSION,
    )
    covered = bool(res.parsed.covered) if isinstance(res.parsed, KeyPointJudgment) else False
    return covered, res.original_cost_micro_usd


async def judge_claims_support(
    *,
    pairs: list[tuple[str, str, str]],  # (id, claim, quote)
    router: LLMRouter,
    judge_ctx: RequestContext,
    judge_model_id: str,
) -> tuple[dict[str, str], int]:
    """Batch-judge claim support using the fixed judge model."""
    if not pairs:
        return {}, 0
    sys_prompt = _SUPPORT_PROMPT.read_text(encoding="utf-8")
    lines = "\n".join(
        f'- id: "{pid}" | claim: "{claim}" | quote: "{quote}"' for pid, claim, quote in pairs
    )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Judge these pairs:\n{lines}"},
    ]
    res = await router.call(
        step="judge_support",
        messages=messages,
        budget_ctx=judge_ctx.budget,
        candidates=[judge_model_id],
        deadline=judge_ctx.deadline,
        response_model=SupportJudgmentBatch,
        json_schema=SupportJudgmentBatch.model_json_schema(),
        schema_name="support_judgment_batch",
        prompt_version=JUDGE_PROMPT_VERSION,
    )
    verdicts: dict[str, str] = {}
    if isinstance(res.parsed, SupportJudgmentBatch):
        for v in res.parsed.verdicts:
            verdicts[v.id] = v.verdict
    return verdicts, res.original_cost_micro_usd


def collect_post_verify_claims(response: PlanResponse) -> list[tuple[str, str, str, str, int]]:
    """Return (id, claim_text, quote, document, page) for every post-verify claim."""
    out: list[tuple[str, str, str, str, int]] = []
    idx = 0
    for item in response.plan:
        claim = f"{item.step}: {item.why}"
        if not item.citations:
            out.append((f"p{idx}", claim, "", "", 0))
            idx += 1
        else:
            for c in item.citations:
                out.append((f"p{idx}", claim, c.quote, c.document, c.page))
                idx += 1
    for na in response.not_allowed:
        claim = f"Not allowed: {na.what}. Alternative: {na.alternative}"
        if not na.citations:
            out.append((f"p{idx}", claim, "", "", 0))
            idx += 1
        else:
            for c in na.citations:
                out.append((f"p{idx}", claim, c.quote, c.document, c.page))
                idx += 1
    return out


def collect_pre_verify_claims(
    draft: Draft,
    chunk_lookup: dict[str, tuple[str, int, str]],
) -> list[tuple[str, str, str, str]]:
    """Return (id, claim_text, quote, chunk_text) for every raw draft claim."""
    out: list[tuple[str, str, str, str]] = []
    idx = 0
    for item in draft.plan:
        claim = f"{item.step}: {item.why}"
        if not item.citations:
            out.append((f"d{idx}", claim, "", ""))
            idx += 1
        else:
            for c in item.citations:
                ctext = chunk_lookup.get(c.chunk_id, ("", 0, ""))[2]
                out.append((f"d{idx}", claim, c.quote, ctext))
                idx += 1
    for na in draft.not_allowed:
        claim = f"Not allowed: {na.what}. Alternative: {na.alternative}"
        if not na.citations:
            out.append((f"d{idx}", claim, "", ""))
            idx += 1
        else:
            for c in na.citations:
                ctext = chunk_lookup.get(c.chunk_id, ("", 0, ""))[2]
                out.append((f"d{idx}", claim, c.quote, ctext))
                idx += 1
    return out
