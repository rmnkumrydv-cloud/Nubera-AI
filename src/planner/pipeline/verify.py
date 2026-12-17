"""Step 4: Deterministic quote/currency verification + batched LLM support check."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from planner.llm.budget import BudgetExceeded
from planner.llm.router import LLMRouter, RoutedCallResult
from planner.pipeline.context import RequestContext
from planner.retrieve.index import RetrievalIndex
from planner.schemas import (
    Chunk,
    Citation,
    Draft,
    DraftCitation,
    NotAllowed,
    OpenQuestion,
    PlanItem,
)

logger = logging.getLogger(__name__)
PROMPT_VERSION = "v4"
_PROMPT_PATH = Path(__file__).parent / "prompts" / "verify.md"
FUZZY_QUOTE_THRESHOLD = 0.92


class VerdictItem(BaseModel):
    id: str
    verdict: Literal["SUPPORTS", "PARTIAL", "NO"]
    reason: str = ""


class VerifyVerdicts(BaseModel):
    verdicts: list[VerdictItem]


@dataclass
class DropRecord:
    section: str
    claim: str
    chunk_id: str
    quote: str
    reason: str


@dataclass
class VerifyResult:
    plan: list[PlanItem]
    not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]
    drops: list[DropRecord] = field(default_factory=list)
    llm_result: RoutedCallResult | None = None


def normalize_quote_text(text: str) -> str:
    """Normalize case, quotes, dashes/non-breaking hyphens, line-break hyphenation, and spaces."""
    s = text.replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = (
        s.replace("\u2010", "-")
        .replace("\u2011", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
        .replace("\u00ad", "-")
    )
    s = s.replace("\u00a0", " ").replace("\u202f", " ")
    s = re.sub(r"(\w)-\s+(\w)", r"\1\2", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def _strip_table_pipes(text: str) -> str:
    """Collapse markdown table cell pipes into spaces for normalized matching."""
    return re.sub(r"\s*\|\s*", " ", text)


def _match_single_segment(quote: str, chunk_text: str) -> str | None:
    """Match a contiguous quote segment (without ellipsis) against chunk_text."""
    norm_q = normalize_quote_text(quote)
    if len(norm_q) < 4:
        return None

    norm_src = normalize_quote_text(chunk_text)
    if norm_q in norm_src:
        exact = _recover_exact_substring(quote, chunk_text)
        return exact if exact is not None else quote.strip()

    if "|" in chunk_text:
        flat_chunk = _strip_table_pipes(chunk_text)
        if normalize_quote_text(_strip_table_pipes(quote)) in normalize_quote_text(flat_chunk):
            exact_flat = _recover_exact_substring(_strip_table_pipes(quote), flat_chunk)
            return exact_flat if exact_flat is not None else quote.strip()

    # Fuzzy sliding window over word spans in chunk_text
    words = list(re.finditer(r"\S+", chunk_text))
    q_word_count = max(1, len(norm_q.split()))
    if not words:
        return None

    best_ratio = 0.0
    best_span: tuple[int, int] | None = None
    min_w = max(1, q_word_count - 3)
    max_w = min(len(words), q_word_count + 4)

    for start in range(len(words)):
        for length in range(min_w, max_w + 1):
            end_idx = start + length - 1
            if end_idx >= len(words):
                break
            cand_raw = chunk_text[words[start].start() : words[end_idx].end()]
            ratio = SequenceMatcher(None, norm_q, normalize_quote_text(cand_raw)).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_span = (words[start].start(), words[end_idx].end())

    if best_ratio >= FUZZY_QUOTE_THRESHOLD and best_span is not None:
        return chunk_text[best_span[0] : best_span[1]]
    return None


def match_quote_in_chunk(quote: str, chunk_text: str) -> str | None:
    """Return exact source substring if quote matches normalized, ellipsis-segmented, or fuzzy."""
    if "..." in quote or "\u2026" in quote:
        raw_parts = [p.strip() for p in re.split(r"\s*(?:\.\.\.|\u2026)\s*", quote) if p.strip()]
        if len(raw_parts) >= 2 and all(len(normalize_quote_text(p)) >= 4 for p in raw_parts):
            matched_parts: list[str] = []
            cursor = 0
            for part in raw_parts:
                sub_match = _match_single_segment(part, chunk_text[cursor:])
                if sub_match is None:
                    return None
                pos = chunk_text.find(sub_match, cursor)
                if pos >= 0:
                    cursor = pos + len(sub_match)
                matched_parts.append(sub_match)
            return " ... ".join(matched_parts)
        return None

    return _match_single_segment(quote, chunk_text)


def _word_to_regex(word: str) -> str:
    parts: list[str] = []
    for ch in word:
        if ch in {"-", "\u2010", "\u2011", "\u2013", "\u2014", "\u2212", "\u00ad"}:
            parts.append(r"[-\u2010\u2011\u2013\u2014\u2212\u00ad]?")
        elif ch in {"'", "\u2018", "\u2019"}:
            parts.append(r"['\u2018\u2019]")
        elif ch in {'"', "\u201c", "\u201d"}:
            parts.append(r'["\u201c\u201d]')
        else:
            parts.append(re.escape(ch))
    return "".join(parts)


def _recover_exact_substring(quote: str, chunk_text: str) -> str | None:
    words = [_word_to_regex(w) for w in quote.strip().split() if w]
    if not words:
        return None
    pattern = r"\s+".join(words)
    m = re.search(pattern, chunk_text, flags=re.IGNORECASE)
    if m:
        return chunk_text[m.start() : m.end()]
    return None


def _resolve_chunk(
    chunk_id: str,
    index: RetrievalIndex,
    retrieved_by_id: dict[str, Chunk],
) -> tuple[Chunk | None, str | None]:
    """Resolve chunk_id -> active Chunk; swap superseded chunks if replacement exists."""
    ch = retrieved_by_id.get(chunk_id)
    if ch is None:
        idx = index.chunk_by_id.get(chunk_id)
        if idx is not None:
            ch = index.chunks[idx]
    if ch is None:
        return None, "unknown_chunk_id"

    if ch.status == "replaced":
        if ch.replaced_by:
            rep_doc = ch.replaced_by[0]
            # Pick best-matching chunk from replacement doc if available in retrieved set
            for rch in retrieved_by_id.values():
                if rch.doc_id == rep_doc:
                    return rch, None
        return None, "superseded_chunk_dropped"
    return ch, None


def _deterministic_filter(
    draft: Draft,
    index: RetrievalIndex,
    retrieved_chunks: list[Chunk],
) -> tuple[
    list[tuple[PlanItem, list[str]]],
    list[tuple[NotAllowed, list[str]]],
    list[OpenQuestion],
    list[DropRecord],
]:
    retrieved_by_id = {c.chunk_id: c for c in retrieved_chunks}
    drops: list[DropRecord] = []
    open_qs = list(draft.open_questions)

    def _check_citations(
        section: str,
        claim_text: str,
        raw_cits: list[DraftCitation],
    ) -> list[Citation]:
        valid: list[Citation] = []
        for dc in raw_cits:
            ch, err = _resolve_chunk(dc.chunk_id, index, retrieved_by_id)
            if ch is None:
                drops.append(
                    DropRecord(section, claim_text, dc.chunk_id, dc.quote, err or "bad_chunk")
                )
                continue
            matched = match_quote_in_chunk(dc.quote, ch.text)
            if matched is None:
                drops.append(
                    DropRecord(
                        section, claim_text, dc.chunk_id, dc.quote, "quote_not_in_chunk"
                    )
                )
                continue
            valid.append(Citation(document=ch.filename, page=ch.page, quote=matched))
        return valid

    plan_kept: list[tuple[PlanItem, list[str]]] = []
    for item in draft.plan:
        cits = _check_citations("plan", item.step, item.citations)
        if not cits:
            drops.append(
                DropRecord("plan", item.step, "", "", "item_dropped_no_surviving_citation")
            )
            continue
        plan_kept.append(
            (
                PlanItem(step=item.step, why=item.why, citations=cits),
                [c.chunk_id for c in item.citations],
            )
        )

    na_kept: list[tuple[NotAllowed, list[str]]] = []
    for na in draft.not_allowed:
        cits = _check_citations("not_allowed", na.what, na.citations)
        if not cits:
            drops.append(
                DropRecord("not_allowed", na.what, "", "", "converted_to_open_question")
            )
            open_qs.append(
                OpenQuestion(
                    question=f"Is the following restricted: {na.what}?",
                    why_unclear=(
                        "Documents provided do not clearly establish a supported citation "
                        "for this restriction."
                    ),
                )
            )
            continue
        na_kept.append(
            (NotAllowed(what=na.what, alternative=na.alternative, citations=cits), [])
        )

    return plan_kept, na_kept, open_qs, drops


async def run_verify(
    draft: Draft,
    index: RetrievalIndex,
    retrieved_chunks: list[Chunk],
    router: LLMRouter,
    ctx: RequestContext,
    candidates: list[str],
    bypass_cache: bool = False,
) -> VerifyResult:
    """Run deterministic quote/currency check ($0) followed by batched LLM support check."""
    plan_kept, na_kept, open_qs, drops = _deterministic_filter(draft, index, retrieved_chunks)

    # Build batched claim+quote pairs for LLM support check
    pairs: list[tuple[str, str, int, int, str, str]] = []
    # (pair_id, section, item_idx, cit_idx, claim_text, quote)
    pid = 0
    for idx, (p_item, _) in enumerate(plan_kept):
        claim = f"{p_item.step} ({p_item.why})"
        for c_idx, cit in enumerate(p_item.citations):
            pairs.append((f"c{pid}", "plan", idx, c_idx, claim, cit.quote))
            pid += 1
    for idx, (na_item, _) in enumerate(na_kept):
        claim = f"Not allowed: {na_item.what}. Alternative: {na_item.alternative}"
        for c_idx, cit in enumerate(na_item.citations):
            pairs.append((f"c{pid}", "not_allowed", idx, c_idx, claim, cit.quote))
            pid += 1

    llm_res: RoutedCallResult | None = None
    verdict_map: dict[str, VerdictItem] = {}

    if pairs:
        sys_prompt = _PROMPT_PATH.read_text(encoding="utf-8")
        pair_lines = "\n".join(
            f'- id: "{p_id}" | claim: "{claim}" | quote: "{quote}"'
            for p_id, _, _, _, claim, quote in pairs
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Check these claim-quote pairs:\n{pair_lines}"},
        ]
        try:
            llm_res = await router.call(
                step="verify",
                messages=messages,
                budget_ctx=ctx.budget,
                candidates=candidates,
                deadline=ctx.deadline,
                response_model=VerifyVerdicts,
                json_schema=VerifyVerdicts.model_json_schema(),
                schema_name="verify_verdicts",
                prompt_version=PROMPT_VERSION,
                bypass_cache=bypass_cache,
            )
            if isinstance(llm_res.parsed, VerifyVerdicts):
                verdict_map = {v.id: v for v in llm_res.parsed.verdicts}
        except BudgetExceeded:
            raise
        except Exception as exc:
            logger.warning("Verify LLM call failed (%s); relying on deterministic check", exc)

    # Filter out citations judged "NO"
    dropped_pairs: set[tuple[str, int, int]] = set()
    for p_id, sec, i_idx, c_idx, claim, quote in pairs:
        v = verdict_map.get(p_id)
        if v is not None and v.verdict == "NO":
            dropped_pairs.add((sec, i_idx, c_idx))
            drops.append(
                DropRecord(sec, claim, "", quote, f"llm_verify_NO: {v.reason}")
            )

    final_plan: list[PlanItem] = []
    for idx, (p_item, _) in enumerate(plan_kept):
        kept_cits = [
            cit
            for c_idx, cit in enumerate(p_item.citations)
            if ("plan", idx, c_idx) not in dropped_pairs
        ]
        if kept_cits:
            final_plan.append(PlanItem(step=p_item.step, why=p_item.why, citations=kept_cits))
        else:
            drops.append(
                DropRecord("plan", p_item.step, "", "", "all_citations_rejected_by_verify")
            )

    final_na: list[NotAllowed] = []
    for idx, (na_item, _) in enumerate(na_kept):
        kept_cits = [
            cit
            for c_idx, cit in enumerate(na_item.citations)
            if ("not_allowed", idx, c_idx) not in dropped_pairs
        ]
        if kept_cits:
            final_na.append(
                NotAllowed(
                    what=na_item.what,
                    alternative=na_item.alternative,
                    citations=kept_cits,
                )
            )
        else:
            drops.append(
                DropRecord(
                    "not_allowed", na_item.what, "", "", "converted_to_open_question_after_verify"
                )
            )
            open_qs.append(
                OpenQuestion(
                    question=f"Is the following restricted: {na_item.what}?",
                    why_unclear=(
                        "Documents provided do not clearly establish support "
                        "for this restriction."
                    ),
                )
            )

    for d in drops:
        logger.info(
            "verify_drop section=%s chunk=%s reason=%s claim=%s",
            d.section,
            d.chunk_id,
            d.reason,
            d.claim[:80],
        )

    return VerifyResult(
        plan=final_plan,
        not_allowed=final_na,
        open_questions=open_qs,
        drops=drops,
        llm_result=llm_res,
    )
