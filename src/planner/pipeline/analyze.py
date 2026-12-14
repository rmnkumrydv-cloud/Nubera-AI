"""Step 1: Analyze scenario into rule-language search queries with deterministic fallback."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from planner.llm.router import LLMRouter, RoutedCallResult
from planner.pipeline.context import RequestContext
from planner.schemas import Analysis

logger = logging.getLogger(__name__)
PROMPT_VERSION = "v1"
_PROMPT_PATH = Path(__file__).parent / "prompts" / "analyze.md"


def load_analyze_prompt() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8")


def deterministic_analyze_fallback(scenario: str) -> Analysis:
    """Fallback query builder if the analyze LLM step fails or hits schema error."""
    low = scenario.lower()
    queries: list[str] = [scenario[:300]]

    # Map common business phrases to SEBI/NSE rule terms
    rule_terms: list[str] = []
    if any(k in low for k in ("python", "own strateg", "retail", "api")):
        rule_terms.append("tech-savvy retail client static IP API key OAuth 2FA TOPS")
    if any(k in low for k in ("hidden", "black", "research analyst", "ra", "subscrib")):
        rule_terms.append("black box algo Research Analyst empanelment broker server")
    if any(k in low for k in ("fintech", "app", "shared", "vendor", "partner")):
        rule_terms.append("open API shared key algo provider empanelment vendor client")
    if any(k in low for k in ("market order", "order type", "nnf")):
        rule_terms.append("NNF algo market orders limit order para 8.1.12")
    if not rule_terms:
        words = [w for w in re.findall(r"[a-zA-Z0-9_-]{4,}", scenario)][:10]
        rule_terms.append(" ".join(words) or scenario[:120])

    queries.extend(rule_terms[:5])
    if len(queries) < 2:
        queries.append("retail algorithmic trading SEBI NSE circular")

    families: list[str] = ["algo"]
    if any(k in low for k in ("research analyst", "ra", "hidden", "black")):
        families.append("ra")
    if any(k in low for k in ("market order", "nnf", "2fa", "ibt", "stwt")):
        families.append("nnf")

    return Analysis(
        actors=["market participant"],
        activities=["algorithmic trading"],
        facts_given=[scenario[:200]],
        facts_missing=[],
        queries=queries[:8],
        families=families,  # type: ignore[arg-type]
    )


async def run_analyze(
    scenario: str,
    router: LLMRouter,
    ctx: RequestContext,
    candidates: list[str],
    bypass_cache: bool = False,
) -> tuple[Analysis, RoutedCallResult | None]:
    """Run analyze LLM step, falling back deterministically only on non-budget/non-fatal failure."""
    system_prompt = load_analyze_prompt()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Scenario:\n{scenario}"},
    ]
    try:
        res = await router.call(
            step="analyze",
            messages=messages,
            budget_ctx=ctx.budget,
            candidates=candidates,
            deadline=ctx.deadline,
            response_model=Analysis,
            json_schema=Analysis.model_json_schema(),
            schema_name="analysis",
            prompt_version=PROMPT_VERSION,
            bypass_cache=bypass_cache,
        )
        if isinstance(res.parsed, Analysis):
            return res.parsed, res
    except Exception as exc:
        # Let budget/rate/timeout/provider errors propagate if caller needs them?
        # Wait: G5 says "on failure use a deterministic fallback so retrieval still works",
        # EXCEPT BudgetExceeded must always stop immediately!
        from planner.llm.budget import BudgetExceeded

        if isinstance(exc, BudgetExceeded):
            raise
        logger.warning("Analyze step failed (%s); using deterministic fallback", exc)

    return deterministic_analyze_fallback(scenario), None
