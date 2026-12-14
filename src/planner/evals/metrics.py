"""Evaluation metrics calculation per Gate G8 definitions."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from planner.evals.dataset import EvalScenario
from planner.pipeline.verify import match_quote_in_chunk, normalize_quote_text
from planner.schemas import PlanResponse


@dataclass
class ScenarioEvalRow:
    scenario_id: str
    split: str
    tags: str
    accuracy: float
    hallucination_rate: float
    pre_verify_hallucination_rate: float
    cost_usd: float
    judge_cost_usd: float
    latency_ms: int
    must_not_say_hit: bool
    key_points_covered: int
    key_points_total: int
    claims_total: int
    claims_hallucinated: int


@dataclass
class AggregateMetrics:
    n_scenarios: int
    accuracy: float
    hallucination_rate: float
    pre_verify_hallucination_rate: float
    quality: float
    cost_per_answer_usd: float
    total_judge_cost_usd: float
    p50_latency_ms: float
    p95_latency_ms: float


def check_must_not_say(response: PlanResponse, forbidden: list[str]) -> bool:
    """Return True if any forbidden string appears anywhere in the serialized response."""
    if not forbidden:
        return False
    blob = normalize_quote_text(
        json.dumps(
            {
                "plan": [p.model_dump() for p in response.plan],
                "not_allowed": [n.model_dump() for n in response.not_allowed],
                "open_questions": [q.model_dump() for q in response.open_questions],
            }
        )
    )
    return any(normalize_quote_text(term) in blob for term in forbidden if term.strip())


def score_post_verify_hallucinations(
    claims: list[tuple[str, str, str, str, int]],
    page_texts: dict[tuple[str, int], str],
    verdicts: dict[str, str],
) -> tuple[int, int]:
    """Return (hallucinated_count, total_claims) for post-verify response."""
    if not claims:
        return 0, 0
    hallucinated = 0
    for cid, _, quote, doc, page in claims:
        if not quote or not doc or page <= 0:
            hallucinated += 1
            continue
        raw_page = page_texts.get((doc, page), "")
        if not raw_page or match_quote_in_chunk(quote, raw_page) is None:
            hallucinated += 1
            continue
        if verdicts.get(cid, "SUPPORTS") == "NO":
            hallucinated += 1
    return hallucinated, len(claims)


def score_pre_verify_hallucinations(
    claims: list[tuple[str, str, str, str]],
    verdicts: dict[str, str],
) -> tuple[int, int]:
    """Return (hallucinated_count, total_claims) for raw draft prior to verify step."""
    if not claims:
        return 0, 0
    hallucinated = 0
    for cid, _, quote, chunk_text in claims:
        if not quote or not chunk_text or match_quote_in_chunk(quote, chunk_text) is None:
            hallucinated += 1
            continue
        if verdicts.get(cid, "SUPPORTS") == "NO":
            hallucinated += 1
    return hallucinated, len(claims)


def compute_scenario_accuracy(
    scenario: EvalScenario,
    response: PlanResponse,
    covered_flags: list[bool],
) -> tuple[float, bool]:
    """Return (accuracy, must_not_say_hit)."""
    if check_must_not_say(response, scenario.must_not_say):
        return 0.0, True
    total = len(scenario.key_points)
    if total == 0:
        return 1.0, False
    return sum(1 for c in covered_flags if c) / float(total), False


def aggregate_rows(rows: list[ScenarioEvalRow]) -> AggregateMetrics:
    """Compute aggregate accuracy, hallucination rates, quality, cost, and p50/p95 latency."""
    if not rows:
        return AggregateMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    acc = float(np.mean([r.accuracy for r in rows]))
    hal = float(np.mean([r.hallucination_rate for r in rows]))
    pre_hal = float(np.mean([r.pre_verify_hallucination_rate for r in rows]))
    quality = acc * (1.0 - hal)
    cost = float(np.mean([r.cost_usd for r in rows]))
    judge_cost = float(sum(r.judge_cost_usd for r in rows))
    lats = [r.latency_ms for r in rows]
    p50 = float(np.percentile(lats, 50))
    p95 = float(np.percentile(lats, 95))

    return AggregateMetrics(
        n_scenarios=len(rows),
        accuracy=round(acc, 4),
        hallucination_rate=round(hal, 4),
        pre_verify_hallucination_rate=round(pre_hal, 4),
        quality=round(quality, 4),
        cost_per_answer_usd=round(cost, 6),
        total_judge_cost_usd=round(judge_cost, 6),
        p50_latency_ms=round(p50, 1),
        p95_latency_ms=round(p95, 1),
    )
