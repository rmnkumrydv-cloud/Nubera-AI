"""Step token profiling, TPM eligibility checks, predicted combo cost, and screening subset."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from planner.evals.dataset import EvalScenario
from planner.llm.config import ModelConfig, cheapest_sorted_ids
from planner.llm.tokens import count_text_tokens
from planner.pipeline.analyze import load_analyze_prompt
from planner.pipeline.draft import build_draft_messages
from planner.retrieve import RetrievalIndex, retrieve_for_queries
from planner.schemas import Analysis


@dataclass
class StepTokenProfile:
    step: str
    median_input_tokens: int
    p95_input_tokens: int
    typical_output_tokens: int


DEFAULT_TYPICAL_OUTPUT: dict[str, int] = {
    "analyze": 250,
    "draft": 850,
    "verify": 250,
}


def profile_pipeline_tokens(
    scenarios: list[EvalScenario],
    index: RetrievalIndex,
    steps: list[str],
) -> dict[str, StepTokenProfile]:
    """Measure realistic prompt sizes per step deterministically (0 LLM calls)."""
    analyze_sys = load_analyze_prompt()
    analyze_inputs: list[int] = []
    draft_inputs: list[int] = []
    verify_inputs: list[int] = []

    sample = scenarios[: min(8, len(scenarios))]
    for sc in sample:
        a_toks = count_text_tokens(analyze_sys) + count_text_tokens(sc.scenario) + 20
        analyze_inputs.append(a_toks)

        pack = retrieve_for_queries(index, [sc.scenario])
        dummy_analysis = Analysis(
            actors=["broker"],
            activities=["algo"],
            facts_given=[sc.scenario[:120]],
            facts_missing=[],
            queries=[sc.scenario[:120], "SEBI NSE retail algo"],
            families=["algo"],
        )
        d_msgs = build_draft_messages(sc.scenario, dummy_analysis, pack)
        d_toks = sum(count_text_tokens(m["content"]) + 8 for m in d_msgs)
        draft_inputs.append(d_toks)
        verify_inputs.append(900)

    def _summarize(step: str, vals: list[int], fallback_in: int) -> StepTokenProfile:
        if not vals:
            return StepTokenProfile(step, fallback_in, int(fallback_in * 1.25), 300)
        sorted_v = sorted(vals)
        p95_idx = min(len(sorted_v) - 1, int(0.95 * (len(sorted_v) - 1)))
        return StepTokenProfile(
            step=step,
            median_input_tokens=int(statistics.median(sorted_v)),
            p95_input_tokens=sorted_v[p95_idx],
            typical_output_tokens=DEFAULT_TYPICAL_OUTPUT.get(step, 300),
        )

    profiles: dict[str, StepTokenProfile] = {}
    for step in steps:
        if step == "analyze":
            profiles[step] = _summarize(step, analyze_inputs, 700)
        elif step == "draft":
            profiles[step] = _summarize(step, draft_inputs, 3800)
        elif step == "verify":
            profiles[step] = _summarize(step, verify_inputs, 1200)
        else:
            profiles[step] = StepTokenProfile(step, 1000, 1400, 400)
    return profiles


def eligible_models_by_step(
    models: dict[str, ModelConfig],
    steps: list[str],
    profiles: dict[str, StepTokenProfile],
    headroom: float = 0.9,
) -> dict[str, list[str]]:
    """Return eligible model IDs per step whose TPM headroom fits worst-case step calls."""
    eligible: dict[str, list[str]] = {}
    ordered_ids = cheapest_sorted_ids(models)
    for step in steps:
        prof = profiles[step]
        step_ids: list[str] = []
        for mid in ordered_ids:
            cfg = models[mid]
            margin = cfg.token_estimate_margin or 1.15
            worst_in = int(prof.p95_input_tokens * margin) + 32
            worst_total = worst_in + cfg.max_tokens_for_step(step)
            if worst_total <= int(cfg.limits.tokens_per_minute * headroom):
                step_ids.append(mid)
        if not step_ids and ordered_ids:
            # Fallback to model with highest TPM if all models are tight
            best_tpm = max(ordered_ids, key=lambda m: models[m].limits.tokens_per_minute)
            step_ids = [best_tpm]
        eligible[step] = step_ids
    return eligible


def predict_combo_cost_usd(
    combo: dict[str, str],
    models: dict[str, ModelConfig],
    profiles: dict[str, StepTokenProfile],
) -> float:
    """Predict USD cost per answer for a combo with zero LLM calls."""
    total_usd = 0.0
    for step, mid in combo.items():
        cfg = models[mid]
        prof = profiles[step]
        total_usd += cfg.cost_usd(prof.median_input_tokens, prof.typical_output_tokens)
    return round(total_usd, 6)


def select_screening_subset(scenarios: Sequence[EvalScenario], size: int = 6) -> list[EvalScenario]:
    """Deterministically pick up to `size` scenarios covering all tags."""
    if len(scenarios) <= size:
        return list(scenarios)

    chosen: list[EvalScenario] = []
    chosen_ids: set[str] = set()
    for tag in ("not_allowed", "unsettled", "amended", "allowed"):
        for sc in scenarios:
            if sc.id not in chosen_ids and tag in sc.tags:
                chosen.append(sc)
                chosen_ids.add(sc.id)
                break
    for sc in scenarios:
        if len(chosen) >= size:
            break
        if sc.id not in chosen_ids:
            chosen.append(sc)
            chosen_ids.add(sc.id)
    return chosen
