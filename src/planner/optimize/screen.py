"""Per-step model screening on a small representative subset."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from planner.evals.dataset import EvalScenario
from planner.evals.metrics import aggregate_rows
from planner.evals.runner import evaluate_one_scenario
from planner.llm.budget import BudgetExceeded, BudgetLedger, micro_to_usd, usd_to_micro
from planner.llm.config import ModelConfig, SelectedStepConfig, strongest_model_id
from planner.llm.router import LLMRouter, RateLimitedError
from planner.optimize.profile import StepTokenProfile, predict_combo_cost_usd
from planner.optimize.report import OptimizeComboRecord
from planner.retrieve import RetrievalIndex

SCREEN_MARGIN = 0.05
logger = logging.getLogger(__name__)


@dataclass
class ScreenOutput:
    reference_combo: dict[str, str]
    reference_record: OptimizeComboRecord | None
    surviving_by_step: dict[str, list[str]]
    records: list[OptimizeComboRecord]
    stopped_reason: str | None = None


def _combo_record(
    *,
    combo_id: str,
    combo: dict[str, str],
    phase: str,
    rows: list,
    search_spend_usd: float,
    status: str,
) -> OptimizeComboRecord:
    agg = aggregate_rows(rows)
    return OptimizeComboRecord(
        combo_id=combo_id,
        analyze=combo.get("analyze", ""),
        draft=combo.get("draft", ""),
        verify=combo.get("verify", ""),
        phase=phase,
        n_scenarios=agg.n_scenarios,
        quality=agg.quality,
        accuracy=agg.accuracy,
        hallucination_rate=agg.hallucination_rate,
        cost_per_answer_usd=agg.cost_per_answer_usd,
        p50_ms=agg.p50_latency_ms,
        p95_ms=agg.p95_latency_ms,
        search_spend_usd=round(search_spend_usd, 6),
        status=status,
    )


async def run_screening(
    *,
    steps: list[str],
    eligible: dict[str, list[str]],
    models: dict[str, ModelConfig],
    profiles: dict[str, StepTokenProfile],
    subset: list[EvalScenario],
    index: RetrievalIndex,
    router: LLMRouter,
    ledger: BudgetLedger,
    judge_model_id: str,
    page_texts: dict[tuple[str, int], str],
    chunk_lookup: dict[str, tuple[str, int, str]],
    min_quality: float,
    on_record: Callable[[list[OptimizeComboRecord]], None] | None = None,
) -> ScreenOutput:
    """Evaluate reference combo and per-step swaps on subset, pruning weak/failed candidates."""
    ref_combo: dict[str, str] = {}
    for step in steps:
        elig_models = {m: models[m] for m in eligible[step] if m in models}
        ref_combo[step] = strongest_model_id(elig_models) or eligible[step][0]

    records: list[OptimizeComboRecord] = []
    surviving: dict[str, list[str]] = {step: [] for step in steps}
    seen_combos: dict[tuple[tuple[str, str], ...], OptimizeComboRecord] = {}
    combo_counter = 0

    async def _eval_subset_combo(
        combo: dict[str, str],
        label: str,
    ) -> tuple[OptimizeComboRecord, str | None]:
        nonlocal combo_counter
        key = tuple(sorted(combo.items()))
        if key in seen_combos:
            return seen_combos[key], None
        combo_counter += 1
        cid = f"screen-{combo_counter:02d}-{label}"
        steps_cfg = {s: SelectedStepConfig(model=m) for s, m in combo.items()}

        pred_usd = predict_combo_cost_usd(combo, models, profiles)
        judge_cfg = models[judge_model_id]
        est_judge_usd = judge_cfg.cost_usd(600, 120)
        est_per_sc_micro = usd_to_micro(pred_usd + est_judge_usd)

        rows = []
        stop_status: str | None = None
        failed_err: str | None = None
        for sc in subset:
            if ledger.global_spent_micro + est_per_sc_micro > ledger.total_budget_micro:
                stop_status = "stopped_budget"
                break
            try:
                row = await evaluate_one_scenario(
                    scenario=sc,
                    index=index,
                    router=router,
                    steps_cfg=steps_cfg,
                    judge_model_id=judge_model_id,
                    page_texts=page_texts,
                    chunk_lookup=chunk_lookup,
                )
                rows.append(row)
            except BudgetExceeded:
                stop_status = "stopped_budget"
                break
            except RateLimitedError:
                stop_status = "stopped_quota"
                break
            except Exception as exc:
                logger.warning("Screening combo %s failed on %s: %s", cid, sc.id, exc)
                failed_err = str(exc)
                break

        spend_usd = micro_to_usd(ledger.global_spent_micro)
        if stop_status is not None:
            rec = _combo_record(
                combo_id=cid,
                combo=combo,
                phase="screen",
                rows=rows,
                search_spend_usd=spend_usd,
                status=stop_status,
            )
            records.append(rec)
            seen_combos[key] = rec
            if on_record is not None:
                on_record(records)
            return rec, stop_status

        if failed_err is not None:
            rec = _combo_record(
                combo_id=cid,
                combo=combo,
                phase="screen",
                rows=rows,
                search_spend_usd=spend_usd,
                status="failed",
            )
            records.append(rec)
            seen_combos[key] = rec
            if on_record is not None:
                on_record(records)
            return rec, None

        agg = aggregate_rows(rows)
        passed = agg.quality >= (min_quality - SCREEN_MARGIN)
        rec = _combo_record(
            combo_id=cid,
            combo=combo,
            phase="screen",
            rows=rows,
            search_spend_usd=spend_usd,
            status="passed" if passed else "failed",
        )
        records.append(rec)
        seen_combos[key] = rec
        if on_record is not None:
            on_record(records)
        return rec, None

    ref_rec, stop_reason = await _eval_subset_combo(ref_combo, "ref")
    if stop_reason is not None:
        for step in steps:
            surviving[step] = [ref_combo[step]]
        return ScreenOutput(ref_combo, ref_rec, surviving, records, stop_reason)

    # If the strongest reference combo itself errored out, fall back to a working combo before swaps
    if ref_rec.n_scenarios < len(subset):
        for step in steps:
            for alt_mid in reversed(eligible[step]):
                if alt_mid == ref_combo[step]:
                    continue
                trial_ref = dict(ref_combo)
                trial_ref[step] = alt_mid
                alt_rec, stop_reason = await _eval_subset_combo(trial_ref, f"recover-{alt_mid}")
                if stop_reason is not None:
                    for s in steps:
                        surviving[s] = surviving[s] or [ref_combo[s]]
                    return ScreenOutput(ref_combo, ref_rec, surviving, records, stop_reason)
                if alt_rec.n_scenarios == len(subset):
                    ref_combo = trial_ref
                    ref_rec = alt_rec
                    break
            if ref_rec.n_scenarios == len(subset):
                break

    for step in steps:
        if ref_rec.n_scenarios == len(subset):
            surviving[step].append(ref_combo[step])
        for cand_mid in eligible[step]:
            if cand_mid == ref_combo[step]:
                continue
            trial = dict(ref_combo)
            trial[step] = cand_mid
            rec, stop_reason = await _eval_subset_combo(trial, f"{step}-{cand_mid}")
            if stop_reason is not None:
                for s in steps:
                    if not surviving[s]:
                        surviving[s] = [ref_combo[s]]
                return ScreenOutput(ref_combo, ref_rec, surviving, records, stop_reason)
            if (
                rec.n_scenarios == len(subset)
                and rec.status == "passed"
                and cand_mid not in surviving[step]
            ):
                surviving[step].append(cand_mid)
        if not surviving[step]:
            # Keep all eligible fallbacks if everything failed quality bar on subset
            surviving[step] = list(eligible[step])

    return ScreenOutput(ref_combo, ref_rec, surviving, records, None)
