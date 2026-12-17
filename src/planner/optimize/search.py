"""Budget-capped cheapest-first combinatorial search with early stopping."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx

from planner.evals.dataset import EvalScenario, load_eval_scenarios
from planner.evals.metrics import aggregate_rows
from planner.evals.runner import _build_page_text_lookup, evaluate_one_scenario
from planner.llm.budget import BudgetExceeded, BudgetLedger, micro_to_usd, usd_to_micro
from planner.llm.cache import LLMCache
from planner.llm.config import (
    LoadedModelsRuntime,
    SelectedStepConfig,
    load_models_config,
)
from planner.llm.router import LLMRouter, RateLimitedError
from planner.optimize.profile import (
    eligible_models_by_step,
    predict_combo_cost_usd,
    profile_pipeline_tokens,
    select_screening_subset,
)
from planner.optimize.report import (
    OptimizeComboRecord,
    write_optimize_csv,
    write_selected_yaml,
)
from planner.optimize.screen import _combo_record, run_screening
from planner.retrieve import RetrievalIndex, load_retrieval_index
from planner.settings import Settings

logger = logging.getLogger(__name__)


@dataclass
class OptimizeResult:
    selected_combo: dict[str, str]
    meets_bar: bool
    quality: float
    cost_per_answer_usd: float
    reference_cost_per_answer_usd: float
    search_spend_usd: float
    records: list[OptimizeComboRecord]
    selected_path: Path
    report_path: Path


async def run_optimize(
    *,
    eval_path: Path,
    min_quality: float,
    budget_usd: float,
    settings: Settings,
    selected_out: Path | None = None,
    report_out: Path | None = None,
    http_client: httpx.AsyncClient | None = None,
    index_override: RetrievalIndex | None = None,
    runtime_override: LoadedModelsRuntime | None = None,
) -> OptimizeResult:
    """Profile -> screen -> cheapest-first walk with early stop -> write selected.yaml + CSV."""
    runtime = runtime_override or load_models_config(settings.models_config)
    if not runtime.active_models or runtime.judge_model_id is None:
        raise RuntimeError("No active models with API keys configured for optimize.")

    index = index_override or load_retrieval_index(settings.index_dir, settings.status_config)
    # Use dev split for tuning when dev scenarios exist (avoid overfitting holdout, R16)
    all_scenarios = load_eval_scenarios(eval_path, split="all", enforce_mix=False)
    dev_scenarios = [s for s in all_scenarios if s.split == "dev"]
    eval_scenarios: list[EvalScenario] = dev_scenarios if dev_scenarios else all_scenarios

    page_texts = _build_page_text_lookup(index)
    chunk_lookup = {c.chunk_id: (c.filename, c.page, c.text) for c in index.chunks}

    settings.state_dir.mkdir(parents=True, exist_ok=True)
    opt_ledger_path = settings.state_dir / f"optimize_ledger_{int(budget_usd * 1000)}.db"
    if opt_ledger_path.exists():
        opt_ledger_path.unlink()
    ledger = BudgetLedger(opt_ledger_path, total_budget_usd=budget_usd)
    cache = LLMCache(settings.state_dir / "cache.db") if settings.cache_enabled else None

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=40)
    )

    selected_path = selected_out or settings.selected_config
    report_path = report_out or Path("reports/optimize.csv")

    records: list[OptimizeComboRecord] = []
    surviving_by_step: dict[str, list[str]] = {
        s: list(runtime.active_models.keys()) for s in runtime.steps
    }
    chosen_combo: dict[str, str] = {
        s: str(runtime.judge_model_id) for s in runtime.steps
    }
    final_quality = 0.0
    final_cost = 0.0
    meets_bar = False

    def _checkpoint(recs: list[OptimizeComboRecord]) -> None:
        if not recs:
            return
        write_optimize_csv(recs, report_path)
        complete_recs = [
            r for r in recs if r.n_scenarios > 0 and r.status in {"passed", "failed"}
        ]
        best = (
            max(complete_recs, key=lambda r: (r.quality, -r.cost_per_answer_usd))
            if complete_recs
            else recs[0]
        )
        combo_pick = {"analyze": best.analyze, "draft": best.draft, "verify": best.verify}
        write_selected_yaml(
            out_path=selected_path,
            combo=combo_pick,
            surviving_by_step=surviving_by_step,
            all_active=runtime.active_models,
            min_quality=min_quality,
            quality=best.quality,
            cost_per_answer_usd=best.cost_per_answer_usd,
            meets_bar=best.quality >= min_quality and best.status == "passed",
        )

    try:
        router = LLMRouter(
            models=runtime.active_models,
            client=client,
            ledger=ledger,
            cache=cache,
            headroom=settings.limit_headroom,
            max_attempts_per_model=settings.llm_max_attempts_per_model,
            cache_enabled=settings.cache_enabled,
        )

        # 1. Profile & eligibility
        profiles = profile_pipeline_tokens(eval_scenarios, index, runtime.steps)
        eligible = eligible_models_by_step(
            runtime.active_models, runtime.steps, profiles, headroom=settings.limit_headroom
        )
        surviving_by_step = {s: list(eligible[s]) for s in runtime.steps}

        # 2. Per-step screening on 6-scenario subset (checkpoints after every combo)
        subset = select_screening_subset(eval_scenarios, size=6)
        screen_out = await run_screening(
            steps=runtime.steps,
            eligible=eligible,
            models=runtime.active_models,
            profiles=profiles,
            subset=subset,
            index=index,
            router=router,
            ledger=ledger,
            judge_model_id=runtime.judge_model_id,
            page_texts=page_texts,
            chunk_lookup=chunk_lookup,
            min_quality=min_quality,
            on_record=_checkpoint,
        )
        records = list(screen_out.records)
        surviving_by_step = dict(screen_out.surviving_by_step)
        ref_cost = (
            screen_out.reference_record.cost_per_answer_usd
            if screen_out.reference_record is not None
            else predict_combo_cost_usd(
                screen_out.reference_combo, runtime.active_models, profiles
            )
        )

        # 3. Generate surviving combos sorted cheapest-first
        step_lists = [screen_out.surviving_by_step[s] for s in runtime.steps]
        candidate_combos: list[dict[str, str]] = [
            dict(zip(runtime.steps, tup, strict=True))
            for tup in itertools.product(*step_lists)
        ]
        candidate_combos.sort(
            key=lambda c: predict_combo_cost_usd(c, runtime.active_models, profiles)
        )

        passing_record: OptimizeComboRecord | None = None
        passing_combo: dict[str, str] | None = None
        best_record: OptimizeComboRecord | None = screen_out.reference_record
        best_combo: dict[str, str] = dict(screen_out.reference_combo)

        if screen_out.stopped_reason is None:
            judge_cfg = runtime.active_models[runtime.judge_model_id]
            est_judge_usd = judge_cfg.cost_usd(600, 120)
            n_total = len(eval_scenarios)

            for idx, combo in enumerate(candidate_combos, start=1):
                cid = f"full-{idx:03d}"
                steps_cfg = {s: SelectedStepConfig(model=m) for s, m in combo.items()}
                pred_usd = predict_combo_cost_usd(combo, runtime.active_models, profiles)
                est_per_sc_micro = usd_to_micro(pred_usd + est_judge_usd)

                rows = []
                acc_sum = 0.0
                combo_status: str | None = None

                for done_idx, sc in enumerate(eval_scenarios):
                    if ledger.global_spent_micro + est_per_sc_micro > ledger.total_budget_micro:
                        combo_status = "stopped_budget"
                        break
                    try:
                        row = await evaluate_one_scenario(
                            scenario=sc,
                            index=index,
                            router=router,
                            steps_cfg=steps_cfg,
                            judge_model_id=runtime.judge_model_id,
                            page_texts=page_texts,
                            chunk_lookup=chunk_lookup,
                        )
                    except BudgetExceeded:
                        combo_status = "stopped_budget"
                        break
                    except RateLimitedError:
                        combo_status = "stopped_quota"
                        break
                    except Exception as exc:
                        logger.warning("Full combo %s failed on %s: %s", cid, sc.id, exc)
                        combo_status = "failed"
                        break

                    rows.append(row)
                    acc_sum += row.accuracy
                    remaining = n_total - (done_idx + 1)
                    max_possible_quality = (acc_sum + remaining * 1.0) / float(n_total)
                    if max_possible_quality < min_quality:
                        combo_status = "early_stopped"
                        break

                spend_usd = micro_to_usd(ledger.global_spent_micro)
                if combo_status is not None:
                    rec = _combo_record(
                        combo_id=cid,
                        combo=combo,
                        phase="full",
                        rows=rows,
                        search_spend_usd=spend_usd,
                        status=combo_status,
                    )
                    records.append(rec)
                    write_optimize_csv(records, report_path)
                    if combo_status in {"stopped_budget", "stopped_quota"}:
                        break
                    continue

                agg = aggregate_rows(rows)
                passed = agg.quality >= min_quality
                rec = _combo_record(
                    combo_id=cid,
                    combo=combo,
                    phase="full",
                    rows=rows,
                    search_spend_usd=spend_usd,
                    status="passed" if passed else "failed",
                )
                records.append(rec)
                if (
                    best_record is None
                    or best_record.n_scenarios == 0
                    or rec.quality > best_record.quality
                ):
                    best_record = rec
                    best_combo = dict(combo)
                write_optimize_csv(records, report_path)
                if passed:
                    passing_record = rec
                    passing_combo = dict(combo)
                    break

        chosen_combo = passing_combo if passing_combo is not None else best_combo
        chosen_rec = passing_record if passing_record is not None else best_record
        meets_bar = passing_combo is not None
        final_quality = chosen_rec.quality if chosen_rec is not None else 0.0
        final_cost = chosen_rec.cost_per_answer_usd if chosen_rec is not None else ref_cost
        final_spend = micro_to_usd(ledger.global_spent_micro)

        write_optimize_csv(records, report_path)
        write_selected_yaml(
            out_path=selected_path,
            combo=chosen_combo,
            surviving_by_step=surviving_by_step,
            all_active=runtime.active_models,
            min_quality=min_quality,
            quality=final_quality,
            cost_per_answer_usd=final_cost,
            meets_bar=meets_bar,
        )

        return OptimizeResult(
            selected_combo=chosen_combo,
            meets_bar=meets_bar,
            quality=final_quality,
            cost_per_answer_usd=final_cost,
            reference_cost_per_answer_usd=ref_cost,
            search_spend_usd=final_spend,
            records=records,
            selected_path=selected_path,
            report_path=report_path,
        )
    finally:
        if records and not report_path.exists():
            write_optimize_csv(records, report_path)
        if records and not selected_path.exists():
            write_selected_yaml(
                out_path=selected_path,
                combo=chosen_combo,
                surviving_by_step=surviving_by_step,
                all_active=runtime.active_models,
                min_quality=min_quality,
                quality=final_quality,
                cost_per_answer_usd=final_cost,
                meets_bar=meets_bar,
            )
        if owns_client:
            await client.aclose()
        if cache is not None:
            cache.close()
        ledger.close()
