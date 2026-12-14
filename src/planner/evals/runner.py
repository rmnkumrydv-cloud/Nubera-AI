"""Concurrent evaluation runner writing CSV and JSON reports."""

from __future__ import annotations

import asyncio
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from planner.evals.dataset import EvalScenario, load_eval_scenarios
from planner.evals.judge import (
    collect_post_verify_claims,
    collect_pre_verify_claims,
    judge_claims_support,
    judge_keypoint,
)
from planner.evals.metrics import (
    AggregateMetrics,
    ScenarioEvalRow,
    aggregate_rows,
    compute_scenario_accuracy,
    score_post_verify_hallucinations,
    score_pre_verify_hallucinations,
)
from planner.llm.config import SelectedStepConfig
from planner.llm.router import LLMRouter
from planner.pipeline.context import RequestContext
from planner.pipeline.run import run_plan_pipeline
from planner.retrieve import RetrievalIndex


@dataclass
class EvalRunOutput:
    rows: list[ScenarioEvalRow]
    overall: AggregateMetrics
    dev: AggregateMetrics
    holdout: AggregateMetrics
    csv_path: Path | None = None
    json_path: Path | None = None


def _build_page_text_lookup(index: RetrievalIndex) -> dict[tuple[str, int], str]:
    pages: dict[tuple[str, int], list[str]] = {}
    for ch in index.chunks:
        pages.setdefault((ch.filename, ch.page), []).append(ch.text)
    return {k: "\n".join(v) for k, v in pages.items()}


async def evaluate_one_scenario(
    *,
    scenario: EvalScenario,
    index: RetrievalIndex,
    router: LLMRouter,
    steps_cfg: dict[str, SelectedStepConfig],
    judge_model_id: str,
    page_texts: dict[tuple[str, int], str],
    chunk_lookup: dict[str, tuple[str, int, str]],
    per_request_cap_usd: float = 0.50,
    timeout_s: float = 120.0,
    bypass_cache: bool = False,
) -> ScenarioEvalRow:
    """Run pipeline + judge for a single scenario and compute metrics."""
    ctx = RequestContext.create(
        request_id=f"eval-{scenario.id}",
        cap_usd=per_request_cap_usd,
        timeout_s=timeout_s,
    )
    pipe_res = await run_plan_pipeline(
        scenario=scenario.scenario,
        index=index,
        router=router,
        steps_cfg=steps_cfg,
        ctx=ctx,
        bypass_cache=bypass_cache,
    )
    resp = pipe_res.response

    judge_ctx = RequestContext.create(
        request_id=f"judge-{scenario.id}",
        cap_usd=per_request_cap_usd,
        timeout_s=timeout_s,
    )
    judge_micro = 0

    covered_flags: list[bool] = []
    for kp in scenario.key_points:
        cov, c_micro = await judge_keypoint(
            response=resp,
            key_point=kp,
            router=router,
            judge_ctx=judge_ctx,
            judge_model_id=judge_model_id,
        )
        covered_flags.append(cov)
        judge_micro += c_micro

    acc, mns_hit = compute_scenario_accuracy(scenario, resp, covered_flags)

    # Post-verify hallucination rate
    post_claims = collect_post_verify_claims(resp)
    post_pairs = [
        (cid, claim, quote)
        for cid, claim, quote, doc, pg in post_claims
        if quote and doc and pg > 0
    ]
    post_verdicts, pv_micro = await judge_claims_support(
        pairs=post_pairs,
        router=router,
        judge_ctx=judge_ctx,
        judge_model_id=judge_model_id,
    )
    judge_micro += pv_micro
    hal_cnt, tot_claims = score_post_verify_hallucinations(post_claims, page_texts, post_verdicts)
    hal_rate = (hal_cnt / tot_claims) if tot_claims else 0.0

    # Pre-verify hallucination rate (on raw draft before verify step)
    pre_claims = collect_pre_verify_claims(pipe_res.draft, chunk_lookup)
    pre_pairs = [(cid, claim, quote) for cid, claim, quote, ctext in pre_claims if quote and ctext]
    pre_verdicts, pre_micro = await judge_claims_support(
        pairs=pre_pairs,
        router=router,
        judge_ctx=judge_ctx,
        judge_model_id=judge_model_id,
    )
    judge_micro += pre_micro
    pre_hal_cnt, pre_tot = score_pre_verify_hallucinations(pre_claims, pre_verdicts)
    pre_hal_rate = (pre_hal_cnt / pre_tot) if pre_tot else 0.0

    return ScenarioEvalRow(
        scenario_id=scenario.id,
        split=scenario.split,
        tags=",".join(scenario.tags),
        accuracy=round(acc, 4),
        hallucination_rate=round(hal_rate, 4),
        pre_verify_hallucination_rate=round(pre_hal_rate, 4),
        cost_usd=pipe_res.effective_cost_usd,
        judge_cost_usd=round(judge_micro / 1_000_000.0, 6),
        latency_ms=pipe_res.effective_latency_ms,
        must_not_say_hit=mns_hit,
        key_points_covered=sum(1 for c in covered_flags if c),
        key_points_total=len(scenario.key_points),
        claims_total=tot_claims,
        claims_hallucinated=hal_cnt,
    )


async def run_evaluation(
    *,
    scenarios_path: Path,
    index: RetrievalIndex,
    router: LLMRouter,
    steps_cfg: dict[str, SelectedStepConfig],
    judge_model_id: str,
    concurrency: int = 4,
    label: str = "dev",
    reports_dir: Path | None = Path("reports"),
    split: Literal["all", "dev", "holdout"] = "all",
    enforce_mix: bool = True,
    bypass_cache: bool = False,
) -> EvalRunOutput:
    """Run evaluation concurrently across scenarios and optionally write CSV/JSON reports."""
    scenarios = load_eval_scenarios(scenarios_path, split=split, enforce_mix=enforce_mix)
    page_texts = _build_page_text_lookup(index)
    chunk_lookup = {c.chunk_id: (c.filename, c.page, c.text) for c in index.chunks}
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _worker(sc: EvalScenario) -> ScenarioEvalRow:
        async with sem:
            return await evaluate_one_scenario(
                scenario=sc,
                index=index,
                router=router,
                steps_cfg=steps_cfg,
                judge_model_id=judge_model_id,
                page_texts=page_texts,
                chunk_lookup=chunk_lookup,
                bypass_cache=bypass_cache,
            )

    rows = await asyncio.gather(*(_worker(sc) for sc in scenarios))
    overall = aggregate_rows(rows)
    dev_agg = aggregate_rows([r for r in rows if r.split == "dev"])
    holdout_agg = aggregate_rows([r for r in rows if r.split == "holdout"])

    csv_path: Path | None = None
    json_path: Path | None = None
    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        csv_path = reports_dir / f"eval_{label}.csv"
        fieldnames = list(ScenarioEvalRow.__dataclass_fields__.keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(asdict(r))

        json_path = reports_dir / f"eval_{label}.json"
        summary = {
            "label": label,
            "steps": {k: v.model for k, v in steps_cfg.items()},
            "judge_model": judge_model_id,
            "overall": asdict(overall),
            "dev": asdict(dev_agg),
            "holdout": asdict(holdout_agg),
        }
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return EvalRunOutput(
        rows=rows,
        overall=overall,
        dev=dev_agg,
        holdout=holdout_agg,
        csv_path=csv_path,
        json_path=json_path,
    )
