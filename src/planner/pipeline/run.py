"""Orchestrate analyze -> retrieve -> draft -> verify into a PlanResponse."""

from __future__ import annotations

import time
from dataclasses import dataclass

from planner.llm.config import SelectedStepConfig
from planner.llm.router import LLMRouter
from planner.observe.tracing import trace_block
from planner.pipeline.analyze import PROMPT_VERSION as ANALYZE_PROMPT_VERSION
from planner.pipeline.analyze import run_analyze
from planner.pipeline.context import RequestContext
from planner.pipeline.draft import run_draft
from planner.pipeline.verify import DropRecord, VerifyResult, run_verify
from planner.retrieve import RetrievalIndex, RetrievalPack, retrieve_for_queries
from planner.schemas import Draft, PlanResponse, StepModel, Usage


@dataclass
class PipelineResult:
    """Full execution result including response plus internal artifacts for eval/tracing."""

    response: PlanResponse
    pack: RetrievalPack
    draft: Draft
    verify: VerifyResult
    drops: list[DropRecord]
    effective_cost_usd: float
    effective_latency_ms: int


async def run_plan_pipeline(
    scenario: str,
    index: RetrievalIndex,
    router: LLMRouter,
    steps_cfg: dict[str, SelectedStepConfig],
    ctx: RequestContext,
    bypass_cache: bool = False,
) -> PipelineResult:
    """Run the 4-stage compliance planning pipeline."""
    t_start = time.perf_counter()

    def _candidates(step: str) -> list[str]:
        sc = steps_cfg.get(step)
        if sc is None:
            return list(router.models.keys())
        return [sc.model, *sc.fallbacks]

    with trace_block(
        name="plan_request",
        run_type="chain",
        inputs={"scenario": scenario},
        metadata={
            "request_id": ctx.request_id,
            "prompt_version": ANALYZE_PROMPT_VERSION,
            "selected_steps": {k: v.model for k, v in steps_cfg.items()},
        },
    ):
        # 1. Analyze
        t0 = time.perf_counter()
        with trace_block(name="analyze", run_type="chain", inputs={"scenario": scenario}):
            analysis, analyze_res = await run_analyze(
                scenario=scenario,
                router=router,
                ctx=ctx,
                candidates=_candidates("analyze"),
                bypass_cache=bypass_cache,
            )
        ctx.step_latencies_ms["analyze"] = int((time.perf_counter() - t0) * 1000)

        # 2. Retrieve (deterministic hybrid + status-aware rerank)
        t1 = time.perf_counter()
        with trace_block(
            name="retrieve",
            run_type="retriever",
            inputs={"queries": analysis.queries, "families": analysis.families},
        ):
            pack = retrieve_for_queries(
                index=index,
                queries=analysis.queries,
                families=analysis.families,
            )
        ctx.retrieval_ms = int((time.perf_counter() - t1) * 1000)
        ctx.step_latencies_ms["retrieve"] = ctx.retrieval_ms

        # 3. Draft
        t2 = time.perf_counter()
        with trace_block(
            name="draft",
            run_type="chain",
            inputs={"chunk_ids": [c.chunk_id for c in pack.chunks]},
        ):
            draft, draft_res = await run_draft(
                scenario=scenario,
                analysis=analysis,
                pack=pack,
                router=router,
                ctx=ctx,
                candidates=_candidates("draft"),
                bypass_cache=bypass_cache,
            )
        ctx.step_latencies_ms["draft"] = int((time.perf_counter() - t2) * 1000)

        # 4. Verify
        t3 = time.perf_counter()
        with trace_block(name="verify", run_type="chain"):
            verify_res = await run_verify(
                draft=draft,
                index=index,
                retrieved_chunks=pack.chunks,
                router=router,
                ctx=ctx,
                candidates=_candidates("verify"),
                bypass_cache=bypass_cache,
            )
        ctx.step_latencies_ms["verify"] = int((time.perf_counter() - t3) * 1000)

    # Deduplicate step->model list preserving execution order
    step_models: list[StepModel] = []
    seen_steps: set[str] = set()
    for step_name, mid in ctx.budget.models_used:
        base_step = step_name.split(":", 1)[0]
        if base_step not in seen_steps:
            seen_steps.add(base_step)
            step_models.append(StepModel(step=base_step, model=mid))

    wall_ms = int((time.perf_counter() - t_start) * 1000)

    # Effective cost/latency (counting original cache-hit values for eval/optimize comparisons)
    eff_micro = 0
    eff_lat = ctx.retrieval_ms
    in_tok = ctx.budget.input_tokens
    out_tok = ctx.budget.output_tokens

    for r in (analyze_res, draft_res, verify_res.llm_result):
        if r is not None:
            eff_micro += r.original_cost_micro_usd
            eff_lat += r.latency_ms
            if r.cache_hit:
                in_tok += r.input_tokens
                out_tok += r.output_tokens

    response = PlanResponse(
        plan=verify_res.plan,
        not_allowed=verify_res.not_allowed,
        open_questions=verify_res.open_questions,
        usage=Usage(
            cost_usd=ctx.total_cost_usd,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=wall_ms,
            models=step_models,
        ),
    )
    return PipelineResult(
        response=response,
        pack=pack,
        draft=draft,
        verify=verify_res,
        drops=verify_res.drops,
        effective_cost_usd=round(eff_micro / 1_000_000.0, 6),
        effective_latency_ms=eff_lat,
    )
