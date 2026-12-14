"""Integration tests for Gate G8 evaluation dataset, metrics, judge, and caching."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from planner.evals.dataset import load_eval_scenarios
from planner.evals.judge import judge_claims_support, judge_keypoint
from planner.evals.metrics import check_must_not_say
from planner.evals.runner import run_evaluation
from planner.llm.budget import BudgetLedger
from planner.llm.cache import LLMCache
from planner.llm.config import ModelConfig, PricePerMillionTokens, RateLimits, SelectedStepConfig
from planner.llm.router import LLMRouter
from planner.pipeline.context import RequestContext
from planner.prep.build_index import run_prep
from planner.retrieve import RetrievalIndex, load_retrieval_index
from planner.schemas import Citation, OpenQuestion, PlanItem, PlanResponse, Usage
from tests.fakes.fake_llm import FakeLLMState, create_fake_llm_app

INDEX_DIR = Path("data/index")
RAW_DIR = Path("data/raw")
STATUS_PATH = Path("data/status.yaml")
SCENARIOS_PATH = Path("eval/scenarios.jsonl")


@pytest.fixture(scope="module")
def retrieval_index() -> RetrievalIndex:
    if not (INDEX_DIR / "chunks.jsonl").exists():
        run_prep(raw_dir=RAW_DIR, index_dir=INDEX_DIR, status_path=STATUS_PATH)
    return load_retrieval_index(index_dir=INDEX_DIR, status_path=STATUS_PATH)


def test_eval_dataset_validates_mix_splits_and_citations(retrieval_index: RetrievalIndex) -> None:
    scenarios = load_eval_scenarios(SCENARIOS_PATH, split="all", enforce_mix=True)
    assert len(scenarios) == 24
    dev = [s for s in scenarios if s.split == "dev"]
    holdout = [s for s in scenarios if s.split == "holdout"]
    assert len(dev) == 16
    assert len(holdout) == 8

    # Every expected citation in scenarios.jsonl points to a valid doc+page in the prepared corpus
    valid_doc_pages = {(c.filename, c.page) for c in retrieval_index.chunks}
    for sc in scenarios:
        for kp in sc.key_points:
            for cit in kp.citations:
                assert (cit.document, cit.page) in valid_doc_pages, (
                    f"{sc.id}/{kp.id}: {cit.document} p.{cit.page} not found in corpus"
                )


def test_must_not_say_check() -> None:
    resp = PlanResponse(
        plan=[
            PlanItem(
                step="Check older circular",
                why="Cited 10_NSE_2025-04-29_Trading-Software-Circular.pdf",
                citations=[
                    Citation(
                        document="10_NSE_2025-04-29_Trading-Software-Circular.pdf",
                        page=1,
                        quote="market order",
                    )
                ],
            )
        ],
        not_allowed=[],
        open_questions=[OpenQuestion(question="q", why_unclear="u")],
        usage=Usage(cost_usd=0.0, input_tokens=1, output_tokens=1, latency_ms=1, models=[]),
    )
    assert check_must_not_say(resp, ["10_NSE_2025-04-29_Trading-Software-Circular.pdf"]) is True
    assert check_must_not_say(resp, ["13_SEBI_RA-Regulations_as-of-2025-11-25.pdf"]) is False


@pytest.mark.asyncio
async def test_eval_runner_metrics_reports_and_cache_reproducibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retrieval_index: RetrievalIndex,
) -> None:
    monkeypatch.setenv("FAKE_EVAL_KEY", "k")
    models = {
        "fast": ModelConfig(
            id="fast",
            api="openai",
            base_url="http://fake-llm/v1",
            api_key_env="FAKE_EVAL_KEY",
            model="eval-ok",
            price_per_million_tokens=PricePerMillionTokens(input=0.2, output=0.5),
            limits=RateLimits(requests_per_minute=5000, tokens_per_minute=5_000_000),
        ),
        "judge": ModelConfig(
            id="judge",
            api="openai",
            base_url="http://fake-llm/v1",
            api_key_env="FAKE_EVAL_KEY",
            model="eval-judge",
            price_per_million_tokens=PricePerMillionTokens(input=0.5, output=1.0),
            limits=RateLimits(requests_per_minute=5000, tokens_per_minute=5_000_000),
        ),
    }
    steps_cfg = {
        "analyze": SelectedStepConfig(model="fast"),
        "draft": SelectedStepConfig(model="fast"),
        "verify": SelectedStepConfig(model="fast"),
    }
    fake_state = FakeLLMState()
    fake_app = create_fake_llm_app(fake_state)
    transport = httpx.ASGITransport(app=fake_app)
    ledger = BudgetLedger(tmp_path / "ledger.db", total_budget_usd=50.0)
    cache = LLMCache(tmp_path / "cache.db")
    reports_dir = tmp_path / "reports"

    try:
        async with httpx.AsyncClient(transport=transport) as client:
            router = LLMRouter(models=models, client=client, ledger=ledger, cache=cache)
            out1 = await run_evaluation(
                scenarios_path=SCENARIOS_PATH,
                index=retrieval_index,
                router=router,
                steps_cfg=steps_cfg,
                judge_model_id="judge",
                concurrency=4,
                label="test_run",
                reports_dir=reports_dir,
            )
            calls_after_first = sum(fake_state.call_counts.values())
            assert calls_after_first > 0
            assert out1.csv_path is not None and out1.csv_path.exists()
            assert out1.json_path is not None and out1.json_path.exists()
            summary = json.loads(out1.json_path.read_text(encoding="utf-8"))
            assert summary["overall"]["n_scenarios"] == 24
            assert summary["dev"]["n_scenarios"] == 16
            assert summary["holdout"]["n_scenarios"] == 8
            assert out1.overall.hallucination_rate == 0.0
            assert out1.overall.cost_per_answer_usd > 0.0

            # Second run must reproduce exact metrics from cache with ZERO provider calls
            out2 = await run_evaluation(
                scenarios_path=SCENARIOS_PATH,
                index=retrieval_index,
                router=router,
                steps_cfg=steps_cfg,
                judge_model_id="judge",
                concurrency=4,
                label="test_run_cached",
                reports_dir=reports_dir,
            )
            assert sum(fake_state.call_counts.values()) == calls_after_first
            assert out2.overall.accuracy == out1.overall.accuracy
            assert out2.overall.hallucination_rate == out1.overall.hallucination_rate
            assert (
                out2.overall.pre_verify_hallucination_rate
                == out1.overall.pre_verify_hallucination_rate
            )
            assert out2.overall.quality == out1.overall.quality
            assert out2.overall.cost_per_answer_usd == out1.overall.cost_per_answer_usd
            assert out2.overall.total_judge_cost_usd == out1.overall.total_judge_cost_usd
            assert out2.overall.p50_latency_ms > 0

            # Judge smoke check on deterministic citation absence & presence
            jctx = RequestContext.create("j-smoke", cap_usd=1.0, timeout_s=10.0)
            scenarios = load_eval_scenarios(SCENARIOS_PATH, split="all")
            s01 = scenarios[0]
            empty_resp = PlanResponse(
                plan=[],
                not_allowed=[],
                open_questions=[],
                usage=Usage(cost_usd=0.0, input_tokens=0, output_tokens=0, latency_ms=0, models=[]),
            )
            cov_empty, _ = await judge_keypoint(
                response=empty_resp,
                key_point=s01.key_points[0],
                router=router,
                judge_ctx=jctx,
                judge_model_id="judge",
            )
            assert cov_empty is False
            verdicts, _ = await judge_claims_support(
                pairs=[("c0", "Static IP required", "static IP")],
                router=router,
                judge_ctx=jctx,
                judge_model_id="judge",
            )
            assert verdicts["c0"] == "SUPPORTS"
    finally:
        cache.close()
        ledger.close()
