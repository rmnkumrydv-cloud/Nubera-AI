"""Integration tests for Gate G9 budget-capped model optimizer."""

from __future__ import annotations

import csv
from pathlib import Path

import httpx
import pytest
import yaml

from planner.optimize.search import run_optimize
from planner.prep.build_index import run_prep
from planner.retrieve import RetrievalIndex, load_retrieval_index
from planner.settings import Settings
from tests.fakes.fake_llm import FakeLLMState, create_fake_llm_app

INDEX_DIR = Path("data/index")
RAW_DIR = Path("data/raw")
STATUS_PATH = Path("data/status.yaml")
EVAL_PATH = Path("eval/scenarios.jsonl")

REQUIRED_CSV_COLUMNS = [
    "combo_id",
    "analyze",
    "draft",
    "verify",
    "phase",
    "n_scenarios",
    "quality",
    "accuracy",
    "hallucination_rate",
    "cost_per_answer_usd",
    "p50_ms",
    "p95_ms",
    "search_spend_usd",
    "status",
]


@pytest.fixture(scope="module")
def retrieval_index() -> RetrievalIndex:
    if not (INDEX_DIR / "chunks.jsonl").exists():
        run_prep(raw_dir=RAW_DIR, index_dir=INDEX_DIR, status_path=STATUS_PATH)
    return load_retrieval_index(index_dir=INDEX_DIR, status_path=STATUS_PATH)


@pytest.mark.asyncio
async def test_optimize_selects_cheapest_passing_respects_budget_and_adapts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retrieval_index: RetrievalIndex,
) -> None:
    monkeypatch.setenv("FAKE_OPT_KEY", "k")

    # 4 models: 1 tiny-TPM (ineligible for draft), 1 cheap eligible, 1 mid, 1 expensive ref
    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        """
models:
  - id: tiny-8b
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_OPT_KEY
    model: opt-tiny
    price_per_million_tokens: {input: 0.05, output: 0.08}
    limits: {requests_per_minute: 5000, tokens_per_minute: 3000}
    max_output_tokens: {analyze: 400, draft: 1500, verify: 500}
  - id: cheap-20b
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_OPT_KEY
    model: opt-cheap
    price_per_million_tokens: {input: 0.15, output: 0.30}
    limits: {requests_per_minute: 5000, tokens_per_minute: 500000}
  - id: mid-70b
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_OPT_KEY
    model: opt-mid
    price_per_million_tokens: {input: 0.40, output: 0.80}
    limits: {requests_per_minute: 5000, tokens_per_minute: 500000}
  - id: big-120b
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_OPT_KEY
    model: opt-big
    price_per_million_tokens: {input: 1.00, output: 2.00}
    limits: {requests_per_minute: 5000, tokens_per_minute: 500000}
""",
        encoding="utf-8",
    )

    fake_app = create_fake_llm_app(FakeLLMState())
    async_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_app))
    selected_out = tmp_path / "selected.yaml"
    report_out = tmp_path / "optimize.csv"

    settings = Settings(
        models_config=models_yaml,
        selected_config=selected_out,
        state_dir=tmp_path / "state",
        cache_enabled=True,
    )

    res = await run_optimize(
        eval_path=EVAL_PATH,
        min_quality=0.2,
        budget_usd=1.0,
        settings=settings,
        selected_out=selected_out,
        report_out=report_out,
        http_client=async_client,
        index_override=retrieval_index,
    )
    assert res.meets_bar is True
    assert res.search_spend_usd <= 1.0
    # tiny-8b is eligible for analyze & verify (<3000 TPM), ineligible for draft (>3000 TPM)
    assert res.selected_combo["analyze"] == "tiny-8b"
    assert res.selected_combo["verify"] == "tiny-8b"
    assert res.selected_combo["draft"] == "cheap-20b"
    assert res.cost_per_answer_usd < res.reference_cost_per_answer_usd

    assert selected_out.exists()
    sel_data = yaml.safe_load(selected_out.read_text(encoding="utf-8"))
    assert sel_data["meets_bar"] is True
    assert sel_data["steps"]["draft"]["model"] == "cheap-20b"

    assert report_out.exists()
    with report_out.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == REQUIRED_CSV_COLUMNS
        rows = list(reader)
        assert len(rows) >= 2

    # Swap models.yaml (remove cheap-20b, add alt-30b) -> adapts with zero code change
    models_yaml.write_text(
        """
models:
  - id: alt-30b
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_OPT_KEY
    model: opt-alt
    price_per_million_tokens: {input: 0.25, output: 0.50}
    limits: {requests_per_minute: 5000, tokens_per_minute: 500000}
  - id: big-120b
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_OPT_KEY
    model: opt-big
    price_per_million_tokens: {input: 1.00, output: 2.00}
    limits: {requests_per_minute: 5000, tokens_per_minute: 500000}
""",
        encoding="utf-8",
    )
    res2 = await run_optimize(
        eval_path=EVAL_PATH,
        min_quality=0.2,
        budget_usd=1.0,
        settings=settings,
        selected_out=selected_out,
        report_out=report_out,
        http_client=async_client,
        index_override=retrieval_index,
    )
    assert res2.meets_bar is True
    assert all(v == "alt-30b" for v in res2.selected_combo.values())

    # Impossible quality bar -> early stop / meets_bar=False
    res_fail = await run_optimize(
        eval_path=EVAL_PATH,
        min_quality=1.05,
        budget_usd=1.0,
        settings=settings,
        selected_out=selected_out,
        report_out=report_out,
        http_client=async_client,
        index_override=retrieval_index,
    )
    assert res_fail.meets_bar is False
    assert any(r.status == "early_stopped" for r in res_fail.records)

    # Tight budget -> stops cleanly with search_spend <= budget_usd
    settings_tight = Settings(
        models_config=models_yaml,
        selected_config=selected_out,
        state_dir=tmp_path / "state_tight",
        cache_enabled=False,
    )
    res_budget = await run_optimize(
        eval_path=EVAL_PATH,
        min_quality=0.8,
        budget_usd=0.002,
        settings=settings_tight,
        selected_out=selected_out,
        report_out=tmp_path / "opt_tight.csv",
        http_client=async_client,
        index_override=retrieval_index,
    )
    assert res_budget.search_spend_usd <= 0.002
    assert any(r.status == "stopped_budget" for r in res_budget.records)
    await async_client.aclose()


@pytest.mark.asyncio
async def test_optimize_continues_and_saves_files_when_one_model_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retrieval_index: RetrievalIndex,
) -> None:
    """Verify #4: failed model does not crash optimize and both output files are always saved."""
    monkeypatch.setenv("FAKE_BROKEN_KEY", "k")
    models_yaml = tmp_path / "models_with_broken.yaml"
    models_yaml.write_text(
        """
models:
  - id: good-cheap
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_BROKEN_KEY
    model: opt-good
    price_per_million_tokens: {input: 0.15, output: 0.30}
    limits: {requests_per_minute: 5000, tokens_per_minute: 500000}
  - id: broken-mid
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_BROKEN_KEY
    model: "500"
    price_per_million_tokens: {input: 1.00, output: 2.00}
    limits: {requests_per_minute: 5000, tokens_per_minute: 500000}
  - id: good-judge
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_BROKEN_KEY
    model: opt-judge
    price_per_million_tokens: {input: 2.00, output: 5.00}
    limits: {requests_per_minute: 5000, tokens_per_minute: 500000}
""",
        encoding="utf-8",
    )
    fake_state = FakeLLMState()
    fake_state.set_rule("500", mode="500")
    fake_app = create_fake_llm_app(fake_state)
    async_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_app))
    sel_out = tmp_path / "selected_broken.yaml"
    csv_out = tmp_path / "optimize_broken.csv"
    settings = Settings(
        models_config=models_yaml,
        selected_config=sel_out,
        state_dir=tmp_path / "state_broken",
        cache_enabled=False,
        llm_max_attempts_per_model=1,
    )
    res = await run_optimize(
        eval_path=EVAL_PATH,
        min_quality=0.2,
        budget_usd=2.0,
        settings=settings,
        selected_out=sel_out,
        report_out=csv_out,
        http_client=async_client,
        index_override=retrieval_index,
    )
    assert csv_out.exists()
    assert sel_out.exists()
    assert any(r.status == "failed" for r in res.records)
    assert all(v == "good-cheap" for v in res.selected_combo.values())
    await async_client.aclose()
