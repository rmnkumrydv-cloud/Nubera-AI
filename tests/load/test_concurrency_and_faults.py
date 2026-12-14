"""Load & fault-injection tests for Gate G10 (25/50 parallel, rate limits, exact spend)."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import httpx
import pytest

from planner.api.deps import AppContainer
from planner.api.main import create_app
from planner.llm.budget import BudgetLedger, RequestBudgetState, usd_to_micro
from planner.llm.config import ModelConfig, PricePerMillionTokens, RateLimits
from planner.llm.router import LLMRouter
from planner.loadtest import run_loadtest
from planner.prep.build_index import run_prep
from planner.retrieve import RetrievalIndex, load_retrieval_index
from planner.settings import Settings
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


def _ledger_totals(db_path: Path) -> tuple[int, int, int]:
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT COALESCE(SUM(cost_micro_usd), 0), COALESCE(SUM(input_tokens), 0), "
        "COALESCE(SUM(output_tokens), 0) FROM spend_journal"
    ).fetchone()
    conn.close()
    return int(row[0]), int(row[1]), int(row[2])


@pytest.mark.asyncio
@pytest.mark.parametrize("n_parallel", [25, 50])
async def test_scenario_a_parallel_load_respects_limits_and_exact_spend(
    n_parallel: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retrieval_index: RetrievalIndex,
) -> None:
    """Scenario A: 25 and 50 parallel requests against 4 rate-limited models (RPM=30, TPM=8000)."""
    monkeypatch.setenv("FAKE_LOAD_KEY", "k")
    models_cfg = tmp_path / "models.yaml"
    models_cfg.write_text(
        """
models:
  - id: m1
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_LOAD_KEY
    model: load-m1
    price_per_million_tokens: {input: 0.15, output: 0.30}
    limits: {requests_per_minute: 30, tokens_per_minute: 8000}
  - id: m2
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_LOAD_KEY
    model: load-m2
    price_per_million_tokens: {input: 0.20, output: 0.40}
    limits: {requests_per_minute: 30, tokens_per_minute: 8000}
  - id: m3
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_LOAD_KEY
    model: load-m3
    price_per_million_tokens: {input: 0.30, output: 0.60}
    limits: {requests_per_minute: 30, tokens_per_minute: 8000}
  - id: m4
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_LOAD_KEY
    model: load-m4
    price_per_million_tokens: {input: 0.50, output: 1.00}
    limits: {requests_per_minute: 30, tokens_per_minute: 8000}
""",
        encoding="utf-8",
    )
    selected_cfg = tmp_path / "selected.yaml"
    selected_cfg.write_text(
        """
steps:
  analyze: {model: m1, fallbacks: [m2, m3, m4]}
  draft:   {model: m2, fallbacks: [m3, m4, m1]}
  verify:  {model: m3, fallbacks: [m4, m1, m2]}
""",
        encoding="utf-8",
    )

    fake_state = FakeLLMState()
    for mname in ("load-m1", "load-m2", "load-m3", "load-m4"):
        fake_state.set_rule(mname, mode="ok", rpm=30, tpm=8000)

    fake_app = create_fake_llm_app(fake_state)
    fake_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_app))
    state_dir = tmp_path / "state"

    settings = Settings(
        models_config=models_cfg,
        selected_config=selected_cfg,
        state_dir=state_dir,
        total_budget_usd=10.0,
        max_cost_per_request_usd=0.05,
        request_timeout_s=3.0,  # short deadline so excess parallel requests fail cleanly as 429
        cache_enabled=False,
        max_concurrent_pipelines=60,
    )
    api_app = create_app(settings=settings, http_client=fake_client, index_override=retrieval_index)

    async with api_app.router.lifespan_context(api_app):
        container: AppContainer = api_app.state.container
        summary = await run_loadtest(
            n=n_parallel,
            target="http://testserver",
            scenarios_path=SCENARIOS_PATH,
            max_cost_usd=0.05,
            timeout_s=15.0,
            transport=httpx.ASGITransport(app=api_app),
        )

        # Every response is 200 or typed error (never 500 or 599 hang)
        assert summary.ok_200 >= 1
        assert 500 not in summary.status_counts
        assert 599 not in summary.status_counts
        for scode in summary.status_counts:
            assert scode in {200, 429, 504, 503}

        # Fake server's sliding 60s counters NEVER exceeded configured RPM=30 or TPM=8000
        for mname, obs_rpm in fake_state.max_rpm_observed.items():
            assert obs_rpm <= 30, f"{mname} exceeded RPM: {obs_rpm}"
        for mname, obs_tpm in fake_state.max_tpm_observed.items():
            assert obs_tpm <= 8000, f"{mname} exceeded TPM: {obs_tpm}"

        # No leaked reservations
        assert container.ledger.global_reserved_micro == 0

        # Journal micro-USD and tokens are exact
        j_micro, j_in, j_out = _ledger_totals(state_dir / "ledger.db")
        assert j_micro == container.ledger.global_spent_micro
        # Sum of 200 responses <= total spent (diff = completed steps of requests that later 429'd)
        ok_micro = usd_to_micro(summary.total_reported_cost_usd)
        assert ok_micro <= j_micro
        assert summary.total_input_tokens <= j_in
        assert summary.total_output_tokens <= j_out
        if summary.ok_200 == n_parallel:
            assert abs(ok_micro - j_micro) <= n_parallel  # <= 1 micro-USD rounding per request
    await fake_client.aclose()


@pytest.mark.asyncio
async def test_scenario_b_parallel_faults_recover_via_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retrieval_index: RetrievalIndex,
) -> None:
    """Scenario B: 25 parallel requests with prob_429, persistent 500, slow timeout, and ok."""
    monkeypatch.setenv("FAKE_FAULT_KEY", "k")
    models_cfg = tmp_path / "models_fault.yaml"
    models_cfg.write_text(
        """
models:
  - id: f-429
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_FAULT_KEY
    model: "prob_429:0.3"
    price_per_million_tokens: {input: 0.1, output: 0.2}
    limits: {requests_per_minute: 500, tokens_per_minute: 500000}
  - id: f-500
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_FAULT_KEY
    model: "500"
    price_per_million_tokens: {input: 0.1, output: 0.2}
    limits: {requests_per_minute: 500, tokens_per_minute: 500000}
  - id: f-slow
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_FAULT_KEY
    model: "slow:1.0"
    price_per_million_tokens: {input: 0.1, output: 0.2}
    limits: {requests_per_minute: 500, tokens_per_minute: 500000}
    timeout_s: 0.05
  - id: f-ok
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_FAULT_KEY
    model: "ok-backup"
    price_per_million_tokens: {input: 0.2, output: 0.4}
    limits: {requests_per_minute: 500, tokens_per_minute: 500000}
""",
        encoding="utf-8",
    )
    selected_cfg = tmp_path / "selected_fault.yaml"
    selected_cfg.write_text(
        """
steps:
  analyze: {model: f-429, fallbacks: [f-ok]}
  draft:   {model: f-500, fallbacks: [f-slow, f-ok]}
  verify:  {model: f-slow, fallbacks: [f-ok]}
""",
        encoding="utf-8",
    )

    fake_state = FakeLLMState()
    fake_app = create_fake_llm_app(fake_state)
    fake_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_app))
    state_dir = tmp_path / "state_fault"

    settings = Settings(
        models_config=models_cfg,
        selected_config=selected_cfg,
        state_dir=state_dir,
        total_budget_usd=10.0,
        max_cost_per_request_usd=0.05,
        request_timeout_s=20.0,
        llm_max_attempts_per_model=1,
        cache_enabled=False,
    )
    api_app = create_app(settings=settings, http_client=fake_client, index_override=retrieval_index)

    async with api_app.router.lifespan_context(api_app):
        container: AppContainer = api_app.state.container
        summary = await run_loadtest(
            n=25,
            target="http://testserver",
            scenarios_path=SCENARIOS_PATH,
            max_cost_usd=0.05,
            timeout_s=25.0,
            transport=httpx.ASGITransport(app=api_app),
        )
        assert summary.ok_200 == 25
        assert container.ledger.global_reserved_micro == 0
        j_micro, _, _ = _ledger_totals(state_dir / "ledger.db")
        assert j_micro == container.ledger.global_spent_micro
        assert abs(usd_to_micro(summary.total_reported_cost_usd) - j_micro) <= 25
        # Circuit breaker should have opened on f-500 so it stopped receiving full 25 calls
        assert fake_state.call_counts.get("500", 0) < 25
    await fake_client.aclose()


@pytest.mark.asyncio
async def test_cancelled_request_releases_budget_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for Incident #2: client cancellation mid-call must release reservation."""
    monkeypatch.setenv("FAKE_CANCEL_KEY", "k")
    state = FakeLLMState()
    state.set_rule("slow-cancel", mode="slow:2.0")
    fake_app = create_fake_llm_app(state)
    ledger = BudgetLedger(tmp_path / "ledger.db", total_budget_usd=1.0)
    models = {
        "slow": ModelConfig(
            id="slow",
            api="openai",
            base_url="http://fake-llm/v1",
            api_key_env="FAKE_CANCEL_KEY",
            model="slow-cancel",
            price_per_million_tokens=PricePerMillionTokens(input=1.0, output=1.0),
            limits=RateLimits(requests_per_minute=100, tokens_per_minute=100_000),
            timeout_s=10.0,
        )
    }

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_app)) as client:
        router = LLMRouter(models=models, client=client, ledger=ledger)
        req_state = RequestBudgetState(request_id="cancel-1", cap_micro=usd_to_micro(0.5))
        task = asyncio.create_task(
            router.call(
                "analyze",
                [{"role": "user", "content": "test cancellation"}],
                req_state,
                ["slow"],
                deadline=1e12,
            )
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert ledger.global_reserved_micro == 0
    assert req_state.reserved_micro == 0
    assert ledger.global_spent_micro == 0
    ledger.close()
