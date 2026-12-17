"""Unit tests for Gate G4 limiter, micro-USD budget ledger, breaker, cache, and router."""

from __future__ import annotations

import asyncio
import random
import sqlite3
from pathlib import Path

import httpx
import pytest

from planner.llm.breaker import CircuitBreaker
from planner.llm.budget import (
    BudgetExceeded,
    BudgetLedger,
    RequestBudgetState,
    micro_to_usd,
    usd_to_micro,
)
from planner.llm.cache import LLMCache
from planner.llm.config import ModelConfig, PricePerMillionTokens, RateLimits
from planner.llm.ratelimit import ModelLimiter
from planner.llm.router import (
    LLMRouter,
    RateLimitedError,
    UpstreamProviderError,
    UpstreamTimeoutError,
)
from planner.schemas import Analysis
from tests.fakes.fake_llm import FakeLLMState, create_fake_llm_app


@pytest.mark.asyncio
async def test_limiter_200_concurrent_never_exceeds_60s_window() -> None:
    """200 concurrent acquire() calls against RPM=30, TPM=8000 over simulated time."""
    sim_now = 1000.0
    events_in_window: list[tuple[float, int]] = []

    def fake_clock() -> float:
        return sim_now

    async def fake_sleep(dt: float) -> None:
        nonlocal sim_now
        await asyncio.sleep(0)
        sim_now += max(0.001, dt)

    limiter = ModelLimiter(
        model_id="test-model",
        rpm=30,
        tpm=8000,
        headroom=1.0,
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )

    async def worker(tok: int) -> None:
        ticket = await limiter.acquire(tok, deadline=sim_now + 5000.0)
        events_in_window.append((ticket.timestamp, tok))

    await asyncio.gather(*(worker(200) for _ in range(200)))
    assert len(events_in_window) == 200

    # Verify EVERY 60s sliding window [t, t+60) respects RPM <= 30 and TPM <= 8000
    events_in_window.sort(key=lambda x: x[0])
    for i, (t_start, _) in enumerate(events_in_window):
        window = [e for e in events_in_window[i:] if e[0] < t_start + 60.0]
        assert len(window) <= 30, f"Window at {t_start} exceeded RPM: {len(window)}"
        assert sum(tok for _, tok in window) <= 8000


@pytest.mark.asyncio
async def test_limiter_release_frees_tpm_immediately() -> None:
    """Releasing a rejected ticket returns its tokens without waiting for window expiry."""
    sim_now = 100.0
    slept = False

    async def fake_sleep(dt: float) -> None:
        nonlocal slept, sim_now
        slept = True
        sim_now += dt

    limiter = ModelLimiter(
        model_id="tight-tpm",
        rpm=30,
        tpm=1000,
        headroom=1.0,
        clock=lambda: sim_now,
        sleep_fn=fake_sleep,
    )
    ticket1 = await limiter.acquire(600, deadline=sim_now + 5.0)
    await limiter.release(ticket1)
    # Without release(), 600 + 600 > 1000 would block until window expiry.
    ticket2 = await limiter.acquire(600, deadline=sim_now + 5.0)
    assert slept is False
    assert ticket2.est_tokens == 600


@pytest.mark.asyncio
async def test_budget_ledger_concurrent_micro_usd_exact_and_no_overspend(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.db"
    ledger = BudgetLedger(db_path=db_path, total_budget_usd=0.01)  # 10,000 micro-USD
    rng = random.Random(42)
    exceeded_count = 0
    committed_count = 0

    async def worker(idx: int) -> None:
        nonlocal exceeded_count, committed_count
        req = RequestBudgetState(request_id=f"r-{idx}", cap_micro=usd_to_micro(0.005))
        reserve_amt = rng.randint(400, 1200)
        try:
            res = await ledger.reserve(req, reserve_amt)
        except BudgetExceeded:
            exceeded_count += 1
            return
        await asyncio.sleep(0)
        actual_amt = rng.randint(100, reserve_amt)
        await ledger.commit(
            req=req,
            res=res,
            model_id="m1",
            step="draft",
            input_tokens=100,
            output_tokens=50,
            actual_micro=actual_amt,
        )
        committed_count += 1

    await asyncio.gather(*(worker(i) for i in range(50)))

    assert committed_count > 0
    assert exceeded_count > 0
    assert ledger.global_spent_micro <= 10_000
    assert ledger.global_reserved_micro == 0

    conn = sqlite3.connect(str(db_path))
    row = conn.execute("SELECT COALESCE(SUM(cost_micro_usd), 0) FROM spend_journal").fetchone()
    conn.close()
    assert int(row[0]) == ledger.global_spent_micro
    assert micro_to_usd(ledger.global_spent_micro) <= 0.01
    ledger.close()


def test_circuit_breaker_opens_and_recovers() -> None:
    now = 100.0
    cb = CircuitBreaker(failure_threshold=5, recovery_s=30.0, clock=lambda: now)
    for _ in range(4):
        assert cb.allow_request()
        cb.failure()
    assert not cb.is_open
    cb.failure()  # 5th failure opens circuit
    assert cb.is_open
    assert not cb.allow_request()

    now += 31.0  # past recovery_s -> half-open allows 1 probe
    assert cb.allow_request()
    assert not cb.allow_request()  # second concurrent probe blocked
    cb.success()
    assert not cb.is_open
    assert cb.allow_request()


def _make_model(
    mid: str,
    model_name: str,
    rpm: int = 1000,
    tpm: int = 100_000,
    timeout_s: float = 5.0,
    rf: str = "json_object",
) -> ModelConfig:
    return ModelConfig(
        id=mid,
        api="openai",
        base_url="http://fake-llm/v1",
        api_key_env="FAKE_ROUTER_KEY",
        model=model_name,
        price_per_million_tokens=PricePerMillionTokens(input=0.5, output=1.0),
        limits=RateLimits(requests_per_minute=rpm, tokens_per_minute=tpm),
        timeout_s=timeout_s,
        response_format=rf,  # type: ignore[arg-type]
    )


@pytest.mark.asyncio
async def test_router_retries_fallbacks_errors_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_ROUTER_KEY", "k")
    state = FakeLLMState()
    state.set_rule("m-500", mode="500")
    state.set_rule("m-slow", mode="slow:0.5")
    state.set_rule("m-429", mode="429:0.2")
    state.set_rule("m-badjson", mode="bad_json")
    state.set_rule("m-reject-rf", mode="reject_rf")
    state.set_rule("m-fail1", mode="fail_n:1")
    state.set_rule("m-ok", mode="ok")

    models = {
        "m-500": _make_model("m-500", "m-500"),
        "m-slow": _make_model("m-slow", "m-slow", timeout_s=0.05),
        "m-429": _make_model("m-429", "m-429"),
        "m-badjson": _make_model("m-badjson", "m-badjson"),
        "m-reject-rf": _make_model("m-reject-rf", "m-reject-rf"),
        "m-fail1": _make_model("m-fail1", "m-fail1"),
        "m-ok": _make_model("m-ok", "m-ok"),
    }

    fake_app = create_fake_llm_app(state)
    transport = httpx.ASGITransport(app=fake_app)
    ledger = BudgetLedger(tmp_path / "ledger.db", total_budget_usd=5.0)
    cache = LLMCache(tmp_path / "cache.db")
    msgs = [
        {"role": "system", "content": "Extract actors, queries, and families in JSON."},
        {"role": "user", "content": "Broker retail Python API"},
    ]

    async def fast_sleep(_: float) -> None:
        await asyncio.sleep(0)

    try:
        async with httpx.AsyncClient(transport=transport) as client:
            router = LLMRouter(
                models=models,
                client=client,
                ledger=ledger,
                cache=cache,
                max_attempts_per_model=2,
                sleep_fn=fast_sleep,
            )

            # 1. Transient failure then success on same model
            ctx1 = RequestBudgetState(request_id="req1", cap_micro=usd_to_micro(1.0))
            res1 = await router.call(
                "analyze", msgs, ctx1, ["m-fail1"], deadline=1e12, response_model=Analysis
            )
            assert res1.model_id == "m-fail1"
            assert isinstance(res1.parsed, Analysis)

            # 2. Cache hit preserves original tokens & latency with $0 actual spend
            ctx1_cached = RequestBudgetState(request_id="req1c", cap_micro=usd_to_micro(1.0))
            res1_c = await router.call(
                "analyze", msgs, ctx1_cached, ["m-fail1"], deadline=1e12, response_model=Analysis
            )
            assert res1_c.cache_hit is True
            assert res1_c.cost_micro_usd == 0
            assert res1_c.input_tokens == res1.input_tokens
            assert res1_c.output_tokens == res1.output_tokens

            # 3. 500 x2 -> fallback to m-ok
            ctx2 = RequestBudgetState(request_id="req2", cap_micro=usd_to_micro(1.0))
            res2 = await router.call(
                "analyze",
                msgs,
                ctx2,
                ["m-500", "m-ok"],
                deadline=1e12,
                response_model=Analysis,
                bypass_cache=True,
            )
            assert res2.model_id == "m-ok"

            # 4. Timeout -> fallback to m-ok
            ctx3 = RequestBudgetState(request_id="req3", cap_micro=usd_to_micro(1.0))
            res3 = await router.call(
                "analyze",
                msgs,
                ctx3,
                ["m-slow", "m-ok"],
                deadline=1e12,
                response_model=Analysis,
                bypass_cache=True,
            )
            assert res3.model_id == "m-ok"

            # 5. Bad JSON -> repair fails -> fallback to m-ok
            ctx4 = RequestBudgetState(request_id="req4", cap_micro=usd_to_micro(1.0))
            res4 = await router.call(
                "analyze",
                msgs,
                ctx4,
                ["m-badjson", "m-ok"],
                deadline=1e12,
                response_model=Analysis,
                bypass_cache=True,
            )
            assert res4.model_id == "m-ok"

            # 6. 400 response_format rejection -> automatic fallback to response_format=none
            ctx5 = RequestBudgetState(request_id="req5", cap_micro=usd_to_micro(1.0))
            res5 = await router.call(
                "analyze",
                msgs,
                ctx5,
                ["m-reject-rf"],
                deadline=1e12,
                response_model=Analysis,
                bypass_cache=True,
            )
            assert res5.model_id == "m-reject-rf"

            # 7. All 500 -> UpstreamProviderError
            ctx6 = RequestBudgetState(request_id="req6", cap_micro=usd_to_micro(1.0))
            with pytest.raises(UpstreamProviderError):
                await router.call("analyze", msgs, ctx6, ["m-500"], deadline=1e12)

            # 8. All timeout -> UpstreamTimeoutError
            ctx7 = RequestBudgetState(request_id="req7", cap_micro=usd_to_micro(1.0))
            with pytest.raises(UpstreamTimeoutError):
                await router.call("analyze", msgs, ctx7, ["m-slow"], deadline=1e12)

            # 9. All 429 -> RateLimitedError with retry_after
            ctx8 = RequestBudgetState(request_id="req8", cap_micro=usd_to_micro(1.0))
            with pytest.raises(RateLimitedError) as exc_info:
                await router.call("analyze", msgs, ctx8, ["m-429"], deadline=1e12)
            assert exc_info.value.retry_after_s >= 0.2
    finally:
        cache.close()
        ledger.close()


@pytest.mark.asyncio
async def test_router_adapts_reasoning_params_and_accounts_timeout_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify #5 parameter adaptation, #8 fast hang failover, and #9 sent-timeout accounting."""
    import json as _json

    import respx

    monkeypatch.setenv("FAKE_REASONING_KEY", "k")
    seen_bodies: list[dict[str, object]] = []
    ledger = BudgetLedger(tmp_path / "ledger_r.db", total_budget_usd=5.0)
    models = {
        "m-strict-oa": _make_model("m-strict-oa", "o-reason", timeout_s=5.0, rf="json_object"),
        "m-hang": _make_model("m-hang", "hang-model", timeout_s=0.05),
        "m-backup": _make_model("m-backup", "backup-model", timeout_s=5.0),
    }

    with respx.mock(assert_all_called=False) as mock:
        def oa_handler(request: httpx.Request) -> httpx.Response:
            body = _json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            if "temperature" in body:
                return httpx.Response(
                    400,
                    json={"error": {"message": "Unsupported parameter: 'temperature'"}},
                )
            if "max_tokens" in body:
                return httpx.Response(
                    400,
                    json={
                        "error": {"message": "Use 'max_completion_tokens' instead of max_tokens"}
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"actors":["a"],"activities":["b"],'
                    '"facts_given":[],"facts_missing":[],"queries":["q1","q2"],"families":["algo"]}'}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 15},
                },
            )

        def hang_handler(request: httpx.Request) -> httpx.Response:
            seen_bodies.append(_json.loads(request.content.decode("utf-8")))
            raise httpx.ReadTimeout("upstream hung after request sent", request=request)

        def ok_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"actors":["ok"],"activities":["b"],'
                    '"facts_given":[],"facts_missing":[],"queries":["q1","q2"],"families":["algo"]}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                },
            )

        mock.post("http://fake-llm/v1/chat/completions").mock(
            side_effect=lambda req: (
                hang_handler(req)
                if _json.loads(req.content)["model"] == "hang-model"
                else (
                    ok_handler(req)
                    if _json.loads(req.content)["model"] == "backup-model"
                    else oa_handler(req)
                )
            )
        )

        async with httpx.AsyncClient() as client:
            router = LLMRouter(
                models=models,
                client=client,
                ledger=ledger,
                max_attempts_per_model=2,
            )
            msgs = [{"role": "user", "content": "check compliance"}]
            ctx1 = RequestBudgetState(request_id="req-adapt", cap_micro=usd_to_micro(1.0))
            res1 = await router.call(
                "analyze", msgs, ctx1, ["m-strict-oa"], deadline=1e12, response_model=Analysis
            )
            assert res1.model_id == "m-strict-oa"
            assert "temperature" not in seen_bodies[-1]
            assert "max_completion_tokens" in seen_bodies[-1]
            # Verify default draft max_tokens raised to 4096 for minimal config
            assert models["m-strict-oa"].max_tokens_for_step("draft") == 4096

            # Hang failover: m-hang is called ONCE (no 2nd attempt), commits sent input cost,
            # keeps limiter window entry, and m-backup finishes immediately.
            ctx2 = RequestBudgetState(request_id="req-hang", cap_micro=usd_to_micro(1.0))
            hang_calls_before = sum(1 for b in seen_bodies if b.get("model") == "hang-model")
            res2 = await router.call(
                "analyze",
                msgs,
                ctx2,
                ["m-hang", "m-backup"],
                deadline=1e12,
                response_model=Analysis,
            )
            hang_calls_after = sum(1 for b in seen_bodies if b.get("model") == "hang-model")
            assert res2.model_id == "m-backup"
            assert hang_calls_after - hang_calls_before == 1
            assert ctx2.spent_micro > res2.cost_micro_usd
            assert len(router.limiters["m-hang"]._min_window) == 1
    ledger.close()
