"""Unit tests for compliance_planner_client (sync + async parity, retries, typed errors)."""

from __future__ import annotations

import httpx
import pytest
import respx

from compliance_planner_client import AsyncPlannerClient, PlannerClient, PlanResponse
from compliance_planner_client.errors import (
    BudgetExceededError,
    InvalidRequestError,
    RateLimitedError,
    ServerError,
    TimeoutError,
)

OK_PAYLOAD = {
    "plan": [
        {
            "step": "Whitelist client static IP",
            "why": "Required by NSE standards.",
            "citations": [
                {
                    "document": "03_NSE_2025-05-05_Implementation-Standards.pdf",
                    "page": 2,
                    "quote": "static IP",
                }
            ],
        }
    ],
    "not_allowed": [],
    "open_questions": [],
    "usage": {
        "cost_usd": 0.0012,
        "input_tokens": 1200,
        "output_tokens": 250,
        "latency_ms": 340,
        "models": [{"step": "draft", "model": "groq-oss-20b"}],
    },
}

SCENARIO = "A stockbroker wants to let retail clients run Python strategies via API."


def test_sync_client_200_and_error_mappings() -> None:
    with respx.mock(base_url="http://test.local", assert_all_called=True) as mock:
        mock.post("/v1/plan").mock(return_value=httpx.Response(200, json=OK_PAYLOAD))
        with PlannerClient(base_url="http://test.local", max_retries=0) as c:
            res = c.plan(SCENARIO, max_cost_usd=0.05)
            assert isinstance(res, PlanResponse)
            assert res.plan[0].citations[0].page == 2
            assert res.usage.cost_usd == pytest.approx(0.0012)

        # 402 -> BudgetExceededError (no retries)
        mock.post("/v1/plan").mock(
            return_value=httpx.Response(
                402, json={"error": {"type": "budget_exceeded", "message": "cap reached"}}
            )
        )
        with PlannerClient(base_url="http://test.local", max_retries=2) as c:
            with pytest.raises(BudgetExceededError) as exc_b:
                c.plan(SCENARIO)
            assert exc_b.value.status_code == 402

        # 422 -> InvalidRequestError
        mock.post("/v1/plan").mock(
            return_value=httpx.Response(
                422, json={"error": {"type": "invalid_request", "message": "too short"}}
            )
        )
        with (
            PlannerClient(base_url="http://test.local", max_retries=2) as c,
            pytest.raises(InvalidRequestError),
        ):
            c.plan(SCENARIO)

        # 500 -> ServerError
        mock.post("/v1/plan").mock(
            return_value=httpx.Response(
                500, json={"error": {"type": "internal_error", "message": "boom"}}
            )
        )
        with (
            PlannerClient(base_url="http://test.local", max_retries=1) as c,
            pytest.raises(ServerError),
        ):
            c.plan(SCENARIO)

        # 504 -> TimeoutError after retries (1 initial + 2 retries = 3 new calls)
        route_504 = mock.post("/v1/plan").mock(
            return_value=httpx.Response(
                504, json={"error": {"type": "upstream_timeout", "message": "slow"}}
            )
        )
        calls_before = route_504.call_count
        with (
            PlannerClient(base_url="http://test.local", max_retries=2) as c,
            pytest.raises(TimeoutError),
        ):
            c.plan(SCENARIO)
        assert route_504.call_count - calls_before == 3


def test_sync_client_429_then_200_honours_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr("compliance_planner_client.client.time.sleep", slept.append)

    with respx.mock(base_url="http://test.local", assert_all_called=True) as mock:
        route = mock.post("/v1/plan").mock(
            side_effect=[
                httpx.Response(
                    429,
                    headers={"Retry-After": "1.5"},
                    json={"error": {"type": "rate_limited", "message": "busy"}},
                ),
                httpx.Response(200, json=OK_PAYLOAD),
            ]
        )
        with PlannerClient(base_url="http://test.local", max_retries=2) as c:
            res = c.plan(SCENARIO)
            assert res.plan[0].step == "Whitelist client static IP"
        assert route.call_count == 2
        assert slept == [1.5]

        # Exhaust retries on persistent 429 -> RateLimitedError with retry_after
        mock.post("/v1/plan").mock(
            return_value=httpx.Response(
                429,
                headers={"Retry-After": "4"},
                json={"error": {"type": "rate_limited", "message": "still busy"}},
            )
        )
        with PlannerClient(base_url="http://test.local", max_retries=1) as c:
            with pytest.raises(RateLimitedError) as exc_rl:
                c.plan(SCENARIO)
            assert exc_rl.value.retry_after == 4.0


@pytest.mark.asyncio
async def test_async_client_parity_retries_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []

    async def fake_sleep(dt: float) -> None:
        slept.append(dt)

    monkeypatch.setattr("compliance_planner_client.client.asyncio.sleep", fake_sleep)

    with respx.mock(base_url="http://test.local", assert_all_called=True) as mock:
        mock.post("/v1/plan").mock(
            side_effect=[
                httpx.Response(
                    429,
                    headers={"Retry-After": "0.5"},
                    json={"error": {"type": "rate_limited", "message": "wait"}},
                ),
                httpx.Response(200, json=OK_PAYLOAD),
            ]
        )
        async with AsyncPlannerClient(base_url="http://test.local", max_retries=2) as c:
            res = await c.plan(SCENARIO)
            assert res.usage.models[0].model == "groq-oss-20b"
        assert slept == [0.5]

        mock.post("/v1/plan").mock(
            return_value=httpx.Response(
                402, json={"error": {"type": "budget_exhausted", "message": "empty"}}
            )
        )
        async with AsyncPlannerClient(base_url="http://test.local", max_retries=2) as c:
            with pytest.raises(BudgetExceededError):
                await c.plan(SCENARIO)

        mock.post("/v1/plan").mock(
            return_value=httpx.Response(
                504, json={"error": {"type": "timeout", "message": "deadline"}}
            )
        )
        async with AsyncPlannerClient(base_url="http://test.local", max_retries=1) as c:
            with pytest.raises(TimeoutError):
                await c.plan(SCENARIO)

        mock.post("/v1/plan").mock(
            return_value=httpx.Response(
                502, json={"error": {"type": "upstream_error", "message": "bad gateway"}}
            )
        )
        async with AsyncPlannerClient(base_url="http://test.local", max_retries=1) as c:
            with pytest.raises(ServerError):
                await c.plan(SCENARIO)

        mock.post("/v1/plan").mock(
            return_value=httpx.Response(
                400, json={"error": {"type": "invalid_request", "message": "bad"}}
            )
        )
        async with AsyncPlannerClient(base_url="http://test.local", max_retries=1) as c:
            with pytest.raises(InvalidRequestError):
                await c.plan(SCENARIO)
