"""Example: send 3 scenarios concurrently using AsyncPlannerClient."""

from __future__ import annotations

import asyncio

from compliance_planner_client import AsyncPlannerClient

SCENARIOS = [
    "A stockbroker wants to let retail clients run Python strategies through its trading API.",
    "A research analyst wants to sell a hidden-logic strategy auto-trading across brokers.",
    "An unregistered fintech wants to place user orders through one shared broker API key.",
]


async def main() -> None:
    async with AsyncPlannerClient(base_url="http://localhost:8000", max_retries=3) as client:
        responses = await asyncio.gather(*(client.plan(s, max_cost_usd=0.05) for s in SCENARIOS))
        for idx, res in enumerate(responses, start=1):
            print(
                f"Scenario {idx}: plan={len(res.plan)} steps, "
                f"not_allowed={len(res.not_allowed)}, "
                f"open_questions={len(res.open_questions)}, "
                f"cost=${res.usage.cost_usd:.5f}"
            )


if __name__ == "__main__":
    asyncio.run(main())
