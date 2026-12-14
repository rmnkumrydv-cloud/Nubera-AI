# compliance-planner-client

Typed synchronous and asynchronous Python SDK for the Compliance Planner REST API.

## Installation

```bash
pip install ./client
```

## Synchronous Usage

```python
from compliance_planner_client import PlannerClient
from compliance_planner_client.errors import BudgetExceededError, RateLimitedError

with PlannerClient(base_url="http://localhost:8000", timeout=130.0, max_retries=3) as client:
    try:
        res = client.plan(
            "A stockbroker wants to let retail clients run Python strategies via API.",
            max_cost_usd=0.05,
        )
        for item in res.plan:
            print(item.step, item.citations[0].document, item.citations[0].page)
        print("Cost:", res.usage.cost_usd)
    except BudgetExceededError as exc:
        print("Budget exceeded:", exc)
    except RateLimitedError as exc:
        print("Rate limited, retry after:", exc.retry_after)
```

## Asynchronous Usage

```python
import asyncio
from compliance_planner_client import AsyncPlannerClient

async def main() -> None:
    async with AsyncPlannerClient(base_url="http://localhost:8000") as client:
        res = await client.plan(
            "A fintech app wants to place orders using one shared broker API key."
        )
        print("Not allowed:", [n.what for n in res.not_allowed])

asyncio.run(main())
```
