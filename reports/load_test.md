# Load & Fault-Injection Report (Gate G10)

All runs below were executed with `cache_enabled=false` against the in-process FastAPI service and `tests/fakes/fake_llm.py` enforcing per-model 60-second sliding-window RPM/TPM limits.

## Scenario A — Rate-Limited Parallel Load (4 models @ 30 RPM / 8,000 TPM each, 3s deadline)

| Run | N | 200 OK | 429 `rate_limited` | 500/Hang | Max RPM Observed | Max TPM Observed | p50 / p95 (ms) | Wall (ms) | 200 Cost ($) | Ledger Spend ($) | Leaked Resv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A-25 | 25 | 4 | 21 | 0 | 9 / 9 / 9 / 6 (<=30) | 7801 / 7814 / 7812 / 6668 (<=8000) | 1923 / 1930 | 2159 | 0.003729 | 0.006162 | 0 |
| A-50 | 50 | 4 | 46 | 0 | 9 / 9 / 9 / 9 (<=30) | 7801 / 7814 / 7812 / 7819 (<=8000) | 1559 / 1561 | 1587 | 0.003729 | 0.006782 | 0 |

> Note: Excess `ledger_spent` over `200 Cost` represents completed `analyze` calls from requests that later exceeded their 3s deadline while waiting in the `draft` TPM queue.

## Scenario B — Fault Injection Under 25 Parallel Requests

Config: `f-429` (`prob_429:0.3`), `f-500` (HTTP 500), `f-slow` (`slow:1.0` > `0.05s` timeout), `f-ok` (`ok-backup`).

| Run | N | 200 OK | p50 / p95 (ms) | Wall (ms) | Calls by Model | 200 Cost ($) | Ledger Spend ($) | Leaked Resv |
|---|---|---|---|---|---|---|---|---|
| B-25 | 25 | 25 | 936 / 1809 | 1832 | `prob_429`: 25, `500`: 5, `slow`: 14, `ok`: 57 | 0.016408 | 0.016408 | 0 |

## Scenario C — Real Groq Parallel Run

- Pending live `GROQ_API_KEY` configuration in `.env` (not present in the offline build environment). Can be run via `planner loadtest --n 10 --target http://localhost:8000 --scenarios eval/scenarios.jsonl`.
