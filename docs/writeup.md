# Compliance Planner — Architecture & Engineering Write-Up

> **Environment note:** Live runtime, latency optimization, and holdout evaluation (`reports/eval_live_holdout.json`) were verified against real Groq endpoints (`GROQ_API_KEY`) on the 16-document index. The multi-model `optimize` combinatorial sweep and 25/50-parallel fault load tests were executed against the deterministic OpenAI+Anthropic `fake_llm` harness using Groq pricing/TPM caps.

## 1. Pipeline & Document Preparation / Retrieval

The online `POST /v1/plan` pipeline executes four stages: **`analyze -> retrieve -> draft -> verify`**.

1. **`analyze`:** Translates business terms into regulatory vocabulary (e.g., *"own Python strategy"* -> *tech-savvy retail client, static IP, undertaking*), emitting 2–8 rule queries and families (`algo | nnf | ra`), with a keyword fallback on non-rate/non-budget failures.
2. **Document prep (`planner prep`):** Processes the 16 SEBI/NSE files (1,349 chunks in Docker with LibreOffice DOCX->PDF; 1,345 locally). Pages are never crossed so every `chunk_id` (`D05-p07-c02`) maps to one `(filename, page)`. Top/bottom 8% headers/footers are stripped; ruled tables extract as markdown (`pdfplumber`); Doc 16 tracked-change redlines are filtered via strike-line geometry.
3. **`retrieve` (p95 < 150 ms):** Fuses `bm25s` and `fastembed` (`BAAI/bge-small-en-v1.5`) via RRF, applies `data/status.yaml` (drops `replaced` docs `10`/`13`, swaps in `11`/`14`, applies section overrides `06 -> 08`, pulls `09`/`12` clarifying neighbours, packs `<= 10` chunks), and flags missing external circulars (`2024/113`, `69289`, `29 Jul 2025`).
4. **`draft` & `verify`:** `draft` cites `chunk_id`s with short quotes (`<= 25` words). `verify` runs a **$0 deterministic check** (case/quotes/dashes/non-breaking hyphens `\u2011`/table pipes/ordered ellipsis segments and `>= 0.92` fuzzy window recovery) plus a batched LLM support verdict (`SUPPORTS | PARTIAL | NO`). Unsupported `not_allowed` items convert safely to `open_questions`.

## 2. Model Search (`optimize`), Latency Optimization & Cost

`optimize` prunes brute-force `N^3` search via: (a) 0-call token profiling + TPM eligibility filtering, (b) reference + per-step screening on 6 dev scenarios, (c) cheapest-first walk with early stop, (d) SQLite cache sharing, and (e) micro-USD budget capping. Selected fake-harness benchmark (`$0.026281` total search spend):

| Combo ID | Phase | Analyze | Draft | Verify | N | Quality | Cost/Ans | Status |
|---|---|---|---|---|---|---|---|---|
| `screen-01-ref` | screen | `groq-llama-70b` | `groq-llama-70b` | `groq-llama-70b` | 6 | 0.2222 | `$0.001893` | passed |
| `screen-05` | screen | `groq-llama-70b` | `groq-oss-20b` | `groq-llama-70b` | 6 | 0.2222 | `$0.000813` | passed |
| **`full-001` (bench)** | **full** | **`groq-llama-8b`** | **`groq-oss-20b`** | **`groq-llama-8b`** | **16** | **0.2708** | **`$0.000503`** | **passed** |

- **Cost before vs. after (benchmark):** `$0.001893` -> `$0.000503` (**73.4% reduction**) by using smaller models for `analyze`/`verify` and `$0` deterministic quote verification.
- **Live Groq Holdout (`reports/eval_live_holdout.json`, N = 8, multi-bucket [config/selected.yaml](../config/selected.yaml)):** Assigning `analyze=groq-qwen-27b`, `draft=groq-oss-120b`, `verify=groq-oss-20b` split traffic across three independent `8,000` TPM buckets, cutting uncached `POST /v1/plan` wall latency from **~71s down to 12.05s**. Live holdout metrics: **`accuracy = 0.4167`**, **`hallucination_rate = 0.0278`** (`pre_verify = 0.075`), **`0/8` `must_not_say` hits**, **`$0.002271`/answer**, **`p50 = 6,909 ms`**.

## 3. Wrong Answers Caught & Concurrency Incidents Fixed

- **Wrong/invented answers caught:** (1) **Doc 16 redlines:** Char-level horizontal strike-line filtering (`prep/redline.py`) stripped 3,945 struck-through deleted tokens (`test_doc16_redlines_and_merged_page_refs_removed`). (2) **Live quote-format false drops:** Initial live holdout showed `37.7%` pre-verify drops because `gpt-oss-120b` emitted `\u2011` non-breaking hyphens, `...` ellipses, and pipe-stripped table quotes (`D08-p03-c01`, `D12-p02-c01`). Fixing deterministic normalization (`verify.py`) + prompt rules (`draft.md` v2) dropped pre-verify misses from `37.7% -> 7.5%` and raised holdout accuracy `0.292 -> 0.417`.
- **Load & provider incidents fixed:** (1) **Strict `json_schema` 400s & TPM leak:** Groq rejected nested Pydantic schemas missing `required` keys with defaults (`VerdictItem.reason`), and failed retries wasted TPM quota; added `_enforce_strict_schema` + `ModelLimiter.release()` (`ratelimit.py`), then switched Groq to `json_object`. (2) **Parallel circuit-breaker false trips:** Separated rate-limit waits/429s from `breaker.failure()` (`25/25` `200` under fault injection, `max TPM <= 7819 <= 8000`, zero reservation leaks on cancellation).

## 4. Next Week Roadmap

1. Run live multi-model `optimize` + `eval --split dev` once higher-tier Groq TPM/TPD limits are enabled, and run 10-parallel live load with LangSmith tracing.
2. Back `ModelLimiter` and `BudgetLedger` with Redis Lua scripts for multi-worker scaling.
3. Add SSE streaming for `POST /v1/plan` and automated diffing when new SEBI/NSE circulars publish.
