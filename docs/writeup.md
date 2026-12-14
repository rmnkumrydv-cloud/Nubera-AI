# Compliance Planner — Architecture & Engineering Write-Up

> **Note on test environment:** No paid `GROQ_API_KEY` or `LANGSMITH_API_KEY` was available in the offline build environment. All optimization, evaluation, and load-test numbers below are exact measured results from our deterministic `fake_llm` OpenAI+Anthropic harness configured with Groq pricing/limits and executed against the real 16-document index.

## 1. Pipeline & Document Preparation / Retrieval

The online `POST /v1/plan` pipeline executes four stages: **`analyze -> retrieve -> draft -> verify`**.

1. **`analyze` (LLM + deterministic fallback):** Translates business terms into regulatory vocabulary (e.g., *"own Python strategy"* -> *tech-savvy retail client, static IP, undertaking*; *"hidden logic"* -> *black-box algo, Research Analyst*), outputting 2–8 search queries and target families (`algo | nnf | ra`). If the LLM step fails (non-budget/non-rate errors), a keyword-rule fallback keeps retrieval working.
2. **Document prep (`planner prep`):** Processes the 16 SEBI/NSE files (1,345 chunks in 278.86s on CPU). Pages are never crossed so every `chunk_id` (`D05-p07-c02`) maps to one exact `(filename, page)`. Repeated headers/footers in top/bottom 8% bands are stripped; ruling-line pages extract tables via `pdfplumber` into markdown chunks (e.g., Doc 12 penalty table); DOCX files convert via LibreOffice headless in Docker (`prep` stage) with `python-docx` page-1 fallback locally.
3. **`retrieve` (hybrid + status-aware rerank, p95 < 150 ms):** Combines `bm25s` and `fastembed` (`BAAI/bge-small-en-v1.5`) via Reciprocal Rank Fusion, then applies `data/status.yaml`: drops `replaced` docs (`10`, `13`) and pulls replacements (`11`, `14`), swaps `partly_amended` chunks via `section_overrides` (`06` -> `08`), pulls up to 2 amending/clarifying neighbours (`09`, `12`), packs <= 10 chunks (~3.5K tokens), and flags missing external circulars (`2024/113`, `69289`, `29 Jul 2025`).
4. **`draft` & `verify`:** `draft` cites only `chunk_id`s with short quotes (`<= 25` words). `verify` runs a **$0 deterministic check** (normalizing case/quotes/dashes/hyphenation, >= 0.92 fuzzy window replacement to exact PDF text, and currency verification) before a single batched LLM support check (`SUPPORTS | PARTIAL | NO`). Unsupported `not_allowed` claims convert to `open_questions`.

## 2. Automated Model Search (`optimize`) & Cost Impact

Instead of brute-forcing 4³ = 64 combinations, `optimize` runs: (a) **0-call token profiling** + TPM eligibility pruning (`groq-llama-8b` at 6K TPM is pruned from `draft` but kept for `analyze`/`verify`), (b) **reference + per-step screening** on 6 tag-diverse `dev` scenarios, (c) **cheapest-first walk** over surviving combos with **early stopping** once remaining scenarios cannot reach `--min-quality`, (d) **SQLite cache sharing** across combos, and (e) a dedicated **micro-USD budget ledger** halting cleanly (`stopped_budget`).

Results from the 4-model fake-provider benchmark (Groq pricing tiers, `min_quality=0.2` for fake-LLM accuracy, `budget_usd=5.0`, total search spend **`$0.026281`**):

| Combo ID | Phase | Analyze | Draft | Verify | N | Quality | Cost/Ans | Status |
|---|---|---|---|---|---|---|---|---|
| `screen-01-ref` | screen | `groq-llama-70b` | `groq-llama-70b` | `groq-llama-70b` | 6 | 0.2222 | `$0.001893` | passed |
| `screen-02` | screen | `groq-llama-8b` | `groq-llama-70b` | `groq-llama-70b` | 6 | 0.2222 | `$0.001711` | passed |
| `screen-05` | screen | `groq-llama-70b` | `groq-oss-20b` | `groq-llama-70b` | 6 | 0.2222 | `$0.000813` | passed |
| `screen-06` | screen | `groq-llama-70b` | `groq-oss-120b` | `groq-llama-70b` | 6 | 0.2222 | `$0.001258` | passed |
| `screen-07` | screen | `groq-llama-70b` | `groq-llama-70b` | `groq-llama-8b` | 6 | 0.2222 | `$0.001764` | passed |
| **`full-001` (selected)** | **full** | **`groq-llama-8b`** | **`groq-oss-20b`** | **`groq-llama-8b`** | **16** | **0.2708** | **`$0.000503`** | **passed** |

**Cost before vs. after:** Reference all-70B cost **`$0.001893`/answer** vs. selected cost **`$0.000503`/answer** (**73.4% reduction**). Savings came from: (1) offloading `analyze` and `verify` to `8B` (`$0.05/$0.08` per 1M), (2) swapping `draft` to `oss-20b` (`$0.17/$0.36`), (3) capping retrieval context at ~2.4K tokens, and (4) `$0` deterministic quote checks eliminating wasted verify calls.

## 3. Wrong Answers Caught & Concurrency Incidents Fixed

- **Wrong/invented answers caught:** (1) **Doc 16 tracked-change redlines:** plain `pymupdf` extraction kept struck-through deleted sections (e.g., old Risk Management §1.1.2.4) and merged TOC page numbers (`4642`). Fixed in `prep/redline.py` using character-level horizontal strike-line geometry (`0.35 <= rel_y <= 0.72`), stripping 3,945 deleted tokens (`test_doc16_redlines_and_merged_page_refs_removed`). (2) **Superseded ISO rules & invented quotes:** `data/status.yaml` swaps Doc 06 point 6 (`CMM/SOC2`) to Doc 08 (`ISO 27001:2022` 3-month provisional), and `verify.py` drops/logs fabricated quotes (`test_invented_quote_dropped_and_logged`).
- **Load & failure incidents fixed:**
  1. *Timeout bypass in `ASGITransport`:* `httpx.Timeout` did not fire in-process; wrapped `client.post` in `asyncio.wait_for(..., timeout=timeout_s)`.
  2. *Healthy breakers tripped under 25/50 parallel load:* `RateLimitWaitExceeded` and `429` previously called `breaker.failure()`, opening circuits on healthy models (`502` responses). Isolated `model_unhealthy` (5xx/timeout/network/schema) from rate-limit throttling and prioritized `429`/`504` over `502`. Under A-25/A-50 (4 models @ 30 RPM / 8K TPM, 3s deadline), max observed limits stayed `<= 9 RPM` and `<= 7819 TPM` with zero `500`s and exact micro-USD ledger parity; under B-25 (30% 429, 500, slow timeouts), **25/25** requests returned `200`.
  3. *Cancelled-task reservation leaks:* Guarded `adapter.complete()` with `except BaseException: await ledger.release(...)` (`test_cancelled_request_releases_budget_reservation`).

## 4. Next Week Roadmap

1. Run live `planner llm-ping`, `optimize`, `eval` (`dev` + `holdout` + 10-answer judge agreement), and 10-parallel Scenario C against real Groq & LangSmith keys.
2. Back `ModelLimiter` and `BudgetLedger` with Redis Lua scripts to scale beyond a single `uvicorn` worker.
3. Add SSE streaming for `POST /v1/plan` and automated section-level diff detection when new SEBI/NSE circulars drop.
