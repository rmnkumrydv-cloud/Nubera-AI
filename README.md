# Compliance Planner

Production-oriented SEBI and NSE algorithmic trading **Compliance Planner** service and Python client SDK. Given a business scenario, it returns a grounded compliance `plan`, `not_allowed` restrictions with nearest compliant alternatives, and `open_questions` where the provided documents are silent—backed strictly by page-accurate verbatim citations.

> **Disclaimer:** The output of this system is an engineering exercise, not legal advice.

## Corpus

The 16 SEBI and NSE regulatory documents (14 PDFs + 2 DOCX files, ~640 pages) live unmodified in `data/raw/`. Note: the two uploaded zip copies provided with the assignment were byte-identical.

Key supersession and amendment relationships tracked in [data/status.yaml](data/status.yaml):
- `02` extends/amends implementation timelines in `01` and `04` (5 Jan 2026 bar; mandatory 1 Apr 2026).
- `08` (Corrigendum) amends `05` and replaces `06` points 6 & 13 (ISO 27001:2022 provisional empanelment within 3 months; half-yearly VAPT).
- `11` (30 Apr 2026) replaces `10` (29 Apr 2025) for NNF algo order-type rules (`§8.1.12`).
- `12` (20 Nov 2026) restricts static IP API access to tech-savvy retail investors with a mandatory undertaking and penalty schedule.
- `14` (as of 10 Oct 2026, w.e.f. 9 Nov 2026) replaces `13` (RA Regulations).
- `09` (FAQ) is clarification-only (`authority_rank: 5`) and never overrides circulars.

## Quick Start

```bash
cp .env.example .env
# Add your GROQ_API_KEY (or ANTHROPIC_API_KEY / OpenAI-compatible key) in .env
docker compose up
```

Open **`http://localhost:8000`** for the web workbench (Compliance Planner, zero-LLM Corpus & Search, and Models & Budget dashboard) or **`http://localhost:8000/docs`** for Swagger UI.

Send a request:

```bash
curl -s -X POST http://localhost:8000/v1/plan \
  -H "Content-Type: application/json" \
  -d '{"scenario": "A stockbroker wants to let retail clients run Python strategies via its trading API.", "max_cost_usd": 0.05}'
```

Keyless demo with the built-in fake OpenAI + Anthropic server:

```bash
docker compose --profile test up
```

### API Endpoints
- `GET /` — Single-page Compliance Planner web UI
- `POST /v1/plan` — Grounded compliance `plan`, `not_allowed`, `open_questions`, and `usage`
- `GET /v1/corpus` — Document status, page/chunk counts, and missing external references
- `GET /v1/search?q=...&family=algo|nnf|ra` — Zero-LLM hybrid status-aware search
- `GET /v1/usage`, `GET /v1/config`, `GET /healthz`, `GET /readyz` — Telemetry and probes

## Configuring Models and Keys

Models are configured declaratively in [config/models.yaml](config/models.yaml); swapping or adding models requires **no code change**. Both **OpenAI-compatible Chat Completions** (`api: openai`) and **Anthropic Messages** (`api: anthropic`) are supported:

```yaml
models:
  - id: small-fast
    api: openai                      # openai | anthropic
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY        # secret read strictly from env
    model: llama-3.1-8b-instant
    price_per_million_tokens: {input: 0.05, output: 0.08}
    limits: {requests_per_minute: 30, tokens_per_minute: 6000}
```

Notes:
- Models whose `api_key_env` is unset are skipped at startup with a warning.
- A minimal file containing only a `models:` list works (`pipeline.steps` defaults to `[analyze, draft, verify]`; `eval.judge` defaults to the highest-output-price active model; default `max_output_tokens` are `{analyze: 1000, draft: 4096, verify: 1000}` with automatic tight-TPM clamping when needed).
- OpenAI-compatible reasoning models (`temperature` rejection / `max_completion_tokens`) and Anthropic models (parameter/prefill restrictions) are auto-detected on HTTP 400 and cached per model without code changes.
- Default budget caps in [src/planner/settings.py](src/planner/settings.py) and [.env.example](.env.example) are `MAX_COST_PER_REQUEST_USD=0.50` and `TOTAL_BUDGET_USD=10.00` (sufficient for paid OpenAI/Claude models; override via `.env` or per-request `max_cost_usd`).
- If `config/selected.yaml` is missing or references unknown/stale model IDs, the service warns and falls back to the strongest active model per step.
- Verify model limits and prices in [config/models.yaml](config/models.yaml) against your provider console before live runs.

## Running `optimize`, Evaluation, Load Tests, and Tests

### Container commands

```bash
docker compose run --rm api optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
docker compose run --rm api planner eval --combo selected --concurrency 4 --label dev
docker compose run --rm api pytest
```

### Local commands (`uv`)

```bash
uv sync
uv run planner prep                                                           # parse 16 docs & build BM25 + dense index
uv run planner llm-ping                                                       # smoke-test configured live models
uv run optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5  # writes config/selected.yaml + reports/optimize.csv
uv run planner eval --combo selected --concurrency 4 --label dev              # writes reports/eval_dev.csv + .json
uv run planner loadtest --n 25 --target http://localhost:8000                 # parallel load test
uv run pytest                                                                 # server unit, integration, and load tests
uv pip install ./client && uv run pytest client/tests                         # Python client SDK tests
```

## Evaluation Metrics Definitions

- **Accuracy**: Per scenario, `(key points judged covered AND in the right section AND citing >= 1 expected document) / total key points`. Any `must_not_say` hit scores `0.0` for that scenario. Overall accuracy is the mean across scenarios.
- **Hallucination rate**: `hallucinated claims / total claims` across `plan` and `not_allowed`. A claim is counted as hallucinated if it lacks a citation, its quote fails normalized/fuzzy (`>= 0.92`) matching on the cited page, or the fixed judge rules the quote does not support (`NO`) the claim. Pre-verify hallucination rate applies the same check to raw draft output before `verify.py`.
- **Quality**: `accuracy * (1 - hallucination_rate)`.
- **Cost per answer**: Sum of `(provider-reported input/output tokens * configured prices)` over pipeline calls (`analyze`, `draft`, `verify`), counting cache hits at their original token cost. Judge spend is tracked separately.
- **Latency**: Retrieval time plus sum of original LLM call latencies (`p50` and `p95`). Run `planner eval --no-cache` for uncached wall-clock latency.

**Live Groq Holdout Verification (`reports/eval_live_holdout.json`, N = 8):**
With `analyze=groq-qwen-27b`, `draft=groq-oss-120b`, `verify=groq-oss-20b` ([config/selected.yaml](config/selected.yaml)):
- `accuracy = 0.4167`, `hallucination_rate = 0.0278` (vs `pre_verify = 0.075`), `quality = 0.4051`, `must_not_say_hit = 0/8`
- `cost_per_answer_usd = $0.002271`, `p50_latency_ms = 6909 ms`, `p95_latency_ms = 8970 ms`

## Optional Observability (LangSmith)

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `TRACE_SAMPLE_RATE` (e.g., `1.0` in dev, `0.1` under load) in `.env`. Tracing stays completely disabled otherwise, and tracing errors never fail requests.

## Limits & Known Issues

1. **Free-tier provider limits**: Groq base limits (e.g., `30 RPM`, `8K TPM`) throttle 25–50 parallel uncached requests; requests queue in the sliding-window limiter up to `REQUEST_TIMEOUT_S` and then fail cleanly with HTTP `429` (`Retry-After`). Full 25/50-parallel proof runs against the built-in fake server (`tests/load/test_concurrency_and_faults.py`).
2. **Missing referenced circulars**: Three external circulars cited inside the corpus (`29 Jul 2025` timeline extension, `NSE/INVG/69289`, `SEBI/HO/ITD-1/ITD_CSC_EXT/P/CIR/2024/113`) are not included in the 16 files and are surfaced as `open_questions`.
3. **DOCX pagination**: Inside Docker (`Dockerfile` `prep` stage), LibreOffice converts `.docx` files (`06`, `07`) to PDF for page extraction. Locally without `soffice` on `PATH`, extraction falls back to `python-docx` mapped to `page = 1`.
4. **Single worker**: `uvicorn` runs as 1 async worker so the sliding-window limiter and SQLite micro-USD ledger stay consistent in-process (multi-worker scaling requires Redis).
5. **Anthropic adapter verification**: Tested via HTTP contract tests (exact headers, `system` field, prefill, documented response replay) and the fake server; not run against a live paid Anthropic key.
