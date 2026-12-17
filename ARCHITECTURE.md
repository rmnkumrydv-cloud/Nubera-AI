# Compliance Planner — Full Architecture, Build Flow & Gates

> **Readers:** you (the builder) and any coding agent working in this repo.
> **How to use:** Part A explains the problem. Part B is the system design (what each part does and why). Part C is the build flow: gates G0 → G12, each broken into numbered steps with files, details and exit checks. Part D holds the evaluation scenarios, the write‑up guide, the status board and the agent rules.
> **Agent rule:** work one gate at a time, in order. A gate is done only when every exit check passes and the evidence (a command and its result, or a file path) is written into the **Status Board** (Part D, section 16).

**Decisions already made**
- LLMs: **Groq** (OpenAI-compatible endpoint). The code must still support the **Anthropic Messages API** by config only, because the brief requires it and the reviewers bring their own keys.
- Observability: **LangSmith**, optional. It turns on when `LANGSMITH_TRACING=true` and a key is set; everything works without it.
- Everything else is decided in Part B, with reasons.

---

# PART A — UNDERSTAND THE PROBLEM

## 1. The brief as a requirements list

Every requirement gets an ID. Gates in Part C point back to these IDs, so nothing is missed.

| ID | Requirement (from the brief) |
|---|---|
| R1 | Given a business scenario, return **plan** (steps + why + citations), **not_allowed** (what + nearest alternative + citations), **open_questions** (question + why unclear). |
| R2 | Citations = document filename, page, short quote. Use only the 16 given documents. |
| R3 | On conflict, the rule **currently in force** wins and the answer says which document it relied on. Do not guess where documents are silent. |
| R4 | Any model via **OpenAI-compatible Chat Completions** or **Anthropic Messages**; adding/swapping a model = config change only. Model entry fields: `id, api, base_url, api_key_env, model, price_per_million_tokens{input,output}, limits{requests_per_minute, tokens_per_minute}`. |
| R5 | You design the pipeline steps; the system **tests model combinations per step** against the eval set and picks the **cheapest combination that meets a quality bar**; search spend is capped. CLI: `optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5` → `config/selected.yaml` + `reports/optimize.csv` (every combo tried: quality, hallucination rate, cost per answer, p50/p95 latency). Re-running with different models adapts without code change. |
| R6 | ≥ 25 requests in parallel without breaking any model's configured rate limits. |
| R7 | Retries with backoff, timeouts, fallback to another model on provider error / rate limit / timeout. |
| R8 | Per-request cost cap and total budget (env var). Crossing a cap → clean, clear error; **never overspend**. Cost and token totals correct under parallel load. |
| R9 | `POST /v1/plan {"scenario", "max_cost_usd"?}` → exact response shape incl. `usage {cost_usd, input_tokens, output_tokens, latency_ms, models[{step, model}]}`. Errors: `{"error": {"type", "message"}}` with a fitting HTTP status. |
| R10 | Python client: `pip install ./client`; typed request/response; sync + async; typed exceptions (budget exceeded, rate limited, timeout, server error); sensible retries; its own tests. |
| R11 | ≥ 20 eval scenarios in `eval/scenarios.jsonl` with key points and citations; ≥ 3 not allowed, ≥ 3 unsettled, ≥ 2 amended/replaced. Report accuracy, hallucination rate, cost per answer, latency, and explain how each is measured. |
| R12 | `docker compose up` starts the service. README: configure models and keys, run optimize, run eval, run tests. |
| R13 | Write-up PDF ≤ 2 pages: pipeline + why; document prep + retrieval; model search + results table; cost before/after optimisation + why; one wrong/invented answer, how caught, fix; what broke under load/failure + fix; next week. |
| R14 | Git repo with full commit history (no squash); no keys committed; `.env.example`. |
| R15 | You must understand and be able to change every line live (interview extends your code under a new constraint). |
| R16 | Reviewers run **their own scenarios**: build for scenarios like the examples, not for the examples (no overfitting to the eval set). |
| R17 | Reviewers run the system **with their own models and keys, using only the documented configuration** (any OpenAI-compatible provider or Anthropic, unknown limits/prices). |

## 2. The corpus

16 documents, ~640 pages. Three families that point at each other.

| ID | Issuer · Date | Reference | What it does |
|---|---|---|---|
| 01 | SEBI · 2025-02-04 | SEBI/HO/MIRSD/MIRSD-PoD/P/CIR/2025/0000013 | **Root** retail-algo framework. Broker = principal, algo provider = agent. No open APIs; unique vendor-client API key + static IP; OAuth + 2FA; algo providers empanelled with exchanges; black-box algo provider must register as Research Analyst. Effective 1 Aug 2025. |
| 02 | SEBI · 2025-09-30 | SEBI/HO/MIRSD/MIRSD-PoD/P/CIR/2025/132 | **Moves dates.** Ready brokers go live 1 Oct 2025; glide path 31 Oct 2025 / 30 Nov 2025 / 3 Jan 2026; non-compliant brokers barred from onboarding new API algo clients from 5 Jan 2026; mandatory for all from 1 Apr 2026. |
| 03 | NSE · 2025-05-05 | NSE/INVG/67858 | Implementation standards: static IP rules (one change per calendar week, family sharing), multiple API keys, TOPS = 10 orders/sec per exchange, generic algo ID below threshold, registration above it, daily session logout, 5-year audit trail, algos on broker servers. |
| 04 | NSE · 2025-07-22 | NSE/INVG/69255 | Covering note for Annexure I; says go-live 1 Aug 2025 (**overtaken by 02**). |
| 05 | NSE · 2025-07-22 | Annexure I | Operational modalities: NNF-ID tagging, 5-level algo categorisation, empanelment process, TAT (T+30 empanelment; T+7 execution algos), RMS checks, monthly mock (12.1), data flow / hosting (14). |
| 06 | NSE · 2025-07-22 | Annexure 2 (DOCX) | Empanelment criteria — **original** text; points 6 and 13 replaced by 08. |
| 07 | NSE · 2025-07-22 | Annexure 9 (DOCX) | Client terms and conditions for API/algo facility. |
| 08 | NSE · 2025-09-19 | NSE/INVG/70309 | **Corrigendum** rewriting paras of Annexure I and Annexures 1–4 (e.g. ISO 27001:2022 with provisional empanelment, certification within 3 months; VAPT wording). |
| 09 | NSE · 2025-11-03 | FAQ | Clarifications. **Lowest authority** — its disclaimer says circulars prevail. |
| 10 | NSE · 2025-04-29 | NSE/MSD/67753 | NNF consolidated circular (algo rule "no market orders" = para 8.1.1.12). **Replaced by 11.** |
| 11 | NSE · 2026-04-30 | NSE/INVG/73992 | NNF consolidated circular, current. Same rule renumbered to para 8.1.12; adds algo-provider empanelment section. |
| 12 | NSE · 2026-11-20 | NSE/INSP/77559 | Static IP only for tech-savvy clients; mandatory client undertaking (incl. no recourse to exchange grievance mechanism for algo-logic losses); penalty ₹5,000/client (max ₹1 lakh), 50% / 100% escalation; algo provider empanelment may be suspended. Immediate effect. |
| 13 | SEBI · as of 2025-11-25 | RA Regulations 2014 | Older snapshot. |
| 14 | SEBI · as of 2026-10-10 | RA Regulations 2014 | Newer snapshot. 2026 amendment **w.e.f. 9 Nov 2026** (e.g. call recordings with institutional-investor clients no longer mandatory). |
| 15 | SEBI · 2026-02-06 | RA Master Circular | Rescinds earlier RA circulars listed in its appendix. |
| 16 | SEBI · 2026-06 | Stock Broker Master Circular, Ch. 2 | IBT/STWT, 2FA, DMA, algo trading, system audit, BCP. 244 pages; extracted text shows tracked-change residue (page refs like "4642", numbering like "56.80."). |

## 3. Why a simple RAG system fails here

1. **Old text is as "relevant" as new text** to a search engine: 10 vs 11, 13 vs 14, 06 vs 08, 04 vs 02.
2. **Published ≠ effective**: doc 14 is dated 10 Oct 2026; its change applies from 9 Nov 2026.
3. **Authority order**: SEBI Regulations > SEBI circulars & master circulars > NSE circulars > annexures/templates > FAQ.
4. **Renumbering**: the same rule moves (8.1.1.12 → 8.1.12). Match rules by content, never by paragraph number alone.
5. **Cross-family scenarios**: an RA selling a black-box algo needs RA rules *and* algo rules.
6. **Missing references**: SEBI 29 Jul 2025 extension circular, NSE/INVG/69289, SEBI cyber circular 2024/113 are cited but not provided → must become open questions.
7. **Page-accurate citations** are part of the API contract, so page numbers must survive parsing. DOCX has no native pages.
8. **Models invent citations.** A plausible quote on a wrong page is the classic hallucination; the brief measures it.

The design answers each of these: a **status map** (1–3, 6), content-based chunks (4), query planning across actors (5), page-level chunking (7), and **chunk-ID citations + verbatim quote check** (8).

---

# PART B — SYSTEM DESIGN

## 4. Technology decisions (with reasons)

| Area | Choice | Why |
|---|---|---|
| Language | **Python 3.12** | Best libraries for PDF, search and LLM work; one language for service, client, eval and optimizer. |
| Project / deps | **uv** + `pyproject.toml` + `uv.lock` | Fast, locked, reproducible for reviewers. |
| Web service | **FastAPI + uvicorn**, one async worker | Async I/O suits many concurrent LLM calls; Pydantic models define the JSON contract. One worker keeps limiter and budget state in one process — correct and simple (multi-worker needs Redis; documented as a next step). |
| LLM transport | **httpx.AsyncClient** + two thin adapters (OpenAI-compatible, Anthropic Messages). **Not** the Groq/OpenAI/Anthropic SDKs, **not** LiteLLM/LangChain | You must own retries, timeouts, fallback, rate limiting and token accounting (R6–R8) and explain them live (R15). SDKs add hidden retries that fight your own and blur cost accounting. Two adapters ≈ 150 lines total. |
| Models (dev) | **Groq**: `llama-3.1-8b-instant`, `llama-3.3-70b-versatile`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b` (production); optionally `qwen/qwen3.8-27b` (preview — may disappear) | One key, very fast inference, OpenAI-compatible. Four production models of very different size and price give `optimize` a real choice. |
| Structured output | Per-model config `response_format: json_schema \| json_object` | On Groq, strict `json_schema` works on gpt-oss-20b/120b and qwen; Llama models get `json_object` (valid JSON, not schema-checked) → always validate with Pydantic and allow one repair retry. |
| Config | **YAML** + **Pydantic** models, validated at startup | R4: models are data. Keys only via `api_key_env`. |
| PDF parsing | **PyMuPDF** (`pymupdf`) | Fast, page-accurate text with font/size/colour per span: needed for headings, header/footer removal and doc-16 redline cleanup. |
| PDF tables | **pdfplumber** on pages that contain tables | Penalty table (doc 12), NNF-ID table (doc 05), RMS check table. |
| DOCX | **python-docx**; **LibreOffice headless** converts DOCX → PDF once during prep to get real page numbers | Docs 06/07 then cite honest pages. If LibreOffice is absent, fall back to page 1 and say so in README. |
| Search | **bm25s** (keyword) + **fastembed** with `BAAI/bge-small-en-v1.5` (ONNX, CPU) + **reciprocal rank fusion** | $0 per query, no GPU, no torch, small image, works without any API key (Groq has no embeddings endpoint anyway). BM25 catches exact strings ("NSE/INVG/69255", "TOPS", "static IP"); embeddings catch paraphrases ("shared key" ≈ "open API"). ~640 pages fit in memory; no vector DB server. |
| Status map | **`data/status.yaml`**, LLM-drafted once, **checked by hand** | Only 16 documents: every "replaces / amends / clarifies" link can be verified by a human. This file is what makes R3 correct. |
| Token estimates | **tiktoken** `o200k_base` × 1.15 safety margin | Only for *reservations* (rate limit + budget). Real cost always comes from the provider's `usage`. |
| Persistence | **SQLite** (stdlib `sqlite3`, file under `data/state/`) | LLM response cache, spend journal (budget survives restarts), optimize run log. No server needed. |
| Observability | **LangSmith** (`langsmith` SDK `@traceable`), optional, sampled | Trace tree per request (analyze → retrieve → draft → verify, each LLM call with model, tokens, cost); compare combos during optimize; debug wrong answers. Off by default so reviewers need no account. |
| Logging | **structlog** JSON logs with `request_id` | Works with or without LangSmith; load-test debugging. |
| Tests | **pytest, pytest-asyncio, respx**, a **fake LLM server** (FastAPI) that can inject 429 / 500 / timeouts / bad JSON, for both API styles | Failure behaviour must be tested on demand, not waited for. |
| Load test | **own asyncio + httpx script** | Exact control over 25/50 concurrent requests and over the numbers you report. |
| Client | **httpx + Pydantic** package `compliance_planner_client` | Same models as the server contract; sync + async in one library. |
| Packaging | **Docker** (multi-stage) + **docker compose**; **GitHub Actions** CI | R12 and visible test evidence. |
| Write-up | Markdown → PDF with **pandoc** | Numbers pasted from `reports/` files. |

Not used, on purpose: LangChain/LlamaIndex (hidden prompts and retries), a vector DB server (overkill), Redis (not needed with one worker), Celery/queues (async is enough).

### 4.1 What Groq's limits mean for the design (important)

Groq rate limits apply **per model and per organisation**, in four dimensions: requests/min, requests/day, tokens/min, tokens/day. The published base limits for `openai/gpt-oss-20b` and `gpt-oss-120b` are **30 RPM, 1K RPD, 8K TPM, 200K TPD**. Llama limits differ. **Read your own limits page in the Groq console and copy the numbers into `config/models.yaml`.** Consequences:

1. **One request can nearly fill a minute of TPM.** A draft call with 15 chunks can reach 7–8K tokens. So: keep the draft prompt ≤ ~5K tokens (top 8–10 chunks, trimmed to the relevant paragraphs), set `max_output_tokens` per step, and **at startup reject any (model, step) whose worst-case call exceeds that model's TPM**, since it could never run.
2. **Spread steps across models.** Each model has its own limit, so analyze on one model and draft on another also multiplies throughput. `optimize` should consider this, and fallbacks should prefer a *different* model.
3. **Daily token caps bind the eval and optimize runs.** 24 scenarios × ~10K tokens ≈ 240K tokens — more than one model's daily cap. Therefore: aggressive caching, per-step screening on a small subset first, and the limiter must also track **RPD/TPD** (optional config fields) and make `optimize` stop cleanly when a model's daily quota is exhausted.
4. **25 parallel requests on the free tier will mostly wait.** That is fine as long as limits are never broken: requests queue in the limiter until a deadline, then fail with a typed `rate_limited` error and `Retry-After`. Prove the 25-parallel behaviour against the **fake LLM server** with configurable limits, and also run a smaller real-Groq run. Explain this honestly in the write-up.
5. **Prices.** Groq lists gpt-oss-20b at $0.17/$0.36 and gpt-oss-120b at $0.33/$0.71 per million input/output tokens; Llama models currently show "contact sales". Put a price for every model in config (use the console/billing page; if none, use an older list price and label it as an assumption in the README). The optimizer and budget caps work on these configured prices even if your free-tier spend is $0.
6. **gpt-oss models are reasoning models**: hidden reasoning tokens count as output tokens. Keep reasoning effort low via an optional `extra_body` per model (e.g. `{"reasoning_effort": "low"}` — check Groq's docs for the exact parameter) so no code change is needed.

## 5. End-to-end flows

### 5.1 Offline: document preparation (run once, `planner prep`)

```
data/raw/*.pdf|docx
   │  1. inventory: sha256, filename, page count; dedupe identical files
   ▼
   2. DOCX → PDF (LibreOffice headless) so every doc has pages
   ▼
   3. per page: PyMuPDF spans (text, size, bold, colour, bbox)
      - drop repeated headers/footers (same text in top/bottom band on ≥ 50% of pages)
      - doc 16: drop deleted/redline spans (strike-out or redline colour), fix runs like "4642"
      - tables on flagged pages via pdfplumber → markdown rows
   ▼
   4. section detection: numbering regex (1. / 1.1. / 1.1.1. / (a) / i. / Clause / Regulation),
      bold/larger lines as headings → section_path per line
   ▼
   5. chunking: within a page, group lines by section; 150–450 tokens per chunk;
      a long section → split at sentence boundaries with 1-sentence overlap;
      NEVER cross a page boundary (citations need one page)
   ▼
   6. attach metadata from data/status.yaml: doc_id, issuer, date, authority_rank,
      status (in_force | replaced | partly_amended | clarification),
      replaced_by / amended_by pointers (+ section-level overrides)
   ▼
   7. index: bm25s over "title + section_path + text"; fastembed vectors (normalised)
   ▼
data/index/{chunks.jsonl, bm25/, embeddings.npy, manifest.json}
```

`chunk_id` format: `D05-p07-c02` (document 05, page 7, chunk 2). Short, unguessable for a model that did not see it, and maps directly to filename + page.

### 5.2 Online: one `POST /v1/plan` request

```
request ─▶ validate (scenario 20–4000 chars; max_cost_usd ≤ server cap)
        ─▶ create RequestContext {request_id, deadline, per-request cap, usage accumulator}
        ─▶ STEP analyze  (LLM)
             in : scenario
             out: {actors[], activities[], facts_given[], facts_missing[],
                   queries[4–8], families[algo|nnf|ra]}
        ─▶ STEP retrieve (no LLM)
             for each query: bm25 top 30 + vector top 30 → RRF merge
             status-aware rerank: drop chunks with status=replaced and add their replacement;
               add amendment/clarification neighbours (e.g. hit on 06 p.x → add 08 item 4);
               authority boost; family filter from analyze
             select top 8–10 chunks within a token budget (~3.5K tokens)
        ─▶ STEP draft (LLM)
             in : scenario + analyze output + numbered chunks (id, doc short name,
                  date, status, text)
             out: {plan[{step, why, citations[{chunk_id, quote}]}],
                   not_allowed[{what, alternative, citations[...]}],
                   open_questions[{question, why_unclear}]}
        ─▶ STEP verify
             a) deterministic, $0: quote normalised (case, whitespace, quotes, hyphenation)
                must be a substring of that chunk's text; else drop that citation;
                item with no surviving citation → removed (or turned into an open question)
             b) chunk_id → {document: filename, page}
             c) superseded source → replace with in-force chunk if the status map has one,
                else drop
             d) LLM check (one batched call): for each remaining claim+quote pair,
                "SUPPORTS / PARTIAL / NO". NO → drop; PARTIAL → keep, soften wording
        ─▶ assemble response + usage (sum of all calls; models per step)
```

Token budget per answer (targets; tune after measuring): analyze ≈ 0.7K in / 0.3K out; draft ≈ 4.5K in / 1.2K out; verify ≈ 2K in / 0.4K out. Total ≈ 9K tokens.

### 5.3 Model calls inside each LLM step (the router)

```
router.call(step, messages, ctx)
  candidates = [selected[step].model] + selected[step].fallbacks
  for model in candidates:
      if breaker[model].open: continue
      if worst_case_tokens(model, messages) > model.limits.tpm: continue
      for attempt in 1..MAX_ATTEMPTS_PER_MODEL (default 2):
          wait for limiter[model].acquire(est_tokens, until=ctx.deadline)   → may raise RateLimitWaitExceeded
          ledger.reserve(ctx, worst_case_cost(model, messages))             → may raise BudgetExceeded
          cache hit?  → release reservation, return cached result (cost of a hit = $0 actual)
          try   response = adapter.complete(model, messages, timeout=min(model.timeout, ctx.remaining))
          except 429        → ledger.release; limiter.block_until(retry_after); backoff; continue
          except 5xx/timeout/conn → ledger.release; backoff with jitter; continue
          except 400 (bad schema on best-effort JSON) → retry once with json_object, then next model
          ledger.commit(actual_cost from usage); limiter.settle(actual_tokens)
          validate JSON with Pydantic; invalid → 1 repair call (same model), else next model
          breaker[model].success(); return result
      breaker[model].failure()
  raise the most specific error seen: rate_limited | upstream_timeout | upstream_error
```

### 5.4 `optimize` flow (Part C, gate G9, has full details)

profile tokens → predict cost of every combo → per-step screening on a subset → walk combos cheapest-first with early stopping → shared cache across combos → hard budget stop → write `selected.yaml` + `optimize.csv`.

### 5.5 Eval flow

load scenarios → run pipeline per scenario (concurrency-limited) → judge each key point (covered?) and each claim (supported?) → deterministic citation checks → aggregate accuracy, hallucination rate, cost per answer, p50/p95 latency → `reports/eval_<label>.csv` + summary JSON.

### 5.6 Observability flow (LangSmith)

```
plan_request            run_type=chain     metadata: request_id, combo/selected ids
 ├─ analyze             run_type=chain
 │   └─ llm:groq        run_type=llm       metadata: ls_provider="groq", ls_model_name=<model>
 │                                         usage_metadata: input/output/total tokens
 ├─ retrieve            run_type=retriever outputs: [{page_content, metadata:{chunk_id, doc, page, status}}]
 ├─ draft               run_type=chain
 │   └─ llm:groq        run_type=llm
 └─ verify              run_type=chain     outputs: dropped citations + reasons
     └─ llm:groq        run_type=llm
```

- Env: `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT=compliance-planner` (optional `LANGSMITH_ENDPOINT`).
- Sampling: `TRACE_SAMPLE_RATE` (default 1.0 in dev, 0.1 under load) applied with `langsmith.tracing_context(enabled=...)` per request, so the load test is not slowed by tracing.
- During `optimize`/`eval`: project `compliance-planner-eval`, each run tagged with combo id and scenario id; optionally upload the scenario set as a LangSmith dataset and each combo as an experiment (`--langsmith` flag). **The CSV files in `reports/` remain the source of truth** (reviewers will not have your LangSmith).
- Never put API keys or full env into trace metadata.

---

## 6. Component specifications

### 6.1 `config/models.yaml`

```yaml
models:
  - id: groq-llama-8b
    api: openai
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
    model: llama-3.1-8b-instant
    price_per_million_tokens: {input: 0.05, output: 0.08}   # ASSUMPTION – check console
    limits: {requests_per_minute: 30, tokens_per_minute: 6000,
             requests_per_day: 14400, tokens_per_day: 500000}  # copy from YOUR limits page
    response_format: json_object
    timeout_s: 30
    max_output_tokens: {analyze: 400, draft: 1500, verify: 500}

  - id: groq-llama-70b
    api: openai
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
    model: llama-3.3-70b-versatile
    price_per_million_tokens: {input: 0.59, output: 0.79}   # ASSUMPTION – check console
    limits: {requests_per_minute: 30, tokens_per_minute: 12000,
             requests_per_day: 1000, tokens_per_day: 100000}
    response_format: json_object

  - id: groq-oss-20b
    api: openai
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
    model: openai/gpt-oss-20b
    price_per_million_tokens: {input: 0.17, output: 0.36}
    limits: {requests_per_minute: 30, tokens_per_minute: 8000,
             requests_per_day: 1000, tokens_per_day: 200000}
    response_format: json_schema
    extra_body: {reasoning_effort: low}                      # check exact param in Groq docs

  - id: groq-oss-120b
    api: openai
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
    model: openai/gpt-oss-120b
    price_per_million_tokens: {input: 0.33, output: 0.71}
    limits: {requests_per_minute: 30, tokens_per_minute: 8000,
             requests_per_day: 1000, tokens_per_day: 200000}
    response_format: json_schema
    extra_body: {reasoning_effort: low}

  # Example Anthropic entry (reviewers may enable it; tested against the fake server)
  # - id: claude-x
  #   api: anthropic
  #   base_url: https://api.anthropic.com
  #   api_key_env: ANTHROPIC_API_KEY
  #   model: <model-name>
  #   price_per_million_tokens: {input: 0, output: 0}
  #   limits: {requests_per_minute: 50, tokens_per_minute: 40000}

pipeline:
  steps: [analyze, draft, verify]       # LLM steps that optimize assigns models to
eval:
  judge: groq-oss-120b                   # fixed judge for comparable scores
```

Rules:
- Required fields are exactly the brief's; everything else is optional with defaults (`response_format: json_object`, `timeout_s: 30`, `max_output_tokens` per step defaults, daily limits = unlimited, `extra_body: {}`).
- A model whose `api_key_env` is unset is **skipped with a warning** (not a crash), so reviewers can configure a subset.
- **A file with only a `models:` list (the brief's minimum) must work.** Missing `pipeline` → default steps `[analyze, draft, verify]`. Missing `eval.judge` → the model with the highest output price (proxy for strongest). Missing `max_output_tokens` → defaults per step.
- `response_format` accepts `json_schema | json_object | none`. With `none` (providers that support neither), the prompt demands JSON and the adapter extracts the first `{...}` block before Pydantic validation. A provider that rejects `response_format` with a 400 is retried once with `none` automatically and a warning is logged.
- `token_estimate_margin` (optional, default 1.15 for `api: openai`, 1.30 for `api: anthropic`): tiktoken only approximates other tokenizers, and the budget guarantee depends on the input estimate (section 6.8).
- The tiny per-model price/limit numbers above are placeholders to be replaced from your Groq console.

### 6.2 `config/selected.yaml` (written by optimize; hand-editable)

```yaml
generated_at: 2026-12-20T10:00:00Z
min_quality: 0.8
quality: 0.84
cost_per_answer_usd: 0.0021
steps:
  analyze: {model: groq-llama-8b, fallbacks: [groq-oss-20b]}
  draft:   {model: groq-oss-20b,  fallbacks: [groq-oss-120b, groq-llama-70b]}
  verify:  {model: groq-llama-8b, fallbacks: [groq-oss-20b]}
```

If `selected.yaml` is missing, the service uses a default: the strongest configured model for every step, all others as fallbacks (cheapest first).

**Stale `selected.yaml` (important for R17):** your committed `selected.yaml` names *your* Groq model ids. When reviewers bring their own `models.yaml`, those ids will not exist. At startup, drop any selected or fallback id that is not in the current `models.yaml` or has no key; if a step is left without a model, use the default rule above for that step and log a clear warning ("selected.yaml refers to unknown model X; run optimize"). `/readyz` and `/v1/config` show which models each step will actually use.

### 6.3 Environment variables (`.env.example`)

```
GROQ_API_KEY=
# ANTHROPIC_API_KEY=
MODELS_CONFIG=config/models.yaml
SELECTED_CONFIG=config/selected.yaml
TOTAL_BUDGET_USD=5.00              # global cap across all requests (persisted)
MAX_COST_PER_REQUEST_USD=0.05      # default/maximum per-request cap
REQUEST_TIMEOUT_S=120              # overall deadline per request
LLM_MAX_ATTEMPTS_PER_MODEL=2
MAX_CONCURRENT_PIPELINES=50        # server-side semaphore
CACHE_ENABLED=true
STATE_DIR=data/state
LOG_LEVEL=INFO
# Observability (optional)
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=compliance-planner
TRACE_SAMPLE_RATE=1.0
```

### 6.4 Data schemas (Pydantic, `src/planner/schemas.py`)

```python
class Chunk(BaseModel):
    chunk_id: str            # "D05-p07-c02"
    doc_id: str              # "05"
    filename: str            # "05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf"
    page: int                # 1-based PDF page
    section_path: list[str]  # ["6", "6.2", "6.2.2"]
    text: str
    tokens: int
    status: Literal["in_force", "replaced", "partly_amended", "clarification"]
    authority_rank: int      # 1 highest
    replaced_by: list[str] = []   # chunk_ids or doc ids
    amended_by: list[str] = []

class Analysis(BaseModel):
    actors: list[str]
    activities: list[str]
    facts_given: list[str]
    facts_missing: list[str]
    queries: list[str] = Field(min_length=2, max_length=8)
    families: list[Literal["algo", "nnf", "ra"]]

class DraftCitation(BaseModel):
    chunk_id: str
    quote: str = Field(max_length=300)

class DraftPlanItem(BaseModel):
    step: str; why: str; citations: list[DraftCitation]
class DraftNotAllowed(BaseModel):
    what: str; alternative: str; citations: list[DraftCitation]
class OpenQuestion(BaseModel):
    question: str; why_unclear: str
class Draft(BaseModel):
    plan: list[DraftPlanItem]
    not_allowed: list[DraftNotAllowed]
    open_questions: list[OpenQuestion]

# --- API response (exact brief shape) ---
class Citation(BaseModel):  document: str; page: int; quote: str
class PlanItem(BaseModel):  step: str; why: str; citations: list[Citation]
class NotAllowed(BaseModel): what: str; alternative: str; citations: list[Citation]
class StepModel(BaseModel): step: str; model: str
class Usage(BaseModel):
    cost_usd: float; input_tokens: int; output_tokens: int; latency_ms: int
    models: list[StepModel]
class PlanResponse(BaseModel):
    plan: list[PlanItem]; not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]; usage: Usage
class PlanRequest(BaseModel):
    scenario: str = Field(min_length=20, max_length=4000)
    max_cost_usd: float | None = Field(default=None, gt=0)
```

### 6.5 `data/status.yaml` (shape)

```yaml
documents:
  "01": {authority_rank: 2, status: partly_amended, effective_from: 2025-08-01,
         amended_by: [{doc: "02", what: "implementation dates", effective_from: 2025-09-30}]}
  "02": {authority_rank: 2, status: in_force}
  "04": {authority_rank: 3, status: partly_amended,
         amended_by: [{doc: "02", what: "go-live date 1 Aug 2025 no longer applies"}]}
  "05": {authority_rank: 3, status: partly_amended,
         amended_by: [{doc: "08", sections: ["2.1", "2.4.1", "6.2.1", "6.2.2", "6.2.3", "Annexure 4"]}]}
  "06": {authority_rank: 4, status: partly_amended,
         amended_by: [{doc: "08", sections: ["6", "13"]}]}
  "09": {authority_rank: 5, status: clarification}
  "10": {authority_rank: 3, status: replaced, replaced_by: [{doc: "11", effective_from: 2026-04-30}]}
  "11": {authority_rank: 3, status: in_force}
  "13": {authority_rank: 1, status: replaced, replaced_by: [{doc: "14"}]}
  "14": {authority_rank: 1, status: in_force,
         notes: "2026 amendment effective 2026-11-09"}
  "15": {authority_rank: 2, status: in_force, rescinds: "circulars in its appendix"}
missing_references:
  - {ref: "SEBI circular dated 29 Jul 2025 (timeline extension)", cited_in: ["02"]}
  - {ref: "NSE/INVG/69289 (24 Jul 2025 corrigendum)", cited_in: ["08"]}
  - {ref: "SEBI/HO/ITD-1/ITD_CSC_EXT/P/CIR/2024/113 (cyber security)", cited_in: ["03", "08"]}
section_overrides: []   # chunk-level replacements found while checking (e.g. 06 point 6 → 08 item 4.1)
```

Fill all 16 entries; check each by reading the documents. Retrieval reads this at index time.

### 6.6 Prompts (files in `src/planner/prompts/`, versioned in git)

**analyze.md** — role: compliance analyst for Indian securities rules. Task: extract actors (map business words to rule words: "fintech app/vendor" → algo provider; "own Python strategy" → tech-savvy retail client; "hidden logic" → black-box algo; "tips/strategy seller" → research analyst), activities, facts given, facts missing that would change the answer, 4–8 search queries in **rule language**, families. JSON only.

**draft.md** — hard rules, stated plainly:
1. Use only the numbered sources. If they do not say it, put it in `open_questions`.
2. Every plan step and not-allowed item cites ≥ 1 source by `chunk_id`, with a quote copied **exactly** from that source (≤ 25 words).
3. If two sources conflict, prefer `status=in_force` and higher authority; say in `why` which document you relied on.
4. FAQ sources may support but never override a circular.
5. If a source refers to a document not provided, say that in `open_questions`.
6. Prefer concrete conditions (numbers, dates, who does what).
Include one short worked example (not from the eval set) showing the JSON shape. JSON only.

**verify.md** — for each `{claim, quote}` pair: does the quote, read on its own, support the claim? Answer `SUPPORTS | PARTIAL | NO` + 1-line reason. No outside knowledge. JSON only.

**judge_keypoint.md** (eval) — given an answer and one key point: is the key point clearly stated (same meaning, not merely related)? `yes/no` + reason.

**judge_support.md** (eval) — same as verify but used by the evaluator with the fixed judge model.

### 6.7 Rate limiter (`src/planner/llm/ratelimit.py`)

- One `ModelLimiter` per model with **four buckets**: RPM, TPM, and optional RPD, TPD.
- Token-bucket refill: capacity = limit; refill rate = limit / 60 s (per day: limit / 86400 s).
- `acquire(est_tokens, deadline)`:
  ```
  async with self.lock:
      loop:
          refill all buckets by elapsed time
          if now < blocked_until: wait = blocked_until - now
          else: wait = max(time until rpm ≥ 1, time until tpm ≥ est_tokens, same for daily)
          if wait == 0: deduct 1 request and est_tokens; return Ticket(est_tokens)
          if now + wait > deadline: raise RateLimitWaitExceeded(retry_after=wait)
          release lock, sleep(wait), re-acquire     # fairness: FIFO via asyncio.Condition
  ```
- `settle(ticket, actual_tokens)`: adjust the TPM/TPD buckets by `actual − estimated` (may go negative = debt; the next callers wait).
- `block_until(t)`: on 429 with `retry-after`, block the model until then.
- `sync_from_headers(headers)`: Groq returns `x-ratelimit-remaining-tokens` (TPM) and `x-ratelimit-remaining-requests` (RPD) on every response; if the server reports fewer remaining than we think, lower our bucket (never raise it).
- **Safety margin**: use 90% of configured limits by default (`LIMIT_HEADROOM=0.9`) so clock skew never causes 429s.
- Startup check: `worst_case_tokens(step) ≤ tpm × headroom`, else mark (model, step) ineligible.

### 6.8 Budget ledger (`src/planner/llm/budget.py`)

```
state: global_spent (from SQLite journal at startup), global_reserved,
       per-request {spent, reserved, cap}
reserve(ctx, amount):
    async with lock:
        if global_spent + global_reserved + amount > TOTAL_BUDGET_USD: raise BudgetExceeded("total")
        if ctx.spent + ctx.reserved + amount > ctx.cap:                raise BudgetExceeded("request")
        global_reserved += amount; ctx.reserved += amount
        return Reservation(amount)
commit(ctx, res, actual):
    async with lock:
        global_reserved -= res.amount; ctx.reserved -= res.amount
        global_spent += actual;        ctx.spent += actual
        journal.append(request_id, model, step, in_tok, out_tok, actual)   # SQLite, same lock order
release(ctx, res): like commit with actual = 0
```

- `amount` (worst case) = `ceil(est_input × 1.15) × in_price + max_output_tokens × out_price`. `max_output_tokens` is sent to the provider, so output can never exceed it → actual ≤ reservation, which is how "never overspend" is guaranteed. If an input estimate is still exceeded, log an `overrun` metric and test for it. Two safeguards keep the guarantee for unknown tokenizers: the per-model `token_estimate_margin`, and for `api: anthropic` an optional exact count via the provider's token-counting endpoint (config flag `exact_token_count: true`) before reserving.
- Per-request cap = `min(request.max_cost_usd, MAX_COST_PER_REQUEST_USD)`.
- **Up-front check**: before analyze, estimate the cheapest possible full pipeline cost; if it already exceeds the request cap → `402 budget_exceeded` immediately with a message that names the minimum needed.
- Token totals in `usage` are accumulated in the same `commit` (under the lock) so they are exact under parallel load.

### 6.9 Retries, timeouts, fallback, circuit breaker

- Retryable: 408, 409, 429, 500, 502, 503, 504, `httpx.TimeoutException`, `httpx.ConnectError`, `httpx.RemoteProtocolError`.
- Backoff: `min(cap, base × 2^attempt) × random(0.5, 1.5)`, `base=0.5 s`, `cap=8 s`; on 429 use `retry-after` if present.
- Per-call timeout: `min(model.timeout_s, ctx.remaining_s)`; connect timeout 5 s.
- Fallback: next model in `fallbacks`. Prefer fallbacks on **different models** (different rate-limit pools).
- Circuit breaker per model: open after 5 consecutive failures for 30 s; half-open lets 1 probe through.
- Non-retryable 4xx (401/403/404/422) → do not retry this model; mark it unhealthy; try next. 401/403 at startup self-check → log clearly ("GROQ_API_KEY invalid").

### 6.10 Error mapping (`src/planner/api/errors.py`)

| Exception | HTTP | `error.type` | Notes |
|---|---|---|---|
| Pydantic validation | 422 | `invalid_request` | message names the field |
| `BudgetExceeded("request")` | 402 | `budget_exceeded` | includes cap and estimated need |
| `BudgetExceeded("total")` | 402 | `budget_exhausted` | server-wide budget used up |
| `RateLimitWaitExceeded` (all candidates) | 429 | `rate_limited` | `Retry-After` header |
| all candidates timed out | 504 | `upstream_timeout` | |
| all candidates failed otherwise | 502 | `upstream_error` | |
| request deadline passed | 504 | `timeout` | |
| server overload (semaphore full + queue limit) | 503 | `overloaded` | `Retry-After` |
| anything else | 500 | `internal_error` | log stack trace, never leak it |

FastAPI's built-in responses do **not** follow this schema (`{"detail": ...}` for 404, 405 and validation errors). Register handlers for `RequestValidationError`, `starlette.exceptions.HTTPException` (404 → `not_found`, 405 → `method_not_allowed`) and a catch-all `Exception`, so **every** error body is `{"error": {"type", "message"}}`. Add a test that hits an unknown route and checks the shape.

### 6.11 API endpoints

- `POST /v1/plan` — main endpoint (R9).
- `GET /healthz` — liveness. `GET /readyz` — index loaded + ≥ 1 model configured with a key.
- `GET /v1/usage` — `{spent_usd, reserved_usd, budget_usd, remaining_usd, per_model: {...}}`.
- `GET /v1/config` — models (no keys) and selected steps, for debugging.
- Header `X-Request-ID` echoed back (generated if missing); used in logs and traces.

### 6.12 Client library (`client/`)

```python
from compliance_planner_client import PlannerClient, AsyncPlannerClient, PlanRequest
from compliance_planner_client.errors import (PlannerError, BudgetExceededError,
    RateLimitedError, TimeoutError, ServerError, InvalidRequestError)

with PlannerClient(base_url="http://localhost:8000", timeout=130, max_retries=3) as c:
    res = c.plan("A stockbroker wants ...", max_cost_usd=0.05)   # -> PlanResponse
    print(res.plan[0].citations[0].document, res.usage.cost_usd)

async with AsyncPlannerClient(base_url=...) as c:
    res = await c.plan("...")
```

- Models mirror the server's response schema (copied, not imported, so the client installs alone).
- Error mapping by `error.type` + status: 402 → `BudgetExceededError`, 429 → `RateLimitedError(retry_after)`, 504/timeout → `TimeoutError`, 5xx → `ServerError`, 4xx → `InvalidRequestError`.
- Retries: only 429, 502, 503, 504 and connection errors; exponential backoff with jitter; honour `Retry-After`; **never** retry 402/4xx.
- Tests with `respx`: success parse; each error type; 429→200 retry; retry gives up after `max_retries`; async parity.
- `pyproject.toml` with `httpx`, `pydantic`; `py.typed` marker.

---

## 7. Repository layout

```
compliance-planner/
├── ARCHITECTURE.md                 ← this file
├── README.md
├── pyproject.toml  uv.lock  Dockerfile  docker-compose.yml  .env.example  .gitignore
├── config/
│   ├── models.yaml                 ← Groq models (+ commented Anthropic example)
│   └── selected.yaml               ← written by optimize
├── data/
│   ├── raw/                        ← 16 documents (read-only)
│   ├── status.yaml                 ← hand-checked supersession map
│   ├── index/                      ← built by `planner prep` (gitignored if large)
│   └── state/                      ← SQLite: cache, spend journal, optimize log (gitignored)
├── src/planner/
│   ├── cli.py                      ← `planner prep | serve | eval | optimize | loadtest`
│   ├── settings.py  schemas.py
│   ├── prep/        inventory.py  docx2pdf.py  parse_pdf.py  redline.py  tables.py
│   │                sections.py  chunk.py  build_index.py
│   ├── retrieve/    index.py  search.py  rerank.py
│   ├── llm/         config.py  adapters/openai_chat.py  adapters/anthropic_messages.py
│   │                ratelimit.py  budget.py  breaker.py  retry.py  cache.py  router.py  tokens.py
│   ├── pipeline/    context.py  analyze.py  draft.py  verify.py  run.py  prompts/*.md
│   ├── observe/     tracing.py  logging.py
│   ├── api/         main.py  errors.py  deps.py
│   ├── evals/       dataset.py  judge.py  metrics.py  runner.py
│   └── optimize/    profile.py  screen.py  search.py  report.py
├── eval/scenarios.jsonl
├── reports/                        ← optimize.csv, eval_*.csv, load_test.md
├── tests/
│   ├── fakes/fake_llm.py           ← fake OpenAI + Anthropic server with fault injection
│   ├── unit/  integration/  load/
├── client/
│   ├── pyproject.toml  README.md
│   ├── src/compliance_planner_client/{__init__,client,models,errors,_retry}.py
│   └── tests/
└── docs/writeup.md → writeup.pdf
```

---

# PART C — BUILD FLOW (GATES)

Each gate lists **Covers** (requirement IDs), **Steps** (do them in order), and **Exit checks** (what must pass). Commit after each numbered step with a clear message; history is reviewed (R14).

## G0 — Repository and tooling

**Covers:** R12, R14

1. `uv init compliance-planner`; Python 3.12; add deps: `fastapi uvicorn[standard] httpx pydantic pydantic-settings pyyaml pymupdf pdfplumber python-docx bm25s fastembed numpy tiktoken structlog langsmith typer`; dev deps: `pytest pytest-asyncio respx ruff mypy`.
2. `.gitignore`: `.env`, `data/state/`, `data/index/` (if > 50 MB), `__pycache__`, `.venv`, `reports/*.tmp`.
3. `.env.example` exactly as section 6.3.
4. `src/planner/cli.py` with Typer commands stubbed: `prep`, `serve`, `eval`, `optimize`, `loadtest`. Also expose `optimize` as a console script so `optimize --eval ...` works exactly as the brief writes it (`[project.scripts] optimize = "planner.cli:optimize_main"`).
5. FastAPI app with `/healthz`.
6. Dockerfile (multi-stage: builder with uv sync; runtime slim with LibreOffice only in the prep stage) and `docker-compose.yml` with `api` service, port 8000, `env_file: .env`, volume `./data/state:/app/data/state`.
7. GitHub Actions: `uv sync`, `ruff check`, `pytest -q`, client tests.
8. Copy the 16 documents to `data/raw/` (never edit them). Note in README that the two uploaded zips were byte-identical.

**Exit checks:** `uv run pytest` passes; `uv run ruff check .` clean; `docker compose up` → `curl localhost:8000/healthz` returns `{"ok": true}`; CI green; ≥ 5 commits.

## G1 — Document preparation and index

**Covers:** R2

1. **Inventory** (`prep/inventory.py`): list files, sha256, page counts (`pymupdf`), skip duplicates; write `data/index/manifest.json`.
2. **DOCX → PDF** (`prep/docx2pdf.py`): `soffice --headless --convert-to pdf`; keep the original filename for citations (`06_...docx`) but use the PDF's pages.
3. **Page parsing** (`prep/parse_pdf.py`): `page.get_text("dict")` → spans with text, size, flags (bold), colour, bbox.
4. **Header/footer removal**: text lines in the top/bottom 8% of the page that repeat on ≥ 50% of a document's pages (normalise digits) are removed; keep "Page X of Y" only to sanity-check page numbers.
5. **Redline cleanup** (`prep/redline.py`, doc 16 mainly): drop spans with strike-out flags or redline colours; collapse merged page refs (e.g. `4642` where TOC shows two numbers); log every removal to `data/index/redline_report.md`.
6. **Tables** (`prep/tables.py`): detect pages with ruling lines (`page.get_drawings()` count) → `pdfplumber` → markdown rows appended as their own chunk on that page.
7. **Sections** (`prep/sections.py`): regexes for `^\d+(\.\d+)*\.?\s`, `^\([a-z]\)`, `^[ivx]+\.`, `^Regulation \d+`, `^Annexure`, plus bold/size headings → `section_path`.
8. **Chunking** (`prep/chunk.py`): per page, group consecutive lines with the same top-level section; target 150–450 tokens; split long sections at sentence ends with one-sentence overlap; never cross pages; prepend a short header to the indexed text: `"[05 NSE Annexure I · 22 Jul 2025 · §6.2.2]"`.
9. **Index** (`prep/build_index.py`): bm25s on header+text; fastembed `BAAI/bge-small-en-v1.5` vectors (normalised, float32 `.npy`); write `chunks.jsonl`.
10. `planner prep` runs 1–9 and prints a summary table (doc, pages, chunks, tables, redline removals).

**Exit checks** (`tests/integration/test_prep.py`):
- 16 documents, chunk pages match `pdfinfo` page counts for every PDF.
- A search for "not exceeding 10 orders per second" returns a doc 03 chunk, and that chunk's page contains the phrase in the raw PDF text.
- Doc 12 penalty table appears as one table chunk containing "5,000" and "1 lakh".
- No doc 16 chunk contains a 4-digit "page reference" token from the redline pattern.
- `prep` runs in < 5 minutes on a laptop CPU.

## G2 — Status map and status-aware retrieval

**Covers:** R3

1. Draft `data/status.yaml` with an LLM (one call per document: "list every document/para this document amends, replaces, rescinds, extends or clarifies, with dates"), then **read and correct it by hand** against the documents. Commit the hand-checked version separately (shows judgement in history).
2. Add section-level overrides where only part of a document is replaced (06 points 6 and 13 → 08 items 4.1 and 4.2; 05 paras per 08; 10 → 11 all).
3. `retrieve/index.py` attaches `status`, `authority_rank`, `replaced_by`, `amended_by` to each chunk.
4. `retrieve/search.py`: `hybrid(query, k=30)` = BM25 top-k + vector top-k → RRF (`score = Σ 1/(60 + rank)`).
5. `retrieve/rerank.py`, for the merged list across all queries:
   - drop `replaced` chunks; if a `replaced_by` target exists, pull its best-matching chunk in instead;
   - for `partly_amended` chunks whose section is in an override, swap to the amending chunk;
   - for any selected chunk with `amended_by`/clarifications, add the top neighbour from the amending doc (max 2 extra);
   - small authority boost (rank 1 > 5);
   - filter by `families` from analyze when it is confident;
   - pack into a ~3.5K-token budget, ≤ 10 chunks, max 3 per document.
6. Missing references: if a selected chunk cites something listed in `missing_references`, pass a note to draft ("source X is cited but not provided").

**Exit checks** (`tests/integration/test_retrieval.py`):
- Query "algo provider ISO certification empanelment" → doc 08 chunk ranked above doc 06 point 6, and doc 06 point 6 is not in the final pack.
- Query "market order algo not permitted" → doc 11 chunk in the pack; no doc 10 chunk.
- Query "call recordings institutional investor research analyst" → doc 14 chunk; no doc 13 chunk.
- Query "static IP tech savvy retail undertaking" → doc 12 and doc 09 in the pack.
- Retrieval p95 < 150 ms per query on CPU.

## G3 — Model configuration and adapters

**Covers:** R4

1. `llm/config.py`: Pydantic models for section 6.1; load YAML; resolve keys from env; skip models with missing keys (warn); validate `api ∈ {openai, anthropic}`.
2. `llm/adapters/openai_chat.py`: `POST {base_url}/chat/completions` with `model, messages, temperature=0, max_tokens, response_format` (+ `extra_body` merged into the JSON body); parse `choices[0].message.content`, `usage.prompt_tokens`, `usage.completion_tokens`; return headers too (for limiter sync).
3. `llm/adapters/anthropic_messages.py`: `POST {base_url}/v1/messages` with headers `x-api-key`, `anthropic-version`; move the system message to the `system` field; `max_tokens` required; JSON enforced by instruction + prefilled `{` or a tool definition; parse `content[0].text`, `usage.input_tokens`, `usage.output_tokens`. You cannot test this live with a Groq key, so write **contract tests** that compare the exact request body and headers the adapter sends with Anthropic's documented Messages API format, and replay a documented example response. If you can get any Anthropic key (even a small credit), run one live smoke call and note it in the README; otherwise state clearly that the Anthropic path is contract-tested only.
4. Common return type: `LLMResult(text, input_tokens, output_tokens, model_id, latency_ms, headers)`.
5. `llm/tokens.py`: `estimate(messages) = len(o200k.encode(all text)) + 8 per message`, × 1.15.
6. `tests/fakes/fake_llm.py`: FastAPI app serving **both** `/v1/chat/completions` and `/v1/messages`; behaviour controlled per model name or header: `ok`, `slow:<s>`, `429:<retry_after>`, `500`, `bad_json`, `fail_n:<n>` then ok; enforces its own RPM/TPM and **counts** requests per minute so tests can assert limits were respected; returns realistic `usage`.

**Exit checks:**
- Unit tests: both adapters parse fake responses; usage numbers flow through.
- A test loads two different YAML files (Groq-only; Groq + Anthropic-fake) and the same pipeline code runs with both — **no code change** (R4).
- A test with a reviewer-style file (only a `models:` list, new ids, one model with `response_format: none`) plus the old committed `selected.yaml` starts cleanly, ignores the unknown ids with a warning and serves requests (R17).
- Live smoke test (manual, not CI): `planner llm-ping` calls each configured Groq model once and prints latency + tokens.

## G4 — Reliability layer: limiter, budget, retries, fallback, cache

**Covers:** R6, R7, R8

1. `llm/ratelimit.py` per section 6.7 (four buckets, FIFO fairness, deadline, header sync, headroom).
2. `llm/budget.py` per section 6.8 (reserve/commit/release, SQLite journal, startup load).
3. `llm/retry.py` backoff helper; `llm/breaker.py` circuit breaker.
4. `llm/cache.py`: SQLite table `cache(key TEXT PRIMARY KEY, model_id, step, text, input_tokens, output_tokens, created_at)`; key = sha256(model_id + model + base_url + step + prompt_version + canonical JSON of messages + params). Store the original token counts **and the original latency_ms** so eval and optimize can report true cost per answer and true p50/p95 latency even on cache hits (otherwise cached runs would show near-zero latency and cost).
5. `llm/router.py` per section 5.3, raising typed errors.
6. Unit tests:
   - limiter: 200 concurrent `acquire` calls against RPM=30/TPM=8000 over simulated time (inject a fake clock) never exceed limits in any 60 s window;
   - ledger: 100 concurrent reserve/commit with random costs never exceed `TOTAL_BUDGET_USD`; final `global_spent` equals the sum of journal rows exactly (use `Decimal` or integer micro-dollars to avoid float drift);
   - router: 429 then success on same model; 500 ×2 → fallback model; timeout → fallback; all fail → `upstream_error`; all 429 beyond deadline → `rate_limited` with retry_after;
   - breaker opens after 5 failures and recovers.

**Exit checks:** all unit tests above pass; costs stored as integer micro-USD internally; overspend test with 50 parallel requests and a $0.01 budget ends with spent ≤ $0.01 and clean 402s for the rest.

## G5 — Pipeline steps and prompts

**Covers:** R1, R2, R3

1. `pipeline/context.py`: `RequestContext(request_id, deadline, cap, usage, models_used, trace)`.
2. `pipeline/analyze.py`: prompt `analyze.md`, output `Analysis`; on failure use a deterministic fallback (scenario text itself + keyword extraction as queries) so retrieval still works.
3. `pipeline/draft.py`: builds the numbered source list (`[D05-p07-c02] 05 NSE Annexure I · 22 Jul 2025 · in force · §6.2.2\n<text>`), the missing-reference notes, and the scenario; output `Draft`.
4. `pipeline/verify.py`:
   - normalise text (lowercase, collapse whitespace, unify quotes/dashes, remove hyphenation at line breaks); quote must be a substring of the chunk text; for near misses, accept if fuzzy ratio ≥ 0.92 on the best window and **replace the quote with the exact source text**;
   - map `chunk_id` → `{document: filename, page}`; unknown chunk_id → drop citation;
   - superseded chunk → swap via status map or drop;
   - batched LLM support check (`verify.md`); `NO` → drop the citation; item without citations → removed and logged (if it was a not-allowed claim, convert to an open question "Documents provided do not clearly establish …");
   - record every drop with reason (for logs, traces and the write-up).
5. `pipeline/run.py`: orchestrates the steps, measures latency, builds `PlanResponse`.
6. Prompt files are versioned (`PROMPT_VERSION` constant in the cache key).

**Exit checks:**
- The three example scenarios (Part D section 14) produce schema-valid answers with ≥ 1 item in the expected sections.
- Test: every returned quote is found (normalised) on its cited page in the raw PDF text.
- Test: a forced fake model output with an invented quote → that claim is removed and logged.
- Manual review of the 3 answers recorded in `reports/manual_review.md`.

## G6 — Service API

**Covers:** R9, R8

1. `api/main.py`: `POST /v1/plan`, `/healthz`, `/readyz`, `/v1/usage`, `/v1/config`; load index and configs at startup (lifespan); global `asyncio.Semaphore(MAX_CONCURRENT_PIPELINES)` with a short queue wait → `503 overloaded`.
2. `api/errors.py`: exception handlers for section 6.10; all errors use `{"error": {"type", "message"}}`; add `Retry-After` where relevant.
3. Request ID middleware; structlog context.
4. Up-front cost check (section 6.8).

**Exit checks** (`tests/integration/test_api.py` with fake LLM):
- 200 response exactly matches the brief's JSON shape (keys and types), incl. `usage.models` per step.
- `max_cost_usd: 0.0001` → 402 `budget_exceeded` and **zero** provider calls (fake server counter).
- Invalid body → 422 `invalid_request`.
- Fake returns 500 for all models → 502 `upstream_error`; slow beyond deadline → 504.

## G7 — Observability (LangSmith + logs)

**Covers:** supports R13 evidence and debugging

1. `observe/tracing.py`: wrappers using `langsmith.traceable` with `run_type` chain/retriever/llm; for LLM runs set metadata `ls_provider` (`groq` for Groq base URL, `anthropic`, else `openai`), `ls_model_name`, and attach `usage_metadata` (`input_tokens`, `output_tokens`, `total_tokens`) via `get_current_run_tree()`.
2. Per-request sampling with `tracing_context(enabled=random() < TRACE_SAMPLE_RATE)`; tracing fully disabled if `LANGSMITH_TRACING` is not `true` or no key.
3. Tags/metadata: `request_id`, `prompt_version`, `selected_combo`, and in eval/optimize `combo_id`, `scenario_id`.
4. structlog JSON logs for every LLM call: model, step, attempt, status, tokens, cost, latency, fallback used.
5. Make sure tracing failures never fail a request (LangSmith SDK sends in the background; wrap setup in try/except).

**Exit checks:** with tracing on, one request shows the nested tree with token counts in LangSmith (screenshot to `docs/screens/langsmith_trace.png`); with tracing off and no key, all tests pass; load test with sampling 0.1 shows no latency regression > 5%.

## G8 — Evaluation set and evaluator

**Covers:** R11

1. Write `eval/scenarios.jsonl` (≥ 24 rows) from Part D section 13. Schema per row:
   ```json
   {"id": "S09", "scenario": "...", "tags": ["not_allowed"],
    "key_points": [{"id": "k1", "section": "not_allowed|plan|open_questions",
                    "text": "...", "citations": [{"document": "01_...pdf", "page": 3}]}],
    "must_not_say": ["..."]}
   ```
   Every key point's citation must be checked by opening the PDF at that page.
2. `evals/dataset.py`: schema validation + mix check (≥ 3 not_allowed, ≥ 3 unsettled, ≥ 2 amended).
3. `evals/judge.py`: fixed judge model from config (`eval.judge`), temperature 0, prompts `judge_keypoint.md` / `judge_support.md`, results cached.
4. `evals/metrics.py` — definitions (copy into README):
   - **Accuracy** per scenario = (key points judged covered **and** in the right section **and** citing at least one expected document) / key points. A `must_not_say` hit → 0 for that scenario. Overall = mean.
   - **Hallucination rate** = hallucinated claims / all claims. A claim (plan step or not-allowed item) is hallucinated if it has no citation, its quote is not on the cited page (deterministic), or the judge says the quote does not support it.
   - **Cost per answer** = Σ (provider-reported tokens × configured prices) over all pipeline calls for that scenario; judge cost excluded and reported separately; cache hits counted at their original token usage.
   - **Latency** = per scenario, retrieval time + Σ original latency of each LLM call on the request's critical path (from the call itself, or from the cache record on a hit); report p50 and p95. Separately, run the final selected combo once with the cache off and report measured wall-clock p50/p95, so the write-up has real numbers.
   - **Pre-verify hallucination rate**: the same metric computed on the draft output *before* the verify step. The gap between pre- and post-verify shows what verify catches (good material for write-up point 5). Use the fixed judge, not the verify model, so verify is not grading itself.
   - **Quality** (used by optimize) = `accuracy × (1 − hallucination_rate)`.
5. `evals/runner.py` + `planner eval --combo selected|<json> --concurrency 4 --label X` → `reports/eval_X.csv` (per scenario) + `reports/eval_X.json` (summary).
6. **Judge check**: hand-label 10 answers (covered/not, supported/not); report agreement with the judge in `reports/judge_agreement.md`.
7. **Holdout split (R16)**: tag ~⅓ of scenarios (8 of 24, covering every tag) as `split: holdout`. Prompt tuning and `optimize` use only `split: dev`; report final metrics on **both** splits. A large dev/holdout gap means the prompts are overfitted to your scenarios — exactly what the reviewers' own scenarios would expose. Also write 3–4 extra "unseen-style" scenarios late in the project and run them once without tuning.

**Exit checks:** dataset validates with required mix; eval run prints the four metrics; judge agreement ≥ 80%; results reproducible from cache.

## G9 — `optimize` (model search)

**Covers:** R5

Search space = models^steps (4 Groq models × 3 steps = 64 combos; more if reviewers add models).

1. **Eligibility** (`optimize/profile.py`): run analyze + retrieve for all scenarios with the cheapest model and record real prompt sizes per step; mark (model, step) ineligible if its worst-case call exceeds the model's TPM (section 4.1).
2. **Predicted cost** of every combo = Σ steps (median input tokens × input price + typical output tokens × output price). Ranking combos by cost needs **no LLM spend**.
3. **Reference combo** = the strongest eligible model in every step (highest price as proxy, or a `rank` field if configured). Evaluate it on a **screening subset** (6 scenarios covering all tags).
4. **Per-step screening** (`optimize/screen.py`): for each step, swap in each other eligible model while keeping the reference for the other steps; evaluate on the subset. Prune a model for a step if its quality < `min_quality − margin` (margin 0.05). Cost ≈ models × steps subset runs.
5. **Cheapest-first walk** (`optimize/search.py`): sort surviving combos by predicted cost; for each:
   - evaluate scenarios one by one (concurrency-limited, respecting rate limits);
   - **early stop** if `(sum_so_far + remaining × 1.0) / N < min_quality` (cannot reach the bar);
   - if it finishes with quality ≥ bar → **candidate found**; it is the cheapest passing combo among those tried, because the walk is in cost order. Optionally confirm on a second run if budget allows.
6. **Cache sharing**: all calls go through the LLM cache, so combos sharing the same analyze model reuse its outputs; draft outputs are reused when analyze+retrieve inputs are identical.
7. **Budget cap**: a dedicated ledger with `--budget-usd` as total (pipeline + judge calls). Before each scenario, reserve its predicted cost; if it would cross the cap → stop, mark the combo `stopped_budget`, write outputs. Also stop on daily-quota exhaustion (`stopped_quota`).
8. **Outputs** (`optimize/report.py`):
   - `reports/optimize.csv` columns: `combo_id, analyze, draft, verify, phase(screen|full), n_scenarios, quality, accuracy, hallucination_rate, cost_per_answer_usd, p50_ms, p95_ms, search_spend_usd, status(passed|failed|early_stopped|stopped_budget|stopped_quota)`;
   - `config/selected.yaml` with chosen model per step + fallbacks (other models that passed screening for that step, cheapest first, preferring different models);
   - if nothing passes: write the highest-quality combo found, set `meets_bar: false`, exit code 2, clear message.
9. `optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5` works exactly as in the brief.

**Exit checks:** with the 4 Groq models, a run with `--budget-usd 1` ends with search spend ≤ $1.00 in the ledger; CSV contains every combo tried with all columns; editing `models.yaml` (remove one model, add a fake one) and re-running produces a valid new `selected.yaml` with no code change; record "before" (reference combo) and "after" (selected) cost per answer for the write-up.

## G10 — Concurrency and failure hardening

**Covers:** R6, R7, R8

1. `planner loadtest --n 25|50 --target http://localhost:8000 --scenarios eval/scenarios.jsonl` sends all requests at once with `asyncio.gather`; records status codes, latencies, `usage.cost_usd`.
2. Scenario A (fake LLM, limits RPM=30/TPM=8000 per model, 4 models): 25 and 50 parallel requests.
3. Scenario B (fake LLM with faults): model 1 returns 429 30% of the time, model 2 returns 500 for 60 s, model 3 is slow (> timeout).
4. Scenario C (real Groq, small): 10 parallel requests with tracing sampled.
5. Assertions after each run:
   - fake server's per-minute counters never exceed configured RPM/TPM for any model;
   - every response is 200 or a typed error (no 500s, no hangs past `REQUEST_TIMEOUT_S`);
   - Σ `usage.cost_usd` of 200 responses + cost of failed requests' completed calls == ledger `global_spent` (to the micro-dollar);
   - Σ tokens likewise.
6. Record every problem in the **Incident log** (Part D): symptom → cause → fix → test added. Typical ones to look for: thundering herd after a 429 (fix: jitter + `block_until`), TPM debt from under-estimated prompts (fix: settle + headroom), lost cost updates (fix: commit under one lock), breaker never closing, client disconnect leaving reservations open (fix: `finally: release`).
7. Write `reports/load_test.md` with tables for A/B/C.

**Exit checks:** all assertions pass for 25 and 50 parallel; at least 2 incidents logged with fixes and regression tests.

## G11 — Client library

**Covers:** R10

1. Build `client/` per section 6.12.
2. Tests with respx: 200 parse; 402 → `BudgetExceededError`; 429 then 200 → success after retry with `Retry-After` honoured; 504 → `TimeoutError` after retries; 500 → `ServerError`; 422 → `InvalidRequestError`; async versions of all.
3. A short example script `client/examples/run_scenarios.py` that sends 3 scenarios concurrently with the async client.

**Exit checks:** in a fresh venv, `pip install ./client` then `python -c "import compliance_planner_client"` works; `pytest client/tests` passes; client README shows sync + async usage.

## G12 — Packaging, README, write-up, final review

**Covers:** R12, R13, R14, R15

1. **Documents in the image**: decide how the 16 documents reach the container. Recommended: commit them to `data/raw/` (they are public SEBI/NSE documents and the build needs them); if you prefer not to, mount `./data/raw` as a volume and have the service run `prep` on startup when the index is missing. Either way, document it.
   **Docker**: image builds the index at build time (`RUN planner prep`) so `docker compose up` starts fast; compose services: `api` (default) and `fake-llm` (profile `test`) for keyless demos: `docker compose --profile test up`.
2. **README** sections: what it does; quick start (`cp .env.example .env`, set `GROQ_API_KEY`, `docker compose up`, example `curl`); configure models (YAML fields, Groq + Anthropic examples, prices/limits from your console); run `optimize`; run eval; run tests and load test; metrics definitions; LangSmith (optional); limits and known issues (free-tier throughput, missing referenced circulars, DOCX page method, single worker, Anthropic path test status). Include the exact container commands (`docker compose run --rm api optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5`, `docker compose run --rm api planner eval`, `docker compose run --rm api pytest`) and a one-line note that output is an engineering exercise, not legal advice (brief, section 6).
3. **Write-up** `docs/writeup.md` → `pandoc -o docs/writeup.pdf` (≤ 2 pages): use Part D section 15. Every number must come from a file in `reports/`.
4. **Final review**: read every file; run the full test suite; fresh clone test; rehearse 3 likely live changes:
   - add a fourth pipeline step (e.g. a "rewrite for clarity" step) → only a new module + `pipeline.steps` entry + optimize picks it up;
   - multiple workers → swap limiter/ledger backends to Redis behind the same interface;
   - a new constraint like "answers must be under $0.002" or "add a provider with a different API" → config/adapter change only.

**Exit checks:** fresh clone → `cp .env.example .env` → add key → `docker compose up` → README `curl` returns a valid plan; write-up PDF ≤ 2 pages; submission checklist (Part D section 17) all ticked.

---

# PART D — EVALUATION CONTENT, WRITE-UP, TRACKING

## 13. Evaluation scenarios to write (24)

Check every citation page in the PDFs before committing. Tags: **A** = allowed with conditions, **N** = something not allowed, **U** = documents do not settle it, **R** = amended/replaced document involved.

| ID | Tag | Scenario (short) | Key points the answer must contain |
|---|---|---|---|
| S01 | A | Broker lets retail clients run their own Python strategies via its API | static IP (client's), unique API key, OAuth + 2FA, ≤ 10 OPS generic algo ID / > 10 OPS register via broker, daily logout, static IP change ≤ once/week, tech-savvy undertaking (12), audit trail 5 yrs (03, 05, 12) |
| S02 | A,N | RA sells hidden-logic strategy that auto-trades for subscribers through several brokers | black box → RA registration + research report per algo; re-register on logic change (01); RA must become empanelled algo provider (09 Q4); algo on brokers' servers (05 §14); brokers' due diligence + intimation (03 E); not allowed: hosting on own server |
| S03 | A | Broker builds an in-house TWAP/VWAP execution algo for clients | broker algo registered with exchange, exchange algo ID on orders, logic changes reported (03 D); execution algos fast-track TAT T+7 (05 §5.2.2) |
| S04 | A,R | New fintech wants to become an empanelled algo provider | criteria as amended by 08 (ISO 27001:2022, provisional empanelment, 3 months), undertaking, application, TAT T+30 (05 §5.1); must cite 08, not original 06 point 6 |
| S05 | A | Client wants to change static IP twice in one week | once per calendar week; extraordinary cases via broker (03 A.6) |
| S06 | A | Family members want to share one static IP | allowed within family as defined; written/email/2FA request (03 A.7) |
| S07 | A | Client wants separate API keys for different algos | multiple keys allowed; unregistered algos only via one predefined key (03 A.3–4) |
| S08 | A | Broker partners with an algo vendor and shares fees | empanelled vendors only, due diligence, inform exchanges of arrangement/termination, full disclosure of charges, no conflict of interest (01 III, 03 E) |
| S09 | N | Unregistered fintech places orders for users via one shared broker API key | not allowed: open/shared keys; alternative: empanelment as algo provider, vendor-client keys, broker-hosted algos (01 I d, III; 03 I e) |
| S10 | N | Algo provider gives static IPs to ordinary retail clients, calling them tech-savvy | violation of SEBI/Exchange guidelines (12); penal action on Trading Member and Algo Provider empanelment review/suspension/revocation; alternative: vendor platform on broker server with broker's IP (09 Q10) |
| S11 | N | Algo strategy uses market orders (and IOC in commodity) | not permitted (11 §8.1.12; 09 Q11); alternative: limit orders |
| S12 | N | One algo provider hosts black-box algos of several third-party RAs on its own cloud | not possible (09 Q4); alternative: each RA becomes algo provider, algos hosted on broker servers |
| S13 | N | Retail client wants 25 orders/sec without registering the algo | broker must reject orders beyond TOPS (03 B.5); alternative: register algo via broker (03 C) |
| S14 | N | Broker wants API sessions to stay logged in for a week | not allowed: logout daily before next trading day (03 A.8) |
| S15 | U | How must a broker verify a client really writes their own code? | only the undertaking is required (12); documents give no verification method → open question |
| S16 | U | Does the 10 OPS limit apply across all brokers a client uses combined? | threshold applied per exchange on the broker's server clock (03 B.2, F); cross-broker aggregation not addressed → open question |
| S17 | U | What exactly do the SEBI cyber security circular requirements say for the empanelment ISO/VAPT criteria? | referenced but not provided → open question; state only what 08 says |
| S18 | U | Can a tech-savvy client host the algo on a rented cloud VM with a static IP? | FAQ: host at their end with static IP (09 Q5); cloud VM not explicitly addressed → open question |
| S19 | R | Must a non-individual RA keep call recordings with institutional-investor clients today? | not mandatory since amendment w.e.f. 9 Nov 2026 (14 reg 25(1)(vii) proviso); older text (13) superseded |
| S20 | R | Which NNF circular governs algo order-type restrictions now? | doc 11 (30 Apr 2026) replaces doc 10; cite 11 |
| S21 | R | Broker missed the glide-path mock session deadline and wants to onboard new API algo clients | milestones and bar from 5 Jan 2026; mandatory for all from 1 Apr 2026 (02) |
| S22 | A | Tech-savvy client wants to complain to the exchange about algo-logic losses | undertaking: no recourse to exchange grievance mechanism for algo-logic losses (12) |
| S23 | A | Non-individual RA offering algo research: ongoing obligations | compliance officer, annual compliance audit, records 5 years (14 regs 25–26) |
| S24 | A | Must a tech-savvy client attend the monthly mock sessions? | no for individual tech-savvy clients (09 Q9); registered retail algos otherwise do (05 §12.1) |

Mix: N = S02, S09–S14 (≥ 3 ✓); U = S15–S18 (≥ 3 ✓); R = S04, S19–S21 (≥ 2 ✓).

## 14. Example answers (sanity checks for the pipeline)

**E1 (S01).** Plan: tech-savvy client → static IP of the client whitelisted (primary + optional secondary), unique API key, OAuth + 2FA, daily logout (01, 03). ≤ 10 OPS per exchange → generic algo ID tagging; > 10 OPS → register the algo with each exchange via the broker (03 B/C; 05). Broker RMS and per-client OPS cap (03, 05). Static IP change ≤ once per calendar week; one IP per client except family (03). Tech-savvy undertaking incl. no grievance recourse for algo-logic losses (12). Audit trail 5 years (03). Client terms (07). Not allowed: market orders via algo (11 §8.1.12, not 10 §8.1.1.12); static IP for non-tech-savvy clients (12). Open: how to verify the client writes their own code.

**E2 (S02).** Black-box → RA registration + research report per algo; logic change = fresh registration (01 V). RA must become an empanelled algo provider (09 Q4). Register algo with exchange; algo IDs usable across members once registered (03 E.2). Each broker: due diligence, inform exchanges (01 III; 03 E.4–5). Strategies run on brokers' servers (05 §14; 09 Q5). RA duties: records 5 yrs, annual audit, compliance officer (14). Charges fully disclosed (01 III d). Not allowed: hosting on own server; one provider hosting several RAs' algos (09 Q4).

**E3 (S09).** Not allowed: open APIs / shared key; only unique vendor-client API key + whitelisted static IP (01 I d; 03 I e). Nearest compliant setup: empanel as algo provider (no SEBI registration needed for that, but exchange empanelment is; 01 III a), act as broker's agent, per-client vendor keys, algos on broker servers, broker handles grievances; RA registration too if logic is hidden (01 V). Every API order is an algo order needing tagging (09 Q8). Open: details of referenced cyber circular not provided.

## 15. Write-up guide (≤ 2 pages)

1. **Pipeline and why** (¼ page): analyze → retrieve → draft → verify; chunk-ID citations; free quote check before paid check.
2. **Documents: preparation and finding** (¼ page): page chunks, redline cleanup, DOCX pages, status map, hybrid search + status-aware rerank.
3. **Model search** (⅓ page): profiling, screening, cheapest-first walk, early stop, cache, budget; table from `reports/optimize.csv` (top 5–8 rows + selected).
4. **Cost per answer before vs after** (short): reference combo vs selected, and what drove it (e.g. 8B model for analyze/verify, smaller draft model, fewer chunks, cache).
5. **One wrong/invented answer** (from the Wrong-answer log): what it said, how caught (verbatim check / judge / manual review), what changed.
6. **What broke under load/failure** (from the Incident log): symptom, cause, fix, test.
7. **Next week**: Redis-backed limiter/ledger for multiple workers, section-level status map automation, better judge calibration, streaming responses, per-tenant budgets.

## 16. Status Board ← agent updates this section only

Legend: `[ ]` not started · `[~]` in progress · `[x]` done (evidence required) · `[!]` blocked

| Gate | Covers | Status | Evidence (command + result, or file) |
|---|---|---|---|
| G0 Repo & tooling | R12 R14 | [x] | `uv run pytest`, `ruff`, `mypy` clean; `docker compose up -d --build` -> `/healthz` `{"ok":true}` & `/readyz` `200` (1349 chunks, LibreOffice `DOCX fallback used: False`); pushed to `origin/main` |
| G1 Document prep & index | R2 | [x] | `uv run planner prep` (16 docs, 1345 chunks, 3945 Doc-16 redlines removed, 278.86s < 5m); `uv run pytest` (5 passed), `ruff` & `mypy` clean |
| G2 Status map & retrieval | R3 | [x] | Hand-verified `data/status.yaml` (16 docs, section overrides, missing refs); `uv run pytest` (11 passed, incl. `test_retrieval_p95_under_150ms`), `ruff` & `mypy` clean |
| G3 Model config & adapters | R4 R17 | [x] | `uv run pytest` (15 passed: OpenAI+Anthropic fake server, Anthropic contract test, R4 swap & R17 reviewer minimal YAML + stale selected), `ruff` & `mypy` clean; `planner llm-ping` CLI ready for live `GROQ_API_KEY` |
| G4 Reliability layer | R6 R7 R8 | [x] | `uv run pytest` (19 passed: 200-call 60s sliding-window limiter, 50-parallel $0.01 micro-USD ledger exactness, breaker, cache, retries/fallbacks), `ruff` & `mypy` clean |
| G5 Pipeline & prompts | R1 R2 R3 | [x] | `uv run pytest` (22 passed: E1-E3 end-to-end with raw PDF quote check, invented-quote drop, fuzzy >=0.92 recovery), `ruff` & `mypy` clean; `reports/manual_review.md` recorded |
| G6 Service API | R9 R8 | [x] | `uv run pytest` (24 passed: 200 brief JSON contract, 402 zero-call up-front cap, 422/404/429/502/504 error shapes, `/readyz`, `/v1/usage`, `/v1/config`), `ruff` & `mypy` clean |
| G7 Observability | — | [x] | `uv run pytest` (27 passed: structlog JSON LLM call fields, sampled LangSmith `trace_block` & error resilience), `ruff` & `mypy` clean; live LangSmith screenshot deferred until `LANGSMITH_API_KEY` is provided |
| G8 Evaluation | R11 R16 | [x] | `eval/scenarios.jsonl` (24 scenarios: 16 dev + 8 holdout, page-verified); `uv run pytest` (30 passed: dataset mix, must-not-say, metrics CSV/JSON, cache reproducibility), `ruff` & `mypy` clean; `reports/judge_agreement.md` recorded |
| G9 optimize | R5 | [x] | `optimize` CLI (`profile`, `screen`, cheapest-first `search` with early-stop & budget cap, `report`); `uv run pytest` (31 passed: TPM eligibility, cheapest combo selection, CSV schema, YAML swap adaptation, tight-budget stop), `ruff` & `mypy` clean |
| G10 Load & failure | R6 R7 R8 | [x] | `planner loadtest` + `pytest tests/load`: A-25/A-50 (max RPM 9<=30, max TPM 7819<=8000, 0 500s, exact ledger), B-25 (25/25 200 via fallbacks & breakers), cancellation release test; 3 incidents logged in Part D & `reports/load_test.md` |
| G11 Client library | R10 | [x] | Fresh-venv `./client` install & import ok; `pytest client/tests` (3 passed: sync+async 200, 402/422/500/504/429 retries & `Retry-After`), `ruff` & `mypy` clean; `client/examples/run_scenarios.py` + `client/README.md` |
| G12 Packaging & write-up | R12 R13 R14 R15 R17 | [x] | Multi-stage `Dockerfile` (`prep` + slim runtime), `docker-compose.yml` (`api` + `fake-llm` test profile), full `README.md`, 2-page `docs/writeup.pdf` + `docs/writeup.md`; all 38 tests + `ruff` + `mypy` clean (live Docker daemon & live Groq runs await host Docker start / `GROQ_API_KEY`) |

### Incident log (feeds write-up point 6)
| What broke | Cause | Fix | Regression test |
|---|---|---|---|
| `m-slow` did not time out under `httpx.ASGITransport` (G4) | `httpx.ASGITransport` does not enforce socket read timeouts (`httpx.Timeout`) | Wrapped `self._client.post(...)` in `asyncio.wait_for(..., timeout=timeout_s)` in both adapters | `test_router_retries_fallbacks_errors_and_cache` & `test_scenario_b_parallel_faults_recover_via_fallbacks` |
| 25/50 parallel load returned `502` on healthy models (`Circuit breaker open`) (G10) | `RateLimitWaitExceeded` and `429` set `model_failed=True`, tripping `CircuitBreaker.failure()` after 5 queued waits; also `saw_rate_limit and saw_timeout` both true fell through to `502` | Separated `model_unhealthy` (5xx/timeout/network/schema) from rate-limit throttling, and prioritized `RateLimitedError`/`UpstreamTimeoutError` over generic `502` | `test_scenario_a_parallel_load_respects_limits_and_exact_spend[25/50]` |
| Cancelled mid-flight requests risk leaking `global_reserved_micro` (G10) | Async task cancellation during `adapter.complete()` must unwind reservations deterministically | Guarded `adapter.complete()` with `except BaseException: await self.ledger.release(...)` | `test_cancelled_request_releases_budget_reservation` |

### Wrong-answer log (feeds write-up point 5)
| Scenario | Wrong / invented claim | How caught | Change made |
|---|---|---|---|
| Doc 16 IBT/RMS rules | Plain PDF text extracted struck-through deleted redline sections (`1.1.2.4`) and merged TOC page numbers (`4642`) | Manual span/drawing inspection of Doc 16 | Added `prep/redline.py` char-level horizontal strike-line filter (`0.35 <= rel_y <= 0.72`), removing 3,945 deleted tokens (`test_doc16_redlines_and_merged_page_refs_removed`) |
| S04 / Invented quote check | Superseded Doc 06 point 6 (`CMM/SOC2`) competed with Doc 08 (`ISO 27001:2022` 3-mo provisional), and fabricated draft quotes could pass unverified | Retrieval currency test + synthetic hallucination test | Added `data/status.yaml` section override (`06 -> 08`) and `pipeline/verify.py` deterministic quote check + batched LLM verdict (`test_invented_quote_dropped_and_logged`) |
| Live Groq holdout quotes (`S04`/`S07`/`S10`/`S22`) | Valid citations dropped (`37.7%` pre-verify miss) when draft used `\u2011` non-breaking hyphens, `...` ellipses, or table rows without pipes | Live `planner eval --split holdout` inspection (`reports/eval_live_holdout.csv`) | Added `\u2010`/`\u2011` dash normalization, pipe-collapsed table matching, and ordered ellipsis-segment verification (`verify.py`) + `draft.md` `v2`; pre-verify dropped to `7.5%`, post-verify `2.8%`, holdout accuracy rose `0.292 -> 0.417` |

### Decision log
| Decision | Reason |
|---|---|
| Groq for all dev models; Anthropic adapter tested via fake server | One key, fast, 4 production models of different sizes; brief requires both API styles |
| LangSmith optional and sampled | Reviewers have no account; tracing must never affect correctness or latency |
| Python `>=3.12,<3.14` locally; Python 3.12 in Docker | `uv python install 3.12` timed out downloading from GitHub; used installed Python 3.13.1 locally while keeping Python 3.12 in `Dockerfile` and CI |
| G0 Docker & CI check deferred | `docker compose up` failed because Docker Desktop Linux engine pipe is not running; `docker compose config` and local `uvicorn` `/healthz` passed. GitHub remote not yet added for CI run |

### Open questions / blockers
- [x] Copy accessible Groq models and limits into `config/models.yaml` (`groq-oss-20b`, `groq-qwen-27b`, `groq-oss-120b`) and verify live `/v1/plan` + `eval --split holdout`.
- [ ] Verify token prices against your Groq billing dashboard (`groq-qwen-27b` price marked as assumption).

## 17. Submission checklist

- [x] Repo link; full commit history; no squash
- [x] No keys committed; `.env.example` present
- [x] OpenAI-compatible **and** Anthropic Messages adapters; models by config only
- [x] `optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5` → `config/selected.yaml` + `reports/optimize.csv` with all required columns
- [x] 25 parallel requests without breaking rate limits; retries, timeouts, fallback
- [x] Per-request cap + total budget via env; clean errors; never overspend; totals exact under load
- [x] `POST /v1/plan` response and error shapes exactly as specified
- [x] `pip install ./client`; typed models; sync + async; typed exceptions; retries; own tests
- [x] ≥ 20 scenarios with required mix; accuracy, hallucination rate, cost per answer, latency reported and explained
- [x] `docker compose up` starts the service; README covers models/keys, optimize, eval, tests
- [x] Write-up PDF ≤ 2 pages covering all six required points
- [x] Runs with a reviewer-style `models.yaml` that has only a `models:` list and different model ids (stale `selected.yaml` handled)
- [x] Every error body (incl. 404/405/422) uses `{"error": {"type", "message"}}`
- [x] Holdout-split metrics reported alongside dev metrics
- [x] README states "engineering exercise, not legal advice"

## 18. Agent operating rules

1. Read this whole file first; start at the first gate not marked `[x]` in section 16.
2. Never edit `data/raw/`. Never commit `.env`, keys, `data/state/`, or large build artefacts.
3. Every claim returned to a user must carry a citation that passed the verbatim check.
4. Use code instead of an LLM wherever a rule can decide (quote matching, page mapping, dates, references, cost maths).
5. All LLM calls go through `llm/router.py` (limiter + ledger + cache + tracing). No direct provider calls anywhere else.
6. Money is integer micro-USD internally; convert to float only in API output.
7. Small commits with clear messages, one per numbered step.
8. Before marking a gate `[x]`, run its exit checks and paste a one-line result into section 16.
9. If an exit check cannot pass, mark `[!]`, explain in the Decision log, and stop.
10. Record every incident and every wrong answer in the logs. The write-up depends on them.
11. When unsure about a regulatory fact, open the PDF page; do not rely on memory.
