"""Integration tests for Gate G5 pipeline (analyze -> retrieve -> draft -> verify)."""

from __future__ import annotations

import json
from pathlib import Path

import docx
import httpx
import pymupdf
import pytest

from planner.llm.budget import BudgetLedger
from planner.llm.cache import LLMCache
from planner.llm.config import ModelConfig, PricePerMillionTokens, RateLimits, SelectedStepConfig
from planner.llm.router import LLMRouter
from planner.pipeline.context import RequestContext
from planner.pipeline.run import run_plan_pipeline
from planner.pipeline.verify import match_quote_in_chunk, normalize_quote_text, run_verify
from planner.prep.build_index import run_prep
from planner.retrieve import RetrievalIndex, load_retrieval_index
from planner.schemas import Draft, DraftCitation, DraftNotAllowed, DraftPlanItem
from tests.fakes.fake_llm import FakeLLMState, create_fake_llm_app

INDEX_DIR = Path("data/index")
RAW_DIR = Path("data/raw")
STATUS_PATH = Path("data/status.yaml")

EXAMPLE_SCENARIOS = [
    (
        "E1",
        "A stockbroker wants to let its retail clients run their own Python strategies "
        "through its trading API. What must it do?",
    ),
    (
        "E2",
        "A research analyst wants to sell a strategy whose logic is hidden from subscribers "
        "and that places orders for them automatically, through several brokers. "
        "How can this be done compliantly?",
    ),
    (
        "E3",
        "A fintech app with no SEBI registration wants to place orders for its users "
        "through a broker's API using one shared API key. Is this possible, and if not, "
        "what is the nearest compliant setup?",
    ),
]


@pytest.fixture(scope="module")
def retrieval_index() -> RetrievalIndex:
    if not (INDEX_DIR / "chunks.jsonl").exists():
        run_prep(raw_dir=RAW_DIR, index_dir=INDEX_DIR, status_path=STATUS_PATH)
    return load_retrieval_index(index_dir=INDEX_DIR, status_path=STATUS_PATH)


def _raw_doc_page_text(filename: str, page: int) -> str:
    path = RAW_DIR / filename
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as pdf:
            return normalize_quote_text(pdf[page - 1].get_text("text"))
    doc = docx.Document(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    return normalize_quote_text(" ".join(parts))


@pytest.mark.asyncio
async def test_three_example_scenarios_end_to_end_and_quotes_in_raw_docs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retrieval_index: RetrievalIndex,
) -> None:
    monkeypatch.setenv("FAKE_G5_KEY", "k")
    models = {
        "fast": ModelConfig(
            id="fast",
            api="openai",
            base_url="http://fake-llm/v1",
            api_key_env="FAKE_G5_KEY",
            model="fast-ok",
            price_per_million_tokens=PricePerMillionTokens(input=0.1, output=0.2),
            limits=RateLimits(requests_per_minute=200, tokens_per_minute=200_000),
        )
    }
    steps_cfg = {
        "analyze": SelectedStepConfig(model="fast"),
        "draft": SelectedStepConfig(model="fast"),
        "verify": SelectedStepConfig(model="fast"),
    }
    fake_app = create_fake_llm_app()
    transport = httpx.ASGITransport(app=fake_app)
    ledger = BudgetLedger(tmp_path / "ledger.db", total_budget_usd=5.0)
    cache = LLMCache(tmp_path / "cache.db")

    try:
        async with httpx.AsyncClient(transport=transport) as client:
            router = LLMRouter(models=models, client=client, ledger=ledger, cache=cache)
            for label, scenario in EXAMPLE_SCENARIOS:
                ctx = RequestContext.create(request_id=f"g5-{label}", cap_usd=0.5, timeout_s=30.0)
                result = await run_plan_pipeline(
                    scenario=scenario,
                    index=retrieval_index,
                    router=router,
                    steps_cfg=steps_cfg,
                    ctx=ctx,
                )
                resp = result.response
                assert len(resp.plan) >= 1, f"{label} missing plan items"
                assert len(resp.open_questions) >= 1, f"{label} missing open_questions"
                assert len(resp.usage.models) == 3

                for item in resp.plan:
                    assert item.citations
                    for cit in item.citations:
                        raw_txt = _raw_doc_page_text(cit.document, cit.page)
                        assert normalize_quote_text(cit.quote) in raw_txt, (
                            f"Quote not on raw {cit.document} p.{cit.page}: {cit.quote!r}"
                        )
                for na in resp.not_allowed:
                    assert na.citations
                    for cit in na.citations:
                        raw_txt = _raw_doc_page_text(cit.document, cit.page)
                        assert normalize_quote_text(cit.quote) in raw_txt
    finally:
        cache.close()
        ledger.close()


@pytest.mark.asyncio
async def test_invented_quote_dropped_and_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retrieval_index: RetrievalIndex,
) -> None:
    monkeypatch.setenv("FAKE_G5_KEY", "k")
    models = {
        "fast": ModelConfig(
            id="fast",
            api="openai",
            base_url="http://fake-llm/v1",
            api_key_env="FAKE_G5_KEY",
            model="fast-ok",
            price_per_million_tokens=PricePerMillionTokens(input=0.1, output=0.2),
            limits=RateLimits(requests_per_minute=200, tokens_per_minute=200_000),
        )
    }
    ledger = BudgetLedger(tmp_path / "ledger.db", total_budget_usd=5.0)
    fake_app = create_fake_llm_app(FakeLLMState())
    transport = httpx.ASGITransport(app=fake_app)

    # Pick a real chunk from doc 03
    real_chunk = next(c for c in retrieval_index.chunks if c.doc_id == "03" and not c.is_table)
    real_quote = " ".join(real_chunk.text.split()[:6])

    bad_draft = Draft(
        plan=[
            DraftPlanItem(
                step="Valid step backed by real quote",
                why="Grounded in doc 03.",
                citations=[DraftCitation(chunk_id=real_chunk.chunk_id, quote=real_quote)],
            ),
            DraftPlanItem(
                step="Hallucinated step with invented quote",
                why="Made up claim.",
                citations=[
                    DraftCitation(
                        chunk_id=real_chunk.chunk_id,
                        quote="completely invented regulatory text never written anywhere",
                    )
                ],
            ),
        ],
        not_allowed=[
            DraftNotAllowed(
                what="Hallucinated restriction",
                alternative="Some alternative",
                citations=[
                    DraftCitation(chunk_id="D99-p99-c99", quote="unknown chunk citation")
                ],
            )
        ],
        open_questions=[],
    )

    try:
        async with httpx.AsyncClient(transport=transport) as client:
            router = LLMRouter(models=models, client=client, ledger=ledger, cache=None)
            ctx = RequestContext.create(request_id="g5-halluc", cap_usd=0.5, timeout_s=30.0)
            vres = await run_verify(
                draft=bad_draft,
                index=retrieval_index,
                retrieved_chunks=[real_chunk],
                router=router,
                ctx=ctx,
                candidates=["fast"],
            )
        assert len(vres.plan) == 1
        assert vres.plan[0].step == "Valid step backed by real quote"
        assert len(vres.not_allowed) == 0
        # Unsupported not_allowed claim is safely converted into an open question
        assert len(vres.open_questions) == 1
        reasons = {d.reason for d in vres.drops}
        assert "quote_not_in_chunk" in reasons
        assert "unknown_chunk_id" in reasons
    finally:
        ledger.close()


def test_fuzzy_quote_recovery_replaces_with_exact_source_text() -> None:
    src = "Brokers shall ensure all API orders are tagged with a unique exchange algo ID."
    near_miss = "Brokers shall ensure all API orders are taggd with a unique exchange algo ID."
    recovered = match_quote_in_chunk(near_miss, src)
    assert recovered is not None
    assert "tagged" in recovered
    assert normalize_quote_text(recovered) in normalize_quote_text(src)
    # Verify JSON serializability of chunks wasn't altered
    assert json.dumps({"recovered": recovered})


def test_quote_matcher_handles_nonbreaking_hyphen_ellipsis_and_tables() -> None:
    chunk_text = (
        "Trading Members and Algo Providers must not, under any circumstances, provide Static IP "
        "access to retail clients who do not fall under the category of "
        "\u2018Tech-savvy Retail Investors\u2019."
    )
    nb_ellipsis = (
        "Trading Members and Algo Providers must not ... provide Static IP access to retail "
        "clients who do not fall under the category of \u2018Tech\u2011savvy Retail Investors\u2019"
    )
    matched = match_quote_in_chunk(nb_ellipsis, chunk_text)
    assert matched is not None
    assert "Tech-savvy Retail Investors" in matched

    # Fabricated ellipsis segment must still be rejected
    assert (
        match_quote_in_chunk(
            "Trading Members and Algo Providers ... invented penalty clause",
            chunk_text,
        )
        is None
    )

    table_chunk = (
        "| Undertaking not obtained by Trading Member | Rs. 5,000/- per client | 2nd time |"
    )
    assert (
        match_quote_in_chunk(
            "Undertaking not obtained by Trading Member Rs. 5,000/- per client",
            table_chunk,
        )
        is not None
    )
