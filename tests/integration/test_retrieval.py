"""Integration tests for Gate G2 status-aware hybrid retrieval."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from planner.prep.build_index import run_prep
from planner.retrieve import RetrievalIndex, load_retrieval_index, retrieve_for_queries

INDEX_DIR = Path("data/index")
RAW_DIR = Path("data/raw")
STATUS_PATH = Path("data/status.yaml")


@pytest.fixture(scope="module")
def retrieval_index() -> RetrievalIndex:
    if not (INDEX_DIR / "chunks.jsonl").exists():
        run_prep(raw_dir=RAW_DIR, index_dir=INDEX_DIR, status_path=STATUS_PATH)
    return load_retrieval_index(index_dir=INDEX_DIR, status_path=STATUS_PATH)


def test_iso_empanelment_prefers_doc08_over_doc06(retrieval_index: RetrievalIndex) -> None:
    pack = retrieve_for_queries(
        retrieval_index, ["algo provider ISO certification empanelment"]
    )
    chunk_ids = [c.chunk_id for c in pack.chunks]
    doc_ids = [c.doc_id for c in pack.chunks]
    assert "08" in doc_ids, f"Expected doc 08 in {chunk_ids}"
    assert "D06-p01-c01" not in chunk_ids, f"Doc 06 point 6 should be swapped out: {chunk_ids}"


def test_market_order_prefers_doc11_excludes_doc10(retrieval_index: RetrievalIndex) -> None:
    pack = retrieve_for_queries(retrieval_index, ["market order algo not permitted"])
    doc_ids = [c.doc_id for c in pack.chunks]
    assert "11" in doc_ids, f"Expected doc 11 in {doc_ids}"
    assert "10" not in doc_ids, f"Replaced doc 10 must be excluded: {doc_ids}"


def test_call_recordings_prefers_doc14_excludes_doc13(retrieval_index: RetrievalIndex) -> None:
    pack = retrieve_for_queries(
        retrieval_index, ["call recordings institutional investor research analyst"]
    )
    doc_ids = [c.doc_id for c in pack.chunks]
    assert "14" in doc_ids, f"Expected doc 14 in {doc_ids}"
    assert "13" not in doc_ids, f"Replaced doc 13 must be excluded: {doc_ids}"


def test_static_ip_includes_doc12_and_doc09(retrieval_index: RetrievalIndex) -> None:
    pack = retrieve_for_queries(
        retrieval_index, ["static IP tech savvy retail undertaking"]
    )
    doc_ids = [c.doc_id for c in pack.chunks]
    assert "12" in doc_ids, f"Expected doc 12 in {doc_ids}"
    assert "09" in doc_ids, f"Expected doc 09 clarification in {doc_ids}"


def test_missing_reference_note_flagged(retrieval_index: RetrievalIndex) -> None:
    pack = retrieve_for_queries(
        retrieval_index, ["algo provider ISO certification cyber security circular 2024/113"]
    )
    assert any("2024/113" in note for note in pack.missing_notes), pack.missing_notes


def test_retrieval_p95_under_150ms(retrieval_index: RetrievalIndex) -> None:
    # Warm up ONNX session once, then clear query cache so all 10 timed queries run uncached
    retrieve_for_queries(retrieval_index, ["retail algo trading static IP"])
    retrieval_index._query_cache.clear()

    queries = [
        "algo provider ISO certification empanelment",
        "market order algo not permitted",
        "call recordings institutional investor research analyst",
        "static IP tech savvy retail undertaking",
        "black box algo research analyst registration",
        "TOPS 10 orders per second threshold",
        "algo strategies hosted on broker servers",
        "monthly mock trading session retail algo",
        "glide path milestone 5 January 2026",
        "two factor authentication OAuth retail API",
    ]
    latencies_ms: list[float] = []
    for q in queries:
        t0 = time.perf_counter()
        pack = retrieve_for_queries(retrieval_index, [q])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert 1 <= len(pack.chunks) <= 10
        assert pack.total_tokens <= 3600

    p95 = float(np.percentile(latencies_ms, 95))
    assert p95 < 150.0, f"Retrieval p95 too slow: {p95:.1f} ms ({latencies_ms})"
