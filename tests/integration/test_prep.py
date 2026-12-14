"""Integration tests for Gate G1 document preparation and indexing."""

from __future__ import annotations

import json
import re
from pathlib import Path

import bm25s
import numpy as np
import pymupdf

from planner.prep.build_index import run_prep
from planner.schemas import Chunk

INDEX_DIR = Path("data/index")
RAW_DIR = Path("data/raw")


def _load_chunks() -> list[Chunk]:
    chunks_path = INDEX_DIR / "chunks.jsonl"
    if not chunks_path.exists():
        run_prep(raw_dir=RAW_DIR, index_dir=INDEX_DIR)
    assert chunks_path.exists(), "Run `planner prep` before running test_prep.py"
    return [
        Chunk.model_validate_json(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_manifest_and_page_counts_match_pdfs() -> None:
    manifest_path = INDEX_DIR / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["document_count"] == 16

    chunks = _load_chunks()
    assert len(chunks) > 100
    embeddings = np.load(INDEX_DIR / "embeddings.npy")
    assert embeddings.shape[0] == len(chunks)
    assert embeddings.dtype == np.float32

    max_page_by_doc: dict[str, int] = {}
    for ch in chunks:
        assert ch.page >= 1
        max_page_by_doc[ch.doc_id] = max(max_page_by_doc.get(ch.doc_id, 0), ch.page)

    for entry in manifest["documents"]:
        doc_id = entry["doc_id"]
        src = RAW_DIR / entry["filename"]
        assert src.exists()
        if src.suffix.lower() == ".pdf":
            with pymupdf.open(src) as pdf:
                assert entry["page_count"] == len(pdf)
                assert max_page_by_doc.get(doc_id, 0) <= len(pdf)


def test_bm25_search_ten_orders_per_second_matches_raw_pdf_page() -> None:
    chunks = _load_chunks()
    retriever = bm25s.BM25.load(str(INDEX_DIR / "bm25"), load_corpus=False)
    query_tokens = bm25s.tokenize(["not exceeding 10 orders per second"], stopwords="en")
    results, _ = retriever.retrieve(query_tokens, k=5)

    top_chunks = [chunks[int(idx)] for idx in results[0]]
    doc03_hits = [c for c in top_chunks if c.doc_id == "03"]
    assert doc03_hits, f"Expected doc 03 hit in top 5, got {[c.chunk_id for c in top_chunks]}"

    hit = doc03_hits[0]
    with pymupdf.open(RAW_DIR / hit.filename) as pdf:
        raw_page_text = " ".join(pdf[hit.page - 1].get_text("text").split()).lower()
    assert "10 orders per second" in raw_page_text


def test_doc12_penalty_table_chunk() -> None:
    chunks = _load_chunks()
    doc12_tables = [c for c in chunks if c.doc_id == "12" and c.is_table]
    assert doc12_tables, "Expected at least one extracted table chunk in doc 12"
    joined = "\n".join(c.text for c in doc12_tables)
    assert "5,000" in joined
    assert "1 lakh" in joined.lower()


def test_doc16_redlines_and_merged_page_refs_removed() -> None:
    chunks = _load_chunks()
    doc16_chunks = [c for c in chunks if c.doc_id == "16"]
    assert doc16_chunks

    report_path = INDEX_DIR / "redline_report.md"
    assert report_path.exists()
    assert "strikethrough_redline" in report_path.read_text(encoding="utf-8")

    # Known redline-merged 4-digit TOC page numbers from raw doc 16 page 1 (e.g., 1211, 4642)
    merged_toc_refs = {
        "1211", "1413", "1817", "2221", "2322", "2423",
        "2826", "2827", "3534", "3635", "3735", "4642",
    }
    for ch in doc16_chunks:
        tokens = set(re.findall(r"\b\d{4}\b", ch.text))
        overlap = tokens & merged_toc_refs
        assert not overlap, f"Found merged redline page ref {overlap} in {ch.chunk_id}"
        assert not re.search(r"(?:\.{3,}|…{2,})\s*\d{4}\b", ch.text)
