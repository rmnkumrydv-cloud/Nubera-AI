"""Orchestrate document prep and build BM25 + fastembed vector indices."""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bm25s
import numpy as np
import yaml
from fastembed import TextEmbedding

from planner.prep.chunk import build_document_chunks
from planner.prep.docx2pdf import convert_docx_to_pdf, extract_docx_fallback
from planner.prep.inventory import build_inventory, write_manifest
from planner.prep.parse_pdf import ParsedLine, parse_pdf_document
from planner.prep.redline import RedlineRemoval, write_redline_report
from planner.prep.tables import ExtractedTable, extract_tables_from_pdf
from planner.schemas import Chunk

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass
class DocPrepStats:
    """Per-document preparation summary."""

    doc_id: str
    filename: str
    pages: int
    chunks: int
    tables: int
    redline_removals: int


@dataclass
class PrepResult:
    """Overall result of `planner prep`."""

    stats: list[DocPrepStats]
    total_chunks: int
    skipped_duplicates: list[str]
    elapsed_s: float
    docx_fallback_used: bool


def _load_status_map(status_path: Path | None) -> dict[str, dict[str, Any]]:
    if not status_path or not status_path.exists():
        return {}
    raw = yaml.safe_load(status_path.read_text(encoding="utf-8")) or {}
    docs = raw.get("documents", {})
    return docs if isinstance(docs, dict) else {}


def _apply_status_metadata(chunks: list[Chunk], status_map: dict[str, dict[str, Any]]) -> None:
    for ch in chunks:
        entry = status_map.get(ch.doc_id)
        if not entry:
            continue
        status = entry.get("status", ch.status)
        if status in {"in_force", "replaced", "partly_amended", "clarification"}:
            ch.status = status
        ch.authority_rank = int(entry.get("authority_rank", ch.authority_rank))
        ch.replaced_by = [
            str(item["doc"] if isinstance(item, dict) else item)
            for item in entry.get("replaced_by", [])
        ]
        ch.amended_by = [
            str(item["doc"] if isinstance(item, dict) else item)
            for item in entry.get("amended_by", [])
        ]


def run_prep(
    raw_dir: Path,
    index_dir: Path,
    status_path: Path | None = None,
) -> PrepResult:
    """Run steps 1-9 of Gate G1 and persist chunks, BM25, embeddings, and reports."""
    t0 = time.perf_counter()
    index_dir.mkdir(parents=True, exist_ok=True)

    records, skipped_duplicates = build_inventory(raw_dir)
    all_chunks: list[Chunk] = []
    all_removals: list[RedlineRemoval] = []
    stats: list[DocPrepStats] = []
    chunk_counts: dict[str, int] = {}
    docx_fallback_used = False

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for rec in records:
            src_path = Path(rec.path)
            tables_by_page: dict[int, list[ExtractedTable]] = {}

            if rec.ext == ".pdf":
                parsed = parse_pdf_document(src_path, doc_id=rec.doc_id)
                tables_by_page = extract_tables_from_pdf(src_path)
                pages_lines = parsed.pages_lines
                median_size = parsed.median_font_size
                removals = parsed.redline_removals
                rec.page_count = parsed.page_count
            else:
                converted = convert_docx_to_pdf(src_path, tmp_dir)
                if converted is not None:
                    parsed = parse_pdf_document(converted, doc_id=rec.doc_id)
                    tables_by_page = extract_tables_from_pdf(converted)
                    pages_lines = parsed.pages_lines
                    median_size = parsed.median_font_size
                    removals = parsed.redline_removals
                    rec.page_count = parsed.page_count
                else:
                    docx_fallback_used = True
                    docx_lines = extract_docx_fallback(src_path)
                    pages_lines = {
                        1: [
                            ParsedLine(
                                page=1,
                                text=dl.text,
                                y0=0.0,
                                y1=0.0,
                                page_height=792.0,
                                font_size=12.0 if dl.is_heading else 10.0,
                                is_bold=dl.is_bold,
                            )
                            for dl in docx_lines
                        ]
                    }
                    median_size = 10.0
                    removals = []
                    rec.page_count = 1

            doc_chunks = build_document_chunks(
                rec=rec,
                pages_lines=pages_lines,
                tables_by_page=tables_by_page,
                median_font_size=median_size,
            )
            all_chunks.extend(doc_chunks)
            all_removals.extend(removals)
            chunk_counts[rec.doc_id] = len(doc_chunks)
            table_count = sum(len(v) for v in tables_by_page.values())
            stats.append(
                DocPrepStats(
                    doc_id=rec.doc_id,
                    filename=rec.filename,
                    pages=rec.page_count,
                    chunks=len(doc_chunks),
                    tables=table_count,
                    redline_removals=len(removals),
                )
            )

    status_map = _load_status_map(status_path)
    _apply_status_metadata(all_chunks, status_map)

    # Persist chunks.jsonl
    chunks_path = index_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as fh:
        for ch in all_chunks:
            fh.write(ch.model_dump_json() + "\n")

    # Build BM25 index
    corpus_texts = [ch.indexed_text or ch.text for ch in all_chunks]
    tokenized = bm25s.tokenize(corpus_texts, stopwords="en")
    retriever = bm25s.BM25()
    retriever.index(tokenized)
    bm25_dir = index_dir / "bm25"
    bm25_dir.mkdir(parents=True, exist_ok=True)
    retriever.save(str(bm25_dir))

    # Build normalized float32 dense embeddings via fastembed (prefer local cache first).
    # Sort by length before batching to minimize padding overhead on CPU, then restore order.
    try:
        embedder = TextEmbedding(model_name=EMBEDDING_MODEL, local_files_only=True)
    except Exception:
        embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
    order = sorted(range(len(corpus_texts)), key=lambda i: len(corpus_texts[i]))
    sorted_texts = [corpus_texts[i] for i in order]
    sorted_vecs = list(embedder.embed(sorted_texts, batch_size=8))
    vectors: list[Any] = [None] * len(corpus_texts)
    for orig_idx, vec in zip(order, sorted_vecs, strict=True):
        vectors[orig_idx] = vec
    emb_array = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(emb_array, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    emb_array = emb_array / norms
    np.save(index_dir / "embeddings.npy", emb_array)

    # Write manifest and redline report
    write_manifest(index_dir, records, skipped_duplicates, chunk_counts=chunk_counts)
    write_redline_report(index_dir, all_removals)

    # Save index metadata
    meta = {
        "embedding_model": EMBEDDING_MODEL,
        "chunk_count": len(all_chunks),
        "embedding_dim": int(emb_array.shape[1]) if emb_array.ndim == 2 else 0,
        "docx_fallback_used": docx_fallback_used,
    }
    (index_dir / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    elapsed_s = time.perf_counter() - t0
    return PrepResult(
        stats=stats,
        total_chunks=len(all_chunks),
        skipped_duplicates=skipped_duplicates,
        elapsed_s=elapsed_s,
        docx_fallback_used=docx_fallback_used,
    )
