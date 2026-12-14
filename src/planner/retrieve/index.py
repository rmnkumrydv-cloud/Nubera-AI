"""Load prepared BM25/dense indices and attach status.yaml metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bm25s
import numpy as np
import yaml
from fastembed import TextEmbedding

from planner.schemas import Chunk

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass
class SectionOverride:
    """Chunk-level amendment override from status.yaml."""

    source_chunk_id: str
    target_chunk_id: str
    keywords: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class MissingReference:
    """External circular referenced in the corpus but not provided."""

    ref: str
    patterns: list[str]
    cited_in: list[str]


@dataclass
class DocStatusMeta:
    """Document-level regulatory status metadata."""

    doc_id: str
    authority_rank: int = 3
    status: str = "in_force"
    families: list[str] = field(default_factory=list)
    replaced_by: list[str] = field(default_factory=list)
    amended_by: list[str] = field(default_factory=list)
    clarified_by: list[str] = field(default_factory=list)


class RetrievalIndex:
    """In-memory hybrid retrieval index with status map attached."""

    def __init__(
        self,
        chunks: list[Chunk],
        bm25_retriever: bm25s.BM25,
        embeddings: np.ndarray,
        embedder: TextEmbedding,
        doc_meta: dict[str, DocStatusMeta],
        section_overrides: list[SectionOverride],
        missing_references: list[MissingReference],
    ) -> None:
        self.chunks = chunks
        self.chunk_by_id: dict[str, int] = {c.chunk_id: i for i, c in enumerate(chunks)}
        self.chunks_by_doc: dict[str, list[int]] = {}
        for i, ch in enumerate(chunks):
            self.chunks_by_doc.setdefault(ch.doc_id, []).append(i)

        self.bm25 = bm25_retriever
        self.embeddings = embeddings
        self.embedder = embedder
        self.doc_meta = doc_meta
        self.section_overrides = section_overrides
        self.missing_references = missing_references
        self._query_cache: dict[str, np.ndarray] = {}

    def embed_query(self, query: str) -> np.ndarray:
        """Return L2-normalized float32 query vector (cached)."""
        cached = self._query_cache.get(query)
        if cached is not None:
            return cached
        vec = np.asarray(next(iter(self.embedder.embed([query]))), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        vec = vec / norm if norm > 0 else vec
        if len(self._query_cache) >= 512:
            self._query_cache.clear()
        self._query_cache[query] = vec
        return vec


def _parse_status_yaml(
    status_path: Path,
) -> tuple[dict[str, DocStatusMeta], list[SectionOverride], list[MissingReference]]:
    if not status_path.exists():
        return {}, [], []

    raw = yaml.safe_load(status_path.read_text(encoding="utf-8")) or {}
    docs_raw: dict[str, Any] = raw.get("documents", {}) or {}
    doc_meta: dict[str, DocStatusMeta] = {}

    for doc_id, info in docs_raw.items():
        if not isinstance(info, dict):
            continue
        did = str(doc_id)
        doc_meta[did] = DocStatusMeta(
            doc_id=did,
            authority_rank=int(info.get("authority_rank", 3)),
            status=str(info.get("status", "in_force")),
            families=[str(f) for f in info.get("families", [])],
            replaced_by=[
                str(x["doc"] if isinstance(x, dict) else x)
                for x in info.get("replaced_by", [])
            ],
            amended_by=[
                str(x["doc"] if isinstance(x, dict) else x)
                for x in info.get("amended_by", [])
            ],
            clarified_by=[
                str(x["doc"] if isinstance(x, dict) else x)
                for x in info.get("clarified_by", [])
            ],
        )

    overrides: list[SectionOverride] = []
    for ov in raw.get("section_overrides", []) or []:
        if isinstance(ov, dict) and ov.get("source_chunk_id") and ov.get("target_chunk_id"):
            overrides.append(
                SectionOverride(
                    source_chunk_id=str(ov["source_chunk_id"]),
                    target_chunk_id=str(ov["target_chunk_id"]),
                    keywords=[str(k).lower() for k in ov.get("keywords", [])],
                    note=str(ov.get("note", "")),
                )
            )

    missing: list[MissingReference] = []
    for mr in raw.get("missing_references", []) or []:
        if isinstance(mr, dict) and mr.get("ref"):
            missing.append(
                MissingReference(
                    ref=str(mr["ref"]),
                    patterns=[str(p).lower() for p in mr.get("patterns", [])],
                    cited_in=[str(d) for d in mr.get("cited_in", [])],
                )
            )

    return doc_meta, overrides, missing


def load_retrieval_index(
    index_dir: Path,
    status_path: Path,
) -> RetrievalIndex:
    """Load chunks, BM25, dense embeddings, and status map into memory."""
    chunks_path = index_dir / "chunks.jsonl"
    if not chunks_path.exists():
        raise FileNotFoundError(f"Index not found at {chunks_path}; run `planner prep` first.")

    chunks = [
        Chunk.model_validate_json(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    doc_meta, overrides, missing = _parse_status_yaml(status_path)
    for ch in chunks:
        meta = doc_meta.get(ch.doc_id)
        if meta is not None:
            if meta.status in {"in_force", "replaced", "partly_amended", "clarification"}:
                ch.status = meta.status  # type: ignore[assignment]
            ch.authority_rank = meta.authority_rank
            ch.replaced_by = list(meta.replaced_by)
            ch.amended_by = list(meta.amended_by)

    bm25_retriever = bm25s.BM25.load(str(index_dir / "bm25"), load_corpus=False)
    embeddings = np.load(index_dir / "embeddings.npy").astype(np.float32, copy=False)

    try:
        embedder = TextEmbedding(model_name=EMBEDDING_MODEL, local_files_only=True)
    except Exception:
        embedder = TextEmbedding(model_name=EMBEDDING_MODEL)

    return RetrievalIndex(
        chunks=chunks,
        bm25_retriever=bm25_retriever,
        embeddings=embeddings,
        embedder=embedder,
        doc_meta=doc_meta,
        section_overrides=overrides,
        missing_references=missing,
    )
