"""Hybrid BM25 + dense vector search merged via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from dataclasses import dataclass

import bm25s
import numpy as np

from planner.retrieve.index import RetrievalIndex
from planner.schemas import Chunk

RRF_K = 60


@dataclass
class ScoredChunk:
    """Candidate chunk paired with its fused retrieval score."""

    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


def score_query_against_docs(
    index: RetrievalIndex,
    query: str,
    doc_ids: set[str],
    top_n: int = 2,
    q_vec: np.ndarray | None = None,
) -> list[ScoredChunk]:
    """Score chunks belonging only to doc_ids against query for replacement/neighbour pull."""
    candidate_indices: list[int] = []
    for did in doc_ids:
        candidate_indices.extend(index.chunks_by_doc.get(did, []))
    if not candidate_indices:
        return []

    vec = q_vec if q_vec is not None else index.embed_query(query)
    sub_emb = index.embeddings[candidate_indices]
    dense_sims = sub_emb @ vec

    q_terms = set(query.lower().split())
    scored: list[ScoredChunk] = []
    for pos, chunk_idx in enumerate(candidate_indices):
        ch = index.chunks[chunk_idx]
        text_lower = (ch.indexed_text or ch.text).lower()
        lex_hits = sum(1 for t in q_terms if len(t) > 2 and t in text_lower)
        score = float(dense_sims[pos]) + 0.05 * lex_hits
        scored.append(ScoredChunk(chunk=ch, score=score))

    scored.sort(key=lambda s: s.score, reverse=True)
    return scored[:top_n]


def hybrid_search(index: RetrievalIndex, query: str, k: int = 30) -> list[ScoredChunk]:
    """Run BM25 top-k + dense vector top-k and combine with Reciprocal Rank Fusion."""
    n_chunks = len(index.chunks)
    if n_chunks == 0:
        return []
    k_eff = min(k, n_chunks)

    # 1. BM25 top-k
    q_tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
    bm25_indices, _ = index.bm25.retrieve(q_tokens, k=k_eff, show_progress=False)
    bm25_ranks: dict[int, int] = {}
    for rank, idx in enumerate(bm25_indices[0], start=1):
        bm25_ranks[int(idx)] = rank

    # 2. Dense vector top-k (normalized dot product)
    q_vec = index.embed_query(query)
    sims = index.embeddings @ q_vec
    if k_eff < n_chunks:
        part = np.argpartition(sims, -k_eff)[-k_eff:]
        vec_order = part[np.argsort(sims[part])[::-1]]
    else:
        vec_order = np.argsort(sims)[::-1]
    vec_ranks: dict[int, int] = {
        int(idx): rank for rank, idx in enumerate(vec_order, start=1)
    }

    # 3. RRF merge
    merged_indices = set(bm25_ranks.keys()) | set(vec_ranks.keys())
    results: list[ScoredChunk] = []
    for idx in merged_indices:
        r_b = bm25_ranks.get(idx)
        r_v = vec_ranks.get(idx)
        score = (1.0 / (RRF_K + r_b) if r_b is not None else 0.0) + (
            1.0 / (RRF_K + r_v) if r_v is not None else 0.0
        )
        results.append(
            ScoredChunk(
                chunk=index.chunks[idx],
                score=score,
                bm25_rank=r_b,
                vector_rank=r_v,
            )
        )

    results.sort(key=lambda item: item.score, reverse=True)
    return results
