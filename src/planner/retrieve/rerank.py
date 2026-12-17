"""Status-aware reranking, replacement substitution, family filtering, and packing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from planner.retrieve.index import RetrievalIndex, SectionOverride
from planner.retrieve.search import ScoredChunk, hybrid_search, score_query_against_docs
from planner.schemas import Chunk


@dataclass
class RetrievalPack:
    """Final chunk pack and metadata notes passed to the draft LLM."""

    chunks: list[Chunk]
    total_tokens: int
    missing_notes: list[str] = field(default_factory=list)
    override_notes: list[str] = field(default_factory=list)


def _override_matches(ov: SectionOverride, query_text_lower: str) -> bool:
    if not ov.keywords:
        return True
    return any(kw in query_text_lower for kw in ov.keywords)


def rerank_and_pack(
    index: RetrievalIndex,
    queries: list[str],
    families: Sequence[str] | None = None,
    k_per_query: int = 30,
    max_chunks: int = 10,
    max_per_doc: int = 3,
    token_budget: int = 2600,
) -> RetrievalPack:
    """Merge multi-query hybrid results and enforce regulatory currency & packing rules."""
    combined_query = " ".join(queries)
    query_lower = combined_query.lower()

    # Pre-compute mean normalized vector across queries so follow-up doc pulls pay 0 ONNX cost
    q_vecs = [index.embed_query(q) for q in queries]
    mean_vec = np.mean(q_vecs, axis=0)
    norm = float(np.linalg.norm(mean_vec))
    combined_vec = (mean_vec / norm) if norm > 0 else q_vecs[0]

    # 1. Merge RRF scores across all queries
    by_cid: dict[str, ScoredChunk] = {}
    for q in queries:
        for sc in hybrid_search(index, q, k=k_per_query):
            cid = sc.chunk.chunk_id
            if cid in by_cid:
                by_cid[cid].score += sc.score
            else:
                by_cid[cid] = ScoredChunk(chunk=sc.chunk, score=sc.score)

    override_by_source: dict[str, list[SectionOverride]] = {}
    for ov in index.section_overrides:
        override_by_source.setdefault(ov.source_chunk_id, []).append(ov)

    override_notes: list[str] = []
    replacement_docs_needed: dict[str, float] = {}

    # 2. Drop replaced chunks; swap partly_amended section overrides
    active: dict[str, ScoredChunk] = {}
    for cid, sc in by_cid.items():
        ch = sc.chunk
        if ch.status == "replaced":
            for rep_doc in ch.replaced_by:
                replacement_docs_needed[rep_doc] = max(
                    replacement_docs_needed.get(rep_doc, 0.0), sc.score
                )
            continue

        swapped = False
        if ch.status == "partly_amended" and cid in override_by_source:
            for ov in override_by_source[cid]:
                if _override_matches(ov, query_lower):
                    target_idx = index.chunk_by_id.get(ov.target_chunk_id)
                    if target_idx is not None:
                        target_ch = index.chunks[target_idx]
                        t_cid = target_ch.chunk_id
                        boosted_score = sc.score * 1.15
                        if t_cid in active:
                            active[t_cid].score = max(active[t_cid].score, boosted_score)
                        else:
                            active[t_cid] = ScoredChunk(chunk=target_ch, score=boosted_score)
                        if ov.note:
                            override_notes.append(ov.note)
                        swapped = True
                        break
        if swapped:
            continue

        if cid in active:
            active[cid].score = max(active[cid].score, sc.score)
        else:
            active[cid] = sc

    # 3. Pull best-matching chunk(s) from replacement docs when a replaced doc matched
    if replacement_docs_needed:
        existing_docs = {sc.chunk.doc_id for sc in active.values()}
        for rep_doc, orig_score in replacement_docs_needed.items():
            if rep_doc in existing_docs:
                continue
            best_reps = score_query_against_docs(
                index, combined_query, {rep_doc}, top_n=2, q_vec=combined_vec
            )
            for rank_idx, rep_sc in enumerate(best_reps):
                rcid = rep_sc.chunk.chunk_id
                boosted = orig_score * (0.98 - 0.05 * rank_idx)
                if rcid in active:
                    active[rcid].score = max(active[rcid].score, boosted)
                else:
                    active[rcid] = ScoredChunk(chunk=rep_sc.chunk, score=boosted)

    # 4. Authority boost + clarification discount + prevent giant manuals crowding circulars
    fam_set_norm = set(families or ())
    algo_requested = "algo" in fam_set_norm and fam_set_norm != {"nnf"}
    for sc in active.values():
        rank = sc.chunk.authority_rank
        sc.score *= 1.0 + 0.05 * max(0, 5 - rank)
        if sc.chunk.status == "clarification":
            sc.score *= 0.92
        n_doc_chunks = len(index.chunks_by_doc.get(sc.chunk.doc_id, []))
        if algo_requested and sc.chunk.doc_id in {"11", "16"}:
            # Prefer retail-algo-specific circulars over consolidated NNF/IBT manuals on algo runs
            if not any(kw in query_lower for kw in ("market order", "ioc", "nnf", "8.1.12", "ibt")):
                sc.score *= 0.85
        elif n_doc_chunks > 100 and sc.chunk.doc_id != "14":
            sc.score *= 0.94

    # 5. Family filter when confident (falls back if < 4 candidates remain)
    candidates = list(active.values())
    if families:
        fam_set = set(families)
        filtered = [
            sc
            for sc in candidates
            if not index.doc_meta.get(sc.chunk.doc_id)
            or not index.doc_meta[sc.chunk.doc_id].families
            or bool(fam_set & set(index.doc_meta[sc.chunk.doc_id].families))
        ]
        if len(filtered) >= 4:
            candidates = filtered

    candidates.sort(key=lambda s: s.score, reverse=True)

    # 6. Initial selection within limits, reserving room for up to 2 amending/clarifying neighbours
    selected: list[ScoredChunk] = []
    doc_counts: dict[str, int] = {}
    used_tokens = 0
    selected_ids: set[str] = set()

    def _doc_cap(did: str) -> int:
        if len(index.chunks_by_doc.get(did, [])) > 60:
            if did == "14" and fam_set_norm == {"ra"}:
                return max_per_doc
            return min(2, max_per_doc)
        return max_per_doc

    for sc in candidates:
        if len(selected) >= max_chunks - 2:
            break
        did = sc.chunk.doc_id
        if doc_counts.get(did, 0) >= _doc_cap(did):
            continue
        if used_tokens + sc.chunk.tokens > token_budget and selected:
            continue
        selected.append(sc)
        selected_ids.add(sc.chunk.chunk_id)
        doc_counts[did] = doc_counts.get(did, 0) + 1
        used_tokens += sc.chunk.tokens

    # 6b. Pull relevant same-page sibling chunks for top primary hits (avoids split-page omissions)
    top_anchors = list(selected[:3])
    for anchor in top_anchors:
        if len(selected) >= max_chunks - 2:
            break
        did = anchor.chunk.doc_id
        page = anchor.chunk.page
        sib_indices = [
            i
            for i in index.chunks_by_doc.get(did, [])
            if index.chunks[i].page == page and index.chunks[i].chunk_id not in selected_ids
        ]
        if not sib_indices:
            continue
        sib_scores = [
            (i, float(index.embeddings[i] @ combined_vec))
            for i in sib_indices
        ]
        sib_scores.sort(key=lambda x: x[1], reverse=True)
        for sib_i, sim in sib_scores:
            if len(selected) >= max_chunks - 2:
                break
            if sim < 0.35:
                continue
            sib_ch = index.chunks[sib_i]
            if used_tokens + sib_ch.tokens > token_budget:
                continue
            selected.append(ScoredChunk(chunk=sib_ch, score=anchor.score * 0.95))
            selected_ids.add(sib_ch.chunk_id)
            doc_counts[did] = doc_counts.get(did, 0) + 1
            used_tokens += sib_ch.tokens
            break

    # 7. Add up to 2 amending/clarification neighbours for selected chunks
    neighbour_docs: list[str] = []
    for sc in selected:
        meta = index.doc_meta.get(sc.chunk.doc_id)
        if not meta:
            continue
        for ndoc in [*meta.amended_by, *meta.clarified_by]:
            if ndoc not in neighbour_docs:
                neighbour_docs.append(ndoc)

    extra_added = 0
    if neighbour_docs:
        present_docs = {sc.chunk.doc_id for sc in selected}
        # Prefer missing neighbour docs first so clarifications/amendments are visible
        prioritized = [d for d in neighbour_docs if d not in present_docs] + [
            d for d in neighbour_docs if d in present_docs
        ]
        for ndoc in prioritized:
            if extra_added >= 2 or len(selected) >= max_chunks:
                break
            if doc_counts.get(ndoc, 0) >= max_per_doc:
                continue
            top_n = score_query_against_docs(
                index, combined_query, {ndoc}, top_n=2, q_vec=combined_vec
            )
            for cand in top_n:
                cid = cand.chunk.chunk_id
                if cid in selected_ids:
                    continue
                if used_tokens + cand.chunk.tokens > token_budget:
                    continue
                selected.append(cand)
                selected_ids.add(cid)
                doc_counts[ndoc] = doc_counts.get(ndoc, 0) + 1
                used_tokens += cand.chunk.tokens
                extra_added += 1
                break

    # Fill any remaining slots up to max_chunks from remaining candidates
    for sc in candidates:
        if len(selected) >= max_chunks:
            break
        cid = sc.chunk.chunk_id
        if cid in selected_ids:
            continue
        did = sc.chunk.doc_id
        if doc_counts.get(did, 0) >= _doc_cap(did):
            continue
        if used_tokens + sc.chunk.tokens > token_budget:
            continue
        selected.append(sc)
        selected_ids.add(cid)
        doc_counts[did] = doc_counts.get(did, 0) + 1
        used_tokens += sc.chunk.tokens

    final_chunks = [sc.chunk for sc in selected]

    # Add explicit supersession notes when replacement docs (11 or 14) appear in final pack
    final_docs = {ch.doc_id for ch in final_chunks}
    if "14" in final_docs:
        override_notes.append(
            "14_SEBI_RA-Regulations_as-of-2026-10-10.pdf (w.e.f. 9 Nov 2026) "
            "supersedes and replaces the older 2025 RA Regulations (Doc 13)."
        )
    if "11" in final_docs:
        override_notes.append(
            "11_NSE_2026-04-30_Trading-Software-Circular.pdf (30 Apr 2026) "
            "supersedes and replaces the older April 2025 NNF circular (Doc 10)."
        )

    # 8. Check missing references cited by selected chunks
    missing_notes: list[str] = []
    seen_refs: set[str] = set()
    for ch in final_chunks:
        text_low = ch.text.lower()
        for mr in index.missing_references:
            if mr.ref in seen_refs:
                continue
            if ch.doc_id in mr.cited_in and any(p in text_low for p in mr.patterns):
                seen_refs.add(mr.ref)
                missing_notes.append(
                    f"Source '{mr.ref}' is cited in doc {ch.doc_id} but not provided in the corpus."
                )

    return RetrievalPack(
        chunks=final_chunks,
        total_tokens=used_tokens,
        missing_notes=missing_notes,
        override_notes=list(dict.fromkeys(override_notes)),
    )


def retrieve_for_queries(
    index: RetrievalIndex,
    queries: list[str],
    families: Sequence[str] | None = None,
) -> RetrievalPack:
    """High-level retrieval entrypoint for the online pipeline."""
    return rerank_and_pack(index=index, queries=queries, families=families)
