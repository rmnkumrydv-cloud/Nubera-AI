"""Page-scoped document chunking with sentence-boundary splitting and overlap."""

from __future__ import annotations

import re

import tiktoken

from planner.prep.inventory import DocumentRecord
from planner.prep.parse_pdf import ParsedLine
from planner.prep.sections import SectionTracker
from planner.prep.tables import ExtractedTable
from planner.schemas import Chunk

_ENCODING: tiktoken.Encoding | None = None
_ENCODING_FAILED = False
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")

TARGET_MIN_TOKENS = 150
TARGET_MAX_TOKENS = 450


def count_tokens(text: str) -> int:
    """Count tokens with tiktoken o200k_base (with offline length fallback)."""
    global _ENCODING, _ENCODING_FAILED
    if _ENCODING is None and not _ENCODING_FAILED:
        try:
            _ENCODING = tiktoken.get_encoding("o200k_base")
        except Exception:
            _ENCODING_FAILED = True
    if _ENCODING is not None:
        return len(_ENCODING.encode(text, disallowed_special=()))
    return max(1, (len(text) + 3) // 4)


def format_chunk_header(rec: DocumentRecord, section_path: list[str]) -> str:
    """Format short indexed metadata header per ARCHITECTURE.md step 8."""
    sec = section_path[-1] if section_path else "root"
    date_part = rec.display_date or rec.date_str or "undated"
    return f"[{rec.doc_id} {rec.issuer} {rec.short_title} · {date_part} · §{sec}]"


def _split_long_text(text: str, max_tokens: int = TARGET_MAX_TOKENS) -> list[str]:
    """Split text exceeding max_tokens at sentence boundaries with 1-sentence overlap."""
    if count_tokens(text) <= max_tokens:
        return [text]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        # Fallback: word-level split if no sentence boundaries exist
        words = text.split()
        chunks: list[str] = []
        cur: list[str] = []
        for w in words:
            cand = " ".join([*cur, w])
            if cur and count_tokens(cand) > max_tokens:
                chunks.append(" ".join(cur))
                overlap = cur[-15:] if len(cur) > 15 else cur[:]
                cur = [*overlap, w]
            else:
                cur.append(w)
        if cur:
            chunks.append(" ".join(cur))
        return chunks

    chunks = []
    cur_sents: list[str] = []
    for sent in sentences:
        cand = " ".join([*cur_sents, sent])
        if cur_sents and count_tokens(cand) > max_tokens:
            chunks.append(" ".join(cur_sents))
            # 1-sentence overlap
            last_sent = cur_sents[-1]
            if count_tokens(last_sent + " " + sent) <= max_tokens:
                cur_sents = [last_sent, sent]
            else:
                cur_sents = [sent]
        else:
            cur_sents.append(sent)
    if cur_sents:
        chunks.append(" ".join(cur_sents))

    # Guard if a single sentence exceeded max_tokens
    final: list[str] = []
    for ch in chunks:
        if count_tokens(ch) > max_tokens:
            final.extend(_split_long_text_words(ch, max_tokens=max_tokens))
        else:
            final.append(ch)
    return final


def _split_long_text_words(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    out: list[str] = []
    cur: list[str] = []
    for w in words:
        cand = " ".join([*cur, w])
        if cur and count_tokens(cand) > max_tokens:
            out.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        out.append(" ".join(cur))
    return out


def build_document_chunks(
    rec: DocumentRecord,
    pages_lines: dict[int, list[ParsedLine]],
    tables_by_page: dict[int, list[ExtractedTable]],
    median_font_size: float = 10.0,
) -> list[Chunk]:
    """Group lines per page by top-level section into 150-450 token page-bound chunks."""
    tracker = SectionTracker(median_size=median_font_size)
    all_chunks: list[Chunk] = []

    for page_num in sorted(pages_lines.keys()):
        lines = pages_lines[page_num]
        # Group consecutive lines on this page sharing top-level section
        groups: list[tuple[list[str], list[str]]] = []
        for ln in lines:
            sec_path = tracker.update(ln.text, font_size=ln.font_size, is_bold=ln.is_bold)
            top_key = sec_path[0] if sec_path else ""
            if groups and (groups[-1][0][0] if groups[-1][0] else "") == top_key:
                groups[-1][1].append(ln.text)
                if sec_path:
                    groups[-1] = (sec_path, groups[-1][1])
            else:
                groups.append((list(sec_path), [ln.text]))

        # Merge tiny consecutive groups on the same page up to TARGET_MIN_TOKENS
        merged_groups: list[tuple[list[str], str]] = []
        for sec_path, line_texts in groups:
            block_text = " ".join(line_texts).strip()
            if not block_text:
                continue
            if merged_groups:
                prev_sec, prev_text = merged_groups[-1]
                prev_toks = count_tokens(prev_text)
                cur_toks = count_tokens(block_text)
                if prev_toks < TARGET_MIN_TOKENS and (prev_toks + cur_toks) <= TARGET_MAX_TOKENS:
                    merged_groups[-1] = (prev_sec or sec_path, f"{prev_text}\n{block_text}")
                    continue
            merged_groups.append((sec_path, block_text))

        page_chunk_idx = 0
        for sec_path, block_text in merged_groups:
            for piece in _split_long_text(block_text, max_tokens=TARGET_MAX_TOKENS):
                page_chunk_idx += 1
                header = format_chunk_header(rec, sec_path)
                indexed = f"{header}\n{piece}"
                all_chunks.append(
                    Chunk(
                        chunk_id=f"D{rec.doc_id}-p{page_num:02d}-c{page_chunk_idx:02d}",
                        doc_id=rec.doc_id,
                        filename=rec.filename,
                        page=page_num,
                        section_path=sec_path,
                        text=piece,
                        indexed_text=indexed,
                        tokens=count_tokens(piece),
                        is_table=False,
                    )
                )

        # Append extracted tables on this page as dedicated chunks
        for tbl in tables_by_page.get(page_num, []):
            page_chunk_idx += 1
            header = format_chunk_header(rec, ["table"])
            indexed = f"{header}\n{tbl.markdown}"
            all_chunks.append(
                Chunk(
                    chunk_id=f"D{rec.doc_id}-p{page_num:02d}-c{page_chunk_idx:02d}",
                    doc_id=rec.doc_id,
                    filename=rec.filename,
                    page=page_num,
                    section_path=["table"],
                    text=tbl.markdown,
                    indexed_text=indexed,
                    tokens=count_tokens(tbl.markdown),
                    is_table=True,
                )
            )

    return all_chunks
