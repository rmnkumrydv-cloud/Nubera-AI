"""Tracked-change / redline strikethrough removal for PDF pages (especially doc 16)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

# PyMuPDF strikeout bit isn't always set in Word PDFs; we also inspect vector lines.
STRIKE_REL_Y_MIN = 0.35
STRIKE_REL_Y_MAX = 0.72
MAX_HORIZONTAL_LINE_HEIGHT = 2.5
MIN_HORIZONTAL_LINE_WIDTH = 3.0


@dataclass
class RedlineRemoval:
    """Record of removed redline/strikeout text for reporting."""

    doc_id: str
    page: int
    reason: str
    removed_text: str


def extract_horizontal_drawings(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Return thin horizontal vector rectangles on a page (strike/underline candidates)."""
    rects: list[pymupdf.Rect] = []
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect is None:
            continue
        height = rect.y1 - rect.y0
        width = rect.x1 - rect.x0
        if 0.1 <= height <= MAX_HORIZONTAL_LINE_HEIGHT and width >= MIN_HORIZONTAL_LINE_WIDTH:
            rects.append(rect)
    return rects


def _span_strike_rects(
    span_bbox: tuple[float, float, float, float],
    horiz_rects: list[pymupdf.Rect],
) -> list[pymupdf.Rect]:
    sy0, sy1 = span_bbox[1], span_bbox[3]
    sh = max(sy1 - sy0, 1.0)
    hits: list[pymupdf.Rect] = []
    for r in horiz_rects:
        y_mid = (r.y0 + r.y1) / 2.0
        if (sy0 - 1.0) <= y_mid <= (sy1 + 1.0):
            rel_y = (y_mid - sy0) / sh
            if STRIKE_REL_Y_MIN <= rel_y <= STRIKE_REL_Y_MAX:
                hits.append(r)
    return hits


def clean_line_redlines(
    doc_id: str,
    page_num: int,
    line_dict: dict[str, Any],
    horiz_rects: list[pymupdf.Rect],
    enable_color_strike: bool,
) -> tuple[str, list[RedlineRemoval], float, bool]:
    """Filter deleted/strikethrough chars from a PyMuPDF rawdict line.

    Returns (clean_text, removals, max_font_size, is_bold).
    """
    kept_chars: list[str] = []
    removed_chars: list[str] = []
    max_size = 0.0
    any_bold = False
    has_nonempty_kept = False

    for span in line_dict.get("spans", []):
        color = int(span.get("color", 0))
        flags = int(span.get("flags", 0))
        size = float(span.get("size", 0.0))
        span_bbox = tuple(span.get("bbox", (0.0, 0.0, 0.0, 0.0)))

        # Flag bit 4 (16) is bold in PyMuPDF span flags
        span_is_bold = bool(flags & 16)
        strike_rects = (
            _span_strike_rects(span_bbox, horiz_rects)
            if (enable_color_strike and color != 0 and horiz_rects)
            else []
        )

        chars = span.get("chars")
        if chars is None:
            # Fallback if dict mode was used instead of rawdict
            span_text = str(span.get("text", ""))
            if strike_rects:
                sx0, sx1 = span_bbox[0], span_bbox[2]
                if any(r.x0 <= (sx0 + sx1) / 2.0 <= r.x1 for r in strike_rects):
                    removed_chars.append(span_text)
                    continue
            kept_chars.append(span_text)
            if span_text.strip():
                has_nonempty_kept = True
                max_size = max(max_size, size)
                any_bold = any_bold or span_is_bold
            continue

        for ch in chars:
            c = str(ch.get("c", ""))
            cb = ch.get("bbox", span_bbox)
            cx = (cb[0] + cb[2]) / 2.0
            is_struck = bool(
                strike_rects and any((r.x0 - 1.0) <= cx <= (r.x1 + 1.0) for r in strike_rects)
            )
            if is_struck:
                removed_chars.append(c)
            else:
                kept_chars.append(c)
                if c.strip():
                    has_nonempty_kept = True
                    max_size = max(max_size, size)
                    any_bold = any_bold or span_is_bold

    text = "".join(kept_chars)
    # Collapse excess spaces created by removed tokens
    text = re.sub(r"[ \t]{2,}", " ", text).strip()

    # Safety check for doc 16 TOC lines: if a trailing 4-digit merged page number survived
    # (e.g. "... 4642" where 46/42 were concatenated without vector geometry), keep first 2 digits?
    # Only apply if doc_id == "16" and TOC dotted line ends with 4 digits.
    removals: list[RedlineRemoval] = []
    if doc_id == "16":
        toc_match = re.match(r"^(.*(?:\.{3,}|…{2,})\s*)(\d{4})$", text)
        if toc_match:
            prefix, four_digits = toc_match.groups()
            kept_num = four_digits[:2]
            dropped_num = four_digits[2:]
            text = f"{prefix}{kept_num}"
            removals.append(
                RedlineRemoval(
                    doc_id=doc_id,
                    page=page_num,
                    reason="toc_merged_page_ref",
                    removed_text=dropped_num,
                )
            )

    removed_str = " ".join("".join(removed_chars).split())
    if removed_str:
        removals.append(
            RedlineRemoval(
                doc_id=doc_id,
                page=page_num,
                reason="strikethrough_redline",
                removed_text=removed_str,
            )
        )

    if not has_nonempty_kept:
        return "", removals, max_size, any_bold
    return text, removals, max_size, any_bold


def write_redline_report(index_dir: Path, removals: list[RedlineRemoval]) -> Path:
    """Write data/index/redline_report.md summarizing all redline removals."""
    index_dir.mkdir(parents=True, exist_ok=True)
    out = index_dir / "redline_report.md"
    lines = [
        "# Redline & Strikeout Cleanup Report",
        "",
        f"Total removal events: **{len(removals)}**",
        "",
        "| Doc | Page | Reason | Removed text (truncated to 120 chars) |",
        "|---|---|---|---|",
    ]
    for rem in removals:
        snippet = rem.removed_text.replace("|", "\\|").replace("\n", " ")[:120]
        lines.append(f"| {rem.doc_id} | {rem.page} | {rem.reason} | {snippet} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
