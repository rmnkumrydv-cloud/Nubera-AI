"""Page-accurate PDF text extraction and repeated header/footer removal."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from planner.prep.redline import RedlineRemoval, clean_line_redlines, extract_horizontal_drawings


@dataclass
class ParsedLine:
    """Single cleaned line on a PDF (or DOCX-converted) page."""

    page: int
    text: str
    y0: float
    y1: float
    page_height: float
    font_size: float
    is_bold: bool


@dataclass
class ParsedDocument:
    """All cleaned lines for a document plus document-level stats."""

    pages_lines: dict[int, list[ParsedLine]]
    page_count: int
    median_font_size: float
    redline_removals: list[RedlineRemoval]
    page_warnings: list[str]


_PAGE_OF_Y_RE = re.compile(r"^\s*page\s+(\d+)\s+of\s+(\d+)\s*$", re.IGNORECASE)


def _normalize_band_text(text: str) -> str:
    return re.sub(r"\d+", "<N>", " ".join(text.split())).strip().lower()


def parse_pdf_document(pdf_path: Path, doc_id: str) -> ParsedDocument:
    """Extract cleaned lines per page, stripping redlines and repeated headers/footers."""
    raw_pages: dict[int, list[ParsedLine]] = {}
    all_font_sizes: list[float] = []
    redline_removals: list[RedlineRemoval] = []
    page_warnings: list[str] = []

    enable_color_strike = doc_id == "16"

    with pymupdf.open(pdf_path) as doc:
        page_count = len(doc)
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            page_height = float(page.rect.height) or 792.0
            horiz_rects = extract_horizontal_drawings(page) if enable_color_strike else []

            page_lines: list[ParsedLine] = []
            text_dict = page.get_text("rawdict")
            for block in text_dict.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    clean_text, removals, max_size, is_bold = clean_line_redlines(
                        doc_id=doc_id,
                        page_num=page_num,
                        line_dict=line,
                        horiz_rects=horiz_rects,
                        enable_color_strike=enable_color_strike,
                    )
                    redline_removals.extend(removals)
                    if not clean_text:
                        continue
                    bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    page_lines.append(
                        ParsedLine(
                            page=page_num,
                            text=clean_text,
                            y0=float(bbox[1]),
                            y1=float(bbox[3]),
                            page_height=page_height,
                            font_size=max_size,
                            is_bold=is_bold,
                        )
                    )
                    if max_size > 0:
                        all_font_sizes.append(max_size)
            raw_pages[page_num] = page_lines

    # Detect repeated headers/footers in top/bottom 8% across >= 50% of pages
    band_page_sets: dict[tuple[str, str], set[int]] = {}
    if page_count >= 3:
        for page_num, lines in raw_pages.items():
            for ln in lines:
                in_top = ln.y1 <= 0.08 * ln.page_height
                in_bottom = ln.y0 >= 0.92 * ln.page_height
                if not (in_top or in_bottom):
                    continue
                norm = _normalize_band_text(ln.text)
                if not norm:
                    continue
                band = "top" if in_top else "bottom"
                band_page_sets.setdefault((band, norm), set()).add(page_num)

    min_repeat_pages = max(2, (page_count + 1) // 2)
    repeated_bands = {
        key for key, pages in band_page_sets.items() if len(pages) >= min_repeat_pages
    }

    cleaned_pages: dict[int, list[ParsedLine]] = {}
    for page_num, lines in raw_pages.items():
        kept: list[ParsedLine] = []
        for ln in lines:
            in_top = ln.y1 <= 0.08 * ln.page_height
            in_bottom = ln.y0 >= 0.92 * ln.page_height
            if in_top or in_bottom:
                m = _PAGE_OF_Y_RE.match(ln.text)
                if m:
                    x, y = int(m.group(1)), int(m.group(2))
                    if y != page_count or x != page_num:
                        page_warnings.append(
                            f"doc {doc_id} p{page_num}: footer says Page {x} of {y} "
                            f"(actual {page_num}/{page_count})"
                        )
                    continue
                band = "top" if in_top else "bottom"
                if (band, _normalize_band_text(ln.text)) in repeated_bands:
                    continue
            kept.append(ln)
        cleaned_pages[page_num] = kept

    median_size = statistics.median(all_font_sizes) if all_font_sizes else 10.0
    return ParsedDocument(
        pages_lines=cleaned_pages,
        page_count=page_count,
        median_font_size=median_size,
        redline_removals=redline_removals,
        page_warnings=page_warnings,
    )
