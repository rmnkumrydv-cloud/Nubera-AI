"""Table detection (PyMuPDF drawings) and Markdown extraction (pdfplumber)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pdfplumber
import pymupdf


@dataclass
class ExtractedTable:
    """Markdown representation of a table extracted from a single PDF page."""

    page: int
    markdown: str


def _format_markdown_table(raw_rows: list[list[str | None]]) -> str | None:
    cleaned_rows: list[list[str]] = []
    for row in raw_rows:
        cells = [" ".join((cell or "").split()) for cell in row]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return None
    width = max(len(r) for r in cleaned_rows)
    if width < 2:
        return None

    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]
    # Escape pipes inside cells
    escaped = [[c.replace("|", "\\|") for c in r] for r in padded]
    header = "| " + " | ".join(escaped[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in escaped[1:]]
    return "\n".join([header, sep, *body])


def extract_tables_from_pdf(
    pdf_path: Path,
    min_drawings: int = 4,
) -> dict[int, list[ExtractedTable]]:
    """Extract markdown tables on pages that exhibit ruling-line drawings."""
    flagged_pages: list[int] = []
    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc):
            if len(page.get_drawings()) >= min_drawings:
                flagged_pages.append(idx + 1)

    if not flagged_pages:
        return {}

    tables_by_page: dict[int, list[ExtractedTable]] = {}
    with pdfplumber.open(pdf_path) as pdf:
        for page_num in flagged_pages:
            if page_num > len(pdf.pages):
                continue
            pl_page = pdf.pages[page_num - 1]
            raw_tables = pl_page.extract_tables() or []
            extracted: list[ExtractedTable] = []
            for raw_table in raw_tables:
                md = _format_markdown_table(raw_table)
                if md:
                    extracted.append(ExtractedTable(page=page_num, markdown=md))
            if extracted:
                tables_by_page[page_num] = extracted

    return tables_by_page
