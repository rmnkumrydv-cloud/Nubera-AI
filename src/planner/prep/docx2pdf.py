"""DOCX to PDF conversion using headless LibreOffice, with python-docx fallback."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import docx


@dataclass
class DocxLine:
    """Extracted line from a DOCX fallback when LibreOffice is unavailable."""

    text: str
    is_bold: bool = False
    is_heading: bool = False


def find_soffice() -> str | None:
    """Return path to soffice binary if installed on PATH."""
    return shutil.which("soffice") or shutil.which("libreoffice")


def convert_docx_to_pdf(docx_path: Path, out_dir: Path) -> Path | None:
    """Convert DOCX to PDF via LibreOffice headless; return None if unavailable."""
    soffice = find_soffice()
    if not soffice:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        soffice,
        "--headless",
        "--convert-to",
        "pdf",
        "--outdir",
        str(out_dir),
        str(docx_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if res.returncode != 0:
        return None
    pdf_path = out_dir / f"{docx_path.stem}.pdf"
    return pdf_path if pdf_path.exists() else None


def extract_docx_fallback(docx_path: Path) -> list[DocxLine]:
    """Fallback extractor when LibreOffice is absent; all content maps to page 1."""
    document = docx.Document(str(docx_path))
    lines: list[DocxLine] = []

    for para in document.paragraphs:
        text = " ".join(para.text.split())
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        is_heading = "heading" in style_name or "title" in style_name
        runs = [r for r in para.runs if r.text.strip()]
        is_bold = bool(runs) and all(bool(r.bold) for r in runs)
        lines.append(DocxLine(text=text, is_bold=is_bold or is_heading, is_heading=is_heading))

    for table in document.tables:
        rows: list[list[str]] = []
        for row in table.rows:
            cells = [" ".join(cell.text.split()) for cell in row.cells]
            if any(cells):
                rows.append(cells)
        if rows:
            width = max(len(r) for r in rows)
            padded = [r + [""] * (width - len(r)) for r in rows]
            header = "| " + " | ".join(padded[0]) + " |"
            sep = "| " + " | ".join(["---"] * width) + " |"
            body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
            md = "\n".join([header, sep, *body])
            lines.append(DocxLine(text=md, is_bold=False, is_heading=False))

    return lines
