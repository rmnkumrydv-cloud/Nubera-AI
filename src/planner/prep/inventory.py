"""Inventory raw regulatory documents and deduplicate identical files."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pymupdf


@dataclass
class DocumentRecord:
    """Metadata for a unique source document in data/raw."""

    doc_id: str
    filename: str
    ext: str
    sha256: str
    size_bytes: int
    page_count: int
    issuer: str
    date_str: str
    display_date: str
    short_title: str
    path: str


def _format_display_date(date_str: str) -> str:
    for fmt, out_fmt in (("%Y-%m-%d", "%d %b %Y"), ("%Y-%m", "%b %Y")):
        try:
            return datetime.strptime(date_str, fmt).strftime(out_fmt)
        except ValueError:
            continue
    return date_str


def parse_filename_metadata(filename: str) -> tuple[str, str, str, str]:
    """Extract (doc_id, issuer, date_str, short_title) from standard filename."""
    stem = Path(filename).stem
    parts = stem.split("_", 3)
    if len(parts) == 4 and re.fullmatch(r"\d{2}", parts[0]):
        doc_id, issuer, date_str, title_slug = parts
        title = title_slug.replace("_", " ").replace("-", " ")
        return doc_id, issuer, date_str, title
    return stem[:2], "UNKNOWN", "", stem.replace("_", " ").replace("-", " ")


def compute_sha256(path: Path) -> str:
    """Return hex SHA-256 digest for a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def build_inventory(raw_dir: Path) -> tuple[list[DocumentRecord], list[str]]:
    """Scan raw_dir, compute hashes and page counts, and skip duplicate files."""
    records: list[DocumentRecord] = []
    skipped_duplicates: list[str] = []
    seen_hashes: dict[str, str] = {}

    files = sorted(
        p
        for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pdf", ".docx"}
    )
    for path in files:
        digest = compute_sha256(path)
        if digest in seen_hashes:
            skipped_duplicates.append(f"{path.name} (duplicate of {seen_hashes[digest]})")
            continue
        seen_hashes[digest] = path.name

        ext = path.suffix.lower()
        page_count = 1
        if ext == ".pdf":
            with pymupdf.open(path) as doc:
                page_count = len(doc)

        doc_id, issuer, date_str, short_title = parse_filename_metadata(path.name)
        records.append(
            DocumentRecord(
                doc_id=doc_id,
                filename=path.name,
                ext=ext,
                sha256=digest,
                size_bytes=path.stat().st_size,
                page_count=page_count,
                issuer=issuer,
                date_str=date_str,
                display_date=_format_display_date(date_str),
                short_title=short_title,
                path=str(path),
            )
        )
    return records, skipped_duplicates


def write_manifest(
    index_dir: Path,
    records: list[DocumentRecord],
    skipped_duplicates: list[str],
    chunk_counts: dict[str, int] | None = None,
) -> Path:
    """Write data/index/manifest.json."""
    index_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "document_count": len(records),
        "skipped_duplicates": skipped_duplicates,
        "documents": [
            {
                **asdict(rec),
                "chunk_count": (chunk_counts or {}).get(rec.doc_id, 0),
            }
            for rec in records
        ],
    }
    out_path = index_dir / "manifest.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
