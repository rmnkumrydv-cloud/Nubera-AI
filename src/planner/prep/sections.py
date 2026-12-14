"""Section header detection and hierarchical section_path tracking."""

from __future__ import annotations

import re

_NUMERIC_SEC_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?(?:\s+|$)")
_ALPHA_SUB_RE = re.compile(r"^\(([a-z0-9]{1,3})\)(?:\s+|$)", re.IGNORECASE)
_ROMAN_RE = re.compile(r"^([ivx]{1,5})\.(?:\s+|$)", re.IGNORECASE)
_REGULATION_RE = re.compile(r"^(Regulation\s+\d+[A-Z]?)\b", re.IGNORECASE)
_ANNEXURE_RE = re.compile(r"^(Annexure(?:\s*[-–]?\s*[A-Z0-9]+)?)\b", re.IGNORECASE)
_CHAPTER_RE = re.compile(r"^(CHAPTER\s+[A-Z0-9]+)\b", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"^(Clause\s+\d+(?:\.\d+)*)\b", re.IGNORECASE)


def detect_section_marker(
    text: str,
    font_size: float = 10.0,
    median_size: float = 10.0,
    is_bold: bool = False,
) -> tuple[int, str] | None:
    """Return (depth, label) if text starts a section or heading, else None."""
    stripped = text.strip()
    if not stripped:
        return None

    for pattern, depth in (
        (_CHAPTER_RE, 1),
        (_ANNEXURE_RE, 1),
        (_REGULATION_RE, 1),
        (_CLAUSE_RE, 2),
    ):
        m = pattern.match(stripped)
        if m:
            return depth, m.group(1).strip()

    m_num = _NUMERIC_SEC_RE.match(stripped)
    if m_num:
        token = m_num.group(1)
        # Avoid matching years like "2025 " or plain numbers unless short section tag
        parts = token.split(".")
        first_val = int(parts[0])
        if len(parts) > 1 or (1 <= first_val <= 99):
            return len(parts), token

    m_rom = _ROMAN_RE.match(stripped)
    if m_rom and len(stripped) <= 160:
        return 3, m_rom.group(1).lower()

    m_alp = _ALPHA_SUB_RE.match(stripped)
    if m_alp:
        return 4, f"({m_alp.group(1).lower()})"

    # Font-based heading when no explicit numbering marker matched
    if len(stripped) <= 110 and not stripped.endswith(".") and (
        font_size >= median_size * 1.15 or (is_bold and len(stripped.split()) <= 12)
    ):
        return 1, stripped[:60]

    return None


class SectionTracker:
    """Tracks hierarchical section_path across lines of a document."""

    def __init__(self, median_size: float = 10.0) -> None:
        self.median_size = median_size
        self._stack: list[tuple[int, str]] = []

    def update(self, text: str, font_size: float = 10.0, is_bold: bool = False) -> list[str]:
        """Update current section path if line starts a section; return current path."""
        marker = detect_section_marker(
            text, font_size=font_size, median_size=self.median_size, is_bold=is_bold
        )
        if marker is not None:
            depth, label = marker
            while self._stack and self._stack[-1][0] >= depth:
                self._stack.pop()
            self._stack.append((depth, label))
        return [label for _, label in self._stack]
