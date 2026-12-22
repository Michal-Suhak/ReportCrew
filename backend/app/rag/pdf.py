"""Text extraction from PDF files, one string per page."""

import re
from pathlib import Path

from pypdf import PdfReader


def extract_pages(path: Path) -> list[str]:
    """Return cleaned text of each page; index 0 is page 1."""
    return [clean_text(page.extract_text() or "") for page in PdfReader(path).pages]


def clean_text(text: str) -> str:
    """Collapse repeated spaces and blank lines left by PDF layout."""
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
