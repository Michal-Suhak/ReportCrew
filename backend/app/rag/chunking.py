"""
Splitting page text into overlapping chunks that never cross a page boundary.

Each chunk records the section it comes from: the last Markdown heading before it, carried
over from earlier pages.
"""

import re
from dataclasses import dataclass

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
# Shorter pieces (page numbers, headers) carry no useful content.
MIN_CHUNK_CHARS = 50

HEADING = re.compile(r"^#{1,6} +(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    page: int
    section: str
    text: str


def chunk_pages(
    pages: list[str], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    """Split each page into chunks of up to ``size`` characters, keeping page and section."""
    chunks: list[Chunk] = []
    section = ""
    for number, text in enumerate(pages, start=1):
        headings = [(m.start(), m.group(1).strip()) for m in HEADING.finditer(text)]
        for start, end in split_spans(text, size, overlap):
            section = next((h for pos, h in reversed(headings) if pos <= start), section)
            chunks.append(Chunk(number, section, text[start:end].strip()))
        if headings:
            section = headings[-1][1]
    return chunks


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into windows of up to ``size`` characters (see ``split_spans``)."""
    return [text[start:end].strip() for start, end in split_spans(text, size, overlap)]


def split_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """
    Return ``(start, end)`` offsets of windows of up to ``size`` characters.

    A window ends at the last line break or sentence end in its second half, so
    chunks rarely cut sentences. The next window starts ``overlap`` characters
    earlier, at a word boundary. Windows shorter than ``MIN_CHUNK_CHARS`` are skipped.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            half = start + size // 2
            cut = max(text.rfind("\n", half, end), text.rfind(". ", half, end) + 1)
            if cut > half:
                end = cut
        if len(text[start:end].strip()) >= MIN_CHUNK_CHARS:
            spans.append((start, end))
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return spans
