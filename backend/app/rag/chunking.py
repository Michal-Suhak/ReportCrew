"""Splitting page text into overlapping chunks that never cross a page boundary."""

from dataclasses import dataclass

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
# Shorter pieces (page numbers, headers) carry no useful content.
MIN_CHUNK_CHARS = 50


@dataclass(frozen=True)
class Chunk:
    page: int
    text: str


def chunk_pages(
    pages: list[str], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    """Split each page into chunks of up to ``size`` characters, keeping its page number."""
    chunks: list[Chunk] = []
    for number, text in enumerate(pages, start=1):
        chunks.extend(Chunk(number, piece) for piece in split_text(text, size, overlap))
    return chunks


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """
    Split text into windows of up to ``size`` characters.

    A window ends at the last line break or sentence end in its second half, so
    chunks rarely cut sentences. The next window starts ``overlap`` characters
    earlier, at a word boundary.
    """
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            half = start + size // 2
            cut = max(text.rfind("\n", half, end), text.rfind(". ", half, end) + 1)
            if cut > half:
                end = cut
        piece = text[start:end].strip()
        if len(piece) >= MIN_CHUNK_CHARS:
            pieces.append(piece)
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return pieces
