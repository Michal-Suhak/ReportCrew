from itertools import pairwise

from app.rag.chunking import MIN_CHUNK_CHARS, chunk_pages, split_text
from app.rag.pdf import clean_text


def test_clean_text_collapses_layout_whitespace():
    assert clean_text("  Revenue   grew \n\n\n\n  by 5%.  ") == "Revenue grew\n\nby 5%."


def test_short_text_is_one_chunk():
    text = "Net profit rose to PLN 1.2 bn in 2024, driven by sales."
    assert split_text(text, size=1000, overlap=100) == [text]


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} about the annual report." for i in range(200))
    pieces = split_text(text, size=300, overlap=60)

    assert len(pieces) > 1
    assert all(len(p) <= 300 for p in pieces)
    # Consecutive chunks share text, so a fact cut at a boundary is still found.
    assert all(b[:20] in a for a, b in pairwise(pieces))
    # Nothing is lost: every sentence appears in some chunk.
    assert all(any(f"number {i} " in p for p in pieces) for i in range(200))


def test_chunks_end_on_sentence_boundary():
    text = " ".join(f"Sentence number {i} about the annual report." for i in range(50))
    assert all(p.endswith(".") for p in split_text(text, size=300, overlap=60))


def test_chunks_keep_page_numbers_and_skip_tiny_pages():
    pages = ["A" * 100, "12", "B" * 100]
    chunks = chunk_pages(pages, size=1000, overlap=100)

    assert [c.page for c in chunks] == [1, 3]
    assert all(len(c.text) >= MIN_CHUNK_CHARS for c in chunks)
