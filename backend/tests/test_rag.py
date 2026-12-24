from itertools import pairwise

import pytest

from app.rag.chunking import MIN_CHUNK_CHARS, chunk_pages, split_text
from app.rag.metadata import ReportMeta, parse_filename, with_context
from app.rag.pdf import clean_text
from app.rag.retrieval import build_prompt
from app.rag.store import SearchHit


def test_clean_text_collapses_layout_whitespace():
    assert clean_text("  Revenue   grew \n\n\n\n  by 5%.  ") == "Revenue grew\n\nby 5%."


def test_clean_text_shortens_markdown_tables_and_drops_images():
    page = (
        "<!-- image -->\n\n"
        "| Item            | 2024      |\n"
        "|-----------------|-----------|\n"
        "| Sales revenue   | 985 030   |"
    )
    assert clean_text(page) == "| Item | 2024 |\n|---|---|\n| Sales revenue | 985 030 |"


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


def test_chunks_keep_current_section_across_pages():
    pages = [
        "## Revenue\n\nSales revenue grew to PLN 985 m in 2024.",
        "| Item | 2024 |\n|---|---|\n| Sales revenue | 985 030 |\n| Net profit | 480 |",
        "## Risks\n\nThe main risks are currency and project delays.",
    ]
    chunks = chunk_pages(pages)

    # A page without its own heading keeps the section from the page before.
    assert [c.section for c in chunks] == ["Revenue", "Revenue", "Risks"]
    assert chunks[1].text == pages[1]


def test_section_changes_within_a_page():
    page = "## First\n\n" + "Alpha text here. " * 40 + "\n## Second\n\n" + "Beta text. " * 60
    chunks = chunk_pages([page], size=400, overlap=50)

    assert chunks[0].section == "First"
    assert chunks[-1].section == "Second"


def test_with_context_prefixes_title_and_section():
    assert with_context("KGHM financial statements 2024", "Equity", "| 2 000 |") == (
        "KGHM financial statements 2024\nSection: Equity\n\n| 2 000 |"
    )
    assert with_context("", "", "plain") == "plain"


def test_parse_filename_reads_company_year_and_kind():
    meta = parse_filename("kghm_2024_financial_statements.pdf")

    assert meta == ReportMeta("KGHM Polska Miedź", 2024, "financial statements")
    assert meta.title == "KGHM Polska Miedź financial statements 2024"


def test_parse_filename_rejects_unexpected_names():
    with pytest.raises(ValueError):
        parse_filename("report.pdf")


def test_build_prompt_numbers_sources():
    hits = [
        SearchHit("a.pdf", 3, "Revenue was PLN 10 m.", 0.1),
        SearchHit("b.pdf", 7, "Net profit was PLN 2 m.", 0.2),
    ]
    prompt = build_prompt("What was the revenue?", hits)

    assert "[1] a.pdf, page 3\nRevenue was PLN 10 m." in prompt
    assert "[2] b.pdf, page 7\nNet profit was PLN 2 m." in prompt
    assert prompt.endswith("Question: What was the revenue?")


def test_build_prompt_adds_context_header_to_sources():
    hit = SearchHit("kghm.pdf", 9, "| Total equity | 31 154 |", 0.1, "KGHM 2024", "Equity")

    assert "[1] kghm.pdf, page 9\nKGHM 2024\nSection: Equity\n\n| Total equity" in build_prompt(
        "Equity?", [hit]
    )


def test_build_prompt_without_sources():
    assert "No sources found." in build_prompt("Anything?", [])
