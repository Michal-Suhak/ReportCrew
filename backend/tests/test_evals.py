import pytest

from app.evals.generate import find_pages
from app.evals.retrieval import (
    RESULTS_DIR,
    QuestionResult,
    first_relevant_rank,
    load_analyses,
    load_questions,
    summarize,
)
from app.rag.store import SearchHit


def hit(filename: str, page: int) -> SearchHit:
    return SearchHit(filename, page, "text", 0.1)


EXPECTED = [{"filename": "pko.pdf", "pages": [36, 59]}, {"filename": "cdp.pdf", "pages": [3]}]


def test_rank_of_first_chunk_from_an_expected_page():
    hits = [hit("pko.pdf", 12), hit("kghm.pdf", 36), hit("pko.pdf", 59), hit("pko.pdf", 36)]
    assert first_relevant_rank(hits, EXPECTED) == 3


def test_answer_may_be_in_any_of_several_reports():
    assert first_relevant_rank([hit("pko.pdf", 1), hit("cdp.pdf", 3)], EXPECTED) == 2


def test_no_rank_when_answer_page_is_missing():
    assert first_relevant_rank([hit("pko.pdf", 1), hit("kghm.pdf", 36)], EXPECTED) is None


def test_summary_counts_hits_per_cutoff_and_mrr():
    ranks = [1, 2, 4, 15, None]
    summary = summarize([QuestionResult(str(i), "q", rank) for i, rank in enumerate(ranks)])

    assert summary == pytest.approx(
        {
            "hit@1": 1 / 5,
            "hit@3": 2 / 5,
            "hit@6": 3 / 5,
            "hit@20": 4 / 5,
            "hit@30": 4 / 5,
            "mrr": (1 + 1 / 2 + 1 / 4 + 1 / 15) / 5,
        }
    )


def test_question_file_is_valid():
    questions = load_questions()

    assert len(questions) >= 10
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        assert q["question"] and q["answer"]
        assert q["expected"]
        for e in q["expected"]:
            assert e["filename"].endswith(".pdf") and e["pages"]


def test_find_pages_matches_quote_in_every_report_ignoring_layout():
    pages_by_file = {
        "cdp_2023.pdf": ["Intro", "Sales revenue\n1 230 199  thousand"],
        "cdp_2024.pdf": ["sales  revenue 1 230 199 thousand (2023)", "Other"],
        "pko.pdf": ["Net profit 9,304"],
    }

    assert find_pages("Sales revenue 1 230 199", pages_by_file) == [
        {"filename": "cdp_2023.pdf", "pages": [2]},
        {"filename": "cdp_2024.pdf", "pages": [1]},
    ]
    assert find_pages("not in any report", pages_by_file) == []


def test_saved_analyses_cover_every_question():
    analyses = load_analyses("hybrid-keywords")

    assert set(analyses) == {q["id"] for q in load_questions()}
    assert (RESULTS_DIR / "hybrid-keywords.json").exists()
