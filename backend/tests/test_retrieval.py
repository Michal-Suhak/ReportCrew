import asyncio

import pytest

from app.rag import retrieval
from app.rag.retrieval import QueryAnalysis, fuse
from app.rag.store import SearchHit

# documents: id -> (company, year)
DOCUMENTS = {
    1: ("CD PROJEKT", 2022),
    2: ("CD PROJEKT", 2024),
    3: ("KGHM Polska Miedź", 2024),
    4: ("PKO Bank Polski", 2024),
}


@pytest.fixture(autouse=True)
def fake_store(monkeypatch):
    async def document_ids(session, companies, years):
        return [
            i
            for i, (company, year) in DOCUMENTS.items()
            if (companies is None or company in companies) and (years is None or year in years)
        ]

    async def companies(session):
        return sorted({c for c, _ in DOCUMENTS.values()})

    monkeypatch.setattr(retrieval.store, "document_ids", document_ids)
    monkeypatch.setattr(retrieval.store, "companies", companies)


def documents_for(companies: list[str], years: list[int]) -> list[int] | None:
    return asyncio.run(
        retrieval.matching_documents(None, QueryAnalysis(companies=companies, years=years))
    )


def test_no_filter_searches_all_reports():
    assert documents_for([], []) is None


def test_year_includes_neighbouring_reports():
    # 2023 figures are compared in the 2024 report; events of early 2023 are in the 2022 one.
    assert documents_for(["CD PROJEKT"], [2023]) == [1, 2]
    assert documents_for(["CD PROJEKT"], [2025]) == [2]
    assert documents_for(["CD PROJEKT"], [2021]) == [1]


def test_several_companies_are_all_searched():
    assert documents_for(["KGHM Polska Miedź", "PKO Bank Polski"], [2024]) == [3, 4]


def test_year_without_report_falls_back_to_company():
    # e.g. "What does KGHM plan for 2026?" is answered by the 2024 report.
    assert documents_for(["KGHM Polska Miedź"], [2026]) == [3]


def test_year_alone_filters_by_year():
    assert documents_for([], [2021]) == [1]
    assert documents_for([], [2030]) is None


def test_analyze_question_keeps_only_known_companies(monkeypatch):
    seen = {}

    async def generate_structured(prompt, schema, system=None):
        seen["system"] = system
        return schema(
            companies=["kghm polska miedź", "Orlen"], years=[2024, 2024], keywords=["net profit"]
        )

    monkeypatch.setattr(retrieval.llm, "generate_structured", generate_structured)
    found = asyncio.run(retrieval.analyze_question("Zysk KGHM i Orlenu w 2024?"))

    assert found == QueryAnalysis(
        companies=["KGHM Polska Miedź"], years=[2024], keywords=["net profit"]
    )
    assert "- PKO Bank Polski" in seen["system"]


def test_retrieve_searches_everything_when_the_model_fails(monkeypatch):
    async def failing(question):
        raise RuntimeError("429 quota exceeded")

    async def embed_query(text):
        return [0.1]

    async def search(question, vector, analysis, k):
        return [analysis]

    monkeypatch.setattr(retrieval, "analyze_question", failing)
    monkeypatch.setattr(retrieval.llm, "embed_query", embed_query)
    monkeypatch.setattr(retrieval, "search", search)

    assert asyncio.run(retrieval.retrieve("Revenue?")) == [QueryAnalysis()]


def hits(*ids: int) -> list[SearchHit]:
    return [SearchHit("r.pdf", i, f"chunk {i}", 0.0, chunk_id=i) for i in ids]


def test_fuse_ranks_chunks_found_by_both_searches_first():
    by_vector = hits(1, 2, 3)
    by_text = hits(4, 3, 5)

    fused = fuse([by_vector, by_text], k=3)

    # 3 is only 3rd and 2nd, but found by both it beats each list's top hit.
    assert [h.chunk_id for h in fused] == [3, 1, 4]
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 62)


def test_fuse_with_one_empty_list_keeps_the_other_order():
    assert [h.chunk_id for h in fuse([hits(7, 8, 9), []], k=2)] == [7, 8]


def test_question_words_for_full_text_search():
    assert retrieval.WORD.findall("KGHM's C1 cost, 2024 (Q4)?") == [
        "KGHM",
        "s",
        "C1",
        "cost",
        "2024",
        "Q4",
    ]


def test_full_text_search_uses_keywords_and_falls_back_to_question_words(monkeypatch):
    seen = []

    async def search_chunks(session, vector, limit, document_ids):
        return []

    async def search_text(session, words, limit, document_ids):
        seen.append(words)
        return []

    monkeypatch.setattr(retrieval.store, "search_chunks", search_chunks)
    monkeypatch.setattr(retrieval.store, "search_text", search_text)
    question = "Ile wyniósł podatek od wydobycia?"

    asyncio.run(retrieval.search(question, [0.1], QueryAnalysis(keywords=["extraction tax"])))
    asyncio.run(retrieval.search(question, [0.1], QueryAnalysis()))

    assert seen == [["extraction", "tax"], ["Ile", "wyniósł", "podatek", "od", "wydobycia"]]


class FakeReranker:
    """Scores a text by how often it contains the query."""

    def __init__(self):
        self.seen = []

    def score(self, query, texts):
        self.seen.append((query, texts))
        return [float(t.count(query)) for t in texts]


def test_rerank_reorders_candidates_and_keeps_the_rest(monkeypatch):
    reranker = FakeReranker()
    monkeypatch.setattr(retrieval.llm, "get_reranker", lambda: reranker)
    monkeypatch.setattr(retrieval, "RERANK_CANDIDATES", 3)
    candidates = [
        SearchHit("r.pdf", 1, "other", 0.0, "KGHM 2024", "Costs", chunk_id=1),
        SearchHit("r.pdf", 2, "equity equity", 0.0, "KGHM 2024", "Equity", chunk_id=2),
        SearchHit("r.pdf", 3, "equity", 0.0, chunk_id=3),
        SearchHit("r.pdf", 4, "equity equity equity", 0.0, chunk_id=4),
    ]

    ranked = asyncio.run(retrieval.rerank_or_keep("equity", candidates))

    # Only the first 3 are reranked; the 4th stays last even with the best text.
    assert [h.chunk_id for h in ranked] == [2, 3, 1, 4]
    assert ranked[0].score == 2.0
    # The reranker reads the question and each chunk with its context header.
    query, texts = reranker.seen[0]
    assert query == "equity"
    assert texts[0] == "KGHM 2024\nSection: Costs\n\nother"


def test_failed_rerank_keeps_the_search_order(monkeypatch):
    async def failing(query, texts):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(retrieval.llm, "rerank", failing)
    candidates = hits(1, 2, 3)

    assert asyncio.run(retrieval.rerank_or_keep("q", candidates)) == candidates
