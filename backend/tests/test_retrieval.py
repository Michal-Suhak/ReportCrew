import asyncio

import pytest

from app.rag import retrieval
from app.rag.retrieval import ReportFilter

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
        retrieval.matching_documents(None, ReportFilter(companies=companies, years=years))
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


def test_extract_filter_keeps_only_known_companies(monkeypatch):
    seen = {}

    async def generate_structured(prompt, schema, system=None):
        seen["system"] = system
        return schema(companies=["kghm polska miedź", "Orlen"], years=[2024, 2024])

    monkeypatch.setattr(retrieval.llm, "generate_structured", generate_structured)
    found = asyncio.run(retrieval.extract_filter("Zysk KGHM i Orlenu w 2024?"))

    assert found == ReportFilter(companies=["KGHM Polska Miedź"], years=[2024])
    assert "- PKO Bank Polski" in seen["system"]


def test_retrieve_searches_everything_when_the_model_fails(monkeypatch):
    async def failing(question):
        raise RuntimeError("429 quota exceeded")

    async def embed_query(text):
        return [0.1]

    async def search(vector, report_filter, k):
        return [report_filter]

    monkeypatch.setattr(retrieval, "extract_filter", failing)
    monkeypatch.setattr(retrieval.llm, "embed_query", embed_query)
    monkeypatch.setattr(retrieval, "search", search)

    assert asyncio.run(retrieval.retrieve("Revenue?")) == [ReportFilter()]
