"""
Finding the report fragments relevant to a question and putting them into the prompt.

Before the vector search, the model reads the question and says which companies and years it
is about (``extract_filter``). The search then covers only the matching reports:

- companies: hard filter, several companies allowed ("KGHM vs PKO");
- years: a question about year Y searches the reports for Y-1, Y and Y+1. The report for
  Y+1 has Y as comparative figures, and the report for Y-1 describes events after its
  balance sheet date and plans for Y (e.g. new CEOs "at the start of 2024" are in the 2023
  report). If no report matches the years, only the companies are used;
- nothing recognised, or the model call fails: the search covers all reports.
"""

import asyncio
import logging

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app import llm
from app.db import SessionLocal
from app.prompts import load_prompt
from app.rag import store
from app.rag.metadata import with_context
from app.rag.store import SearchHit

TOP_K = 6

logger = logging.getLogger(__name__)


class ReportFilter(BaseModel):
    companies: list[str] = Field(
        default_factory=list, description="Companies the question is about, as in the list"
    )
    years: list[int] = Field(default_factory=list, description="Years the question asks about")


async def retrieve(question: str, k: int = TOP_K) -> list[SearchHit]:
    """Return the ``k`` chunks most similar to the question, from the reports it is about."""
    report_filter, vector = await asyncio.gather(
        extract_filter_or_none(question), llm.embed_query(question)
    )
    return await search(vector, report_filter, k)


async def extract_filter_or_none(question: str) -> ReportFilter:
    """``extract_filter``, or an empty filter (search everything) if the model call fails."""
    try:
        return await extract_filter(question)
    except Exception:
        logger.exception("Could not read companies and years from the question; not filtering")
        return ReportFilter()


async def extract_filter(question: str) -> ReportFilter:
    """Ask the model which known companies and which years the question is about."""
    async with SessionLocal() as session:
        known = await store.companies(session)
    system = load_prompt("query_filter").format(companies="\n".join(f"- {c}" for c in known))
    found = await llm.generate_structured(question, ReportFilter, system=system)
    # The model may answer with a name that is not in the reports; keep known ones only.
    by_lower = {c.lower(): c for c in known}
    companies = [by_lower[c.lower()] for c in found.companies if c.lower() in by_lower]
    return ReportFilter(companies=sorted(set(companies)), years=sorted(set(found.years)))


async def search(
    vector: list[float], report_filter: ReportFilter, k: int = TOP_K
) -> list[SearchHit]:
    """Return the ``k`` chunks closest to the question vector within the filtered reports."""
    async with SessionLocal() as session:
        document_ids = await matching_documents(session, report_filter)
        return await store.search_chunks(session, vector, k, document_ids)


async def matching_documents(
    session: AsyncSession, report_filter: ReportFilter
) -> list[int] | None:
    """IDs of the reports to search, or None to search all of them."""
    companies = report_filter.companies or None
    report_years = {y + d for y in report_filter.years for d in (-1, 0, 1)} or None
    if report_years:
        ids = await store.document_ids(session, companies, report_years)
        if ids:
            return ids
    if companies:
        return await store.document_ids(session, companies, None)
    return None


def build_prompt(question: str, hits: list[SearchHit]) -> str:
    """Put numbered sources and the question into the user prompt; [n] in answers refers to them."""
    sources = "\n\n".join(
        f"[{i}] {hit.filename}, page {hit.page}\n{with_context(hit.title, hit.section, hit.content)}"
        for i, hit in enumerate(hits, 1)
    )
    return load_prompt("chat_user").format(
        sources=sources or "No sources found.", question=question
    )
