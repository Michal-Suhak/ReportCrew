"""
Finding the report fragments relevant to a question and formatting them for the model.

A search gets a ``QueryAnalysis``: which companies and years the question is about, and English
keywords for the full-text search. The chat agent fills it in as search tool arguments; the
eval gets it from one model call per question (``analyze_question``). The search then covers
only the matching reports:

- companies: hard filter, several companies allowed ("KGHM vs PKO");
- years: a question about year Y searches the reports for Y-1, Y and Y+1. The report for
  Y+1 has Y as comparative figures, and the report for Y-1 describes events after its
  balance sheet date and plans for Y (e.g. new CEOs "at the start of 2024" are in the 2023
  report). If no report matches the years, only the companies are used;
- no companies or years: the search covers all reports.

The search is hybrid: vector search (meaning, paraphrases, other languages) and Postgres
full-text search (exact words: names, acronyms, figure labels) each return ``POOL``
candidates, merged by Reciprocal Rank Fusion (``fuse``). The full-text search uses the
keywords, not the question itself: the reports are in English, so Polish words would
match nothing, and company names or years match hundreds of chunks. Without keywords it
falls back to the question's words.

Finally a reranker (``settings.rerank_model``) reads the question with each of the best
``RERANK_CANDIDATES`` chunks and reorders them. It gets the question, not the keywords, and
each chunk with its context header. If reranking is off or fails, the fused order is kept.
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import replace

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app import llm
from app.db import SessionLocal
from app.prompts import load_prompt
from app.rag import store
from app.rag.metadata import with_context
from app.rag.store import SearchHit

TOP_K = 6
# Candidates taken from each search before fusion.
POOL = 50
# RRF constant: a hit at rank r adds 1 / (RRF_K + r). 60 is the value from the original
# paper and the usual default; it keeps one list's top hit from dominating.
RRF_K = 60
WORD = re.compile(r"[^\W_]+")
# Chunks the reranker reorders: one model pass each (~0.15 s on a CPU for the local model).
# The answer is in the fused top 30 for 98% of the eval questions; reranking 30 instead of 20
# gave hit@6 88% vs 85%.
RERANK_CANDIDATES = 30

logger = logging.getLogger(__name__)


class QueryAnalysis(BaseModel):
    companies: list[str] = Field(
        default_factory=list, description="Companies the question is about, as in the list"
    )
    years: list[int] = Field(default_factory=list, description="Years the question asks about")
    keywords: list[str] = Field(
        default_factory=list, description="English search terms, without company names or years"
    )


async def analyze_question(question: str) -> QueryAnalysis:
    """Ask the model for the question's known companies, years and English keywords."""
    async with SessionLocal() as session:
        known = await store.companies(session)
    system = load_prompt("query_analysis").format(companies=company_list(known))
    found = await llm.generate_structured(question, QueryAnalysis, system=system)
    return known_companies_only(found, known)


def company_list(known: Sequence[str]) -> str:
    return "\n".join(f"- {c}" for c in known)


def known_companies_only(analysis: QueryAnalysis, known: Sequence[str]) -> QueryAnalysis:
    """
    Keep only companies that have reports, spelled as in the database; dedupe years.

    A model may name a company that is not in the reports or spell it differently.
    """
    by_lower = {c.lower(): c for c in known}
    companies = {by_lower[c.lower()] for c in analysis.companies if c.lower() in by_lower}
    return QueryAnalysis(
        companies=sorted(companies), years=sorted(set(analysis.years)), keywords=analysis.keywords
    )


async def search(
    question: str,
    vector: list[float],
    analysis: QueryAnalysis,
    k: int = TOP_K,
    hybrid: bool = True,
    rerank: bool = True,
) -> list[SearchHit]:
    """Return the ``k`` best chunks for the question within the filtered reports."""
    async with SessionLocal() as session:
        document_ids = await matching_documents(session, analysis)
        by_vector = await store.search_chunks(session, vector, POOL, document_ids)
        if hybrid:
            words = WORD.findall(" ".join(analysis.keywords) or question)
            by_text = await store.search_text(session, words, POOL, document_ids)
    hits = fuse([by_vector, by_text], max(k, RERANK_CANDIDATES)) if hybrid else by_vector
    if rerank and llm.get_reranker() is not None:
        hits = await rerank_or_keep(question, hits)
    return hits[:k]


async def rerank_or_keep(question: str, hits: list[SearchHit]) -> list[SearchHit]:
    """Reorder the first ``RERANK_CANDIDATES`` hits by reranker score; keep order on errors."""
    head, tail = hits[:RERANK_CANDIDATES], hits[RERANK_CANDIDATES:]
    texts = [with_context(h.title, h.section, h.content) for h in head]
    try:
        scores = await llm.rerank(question, texts)
    except Exception:
        logger.exception("Reranking failed; keeping the search order")
        return hits
    ranked = sorted(zip(scores, head, strict=True), key=lambda pair: pair[0], reverse=True)
    return [replace(hit, score=score) for score, hit in ranked] + tail


def fuse(rankings: Sequence[Sequence[SearchHit]], k: int) -> list[SearchHit]:
    """
    Merge ranked lists with Reciprocal Rank Fusion and return the top ``k``.

    Each list adds ``1 / (RRF_K + rank)`` to a chunk's score, so chunks found by both
    searches rise, and the scores of the two searches never need to be comparable.
    """
    scores: dict[int, float] = {}
    hits: dict[int, SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0) + 1 / (RRF_K + rank)
            hits.setdefault(hit.chunk_id, hit)
    best = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
    return [replace(hits[i], score=scores[i]) for i in best]


async def matching_documents(session: AsyncSession, analysis: QueryAnalysis) -> list[int] | None:
    """IDs of the reports to search, or None to search all of them."""
    companies = analysis.companies or None
    report_years = {y + d for y in analysis.years for d in (-1, 0, 1)} or None
    if report_years:
        ids = await store.document_ids(session, companies, report_years)
        if ids:
            return ids
    if companies:
        return await store.document_ids(session, companies, None)
    return None


def format_sources(hits: Sequence[SearchHit], numbers: Sequence[int]) -> str:
    """Numbered passages for the model, each with its file, page and context header."""
    return "\n\n".join(
        f"[{n}] {hit.filename}, page {hit.page}\n{with_context(hit.title, hit.section, hit.content)}"
        for n, hit in zip(numbers, hits, strict=True)
    )
