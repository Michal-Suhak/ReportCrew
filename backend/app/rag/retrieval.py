"""
Finding the report fragments relevant to a question and putting them into the prompt.

Before searching, one model call reads the question (``analyze_question``): which companies
and years it is about, and English keywords for the full-text search. The search then covers
only the matching reports:

- companies: hard filter, several companies allowed ("KGHM vs PKO");
- years: a question about year Y searches the reports for Y-1, Y and Y+1. The report for
  Y+1 has Y as comparative figures, and the report for Y-1 describes events after its
  balance sheet date and plans for Y (e.g. new CEOs "at the start of 2024" are in the 2023
  report). If no report matches the years, only the companies are used;
- nothing recognised, or the model call fails: the search covers all reports.

The search is hybrid: vector search (meaning, paraphrases, other languages) and Postgres
full-text search (exact words: names, acronyms, figure labels) each return ``POOL``
candidates, merged by Reciprocal Rank Fusion (``fuse``). The full-text search uses the
model's keywords, not the question itself: the reports are in English, so Polish words would
match nothing, and company names or years match hundreds of chunks. Without keywords (the
model call failed) it falls back to the question's words.

Finally a reranker (``settings.rerank_model``) reads the question with each of the best
``RERANK_CANDIDATES`` chunks and reorders them. It gets the question, not the keywords, and
each chunk with its context header. If reranking is off or fails, the fused order is kept.
"""

import asyncio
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


async def retrieve(question: str, k: int = TOP_K) -> list[SearchHit]:
    """Return the ``k`` chunks most similar to the question, from the reports it is about."""
    analysis, vector = await asyncio.gather(
        analyze_question_or_empty(question), llm.embed_query(question)
    )
    return await search(question, vector, analysis, k)


async def analyze_question_or_empty(question: str) -> QueryAnalysis:
    """``analyze_question``, or an empty analysis (no filter, question words) on model errors."""
    try:
        return await analyze_question(question)
    except Exception:
        logger.exception("Could not analyze the question; searching without filter or keywords")
        return QueryAnalysis()


async def analyze_question(question: str) -> QueryAnalysis:
    """Ask the model for the question's known companies, years and English keywords."""
    async with SessionLocal() as session:
        known = await store.companies(session)
    system = load_prompt("query_analysis").format(companies="\n".join(f"- {c}" for c in known))
    found = await llm.generate_structured(question, QueryAnalysis, system=system)
    # The model may answer with a name that is not in the reports; keep known ones only.
    by_lower = {c.lower(): c for c in known}
    companies = [by_lower[c.lower()] for c in found.companies if c.lower() in by_lower]
    return QueryAnalysis(
        companies=sorted(set(companies)), years=sorted(set(found.years)), keywords=found.keywords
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


def build_prompt(question: str, hits: list[SearchHit]) -> str:
    """Put numbered sources and the question into the user prompt; [n] in answers refers to them."""
    sources = "\n\n".join(
        f"[{i}] {hit.filename}, page {hit.page}\n{with_context(hit.title, hit.section, hit.content)}"
        for i, hit in enumerate(hits, 1)
    )
    return load_prompt("chat_user").format(
        sources=sources or "No sources found.", question=question
    )
