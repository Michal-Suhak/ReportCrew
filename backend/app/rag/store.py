"""Reading and writing documents and their chunks."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Chunk as ChunkRow
from app.models import Document
from app.rag.chunking import Chunk
from app.rag.metadata import ReportMeta


@dataclass(frozen=True)
class SearchHit:
    filename: str
    page: int
    content: str
    distance: float
    title: str = ""
    section: str = ""


async def search_chunks(
    session: AsyncSession,
    embedding: Sequence[float],
    limit: int,
    document_ids: Collection[int] | None = None,
) -> list[SearchHit]:
    """
    Return the chunks closest to ``embedding`` by cosine distance, nearest first.

    With ``document_ids``, only chunks of those documents are searched.
    """
    distance = ChunkRow.embedding.cosine_distance(embedding)
    query = (
        select(Document, ChunkRow.page, ChunkRow.section, ChunkRow.content, distance)
        .join(Document)
        .order_by(distance)
        .limit(limit)
    )
    if document_ids is not None:
        query = query.where(ChunkRow.document_id.in_(document_ids))
        # The HNSW index returns the ef_search (default 40) nearest chunks and the filter
        # runs on those, so a filter can leave fewer than ``limit``. Iterative scan keeps
        # reading the index until enough chunks pass (pgvector 0.8+), in exact order.
        await session.execute(select(func.set_config("hnsw.iterative_scan", "strict_order", True)))
    rows = await session.execute(query)
    return [
        SearchHit(
            filename=doc.filename,
            page=page,
            content=content,
            distance=dist,
            title=ReportMeta(doc.company, doc.year, doc.kind).title,
            section=section,
        )
        for doc, page, section, content, dist in rows
    ]


async def companies(session: AsyncSession) -> list[str]:
    """Names of the companies that have reports, alphabetically."""
    return list(
        await session.scalars(select(Document.company).distinct().order_by(Document.company))
    )


async def document_ids(
    session: AsyncSession, companies: Collection[str] | None, years: Collection[int] | None
) -> list[int]:
    """IDs of the documents of ``companies`` for ``years``; None means any."""
    query = select(Document.id)
    if companies is not None:
        query = query.where(Document.company.in_(companies))
    if years is not None:
        query = query.where(Document.year.in_(years))
    return list(await session.scalars(query))


async def document_hash(session: AsyncSession, filename: str) -> str | None:
    """SHA-256 of the stored version of a file, or None if it was never ingested."""
    return await session.scalar(select(Document.sha256).where(Document.filename == filename))


async def save_document(
    session: AsyncSession,
    filename: str,
    meta: ReportMeta,
    sha256: str,
    pages: int,
    chunks: Sequence[Chunk],
    embeddings: Sequence[Sequence[float]],
) -> None:
    """Replace a document and all its chunks, then commit."""
    await session.execute(delete(Document).where(Document.filename == filename))
    session.add(
        Document(
            filename=filename,
            company=meta.company,
            year=meta.year,
            kind=meta.kind,
            sha256=sha256,
            pages=pages,
            chunks=[
                ChunkRow(page=c.page, section=c.section, content=c.text, embedding=list(e))
                for c, e in zip(chunks, embeddings, strict=True)
            ],
        )
    )
    await session.commit()
