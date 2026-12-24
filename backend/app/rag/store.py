"""Reading and writing documents and their chunks."""

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import delete, select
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
    session: AsyncSession, embedding: Sequence[float], limit: int
) -> list[SearchHit]:
    """Return the chunks closest to ``embedding`` by cosine distance, nearest first."""
    distance = ChunkRow.embedding.cosine_distance(embedding)
    rows = await session.execute(
        select(Document, ChunkRow.page, ChunkRow.section, ChunkRow.content, distance)
        .join(Document)
        .order_by(distance)
        .limit(limit)
    )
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
