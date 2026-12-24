"""
Ingest PDF reports: extract text, chunk with context headers, embed and store in pgvector.

Usage (from ``backend/``)::

    uv run python -m app.rag.ingest              # every PDF in data/
    uv run python -m app.rag.ingest FILE.pdf ...
    uv run python -m app.rag.ingest --force      # re-ingest unchanged files too

Files whose content did not change since the last run are skipped. The tables must
exist first: ``uv run alembic upgrade head``.
"""

import argparse
import asyncio
import hashlib
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app import llm
from app.config import settings
from app.db import SessionLocal, engine
from app.rag import store
from app.rag.chunking import chunk_pages
from app.rag.metadata import parse_filename, with_context
from app.rag.pdf import extract_pages

EMBED_BATCH = 50
# Free-tier quotas are per minute, so a rate-limited batch waits and retries.
RATE_LIMIT_WAIT_S = 60
RATE_LIMIT_RETRIES = 10


async def embed_in_batches(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i : i + EMBED_BATCH]
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            try:
                vectors.extend(await llm.embed_documents(batch))
                break
            except Exception as e:
                if "429" not in str(e) or attempt == RATE_LIMIT_RETRIES:
                    raise
                print(f"  rate limited, waiting {RATE_LIMIT_WAIT_S}s", flush=True)
                await asyncio.sleep(RATE_LIMIT_WAIT_S)
        print(f"  embedded {len(vectors)}/{len(texts)}", flush=True)
    return vectors


async def ingest_file(session: AsyncSession, path: Path, force: bool) -> None:
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if not force and await store.document_hash(session, path.name) == sha256:
        print(f"{path.name}: unchanged, skipped")
        return

    meta = parse_filename(path.name)
    pages = extract_pages(path)
    chunks = chunk_pages(pages)
    print(f"{path.name}: {len(pages)} pages, {len(chunks)} chunks", flush=True)
    embeddings = await embed_in_batches(
        [with_context(meta.title, c.section, c.text) for c in chunks]
    )
    await store.save_document(session, path.name, meta, sha256, len(pages), chunks, embeddings)
    print(f"{path.name}: stored")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", type=Path, help="PDFs (default: all in data/)")
    parser.add_argument("--force", action="store_true", help="re-ingest unchanged files")
    args = parser.parse_args()

    files = args.files or sorted(settings.data_dir.glob("*.pdf"))
    if not files:
        raise SystemExit(f"No PDFs found in {settings.data_dir}")

    try:
        async with SessionLocal() as session:
            for path in files:
                await ingest_file(session, path, args.force)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
