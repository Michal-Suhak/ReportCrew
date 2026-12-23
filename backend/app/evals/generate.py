"""
Generate candidate test questions from random report fragments, for manual review.

An LLM writes a question, an answer and a verbatim quote from each sampled chunk. The
expected pages are every page of any report that contains the quote, so the label does
not depend on the chunk the question came from. Candidates are appended to
``evals/candidates.jsonl`` one by one; a rerun with the same seed skips chunks already
done, so a run interrupted by API errors can be resumed. Reviewed candidates are copied to
``evals/questions.jsonl`` by hand and marked with ``review`` (accepted/rejected).

Usage (from ``backend/``)::

    uv run python -m app.evals.generate --per-document 8
"""

import argparse
import asyncio
import json
import random
import re
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app import llm
from app.config import ROOT_DIR, settings
from app.db import SessionLocal, engine
from app.models import Chunk, Document
from app.prompts import load_prompt
from app.rag.pdf import extract_pages

CANDIDATES_FILE = ROOT_DIR / "evals" / "candidates.jsonl"
# Free-tier chat quotas are per minute; stay well below them.
SECONDS_BETWEEN_CALLS = 5
MIN_CHUNK_CHARS = 400


class Candidate(BaseModel):
    usable: bool
    category: Literal["text_fact", "table_figure", "acronym", "date_or_name"]
    question: str
    answer: str = Field(description="Short answer with units, e.g. 'PLN 985,030 thousand'")
    quote: str = Field(description="Exact substring of the fragment that contains the answer")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def find_pages(quote: str, pages_by_file: dict[str, list[str]]) -> list[dict]:
    """Every report page whose text contains the quote (whitespace and case ignored)."""
    needle = normalize(quote)
    expected = []
    for filename, pages in pages_by_file.items():
        found = [i for i, text in enumerate(pages, 1) if needle in normalize(text)]
        if found:
            expected.append({"filename": filename, "pages": found})
    return expected


async def sample_chunks(per_document: int, seed: int) -> list[tuple[str, int, str]]:
    async with SessionLocal() as session:
        rows = await session.execute(
            select(Document.filename, Chunk.page, Chunk.content)
            .join(Document)
            .where(func.length(Chunk.content) >= MIN_CHUNK_CHARS)
            .order_by(Document.filename, Chunk.id)
        )
        by_file: dict[str, list[tuple[str, int, str]]] = {}
        for row in rows:
            by_file.setdefault(row.filename, []).append(tuple(row))
    rng = random.Random(seed)
    return [c for chunks in by_file.values() for c in rng.sample(chunks, per_document)]


def done_sources() -> set[tuple[str, int]]:
    """(filename, page) of chunks already turned into candidates or rejected."""
    if not CANDIDATES_FILE.exists():
        return set()
    with CANDIDATES_FILE.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {(r["source"]["filename"], r["source"]["page"]) for r in rows}


def append(row: dict) -> None:
    with CANDIDATES_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


async def generate(per_document: int, seed: int) -> None:
    pages_by_file = {p.name: extract_pages(p) for p in sorted(settings.data_dir.glob("*.pdf"))}
    system = load_prompt("eval_question")
    done = done_sources()
    for filename, page, content in await sample_chunks(per_document, seed):
        if (filename, page) in done:
            continue
        try:
            c = await llm.generate_structured(content, Candidate, system=system)
        # Overloaded or rate-limited API (or a malformed reply): skip, a rerun retries it.
        except Exception as e:  # noqa: BLE001
            print(f"{'api error':>15}  {filename} p{page}: {str(e)[:80]}", flush=True)
            await asyncio.sleep(SECONDS_BETWEEN_CALLS)
            continue
        expected = find_pages(c.quote, pages_by_file) if c.usable else []
        status = "ok" if expected else ("unusable" if not c.usable else "quote not found")
        print(f"{status:>15}  {filename} p{page}: {c.question}", flush=True)
        append(
            {
                "id": "gen-{}-{}-p{}".format(*filename.split("_")[:2], page),
                "status": status,
                "lang": "en",
                "category": c.category,
                "question": c.question,
                "expected": expected,
                "answer": c.answer,
                "quote": c.quote,
                "source": {"filename": filename, "page": page},
            }
        )
        await asyncio.sleep(SECONDS_BETWEEN_CALLS)
    await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--per-document", type=int, default=8, help="chunks sampled per report")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    asyncio.run(generate(args.per_document, args.seed))
    print(f"candidates in {CANDIDATES_FILE.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
