"""Finding the report fragments relevant to a question and putting them into the prompt."""

from app import llm
from app.db import SessionLocal
from app.prompts import load_prompt
from app.rag import store
from app.rag.metadata import with_context
from app.rag.store import SearchHit

TOP_K = 6


async def retrieve(question: str, k: int = TOP_K) -> list[SearchHit]:
    """Return the ``k`` chunks most similar to the question."""
    vector = await llm.embed_query(question)
    async with SessionLocal() as session:
        return await store.search_chunks(session, vector, k)


def build_prompt(question: str, hits: list[SearchHit]) -> str:
    """Put numbered sources and the question into the user prompt; [n] in answers refers to them."""
    sources = "\n\n".join(
        f"[{i}] {hit.filename}, page {hit.page}\n{with_context(hit.title, hit.section, hit.content)}"
        for i, hit in enumerate(hits, 1)
    )
    return load_prompt("chat_user").format(
        sources=sources or "No sources found.", question=question
    )
