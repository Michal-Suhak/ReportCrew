"""FastAPI: REST API + streaming SSE."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app import llm
from app.config import settings
from app.db import engine
from app.prompts import load_prompt
from app.rag.retrieval import build_prompt, retrieve

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = load_prompt("chat_system")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Local embedding and reranking models take seconds to load; do it at startup, not on the
    # first question.
    await asyncio.to_thread(llm.get_embeddings)
    await asyncio.to_thread(llm.get_reranker)
    yield
    await engine.dispose()


app = FastAPI(title="ReportCrew API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/documents/{filename}")
def document(filename: str) -> FileResponse:
    """Serve a report PDF inline, so the browser can open it at a page (``#page=N``)."""
    data_dir = settings.data_dir.resolve()
    path = (data_dir / filename).resolve()
    # Only plain PDF names inside data/; rejects "../" and other paths.
    if path.parent != data_dir or path.suffix.lower() != ".pdf" or not path.is_file():
        raise HTTPException(status_code=404, detail="Document not found")
    return FileResponse(
        path, media_type="application/pdf", filename=path.name, content_disposition_type="inline"
    )


@app.post("/api/chat")
async def chat(req: ChatRequest) -> EventSourceResponse:
    """
    Answer from the reports, streamed as SSE events.

    Events: ``sources`` (list of {"id", "filename", "page", "text"}; answers cite them as
    [id]), then ``token`` ({"text": ...}) for each chunk, then ``done``. If retrieval or the
    model fails: ``error`` ({"message": ...}).
    """

    async def events():
        try:
            hits = await retrieve(req.message)
            sources = [
                {"id": i, "filename": h.filename, "page": h.page, "text": h.content}
                for i, h in enumerate(hits, 1)
            ]
            yield {"event": "sources", "data": json.dumps(sources)}

            prompt = build_prompt(req.message, hits)
            async for text in llm.stream(prompt, system=SYSTEM_PROMPT):
                yield {"event": "token", "data": json.dumps({"text": text})}
        except Exception:
            logger.exception("Chat answer failed")
            message = "Could not answer right now. Please try again."
            yield {"event": "error", "data": json.dumps({"message": message})}
            return
        yield {"event": "done", "data": "{}"}

    return EventSourceResponse(events())
