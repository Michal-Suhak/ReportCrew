"""FastAPI: REST API + streaming SSE."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app import llm
from app.config import settings
from app.db import engine
from app.graph.agent import build_graph, thread_config, turn_input
from app.graph.memory import postgres_checkpointer
from app.rag.store import SearchHit

logger = logging.getLogger(__name__)

# Compiled at startup, with the Postgres checkpointer (conversation memory).
agent_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global agent_graph
    # Local embedding and reranking models take seconds to load; do it at startup, not on the
    # first question.
    await asyncio.to_thread(llm.get_embeddings)
    await asyncio.to_thread(llm.get_reranker)
    async with postgres_checkpointer() as checkpointer:
        agent_graph = build_graph(checkpointer)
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
    # One per conversation, made by the client; the agent remembers earlier turns under it.
    thread_id: UUID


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
    Answer from the reports with the agent (``app.graph.agent``), streamed as SSE events.

    The answer continues the conversation ``thread_id``: follow-up questions ("and in 2023?")
    are read with the earlier ones.

    Events: ``sources`` after each search the agent makes, with all sources found so far in
    the conversation (list of {"id", "filename", "page", "text"}; answers cite them as [id]);
    ``token`` ({"text": ...}) for each chunk of the answer; then ``done``. ``reset`` means the text
    sent so far is void: a model call failed mid-stream and was retried, or the model wrote
    text before searching. If a search or the model fails: ``error`` ({"message": ...}).
    """

    async def events():
        message_id, sent_text = None, False
        try:
            async for mode, data in agent_graph.astream(
                turn_input(req.message),
                thread_config(str(req.thread_id)),
                stream_mode=["updates", "messages"],
            ):
                if mode == "updates" and "tools" in data:
                    sources = source_list(data["tools"]["sources"])
                    yield {"event": "sources", "data": json.dumps(sources)}
                elif mode == "messages":
                    chunk, metadata = data
                    if metadata.get("langgraph_node") != "agent":
                        continue
                    if chunk.id != message_id:
                        if sent_text:
                            yield {"event": "reset", "data": "{}"}
                        message_id, sent_text = chunk.id, False
                    if chunk.text:
                        sent_text = True
                        yield {"event": "token", "data": json.dumps({"text": chunk.text})}
        except Exception:
            logger.exception("Chat answer failed")
            message = "Could not answer right now. Please try again."
            yield {"event": "error", "data": json.dumps({"message": message})}
            return
        yield {"event": "done", "data": "{}"}

    return EventSourceResponse(events())


def source_list(hits: list[SearchHit]) -> list[dict]:
    return [
        {"id": i, "filename": h.filename, "page": h.page, "text": h.content}
        for i, h in enumerate(hits, 1)
    ]
