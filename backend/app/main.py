"""FastAPI: REST API + streaming SSE."""

import json
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app import llm
from app.prompts import load_prompt

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = load_prompt("chat_system")

app = FastAPI(title="ReportCrew API")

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


@app.post("/api/chat")
async def chat(req: ChatRequest) -> EventSourceResponse:
    """
    Stream the model answer as SSE events.

    Events: ``token`` ({"text": ...}) for each chunk, then ``done``, or ``error``
    ({"message": ...}) if the model call fails.
    """

    async def events():
        try:
            async for text in llm.stream(req.message, system=SYSTEM_PROMPT):
                yield {"event": "token", "data": json.dumps({"text": text})}
        except Exception:
            logger.exception("LLM stream failed")
            message = "The model is unavailable right now. Please try again."
            yield {"event": "error", "data": json.dumps({"message": message})}
            return
        yield {"event": "done", "data": "{}"}

    return EventSourceResponse(events())
