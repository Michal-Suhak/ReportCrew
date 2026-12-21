"""FastAPI: REST API + streaming SSE."""

import asyncio
import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

app = FastAPI(title="ReportCrew API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat")
async def chat(req: ChatRequest) -> EventSourceResponse:
    """Stub: streams an echo of the message. Target: LangGraph graph events."""

    async def events():
        for word in f"Echo: {req.message}".split():
            yield {"event": "token", "data": json.dumps({"text": word + " "})}
            await asyncio.sleep(0.05)
        yield {"event": "done", "data": "{}"}

    return EventSourceResponse(events())
