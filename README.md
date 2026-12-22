# ReportCrew

A multi-agent analyst for annual reports of Warsaw Stock Exchange (GPW) companies that answers with source citations.

> Status: project skeleton (work in progress).

## Stack

Python 3.12, FastAPI, LangGraph, Gemini API, FastMCP, Postgres + pgvector, React + TypeScript (Vite).

## Structure

```
.devcontainer/   # Codespaces: Python, Node, Postgres with pgvector
backend/         # FastAPI (SSE), LangGraph, RAG, LLM client
mcp_server/      # FastMCP: SQL tools
frontend/        # React + TypeScript (Vite)
evals/           # test questions and LLM-as-judge
data/            # public PDF reports (not committed)
```

## Running

In a Codespace (with the `GOOGLE_API_KEY` secret set in GitHub):

```bash
cd backend && uv run uvicorn app.main:app --reload --port 8000
```

```bash
cd frontend && npm run dev
```

```bash
cd backend && uv run pytest
```

## Switching the LLM provider

All model calls go through `backend/app/llm.py`, which uses LangChain's `init_chat_model`. The provider is set by a single `"<provider>:<model>"` string (default: `google_genai:gemini-3.5-flash-lite`).

To switch, e.g. to OpenAI:

1. Install the provider package: `cd backend && uv add langchain-openai`.
2. Add the provider's API key to `.env`, e.g. `OPENAI_API_KEY=...`.
3. Set the model: change `chat_model` in `backend/app/config.py` or set `CHAT_MODEL=openai:<model>` in `.env`.

No other code changes are needed.
