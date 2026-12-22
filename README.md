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

Locally, start Postgres with pgvector (port 5433). In a Codespace it is already running:

```bash
docker compose -f .devcontainer/docker-compose.yml up -d db
```

Create the tables and load the reports from `data/`. Embeddings are computed locally with `intfloat/multilingual-e5-base` (CPU, ~1 GB model downloaded on first run, roughly 15–20 min for ~2500 chunks on a laptop):

```bash
cd backend
uv run alembic upgrade head
uv run python -m app.rag.ingest
```

Then start the app (in a Codespace the `GOOGLE_API_KEY` secret must be set in GitHub; locally it goes in `.env`):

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

Embeddings work the same way through `init_embeddings` and `embedding_model` (default: local `huggingface:intfloat/multilingual-e5-base`). An API model such as `google_genai:gemini-embedding-2` also works, but the Gemini free tier allows only 1000 embedded chunks a day. Changing `embedding_dim` needs a migration and re-ingesting the documents.
