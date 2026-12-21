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
