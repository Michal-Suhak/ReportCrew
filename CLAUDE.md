# ReportCrew

Multi-agent analyst for annual reports of GPW companies, answering with source citations.

## Repo map

- `backend/app/main.py` – FastAPI app, `/api/chat` SSE endpoint
- `backend/app/llm.py` – all LLM calls (provider-agnostic, LangChain `init_chat_model`)
- `backend/app/config.py` – settings (`.env`, model names, DB URL)
- `backend/app/graph/` – LangGraph agents (supervisor, retriever, writer, critic) – empty
- `backend/app/rag/` – PDF ingest, chunking, embeddings, pgvector – empty
- `backend/tests/` – pytest, model mocked (no network)
- `mcp_server/server.py` – FastMCP server with SQL tools for the data agent – stub
- `frontend/src/App.tsx` – React chat UI
- `evals/` – test questions and LLM-as-judge
- `data/` – public report PDFs (not committed)
- `.devcontainer/` – Codespaces: app + Postgres with pgvector
- `.github/workflows/ci.yml` – CI

Subfolder rules: `backend/CLAUDE.md`.

## Keeping this file current

When you add, move, rename or delete a module or folder, update the repo map above in the same change.
When you add a large generated or lock file, add a `Read` deny rule for it in `.claude/settings.json`.
