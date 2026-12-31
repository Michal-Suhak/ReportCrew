# ReportCrew

Multi-agent analyst for annual reports of GPW companies, answering with source citations.

## Repo map

- `backend/app/main.py` – FastAPI app: `/api/chat` SSE endpoint (runs the agent, streams sources and a cited answer), `/api/documents/{file}` serves report PDFs
- `backend/app/llm.py` – all model calls: chat, embeddings, reranking (provider-agnostic, LangChain `init_chat_model`)
- `backend/app/rerankers/` – reranker providers, one module per provider, loaded by name from `RERANK_MODEL` (`huggingface.py`: local cross-encoder, dev-only)
- `backend/app/config.py` – settings (`.env`, model names, DB URL)
- `backend/app/prompts/` – prompts as `<name>.md`, loaded with `load_prompt("<name>")`
- `backend/app/graph/` – LangGraph agents: `agent.py` (one agent with a report search tool; supervisor, writer and critic come later), `memory.py` (Postgres checkpointer: conversations by `thread_id`; its tables are created by LangGraph, not Alembic)
- `backend/app/models.py` – SQLAlchemy tables (`documents` with company/year/kind, `chunks` with section and pgvector embeddings)
- `backend/app/db.py` – async engine and `SessionLocal`
- `backend/migrations/` – Alembic migrations (`alembic.ini` in `backend/`)
- `backend/app/rag/` – PDF → Markdown per page with Docling, dev-only (`pdf.py`), chunking per page with section (`chunking.py`), report metadata from file names and chunk context headers (`metadata.py`), DB read/write and vector search (`store.py`), company/year filter and English keywords (`QueryAnalysis`) → hybrid vector + full-text search with RRF → reranking → numbered passages (`retrieval.py`), ingest CLI: `uv run python -m app.rag.ingest` (`ingest.py`)
- `backend/tests/` – pytest, model mocked (no network)
- `mcp_server/server.py` – FastMCP server with SQL tools for the data agent – stub
- `frontend/src/` – React UI: `api/` (SSE client, typed `/api/chat` events), `hooks/useChat/` (chat state), `components/chat/` (messages, answer with clickable citations, source list), `lib/citations/` (citation parsing)
- `evals/` – test questions with expected pages (`questions.jsonl`), reviewed candidates (`candidates.jsonl`), saved runs (`results/`); retrieval eval: `uv run python -m app.evals.retrieval`, candidate generator: `uv run python -m app.evals.generate` (`backend/app/evals/`)
- `data/` – public report PDFs (not committed); `data/parsed/` – Docling parse cache (not committed)
- `.devcontainer/` – Codespaces: app + Postgres with pgvector; local DB only: `docker compose -f .devcontainer/docker-compose.yml up -d db` (port 5433)
- `.github/workflows/ci.yml` – CI

Subfolder rules: `backend/CLAUDE.md`, `frontend/CLAUDE.md`.

## Keeping this file current

When you add, move, rename or delete a module or folder, update the repo map above in the same change.
When you add a large generated or lock file, add a `Read` deny rule for it in `.claude/settings.json`.
