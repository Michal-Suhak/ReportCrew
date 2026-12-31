# ReportCrew

A multi-agent analyst for annual reports of Warsaw Stock Exchange (GPW) companies that answers with source citations.

> Status: work in progress. Done: cited answers from the reports with clickable sources, hybrid retrieval with reranking and a retrieval eval, a LangGraph agent that plans its searches and remembers the conversation. Next: human approval of the agent's plan, then multiple agents.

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

Create the tables and load the reports from `data/`. Everything runs locally on the CPU (models are downloaded on first run): Docling parses the PDFs (~1 h for the four reports, then cached in `data/parsed/`) and `intfloat/multilingual-e5-base` embeds ~2500 chunks (~15–20 min on a laptop):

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

## Retrieval quality

Measured on 82 reviewed test questions (18 hand-written, 64 generated from random report fragments and checked by hand) with the pages that hold each answer. `hit@6` is the share of questions whose answer page is among the 6 fragments the chat model gets; MRR rewards putting it first.

| Step | hit@1 | hit@6 | hit@30 | MRR |
|---|---|---|---|---|
| Baseline: `pypdf` text, vector search | 43% | 74% | 93% | 0.56 |
| Docling parsing (no page headers, tables as Markdown) | 35% | 66% | 85% | 0.48 |
| + context header per chunk (company, report, section) | 49% | 73% | 90% | 0.61 |
| + company/year filter read from the question | 49% | 73% | 90% | 0.61 |
| + hybrid search (Postgres full-text + vectors, RRF) with English keywords | 51% | 85% | 98% | 0.66 |
| + reranking the top 30 with a cross-encoder | **60%** | **88%** | 98% | **0.70** |

- Docling alone made retrieval worse: cleaner tables, but chunks lost the company and report context that page headers used to give. The context header put it back.
- The filter changes nothing on four reports (the search already stays within the right company); it matters with many reports per company.
- Full-text search uses English keywords from the same model call as the filter, so Polish questions match the English reports.
- Polish questions (10 of 82) are still weaker, mostly after reranking: the local reranker was not trained on Polish.

Details per run and per question type: [`evals/README.md`](evals/README.md).

## Switching the LLM provider

All model calls go through `backend/app/llm.py`, which uses LangChain's `init_chat_model`. The provider is set by a single `"<provider>:<model>"` string (default: `google_genai:gemini-3.5-flash-lite`).

To switch, e.g. to OpenAI:

1. Install the provider package: `cd backend && uv add langchain-openai`.
2. Add the provider's API key to `.env`, e.g. `OPENAI_API_KEY=...`.
3. Set the model: change `chat_model` in `backend/app/config.py` or set `CHAT_MODEL=openai:<model>` in `.env`.

No other code changes are needed.

Embeddings work the same way through `init_embeddings` and `embedding_model` (default: local `huggingface:intfloat/multilingual-e5-base`). An API model such as `google_genai:gemini-embedding-2` also works, but the Gemini free tier allows only 1000 embedded chunks a day. Changing `embedding_dim` needs a migration and re-ingesting the documents.

Reranking uses `rerank_model` (default: local `huggingface:cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, ~5 s per question on a CPU). Each provider is a module in `backend/app/rerankers/`; set `RERANK_MODEL=` (empty) in `.env` to turn reranking off.
