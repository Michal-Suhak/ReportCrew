"""Conversation memory: LangGraph checkpoints of agent runs, stored in Postgres."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import settings
from app.rag.store import SearchHit

# Saved state is read back only as LangChain messages and these app types; any other class
# in a checkpoint is rejected instead of being imported and built.
SERIALIZER = JsonPlusSerializer(
    allowed_msgpack_modules=[(SearchHit.__module__, SearchHit.__name__)]
)

# Connection settings the Postgres checkpointer requires.
CONNECTION_KWARGS = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}


@asynccontextmanager
async def postgres_checkpointer() -> AsyncIterator[AsyncPostgresSaver]:
    """
    Checkpointer on a connection pool, with its tables created or migrated.

    The tables (``checkpoints``, ``checkpoint_blobs``, ``checkpoint_writes``,
    ``checkpoint_migrations``) belong to LangGraph: ``setup()`` runs its own migrations, and
    Alembic ignores them (``migrations/env.py``).
    """
    async with AsyncConnectionPool(
        settings.database_url, kwargs=CONNECTION_KWARGS, open=False
    ) as pool:
        checkpointer = AsyncPostgresSaver(pool, serde=SERIALIZER)
        await checkpointer.setup()
        yield checkpointer
