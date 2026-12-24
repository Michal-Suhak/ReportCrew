"""
Provider-agnostic model layer: answers, streaming, structured output, tools, embeddings, reranking.

The rest of the app imports only from this module. The provider is picked by
``settings.chat_model``, ``settings.embedding_model`` and ``settings.rerank_model``
("<provider>:<model>"), so switching from Gemini to e.g. OpenAI means changing that string and
installing the matching langchain package. Rerankers have no common LangChain interface, so
each provider is a module in ``app/rerankers/``.
Retries on rate limits and transient errors are handled by the provider client.
"""

import asyncio
import importlib
from collections.abc import AsyncIterator, Callable
from functools import lru_cache
from typing import Protocol

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel

from app.config import settings

MAX_TOOL_STEPS = 5

# Name of the "output vector size" argument, per embedding provider.
_DIM_ARG = {"google_genai": "output_dimensionality", "openai": "dimensions"}


@lru_cache
def get_model() -> BaseChatModel:
    return init_chat_model(settings.chat_model, max_retries=settings.llm_max_retries)


@lru_cache
def get_embeddings() -> Embeddings:
    provider = settings.embedding_model.split(":", 1)[0]
    kwargs = {_DIM_ARG[provider]: settings.embedding_dim} if provider in _DIM_ARG else {}
    return init_embeddings(settings.embedding_model, **kwargs)


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


@lru_cache
def get_reranker() -> Reranker | None:
    """The configured reranker, or None if reranking is off."""
    if not settings.rerank_model:
        return None
    provider, model = settings.rerank_model.split(":", 1)
    # Loaded by name, like init_chat_model does, so unused providers' dependencies are optional.
    return importlib.import_module(f"app.rerankers.{provider}").Reranker(model)


def _messages(prompt: str, system: str | None) -> list[BaseMessage]:
    msgs: list[BaseMessage] = [SystemMessage(system)] if system else []
    msgs.append(HumanMessage(prompt))
    return msgs


async def generate(prompt: str, system: str | None = None) -> str:
    """Single, non-streaming answer."""
    resp = await get_model().ainvoke(_messages(prompt, system))
    return resp.text


async def stream(prompt: str, system: str | None = None) -> AsyncIterator[str]:
    """Yield text chunks as they arrive."""
    async for chunk in get_model().astream(_messages(prompt, system)):
        if chunk.text:
            yield chunk.text


async def generate_structured[T: BaseModel](
    prompt: str, schema: type[T], system: str | None = None
) -> T:
    """Answer parsed into a Pydantic model."""
    model = get_model().with_structured_output(schema)
    return await model.ainvoke(_messages(prompt, system))  # type: ignore[return-value]


async def generate_with_tools(
    prompt: str, tools: list[Callable | BaseTool], system: str | None = None
) -> str:
    """
    Answer using Python functions as tools.

    The model gets tool schemas built from signatures and docstrings. Each tool
    call it requests is executed here and the result is sent back, until the
    model returns a final answer or MAX_TOOL_STEPS is reached.
    """
    lc_tools = [t if isinstance(t, BaseTool) else tool(t) for t in tools]
    by_name = {t.name: t for t in lc_tools}
    model = get_model().bind_tools(lc_tools)
    msgs = _messages(prompt, system)

    for _ in range(MAX_TOOL_STEPS):
        resp = await model.ainvoke(msgs)
        msgs.append(resp)
        if not resp.tool_calls:
            return resp.text
        for call in resp.tool_calls:
            msgs.append(await by_name[call["name"]].ainvoke(call))

    raise RuntimeError(f"No final answer after {MAX_TOOL_STEPS} tool steps")


async def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed document chunks for storage."""
    prefix = settings.embedding_document_prefix
    return await get_embeddings().aembed_documents([prefix + t for t in texts])


async def embed_query(text: str) -> list[float]:
    """Embed a search query."""
    return await get_embeddings().aembed_query(settings.embedding_query_prefix + text)


async def rerank(query: str, texts: list[str]) -> list[float]:
    """Relevance score of each text for the query (higher is better); needs a reranker."""
    reranker = get_reranker()
    if reranker is None:
        raise RuntimeError("Reranking is off (settings.rerank_model is empty)")
    # Local models run on the CPU; a thread keeps the event loop free for other requests.
    return await asyncio.to_thread(reranker.score, query, texts)
