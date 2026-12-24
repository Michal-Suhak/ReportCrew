import asyncio

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import BaseModel

from app import llm


class FakeEmbeddings(Embeddings):
    """Embeds a text as [length, number of words] and records what it got."""

    def __init__(self):
        self.seen: list[str] = []

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        self.seen.append(text)
        return [float(len(text)), float(len(text.split()))]


class FakeModel(GenericFakeChatModel):
    """Fake chat model that accepts tools (replies come from ``messages``)."""

    def bind_tools(self, tools, **kwargs):
        return self


def use_fake(monkeypatch, *replies: AIMessage) -> FakeModel:
    fake = FakeModel(messages=iter(replies))
    monkeypatch.setattr(llm, "get_model", lambda: fake)
    return fake


def run(coro):
    return asyncio.run(coro)


def test_generate_returns_text(monkeypatch):
    use_fake(monkeypatch, AIMessage("hi there"))
    assert run(llm.generate("hello", system="be brief")) == "hi there"


def test_stream_yields_chunks(monkeypatch):
    use_fake(monkeypatch, AIMessage("one two three"))

    async def collect():
        return [c async for c in llm.stream("count")]

    chunks = run(collect())
    assert len(chunks) > 1
    assert "".join(chunks) == "one two three"


def test_generate_structured_parses_model(monkeypatch):
    class Answer(BaseModel):
        company: str
        year: int

    use_fake(
        monkeypatch,
        AIMessage(
            "",
            tool_calls=[{"name": "Answer", "args": {"company": "PKN", "year": 2024}, "id": "1"}],
        ),
    )
    assert run(llm.generate_structured("q", Answer)) == Answer(company="PKN", year=2024)


def test_generate_with_tools_runs_tool_and_returns_final_answer(monkeypatch):
    calls = []

    def get_revenue(company: str, year: int) -> float:
        """Return company revenue in PLN billion."""
        calls.append((company, year))
        return 42.5

    fake = use_fake(
        monkeypatch,
        AIMessage(
            "",
            tool_calls=[
                {"name": "get_revenue", "args": {"company": "ACME", "year": 2024}, "id": "c1"}
            ],
        ),
        AIMessage("ACME revenue in 2024 was 42.5 bn PLN."),
    )
    seen = []
    original = fake._generate

    def spy(messages, *args, **kwargs):
        seen.append(messages)
        return original(messages, *args, **kwargs)

    monkeypatch.setattr(fake, "_generate", spy)

    answer = run(llm.generate_with_tools("ACME revenue 2024?", [get_revenue]))

    assert answer == "ACME revenue in 2024 was 42.5 bn PLN."
    assert calls == [("ACME", 2024)]
    tool_msg = seen[-1][-1]
    assert isinstance(tool_msg, ToolMessage) and tool_msg.content == "42.5"


def test_generate_with_tools_stops_after_max_steps(monkeypatch):
    def noop() -> str:
        """Do nothing."""
        return "ok"

    loop_call = AIMessage("", tool_calls=[{"name": "noop", "args": {}, "id": "x"}])
    use_fake(monkeypatch, *[loop_call] * llm.MAX_TOOL_STEPS)
    with pytest.raises(RuntimeError):
        run(llm.generate_with_tools("loop", [noop]))


@pytest.mark.parametrize(
    ("model", "expected_kwargs"),
    [
        ("google_genai:gemini-embedding-2", {"output_dimensionality": 768}),
        ("openai:text-embedding-3-small", {"dimensions": 768}),
        # Local models have a fixed size, so nothing is passed.
        ("huggingface:intfloat/multilingual-e5-base", {}),
    ],
)
def test_embeddings_pass_vector_size_per_provider(monkeypatch, model, expected_kwargs):
    monkeypatch.setattr(llm.settings, "embedding_model", model)
    monkeypatch.setattr(llm.settings, "embedding_dim", 768)
    monkeypatch.setattr(llm, "init_embeddings", lambda model, **kw: (model, kw))
    llm.get_embeddings.cache_clear()
    try:
        assert llm.get_embeddings() == (model, expected_kwargs)
    finally:
        llm.get_embeddings.cache_clear()


def test_embed_adds_query_and_document_prefixes(monkeypatch):
    fake = FakeEmbeddings()
    monkeypatch.setattr(llm, "get_embeddings", lambda: fake)
    monkeypatch.setattr(llm.settings, "embedding_document_prefix", "passage: ")
    monkeypatch.setattr(llm.settings, "embedding_query_prefix", "query: ")

    docs = asyncio.run(llm.embed_documents(["revenue", "profit"]))
    query = asyncio.run(llm.embed_query("revenue"))

    assert fake.seen == ["passage: revenue", "passage: profit", "query: revenue"]
    assert docs == [[16.0, 2.0], [15.0, 2.0]]
    assert query == [14.0, 2.0]


def test_rerank_needs_a_configured_reranker():
    with pytest.raises(RuntimeError, match="Reranking is off"):
        asyncio.run(llm.rerank("q", ["text"]))
