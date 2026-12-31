import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from pydantic import Field

from app.graph import agent
from app.rag.retrieval import QueryAnalysis
from app.rag.store import SearchHit

KNOWN = ["KGHM Polska Miedź", "PKO Bank Polski"]
KGHM = SearchHit("kghm.pdf", 9, "Profit for the period 2 788", 0.9, "KGHM 2024", "Equity", 1)
PKO = SearchHit("pko.pdf", 36, "Net profit PLN 9 304 m", 0.8, "PKO 2024", "Results", 2)
SHARED = SearchHit("market.pdf", 3, "Polish economy in 2024", 0.5, chunk_id=3)


class FakeModel(GenericFakeChatModel):
    """Replies come from ``messages``; records what it was asked and whether it had tools."""

    seen: list = Field(default_factory=list)
    with_tools: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.with_tools.append(True)
        return self

    async def _agenerate(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return await super()._agenerate(messages, *args, **kwargs)


def search_call(query: str, call_id: str, **filters) -> dict:
    return {"name": "SearchReports", "args": {"query": query, **filters}, "id": call_id}


@pytest.fixture
def searches(monkeypatch):
    """Fake searches: KGHM and PKO queries return their passage plus a shared one."""
    seen: list[tuple[str, QueryAnalysis]] = []

    async def search(query, vector, analysis, k=6):
        seen.append((query, analysis))
        return [KGHM if "KGHM" in query else PKO, SHARED]

    async def companies(session):
        return KNOWN

    async def embed_query(text):
        return [0.1]

    monkeypatch.setattr(agent, "search", search)
    monkeypatch.setattr(agent.store, "companies", companies)
    monkeypatch.setattr(agent.llm, "embed_query", embed_query)
    return seen


def use_model(monkeypatch, *replies: AIMessage) -> FakeModel:
    model = FakeModel(messages=iter(replies))
    monkeypatch.setattr(agent.llm, "get_model", lambda: model)
    return model


def run(question: str) -> dict:
    return asyncio.run(agent.build_graph().ainvoke(agent.initial_state(question)))


def test_comparison_searches_each_company_and_numbers_sources_once(monkeypatch, searches):
    model = use_model(
        monkeypatch,
        AIMessage(
            "",
            tool_calls=[
                search_call("KGHM net profit 2024", "c1", companies=["kghm polska miedź"]),
                search_call("PKO Bank Polski net profit 2024", "c2", companies=["Orlen"]),
            ],
        ),
        AIMessage("KGHM 2 788 [1], PKO 9 304 [3]."),
    )

    state = run("Porównaj zysk netto KGHM i PKO BP w 2024")

    # The shared passage found by both searches keeps one number.
    assert state["sources"] == [KGHM, SHARED, PKO]
    tool_replies = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert tool_replies[0].content.startswith("[1] kghm.pdf, page 9\nKGHM 2024")
    assert "[2] market.pdf, page 3" in tool_replies[1].content
    assert tool_replies[1].content.startswith("[3] pko.pdf, page 36")
    assert state["messages"][-1].content == "KGHM 2 788 [1], PKO 9 304 [3]."
    # Companies from the model are matched to the database spelling; unknown ones dropped.
    assert [a.companies for _, a in searches] == [["KGHM Polska Miedź"], []]
    # The system prompt lists the companies with reports.
    system = model.seen[0][0]
    assert isinstance(system, SystemMessage) and "- PKO Bank Polski" in system.content


def test_answer_without_search_ends_the_run(monkeypatch, searches):
    use_model(monkeypatch, AIMessage("Please ask about a company report."))

    state = run("Hi")

    assert searches == [] and state["sources"] == []


def test_model_must_answer_after_max_searches(monkeypatch, searches):
    calls = [AIMessage("", tool_calls=[search_call(f"KGHM {i}", f"c{i}")]) for i in range(10)]
    model = use_model(monkeypatch, *calls[: agent.MAX_SEARCHES], AIMessage("Answer [1]."))

    state = run("KGHM?")

    assert len(searches) == agent.MAX_SEARCHES
    # Tools are offered for each search step, but not for the last call.
    assert len(model.with_tools) == agent.MAX_SEARCHES
    assert state["messages"][-1].content == "Answer [1]."
