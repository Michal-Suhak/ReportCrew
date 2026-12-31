import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from app.graph import agent, memory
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
    return asyncio.run(agent.build_graph().ainvoke(agent.turn_input(question)))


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

    assert searches == [] and state.get("sources", []) == []


def test_model_must_answer_after_max_searches(monkeypatch, searches):
    calls = [AIMessage("", tool_calls=[search_call(f"KGHM {i}", f"c{i}")]) for i in range(10)]
    model = use_model(monkeypatch, *calls[: agent.MAX_SEARCHES], AIMessage("Answer [1]."))

    state = run("KGHM?")

    assert len(searches) == agent.MAX_SEARCHES
    # Tools are offered for each search step, but not for the last call.
    assert len(model.with_tools) == agent.MAX_SEARCHES
    assert state["messages"][-1].content == "Answer [1]."


def test_conversation_continues_with_saved_messages_and_source_numbers(monkeypatch, searches):
    model = use_model(
        monkeypatch,
        AIMessage("", tool_calls=[search_call("KGHM net profit 2024", "c1")]),
        AIMessage("KGHM 2 788 [1]."),
        AIMessage("", tool_calls=[search_call("PKO Bank Polski net profit 2024", "c2")]),
        AIMessage("PKO 9 304 [3], KGHM 2 788 [1]."),
    )
    graph = agent.build_graph(InMemorySaver(serde=memory.SERIALIZER))
    config = agent.thread_config("t1")

    async def conversation():
        await graph.ainvoke(agent.turn_input("Zysk netto KGHM 2024?"), config)
        return await graph.ainvoke(agent.turn_input("A PKO?"), config)

    state = asyncio.run(conversation())

    # The follow-up is asked with the first turn's question, passages and answer.
    second_turn = model.seen[2]
    assert [m.content for m in second_turn if isinstance(m, HumanMessage)] == [
        "Zysk netto KGHM 2024?",
        "A PKO?",
    ]
    assert any(isinstance(m, ToolMessage) and "[1] kghm.pdf" in m.content for m in second_turn)
    # New passages are numbered after the earlier ones; the saved hits survive serialization.
    assert state["sources"] == [KGHM, SHARED, PKO]
    # Searches are counted per turn.
    assert state["searches"] == 1


def test_tool_call_without_result_is_not_sent_to_the_model():
    question = HumanMessage("KGHM?")
    failed = AIMessage("", tool_calls=[search_call("KGHM", "c1")])
    answered = AIMessage("", tool_calls=[search_call("KGHM", "c2")])
    result = ToolMessage("[1] kghm.pdf, page 9", tool_call_id="c2")

    messages = [question, failed, HumanMessage("KGHM?"), answered, result]

    assert agent.answered_tool_calls(messages) == [question, messages[2], answered, result]
