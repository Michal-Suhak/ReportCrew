"""
Report analyst agent: a LangGraph loop of the chat model and a report search tool.

The model decides what to search for and how many times, e.g. one search per company when a
question compares two of them, then answers with citations. Graph::

    START -> agent --(tool calls)--> tools -> agent -> ... --(answer)--> END

Sources are numbered once for the whole run: every search adds its new chunks to
``state["sources"]``, a chunk found again keeps its number, and ``[n]`` in the answer is
``sources[n - 1]``. After ``MAX_SEARCHES`` searches in one turn the model gets no tools and
must answer.

With a checkpointer the graph keeps a conversation per ``thread_id``: each turn adds the
question to the saved messages, so the model sees earlier questions, passages and answers.
Source numbers stay the same for the whole conversation.

The model fills in the search filter itself (companies, years, English keywords) as tool
arguments, so a search needs no extra model call to read the question.
"""

import asyncio
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import RetryPolicy
from pydantic import BaseModel, Field

from app import llm
from app.db import SessionLocal
from app.prompts import load_prompt
from app.rag import store
from app.rag.retrieval import (
    QueryAnalysis,
    company_list,
    format_sources,
    known_companies_only,
    search,
)
from app.rag.store import SearchHit

MAX_SEARCHES = 4
# Model calls that stream are not retried by the provider client; overloaded (503) or
# rate-limited (429) calls are retried here with backoff.
MODEL_RETRY = RetryPolicy(max_attempts=3, initial_interval=2.0)


class SearchReports(BaseModel):
    """
    Search the annual reports for passages relevant to a query.

    Returns numbered passages; cite them in the answer by their numbers, e.g. [3].
    """

    query: str = Field(
        description="What to look for, in English, with the company and year, e.g. "
        '"KGHM net profit 2024". One topic and one company per search.'
    )
    companies: list[str] = Field(
        default_factory=list,
        description="Companies to search, names exactly as in the company list; "
        "empty to search all reports",
    )
    years: list[int] = Field(
        default_factory=list, description="Years the query is about; empty if none"
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="3 to 8 English words or short phrases the passage likely contains, "
        'e.g. "net profit", "profit for the period"; no company names or years',
    )


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    # All passages found in the conversation; a passage cited as [n] is sources[n - 1].
    sources: list[SearchHit]
    # Searches in the current turn; each turn's input sets it back to 0.
    searches: int


async def agent(state: AgentState) -> dict:
    """Ask the model for the next step: search calls or the final answer."""
    model = llm.get_model()
    if state["searches"] < MAX_SEARCHES:
        model = model.bind_tools([SearchReports])
    async with SessionLocal() as session:
        companies = await store.companies(session)
    system = SystemMessage(load_prompt("chat_system").format(companies=company_list(companies)))
    response = await model.ainvoke([system, *answered_tool_calls(state["messages"])])
    return {"messages": [response]}


async def tools(state: AgentState) -> dict:
    """Run the model's searches (in parallel) and add their results to the numbered sources."""
    calls = state["messages"][-1].tool_calls
    async with SessionLocal() as session:
        known = await store.companies(session)
    results = await asyncio.gather(
        *(run_search(SearchReports(**call["args"]), known) for call in calls)
    )
    sources = list(state.get("sources", []))
    number_of = {hit.chunk_id: n for n, hit in enumerate(sources, 1)}
    replies = []
    for call, hits in zip(calls, results, strict=True):
        numbers = []
        for hit in hits:
            if hit.chunk_id not in number_of:
                sources.append(hit)
                number_of[hit.chunk_id] = len(sources)
            numbers.append(number_of[hit.chunk_id])
        content = format_sources(hits, numbers) or "No passages found."
        replies.append(ToolMessage(content, tool_call_id=call["id"]))
    return {"messages": replies, "sources": sources, "searches": state["searches"] + len(replies)}


async def run_search(args: SearchReports, known: list[str]) -> list[SearchHit]:
    analysis = known_companies_only(
        QueryAnalysis(companies=args.companies, years=args.years, keywords=args.keywords), known
    )
    vector = await llm.embed_query(args.query)
    return await search(args.query, vector, analysis)


def answered_tool_calls(messages: list[AnyMessage]) -> list[AnyMessage]:
    """
    Drop model messages whose tool calls got no reply.

    A turn that failed during a search leaves such a message in the saved conversation, and
    chat APIs reject a tool call without its result.
    """
    replied = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    return [
        m
        for m in messages
        if not (isinstance(m, AIMessage) and any(c["id"] not in replied for c in m.tool_calls))
    ]


def next_step(state: AgentState) -> str:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else END


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Compile the agent; with a ``checkpointer`` it remembers conversations by ``thread_id``."""
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent, retry_policy=MODEL_RETRY)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", next_step, ["tools", END])
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)


def turn_input(question: str) -> dict:
    """Input for one turn: the question added to the conversation, search count reset."""
    return {"messages": [("user", question)], "searches": 0}


def thread_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}
