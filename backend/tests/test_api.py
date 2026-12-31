import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk

from app import main
from app.main import app
from app.rag.store import SearchHit

client = TestClient(app)

HITS = [
    SearchHit("pkobp_2024.pdf", 36, "Net profit amounted to PLN 9,304 million.", 0.1, chunk_id=1),
    SearchHit(
        "pkobp_2024.pdf", 37, "Total income amounted to PLN 28,765 million.", 0.2, chunk_id=2
    ),
]


class FakeGraph:
    """Replays the (mode, data) pairs that ``astream`` of the agent graph yields."""

    def __init__(self, *events, error: Exception | None = None):
        self.events, self.error = events, error
        self.calls: list[tuple[dict, dict]] = []

    async def astream(self, state, config, stream_mode):
        self.calls.append((state, config))
        for event in self.events:
            yield event
        if self.error:
            raise self.error


def token(text: str, message_id: str = "run-1", node: str = "agent"):
    return ("messages", (AIMessageChunk(content=text, id=message_id), {"langgraph_node": node}))


def searched(*hits: SearchHit):
    return ("updates", {"tools": {"sources": list(hits)}})


def use_graph(monkeypatch, graph: FakeGraph) -> None:
    monkeypatch.setattr(main, "agent_graph", graph)


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.replace("\r\n", "\n").strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((fields["event"], json.loads(fields["data"])))
    return events


THREAD_ID = "9b2f7c1e-3d4a-4c8e-9f10-2a6b5c7d8e90"


def post_chat(message: str) -> list[tuple[str, dict]]:
    body = {"message": message, "thread_id": THREAD_ID}
    with client.stream("POST", "/api/chat", json=body) as resp:
        assert resp.status_code == 200
        return parse_sse("".join(resp.iter_text()))


def test_health():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_chat_sends_sources_after_each_search_then_streams_answer(monkeypatch):
    use_graph(
        monkeypatch,
        FakeGraph(
            token("", "run-1"),  # the tool-call message has no text
            searched(HITS[0]),
            searched(HITS[0], HITS[1]),
            token("9 304 mln PLN", "run-2"),
            token(" [1]", "run-2"),
        ),
    )

    assert post_chat("Zysk netto PKO BP?") == [
        ("sources", [{"id": 1, "filename": "pkobp_2024.pdf", "page": 36, "text": HITS[0].content}]),
        (
            "sources",
            [
                {"id": 1, "filename": "pkobp_2024.pdf", "page": 36, "text": HITS[0].content},
                {"id": 2, "filename": "pkobp_2024.pdf", "page": 37, "text": HITS[1].content},
            ],
        ),
        ("token", {"text": "9 304 mln PLN"}),
        ("token", {"text": " [1]"}),
        ("done", {}),
    ]


def test_chat_resets_the_answer_when_a_model_call_restarts(monkeypatch):
    # The first call streamed "W 20", failed and was retried as a new message.
    use_graph(monkeypatch, FakeGraph(token("W 20", "run-1"), token("W 2024", "run-2")))

    assert [e for e in post_chat("Zysk?") if e[0] != "done"] == [
        ("token", {"text": "W 20"}),
        ("reset", {}),
        ("token", {"text": "W 2024"}),
    ]


def test_chat_streams_only_the_agent_node(monkeypatch):
    use_graph(monkeypatch, FakeGraph(token("internal", node="tools"), token("answer")))

    assert ("token", {"text": "internal"}) not in post_chat("hej")


def test_chat_sends_error_event_when_the_agent_fails(monkeypatch):
    use_graph(monkeypatch, FakeGraph(token("partial"), error=ConnectionError("database is down")))

    events = post_chat("hej")
    assert events[0] == ("token", {"text": "partial"})
    assert events[-1][0] == "error"
    assert "database" not in events[-1][1]["message"]


def test_chat_continues_the_conversation_of_the_thread(monkeypatch):
    graph = FakeGraph(token("answer"))
    use_graph(monkeypatch, graph)

    post_chat("A PKO?")

    [(state, config)] = graph.calls
    assert state["messages"] == [("user", "A PKO?")]
    assert config == {"configurable": {"thread_id": THREAD_ID}}


@pytest.mark.parametrize(
    "body",
    [
        {"message": "", "thread_id": THREAD_ID},
        {"message": "hej"},
        {"message": "hej", "thread_id": "not-a-uuid"},
    ],
)
def test_chat_rejects_empty_message_or_missing_thread(body):
    resp = client.post("/api/chat", json=body)
    assert resp.status_code == 422


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    (tmp_path / "report.pdf").write_bytes(b"%PDF-1.7 test")
    (tmp_path / "notes.txt").write_text("not a pdf")
    (tmp_path.parent / "secret.pdf").write_bytes(b"%PDF outside data dir")
    monkeypatch.setattr(main.settings, "data_dir", tmp_path)
    return tmp_path


def test_document_is_served_inline(data_dir):
    resp = client.get("/api/documents/report.pdf")

    assert resp.status_code == 200
    assert resp.content == b"%PDF-1.7 test"
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.headers["content-disposition"].startswith("inline")


@pytest.mark.parametrize(
    "filename", ["missing.pdf", "notes.txt", "..%2Fsecret.pdf", "%2E%2E%2Fsecret.pdf"]
)
def test_document_outside_data_dir_or_not_pdf_is_404(data_dir, filename):
    assert client.get(f"/api/documents/{filename}").status_code == 404
