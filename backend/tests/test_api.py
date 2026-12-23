import json

import pytest
from fastapi.testclient import TestClient

from app import main
from app.main import app
from app.rag.store import SearchHit

client = TestClient(app)

HITS = [
    SearchHit("pkobp_2024.pdf", 36, "Net profit amounted to PLN 9,304 million.", 0.1),
    SearchHit("pkobp_2024.pdf", 37, "Total income amounted to PLN 28,765 million.", 0.2),
]


@pytest.fixture(autouse=True)
def fake_retrieve(monkeypatch):
    async def retrieve(question):
        return HITS

    monkeypatch.setattr(main, "retrieve", retrieve)


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.replace("\r\n", "\n").strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def post_chat(message: str) -> list[tuple[str, dict]]:
    with client.stream("POST", "/api/chat", json={"message": message}) as resp:
        assert resp.status_code == 200
        return parse_sse("".join(resp.iter_text()))


def test_health():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_chat_sends_sources_then_streams_answer(monkeypatch):
    prompts = []

    async def fake_stream(prompt, system=None):
        prompts.append(prompt)
        assert system
        for chunk in ["9 304 mln PLN", " [1]"]:
            yield chunk

    monkeypatch.setattr(main.llm, "stream", fake_stream)

    assert post_chat("Zysk netto PKO BP?") == [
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
    # The model sees the numbered sources and the question.
    assert "[1] pkobp_2024.pdf, page 36" in prompts[0]
    assert "Zysk netto PKO BP?" in prompts[0]


def test_chat_sends_error_event_when_model_fails(monkeypatch):
    async def failing_stream(prompt, system=None):
        yield "partial"
        raise RuntimeError("503")

    monkeypatch.setattr(main.llm, "stream", failing_stream)

    events = post_chat("hej")
    assert events[1] == ("token", {"text": "partial"})
    assert events[-1][0] == "error"
    assert "503" not in events[-1][1]["message"]


def test_chat_sends_error_event_when_retrieval_fails(monkeypatch):
    async def failing_retrieve(question):
        raise ConnectionError("database is down")

    monkeypatch.setattr(main, "retrieve", failing_retrieve)

    events = post_chat("hej")
    assert [name for name, _ in events] == ["error"]
    assert "database" not in events[0][1]["message"]


def test_chat_rejects_empty_message():
    resp = client.post("/api/chat", json={"message": ""})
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
