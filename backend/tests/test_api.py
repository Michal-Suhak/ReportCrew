import json

from fastapi.testclient import TestClient

from app import main
from app.main import app

client = TestClient(app)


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


def test_chat_streams_model_tokens(monkeypatch):
    async def fake_stream(prompt, system=None):
        assert prompt == "hej"
        assert system
        for chunk in ["Cześć", "!"]:
            yield chunk

    monkeypatch.setattr(main.llm, "stream", fake_stream)

    assert post_chat("hej") == [
        ("token", {"text": "Cześć"}),
        ("token", {"text": "!"}),
        ("done", {}),
    ]


def test_chat_sends_error_event_when_model_fails(monkeypatch):
    async def failing_stream(prompt, system=None):
        yield "partial"
        raise RuntimeError("503")

    monkeypatch.setattr(main.llm, "stream", failing_stream)

    events = post_chat("hej")
    assert events[0] == ("token", {"text": "partial"})
    assert events[-1][0] == "error"
    assert "503" not in events[-1][1]["message"]


def test_chat_rejects_empty_message():
    resp = client.post("/api/chat", json={"message": ""})
    assert resp.status_code == 422
