import pytest

from app import llm


@pytest.fixture(autouse=True)
def no_local_reranker(monkeypatch):
    """Tests never load the real reranking model; tests that rerank set a fake one."""
    monkeypatch.setattr(llm, "get_reranker", lambda: None)
