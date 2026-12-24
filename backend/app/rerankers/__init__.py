"""
Reranker providers, one module per provider, loaded by name from ``settings.rerank_model``.

Each module has ``Reranker(model: str)`` with ``score(query, texts) -> list[float]`` (higher
is more relevant). Modules are imported only when their provider is configured, so the API
does not need a local provider's dependencies (e.g. torch) when it uses another one.
"""
