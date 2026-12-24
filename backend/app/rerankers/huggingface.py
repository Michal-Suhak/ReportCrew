"""
Local cross-encoder reranker (sentence-transformers); a dev dependency, like local embeddings.

A cross-encoder reads the question and a chunk together and scores how well the chunk answers
it. That is more precise than comparing two separately computed vectors, but needs one model
pass per chunk, so it only reorders the few best candidates of the search.
"""

from sentence_transformers import CrossEncoder

MAX_TOKENS = 512


class Reranker:
    def __init__(self, model: str) -> None:
        self._model = CrossEncoder(model, max_length=MAX_TOKENS)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.predict([(query, t) for t in texts])]
