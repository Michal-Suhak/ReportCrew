"""
Retrieval eval: does search return a fragment from the page that holds the answer?

Each question in ``evals/questions.jsonl`` lists the reports and pages where the answer
appears (found by searching the PDF text, not by our retrieval). A question is a hit at
k if any of the top-k chunks comes from one of those pages. Cutoffs above the chat's
top 6 show whether the answer is among the candidates a reranker could choose from.

Usage (from ``backend/``)::

    uv run python -m app.evals.retrieval                    # print results
    uv run python -m app.evals.retrieval --save baseline    # also save evals/results/baseline.json
    uv run python -m app.evals.retrieval --no-filter        # no question analysis: all reports, question words
    uv run python -m app.evals.retrieval --no-hybrid        # vector search only

By default each question is first analyzed by the model (company/year filter and English
keywords; one call per question, spaced out for the free-tier rate limit). A failed model call stops the eval
instead of silently searching without the filter.
"""

import argparse
import asyncio
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from app import llm
from app.config import ROOT_DIR
from app.db import engine
from app.rag.retrieval import TOP_K, QueryAnalysis, analyze_question, search
from app.rag.store import SearchHit

QUESTIONS_FILE = ROOT_DIR / "evals" / "questions.jsonl"
RESULTS_DIR = ROOT_DIR / "evals" / "results"
CUTOFFS = (1, 3, TOP_K, 20, 30)
CANDIDATES = max(CUTOFFS)
SECONDS_BETWEEN_CALLS = 4


@dataclass(frozen=True)
class QuestionResult:
    id: str
    question: str
    rank: int | None  # 1-based position of the first relevant chunk, None if not in top k
    companies: list[str] | None = None  # filter read from the question; None: not used
    years: list[int] | None = None
    keywords: list[str] | None = None


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def first_relevant_rank(hits: list[SearchHit], expected: list[dict]) -> int | None:
    """1-based rank of the first hit from an expected file and page, or None."""
    relevant = {(e["filename"], page) for e in expected for page in e["pages"]}
    for rank, hit in enumerate(hits, 1):
        if (hit.filename, hit.page) in relevant:
            return rank
    return None


def summarize(results: list[QuestionResult]) -> dict[str, float]:
    """hit@k for each cutoff (share of questions answered in top k) and MRR."""
    n = len(results)
    summary = {
        f"hit@{k}": sum(r.rank is not None and r.rank <= k for r in results) / n for k in CUTOFFS
    }
    summary["mrr"] = sum(1 / r.rank for r in results if r.rank) / n
    return summary


async def run(use_filter: bool, hybrid: bool) -> list[QuestionResult]:
    results = []
    for i, q in enumerate(load_questions()):
        analysis = QueryAnalysis()
        if use_filter:
            if i:
                await asyncio.sleep(SECONDS_BETWEEN_CALLS)
            analysis = await analyze_question(q["question"])
        vector = await llm.embed_query(q["question"])
        hits = await search(q["question"], vector, analysis, CANDIDATES, hybrid)
        results.append(
            QuestionResult(
                q["id"],
                q["question"],
                first_relevant_rank(hits, q["expected"]),
                analysis.companies if use_filter else None,
                analysis.years if use_filter else None,
                analysis.keywords if use_filter else None,
            )
        )
    await engine.dispose()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--save", metavar="NAME", help="save results to evals/results/NAME.json")
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="skip the question analysis: no company/year filter, full-text search on the question words",
    )
    parser.add_argument("--no-hybrid", action="store_true", help="vector search only")
    args = parser.parse_args()

    results = asyncio.run(run(use_filter=not args.no_filter, hybrid=not args.no_hybrid))
    for r in results:
        found = "" if r.companies is None else f"  {r.companies} {r.years} {r.keywords}"
        print(f"{'miss' if r.rank is None else f'#{r.rank}':>5}  {r.id}{found}", flush=True)
    summary = summarize(results)
    print(
        "  ".join(
            f"{name}={value:.0%}" if name != "mrr" else f"mrr={value:.2f}"
            for name, value in summary.items()
        )
    )

    if args.save:
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / f"{args.save}.json"
        payload = {"summary": summary, "questions": [asdict(r) for r in results]}
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"saved {path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
