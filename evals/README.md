# Evals

`questions.jsonl` – test questions (Polish and English) about the reports in `data/`. Each has:

- `expected` – the reports and every page where the answer appears (a fact can be in several reports, e.g. 2023 figures in the 2024 report), found by searching the PDF text (not by our retrieval, so the eval does not grade itself);
- `answer` – reference answer, for grading generated answers later (LLM-as-judge).

## Retrieval

```bash
cd backend
uv run python -m app.evals.retrieval                  # print results
uv run python -m app.evals.retrieval --save <name>    # also save evals/results/<name>.json
```

A question is a hit at k if one of the top-k retrieved chunks comes from an expected page.

- `hit@k` – share of questions with a hit at k. The chat uses the top 6; hit@20 and hit@30 show whether the answer is among the candidates a reranker could pick from.
- `mrr` – mean reciprocal rank of the first relevant chunk (1.0 = always first).

18 questions: 10 direct ones and 8 harder ones (figures from tables, acronyms such as CET1 and C1, the same year covered by two reports, names like Sierra Gorda).

| Run | Setup | hit@1 | hit@3 | hit@6 | hit@20 | hit@30 | MRR |
|---|---|---|---|---|---|---|---|
| `baseline` | vector search only (multilingual-e5-base, 768 dims) | 50% | 72% | 89% | 94% | 100% | 0.64 |
