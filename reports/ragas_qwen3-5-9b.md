# RAGAS: CRAG vs naive RAG (qwen3.5:9b, 2026-12-09)

Questions: `data/processed/eval_dataset.json` (51 questions; LLM-generated from v0.1 chunks, single-paper, extractive). Metrics follow the RAGAS definitions, implemented in `src/evaluation/ragas_eval.py` with schema-constrained judge calls; the judge is the same local model. Judged means are over answered questions; abstentions are counted, not scored. Gold paper columns are deterministic.

## All answered questions

| run | answered | faithfulness | answer relevancy | context precision | context recall | gold paper in contexts | gold paper cited | web search | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| Naive RAG | 51/51 | 0.961 | 0.768 | 0.719 | 0.744 | 0.961 | n/a | 0% | 16.2 |
| CRAG | 49/51 | 0.958 | 0.791 | 0.888 | 0.810 | 0.922 | 0.959 | 0% | 71.0 |

## Questions both answered (49)

| run | answered | faithfulness | answer relevancy | context precision | context recall | gold paper in contexts | gold paper cited | web search | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| Naive RAG | 49/49 | 0.959 | 0.782 | 0.748 | 0.767 | 0.980 | n/a | 0% | 16.3 |
| CRAG | 49/49 | 0.958 | 0.791 | 0.888 | 0.810 | 0.959 | 0.959 | 0% | 71.0 |

## v0.1 results (not comparable: Gemini 3.1 Flash Lite as generator and judge via the ragas library, v0.1 retrieval, context precision over the first 3 passages, 50 questions)

| run | answered | faithfulness | answer relevancy | context precision | context recall | gold paper in contexts | gold paper cited | web search | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| Naive RAG (v0.1) | 50/50 | 0.961 | 0.760 | 0.490 | n/a | n/a | n/a | 0% | 1.8 |
| CRAG (v0.1) | 50/50 | 0.918 | 0.675 | 0.482 | n/a | n/a | n/a | 46% | 24.6 |

Answered rows the judge could not score (left out of the means): Naive RAG: context_recall 1; CRAG: context_recall 1.
