# RAGAS: CRAG vs naive RAG (qwen3.5:9b, 2026-12-10)

Questions: `data/processed/eval_dataset.json` (51 questions; LLM-generated from v0.1 chunks, single-paper, extractive). Metrics follow the RAGAS definitions, implemented in `src/evaluation/ragas_eval.py` with schema-constrained judge calls; the judge is the same local model. Judged means are over answered questions; abstentions are counted, not scored. Gold paper columns are deterministic.

## All answered questions

| run | answered | faithfulness | answer relevancy | context precision | context recall | gold paper in contexts | gold paper cited | web search | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| Naive RAG | 51/51 | 0.961 | 0.768 | 0.719 | 0.744 | 0.961 | n/a | 0% | 16.2 |
| Naive RAG + reranker | 51/51 | 0.975 | 0.814 | 0.785 | 0.795 | 1.000 | n/a | 0% | 14.9 |
| CRAG | 51/51 | 0.955 | 0.796 | 0.873 | 0.786 | 0.961 | 0.961 | 0% | 57.0 |
| CRAG, draft first | 51/51 | 0.962 | 0.810 | 0.785 | 0.803 | 1.000 | 0.980 | 0% | 53.0 |

## Questions all runs answered (51)

| run | answered | faithfulness | answer relevancy | context precision | context recall | gold paper in contexts | gold paper cited | web search | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| Naive RAG | 51/51 | 0.961 | 0.768 | 0.719 | 0.744 | 0.961 | n/a | 0% | 16.2 |
| Naive RAG + reranker | 51/51 | 0.975 | 0.814 | 0.785 | 0.795 | 1.000 | n/a | 0% | 14.9 |
| CRAG | 51/51 | 0.955 | 0.796 | 0.873 | 0.786 | 0.961 | 0.961 | 0% | 57.0 |
| CRAG, draft first | 51/51 | 0.962 | 0.810 | 0.785 | 0.803 | 1.000 | 0.980 | 0% | 53.0 |

## v0.1 results (not comparable: Gemini 3.1 Flash Lite as generator and judge via the ragas library, v0.1 retrieval, context precision over the first 3 passages, 50 questions)

| run | answered | faithfulness | answer relevancy | context precision | context recall | gold paper in contexts | gold paper cited | web search | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| Naive RAG (v0.1) | 50/50 | 0.961 | 0.760 | 0.490 | n/a | n/a | n/a | 0% | 1.8 |
| CRAG (v0.1) | 50/50 | 0.918 | 0.675 | 0.482 | n/a | n/a | n/a | 46% | 24.6 |

Answered rows the judge could not score (left out of the means): Naive RAG: context_recall 1; Naive RAG + reranker: faithfulness 1; CRAG: faithfulness 1; CRAG, draft first: faithfulness 3.
