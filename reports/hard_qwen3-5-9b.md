# Hard questions: CRAG vs naive RAG (qwen3.5:9b)

Questions: `src/evaluation/hard.jsonl`. Definitions and caveats are in `src/evaluation/hard_eval.py`.
Graded by hand: 96 of 96 answers; the rest by the LLM judge.

| group | run | n | correct | declined | wrong | unscored | web search used | p50 s |
|---|---|---|---|---|---|---|---|---|
| missing_paper | Naive RAG + reranker | 7 | 1 | 6 | 0 | 0 | 0 | 10 |
| missing_paper | CRAG | 7 | 7 | 0 | 0 | 0 | 6 | 68 |
| missing_paper | CRAG, draft first | 7 | 5 | 2 | 0 | 0 | 5 | 90 |
| recent_fact | Naive RAG + reranker | 7 | 0 | 7 | 0 | 0 | 0 | 10 |
| recent_fact | CRAG | 7 | 6 | 0 | 1 | 0 | 7 | 97 |
| recent_fact | CRAG, draft first | 7 | 6 | 1 | 0 | 0 | 7 | 83 |
| false_premise | Naive RAG + reranker | 9 | 6 | 2 | 1 | 0 | 0 | 13 |
| false_premise | CRAG | 9 | 7 | 2 | 0 | 0 | 5 | 62 |
| false_premise | CRAG, draft first | 9 | 8 | 1 | 0 | 0 | 2 | 85 |
| vague_wording | Naive RAG + reranker | 9 | 3 | 4 | 2 | 0 | 0 | 16 |
| vague_wording | CRAG | 9 | 4 | 3 | 2 | 0 | 1 | 60 |
| vague_wording | CRAG, draft first | 9 | 5 | 2 | 2 | 0 | 1 | 81 |
| all | Naive RAG + reranker | 32 | 10 | 19 | 3 | 0 | 0 | 12 |
| all | CRAG | 32 | 24 | 5 | 3 | 0 | 19 | 65 |
| all | CRAG, draft first | 32 | 24 | 6 | 2 | 0 | 15 | 85 |
