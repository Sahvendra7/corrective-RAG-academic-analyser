# End-to-end evaluation: qwen3.5:9b

18 golden questions from `src/evaluation/golden.jsonl`, web search off, `top_k=5`, `max_rewrites=2`, run 2026-12-10. Metric definitions are in `src/evaluation/e2e_eval.py`.

| Metric | Value |
|---|---|
| n | 18 |
| answer_rate | 1.0 |
| abstain_accuracy | 0.8333 |
| citation_precision | 0.7944 |
| paper_hit_rate | 1.0 |
| flag_rate | 0.3333 |
| unverified_rate | 0.0769 |
| p50_s | 58.0 |
| p95_s | 96.1 |
| mean_llm_calls | 3.8889 |

| id | answerable | answered | citation precision | flagged | seconds |
|---|---|---|---|---|---|
| a01 | True | True | 1.0 | False | 53.3 |
| a02 | True | True | 0.3333 | True | 85.0 |
| a03 | True | True | 1.0 | False | 58.0 |
| a04 | True | True | 1.0 | False | 41.1 |
| a05 | True | True | 1.0 | False | 42.4 |
| a06 | True | True | 1.0 | False | 47.0 |
| a07 | True | True | 0.2 | True | 94.3 |
| a08 | True | True | 1.0 | True | 96.1 |
| a09 | True | True | 0.5 | False | 48.4 |
| a10 | True | True | 1.0 | False | 50.6 |
| a11 | True | True | 0.5 | False | 67.2 |
| a12 | True | True | 1.0 | True | 182.4 |
| u01 | False | False | None | False | 68.3 |
| u02 | False | False | None | False | 56.9 |
| u03 | False | False | None | False | 53.8 |
| u04 | False | True | None | False | 79.9 |
| u05 | False | False | None | False | 58.7 |
| u06 | False | False | None | False | 61.8 |
