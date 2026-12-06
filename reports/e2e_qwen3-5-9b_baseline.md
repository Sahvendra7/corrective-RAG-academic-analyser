# End-to-end evaluation: qwen3.5:9b

18 golden questions from `src/evaluation/golden.jsonl`, web search off, `top_k=5`, `max_rewrites=2`, run 2026-12-06. Metric definitions are in `src/evaluation/e2e_eval.py`.

| Metric | Value |
|---|---|
| n | 18 |
| answer_rate | 1.0 |
| abstain_accuracy | 0.8333 |
| citation_precision | 0.7292 |
| paper_hit_rate | 0.75 |
| flag_rate | 0.4167 |
| unverified_rate | 0.0 |
| p50_s | 75.0 |
| p95_s | 100.4 |
| mean_llm_calls | 4.1111 |

| id | answerable | answered | citation precision | flagged | seconds |
|---|---|---|---|---|---|
| a01 | True | True | 0.75 | False | 61.5 |
| a02 | True | True | 0.0 | True | 35.0 |
| a03 | True | True | 1.0 | True | 92.6 |
| a04 | True | True | 0.0 | True | 169.3 |
| a05 | True | True | 1.0 | False | 54.3 |
| a06 | True | True | 1.0 | False | 48.9 |
| a07 | True | True | 1.0 | True | 66.3 |
| a08 | True | True | 1.0 | True | 86.5 |
| a09 | True | True | 1.0 | False | 42.2 |
| a10 | True | True | 1.0 | False | 80.6 |
| a11 | True | True | 0.0 | False | 58.1 |
| a12 | True | True | 1.0 | False | 56.8 |
| u01 | False | False | None | False | 92.8 |
| u02 | False | False | None | False | 83.2 |
| u03 | False | False | None | False | 87.4 |
| u04 | False | True | None | False | 100.4 |
| u05 | False | False | None | False | 88.9 |
| u06 | False | False | None | False | 75.0 |
