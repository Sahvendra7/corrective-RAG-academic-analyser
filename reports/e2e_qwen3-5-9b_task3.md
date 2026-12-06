# End-to-end evaluation: qwen3.5:9b

18 golden questions from `src/evaluation/golden.jsonl`, web search off, `top_k=5`, `max_rewrites=2`, run 2026-12-06. Metric definitions are in `src/evaluation/e2e_eval.py`.

| Metric | Value |
|---|---|
| n | 18 |
| answer_rate | 1.0 |
| abstain_accuracy | 0.6667 |
| citation_precision | 0.7292 |
| paper_hit_rate | 0.75 |
| flag_rate | 0.1667 |
| unverified_rate | 0.0714 |
| p50_s | 74.0 |
| p95_s | 173.6 |
| mean_llm_calls | 4.4444 |

| id | answerable | answered | citation precision | flagged | seconds |
|---|---|---|---|---|---|
| a01 | True | True | 0.75 | False | 59.4 |
| a02 | True | True | 0.0 | False | 30.0 |
| a03 | True | True | 1.0 | True | 173.6 |
| a04 | True | True | 0.0 | False | 163.1 |
| a05 | True | True | 1.0 | False | 47.7 |
| a06 | True | True | 1.0 | False | 81.0 |
| a07 | True | True | 1.0 | False | 54.1 |
| a08 | True | True | 1.0 | True | 174.6 |
| a09 | True | True | 1.0 | False | 44.4 |
| a10 | True | True | 1.0 | False | 122.7 |
| a11 | True | True | 0.0 | False | 68.5 |
| a12 | True | True | 1.0 | False | 55.9 |
| u01 | False | False | None | False | 81.1 |
| u02 | False | False | None | False | 70.9 |
| u03 | False | False | None | False | 81.3 |
| u04 | False | True | None | False | 105.2 |
| u05 | False | True | None | False | 110.2 |
| u06 | False | False | None | False | 74.0 |
