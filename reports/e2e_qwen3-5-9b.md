# End-to-end evaluation: qwen3.5:9b

18 golden questions from `src/evaluation/golden.jsonl`, web search off, `top_k=5`, `max_rewrites=2`, run 2026-12-06. Metric definitions are in `src/evaluation/e2e_eval.py`.

| Metric | Value |
|---|---|
| n | 18 |
| answer_rate | 1.0 |
| abstain_accuracy | 1.0 |
| citation_precision | 0.9583 |
| paper_hit_rate | 1.0 |
| flag_rate | 0.5 |
| unverified_rate | 0.0833 |
| p50_s | 82.9 |
| p95_s | 174.0 |
| mean_llm_calls | 4.3333 |

| id | answerable | answered | citation precision | flagged | seconds |
|---|---|---|---|---|---|
| a01 | True | True | 1.0 | False | 59.1 |
| a02 | True | True | 1.0 | True | 113.2 |
| a03 | True | True | 1.0 | True | 125.8 |
| a04 | True | True | 1.0 | False | 51.3 |
| a05 | True | True | 1.0 | False | 44.4 |
| a06 | True | True | 1.0 | True | 175.8 |
| a07 | True | True | 0.5 | False | 119.8 |
| a08 | True | True | 1.0 | True | 123.9 |
| a09 | True | True | 1.0 | False | 47.9 |
| a10 | True | True | 1.0 | True | 134.1 |
| a11 | True | True | 1.0 | False | 71.0 |
| a12 | True | True | 1.0 | True | 174.0 |
| u01 | False | False | None | False | 95.6 |
| u02 | False | False | None | False | 82.2 |
| u03 | False | False | None | False | 79.8 |
| u04 | False | False | None | False | 81.5 |
| u05 | False | False | None | False | 82.9 |
| u06 | False | False | None | False | 97.2 |
