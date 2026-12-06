# End-to-end evaluation: qwen3.5:9b

18 golden questions from `src/evaluation/golden.jsonl`, web search off, `top_k=5`, `max_rewrites=2`, run 2026-12-06. Metric definitions are in `src/evaluation/e2e_eval.py`.

| Metric | Value |
|---|---|
| n | 18 |
| answer_rate | 1.0 |
| abstain_accuracy | 0.6667 |
| citation_precision | 0.75 |
| paper_hit_rate | 0.75 |
| flag_rate | 0.3333 |
| unverified_rate | 0.1429 |
| p50_s | 82.3 |
| p95_s | 178.2 |
| mean_llm_calls | 4.2222 |

| id | answerable | answered | citation precision | flagged | seconds |
|---|---|---|---|---|---|
| a01 | True | True | 1.0 | False | 63.2 |
| a02 | True | True | 0.0 | True | 178.2 |
| a03 | True | True | 1.0 | True | 135.0 |
| a04 | True | True | 0.0 | False | 186.3 |
| a05 | True | True | 1.0 | False | 52.1 |
| a06 | True | True | 1.0 | True | 173.6 |
| a07 | True | True | 1.0 | False | 55.8 |
| a08 | True | True | 1.0 | True | 82.6 |
| a09 | True | True | 1.0 | False | 46.1 |
| a10 | True | True | 1.0 | False | 84.3 |
| a11 | True | True | 0.0 | False | 66.2 |
| a12 | True | True | 1.0 | False | 50.7 |
| u01 | False | False | None | False | 85.0 |
| u02 | False | False | None | False | 82.3 |
| u03 | False | False | None | False | 79.8 |
| u04 | False | True | None | False | 113.4 |
| u05 | False | True | None | False | 100.4 |
| u06 | False | False | None | False | 75.4 |
