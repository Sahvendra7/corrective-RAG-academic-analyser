# End-to-end evaluation: qwen3.5:9b

18 golden questions from `src/evaluation/golden.jsonl`, web search off, `top_k=5`, `max_rewrites=2`, run 2026-12-06. Metric definitions are in `src/evaluation/e2e_eval.py`.

| Metric | Value |
|---|---|
| n | 18 |
| answer_rate | 1.0 |
| abstain_accuracy | 0.5 |
| citation_precision | 0.9583 |
| paper_hit_rate | 1.0 |
| flag_rate | 0.3333 |
| unverified_rate | 0.1333 |
| p50_s | 101.3 |
| p95_s | 215.4 |
| mean_llm_calls | 4.4444 |

| id | answerable | answered | citation precision | flagged | seconds |
|---|---|---|---|---|---|
| a01 | True | True | 1.0 | False | 71.2 |
| a02 | True | True | 1.0 | True | 135.4 |
| a03 | True | True | 1.0 | True | 215.4 |
| a04 | True | True | 1.0 | False | 62.7 |
| a05 | True | True | 1.0 | False | 46.5 |
| a06 | True | True | 1.0 | False | 85.8 |
| a07 | True | True | 0.5 | False | 63.4 |
| a08 | True | True | 1.0 | True | 133.5 |
| a09 | True | True | 1.0 | False | 54.7 |
| a10 | True | True | 1.0 | True | 101.3 |
| a11 | True | True | 1.0 | False | 78.9 |
| a12 | True | True | 1.0 | False | 173.5 |
| u01 | False | False | None | False | 105.4 |
| u02 | False | False | None | False | 77.1 |
| u03 | False | True | None | False | 118.1 |
| u04 | False | True | None | False | 116.9 |
| u05 | False | True | None | True | 241.8 |
| u06 | False | False | None | False | 103.9 |
