# Changelog

## 2026-12-06 — local model and measured improvements

Runs fully locally on a 16 GB M4: Ollama `qwen3.5:9b` (thinking off). Every change below was
measured on the golden set (`python -m src.evaluation.e2e_eval`; 12 answerable and 6 unanswerable
questions, no LLM judge) and, for retrieval, on the 51-question retrieval benchmark.

| | Baseline | Now |
|---|---|---|
| Answerable questions answered | 12/12 | 12/12 |
| Unanswerable questions declined | 5/6 | **6/6** |
| Citation precision (cited passages from the gold paper) | 0.73 | **0.96** |
| Gold paper cited | 0.75 | **1.00** |
| Retrieval paper hit@1 / evidence recall@5 | 0.745 / 0.504 | **0.843 / 0.651** |
| Median seconds per question | 75 | 83 |

### Added
- End-to-end harness and golden set (`src/evaluation/e2e_eval.py`, `golden.jsonl`), resumable.
- Grader benchmark (`src/evaluation/grader_benchmark.py`).
- Hybrid retrieval: TF-IDF fused with dense search by reciprocal rank fusion
  (`src/vectorstore/lexical.py`; `CRAG_HYBRID_SEARCH`, `CRAG_HYBRID_CANDIDATES`).
- Regenerate once from verifier feedback (`route_after_verifier`; `CRAG_MAX_REGENERATIONS`, default 1).
- `python -m src.vectorstore.faiss_store --reembed`: re-embed the existing chunks after a model change.

### Changed
- Default LLM `qwen3.5:9b`; `CRAG_LLM_TIMEOUT_S` 120.
- Default embedding model `BAAI/bge-small-en-v1.5`, with its query instruction. **Rebuild the index**
  (`--reembed`, about 5 min) after upgrading; an index built with MiniLM still loads and uses MiniLM.
- Generator prompt: report what a paper did with the source's own verb.
- Verifier schema: verdict last, so it follows from the listed claims; a flag without claims shows the reasoning.
- With no relevant passage and no usable web results, the pipeline abstains without an LLM call
  instead of answering from ambiguous passages.

### Fixed
- `CRAG_LLM_TIMEOUT_S` is a hard limit on streamed Ollama calls (it was per read, so a slow stream never timed out).
- pyarrow pinned to `>=21,<26` (26 needs NumPy 2).

### Not adopted (measured)
- Grader writing a ≤12-word reason before its grade: slower and less precise (`reports/grader_benchmark.md`).
- EmbeddingGemma 2: best on a subset, but needs transformers 5 and about 40 min per index build.
