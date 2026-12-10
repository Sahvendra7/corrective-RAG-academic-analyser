# Changelog

## 2026-12-10 — formatted answers

### Fixed
- The UI renders markdown and LaTeX formulas in answers instead of showing the raw symbols
  (`react-markdown`, KaTeX). Links and images in model output stay inert.

## 2026-12-10 — answers appear before the claim check

### Added
- `answer_draft` SSE event: the UI shows the answer as soon as it is written, marked as unchecked, instead
  of about 20 s later when the grounding check ends. A rewritten answer replaces it.
- The UI says when the grounding check failed or found unsupported claims or numbers (it showed neither).

### Fixed
- Progress rings: a step that runs again (after a question or answer rewrite) shows as running, not done.
- The number check no longer reports a cited paper's own arXiv id.

## 2026-12-10 — hard questions, and draft-first routing (off)

### Added
- `hard_eval` and `hard.jsonl`: 32 questions on missing papers, recent facts, false premises and vague
  wording, hand graded. Correct: naive + reranker 10, CRAG 24, CRAG draft-first 24. Nearly all of
  CRAG's gain comes from web search.
- `CRAG_DRAFT_FIRST` (default false): answer ungraded first, correct only if that answer declines. On the
  51 questions it matched CRAG (faithfulness 0.962 / 0.955, relevancy 0.810 / 0.796, context recall
  0.803 / 0.786; precision 0.785 / 0.873) but took 53 s against 57 s, and 85 s against 65 s on the
  hard ones, so it stays off.

## 2026-12-10 — reranker, and CRAG answers from on-topic passages

### Added
- Cross-encoder reranking of the top 30 hybrid results (`CRAG_RERANK_MODEL`, empty = off; search
  keeps the fused order if the model cannot load). Paper hit@5 0.961 → 1.000.
- `ragas_eval --modes naive-rerank`: naive RAG with the same reranker, so the reranker's effect and the
  corrective steps' effect are measured separately.

### Changed
- With no relevant passage and no usable web results, CRAG answers from on-topic passages with a
  warning instead of abstaining, unless they score below `CRAG_MIN_AMBIGUOUS_RERANK_SCORE` (-2).
  Golden set: 5/6 unanswerable questions refused (3/6 without the floor, 6/6 before); citation
  precision 0.96 → 0.79.
- The grader counts partial answers and needed details as relevant.
- 51 questions, naive / naive + reranker / CRAG: faithfulness 0.961 / 0.975 / 0.955, relevancy
  0.768 / 0.814 / 0.796, context precision 0.719 / 0.785 / 0.873, context recall 0.744 / 0.795 / 0.786,
  p50 16 / 15 / 57 s. CRAG answered 51 (was 49) at 57 s (was 71 s).

## 2026-12-09 — RAGAS evaluation rewrite

### Changed
- `python -m src.evaluation.ragas_eval` replaces the v0.1 evaluation scripts. CRAG is compared with
  a naive baseline on the same retriever, `top_k`, passage cut and generator, on faithfulness,
  answer relevancy, context precision (all passages) and context recall, implemented with RAGAS's
  definitions and schema-constrained judge calls (the ragas library left rows unscored with a local
  judge). Adds gold paper retrieved/cited, counts abstentions, compares on questions both answered,
  and resumes per question.
- qwen3.5:9b, 51 questions, naive vs CRAG: faithfulness 0.961 / 0.958, relevancy 0.768 / 0.791,
  context precision 0.719 / 0.888, context recall 0.744 / 0.810, answered 51 / 49, p50 16 s / 71 s.

### Removed
- `evaluation.py`, `graph_naive.py`, `ragas_only_evaluation.py`, `run_eval.py`, `visualisation.py`,
  the Gemini result CSVs, `data/plots/`, `config.results_csv_path`, and the `ragas`, `datasets`,
  `pyarrow`, `langchain-community` and `pandas` dependencies.

## 2026-12-07 — research notebook

### Added
- Chat sessions with follow-ups: SQLite store (`src/notebook/`), `condense` turns a follow-up into a
  standalone query from the chat history and recalled notes; routes under `/sessions`.
- Notes agent (LangGraph tool agent: `search_notes`, `create_note`, `update_note`, `skip`; at most
  3 calls, length and reason limits enforced in code) runs after each answer; every note keeps an
  event history; routes under `/notes` and `/messages/{id}/note-decision`; Markdown export.
- Notes-agent evaluation (`python -m src.evaluation.notes_eval`, 6 scripted chats, 21 turns) against
  a single-call baseline. qwen3.5:9b: decision accuracy 0.29 (agent) vs 0.33 (single call), 0.38
  for both on turns citing the gold paper; memory recall@3 0.20 vs 0.00; rewrite hit@5 0.67.
- Next.js UI in `web/`: chats, chat and notebook panels, citation hover cards, command menu
  (Cmd/Ctrl+K), gold ring motion for pipeline stages and saved notes (snaps with reduced motion).
  Vitest unit tests and a Playwright suite with axe checks on phone, tablet and desktop.

### Removed
- The Streamlit UI (`ui/`, `tests/test_ui.py`) and the `streamlit` dependency. The default CORS
  origin is now `http://localhost:3000`.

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
