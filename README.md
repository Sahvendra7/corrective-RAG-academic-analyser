# 📚 Corrective RAG (CRAG) Academic Analyzer

Question answering over a corpus of arXiv papers with **cited, page-level evidence**, built with
LangGraph, FAISS, sentence-transformers, a **local LLM** (Ollama by default) and FastAPI, with a
Next.js research notebook UI (chats with follow-ups, and a notes agent that keeps notes on what you
learn). No paid LLM API is needed.

It implements the corrective loop of [CRAG (Yan et al., 2024)](https://arxiv.org/abs/2401.15884):
retrieved passages are graded, the query is rewritten when retrieval is ambiguous, and a Tavily web
search is used when the papers do not contain the answer. Answers cite the passages they use with
`[n]` markers; the source list (paper, section, pages, link) is generated from passage metadata,
not written by the model, and a grounding check flags claims and numbers the sources do not support.
When no usable evidence is found the system says so instead of answering.

Retrieval fuses dense (bge-small) and keyword (TF-IDF) search and reorders the results with a
cross-encoder; an answer the grounding check flags is
rewritten once without the unsupported claims. Every change is measured on a golden set: 12/12
answerable questions answered with the gold paper cited, 5/6 unanswerable ones declined (the sixth got an answer saying the sources do not cover it), on a
16 GB M4 with `qwen3.5:9b` (see [Evaluation](#evaluation) and [`CHANGELOG.md`](CHANGELOG.md)).

> A grounding check reduces, but does not eliminate, unsupported statements. Verify important
> claims against the cited passages.

## Contents
- [How it works](#how-it-works)
- [Getting started](#getting-started)
- [Building the index](#building-the-index)
- [Running the API and UI](#running-the-api-and-ui)
- [Configuration](#configuration)
- [Testing](#testing)
- [Evaluation](#evaluation)
- [Project layout](#project-layout)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)

## How it works

```text
arXiv PDF ─► pdf_parser (reading order, headings, pages, de-hyphenation, header/footer removal)
          ─► sections   (canonical labels: abstract, method, results, references, appendix …)
          ─► chunker    (≤170 words, section-bounded, sentence overlap, page range; bibliography dropped)
          ─► FAISS      (bge-small-en-v1.5, cosine; manifest-validated data/index/) + TF-IDF

question ─► retriever (dense + TF-IDF, fused by RRF, reranked) ─► grader (1 batched LLM call)
              relevant ────────────────────────────────► generator ─► grounding check ─► answer
              ambiguous, rewrites left ─► rewriter ─► retriever (bounded by CRAG_MAX_REWRITES)
              otherwise ─► web search (Tavily, results graded) ─► generator
              no usable evidence ─► fixed "not found" answer (no LLM call)
grounding check ─ unsupported claims ─► generator rewrites the answer without them, checked again
                                        (once, bounded by CRAG_MAX_REGENERATIONS and half the request time)
```

* **Evidence classes.** Paper passages and web results are kept apart: web results are labelled
  `🌐 web` in prompts, citations and the UI.
* **Untrusted content.** Paper text and web pages are wrapped in `<source>` tags and every prompt
  tells the model to ignore instructions inside them. No node executes tools or code.
* **Bounded cost.** One grading call per retrieval round, one call per rewrite, one generation call
  and one verification call, plus two per answer regeneration: at most 10 LLM calls per question
  with the defaults.
* **Observability.** Every node appends a trace entry (duration and a short detail) that the API
  returns and the UI shows; problems (index missing, grader failure, web search unavailable)
  are returned as user-visible warnings.

## Getting started

Prerequisites: Python **3.10–3.12** (NumPy < 2 has no wheels for 3.13), a local LLM server
(see below), optionally a [Tavily](https://tavily.com) key.

```bash
git clone https://github.com/Sahvendra7/corrective-RAG-academic-analyser.git
cd corrective-RAG-academic-analyser
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Optional but recommended on machines without a GPU: CPU-only torch (avoids ~GBs of CUDA wheels)
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[test]"
cp .env.example .env        # then adjust .env (LLM provider/model, optional Tavily key)
```

### Local LLM

The pipeline needs a chat model that can follow a JSON schema (grading and grounding checks use
structured output). By default it talks to [Ollama](https://ollama.com):

```bash
ollama pull qwen3.5:9b      # default model (~7.6 GB); any Ollama chat model works
ollama serve                # if the Ollama app is not already running (http://localhost:11434)
```

Pick another model with `CRAG_LLM_MODEL`. On a 16 GB machine `qwen3.5:9b` fits comfortably; on
smaller machines use `qwen2.5:7b` (faster, weaker grading) or `qwen2.5:3b`.

#### Choosing a model

Compared end-to-end (grader, generator, grounding check) on three questions about the CRAG paper,
one of them outside the corpus, with thinking off (`CRAG_LLM_THINK=false`; thinking was ~3× slower
with no quality gain):

| Model | Result |
|---|---|
| **`qwen3.5:9b`** (default) | All three answered correctly with citations, best grading, declined the out-of-corpus question, no false grounding flags |
| `qwen3:8b` | Good runner-up; its grader passed one irrelevant passage and its verifier was inconsistent once |
| `qwen2.5:7b` | Fastest; gave a partial answer and the verifier flagged a true claim |
| `granite4.1:8b` | Grader too lenient (marks almost everything relevant), which defeats the corrective loop |
| `qwen2.5:3b` / `qwen2.5:1.5b` | 3b works but grades weakly; 1.5b ignores the citation instructions |

On Apple Silicon (Ollama ≥ 0.40) `qwen3.5:9b` already runs on the MLX runner; the separate
`qwen3.5:9b-mlx` tag gave the same answers at the same speed (~12–15 tok/s on an M4, 16 GB) while
using ~1.2 GB more memory, so it is not recommended. Expect ~35–55 s per answered question and
~80–120 s for one the corpus cannot answer (two query rewrites before declining).

Any **OpenAI-compatible** local server works too (LM Studio, llama.cpp `llama-server`, vLLM):

```bash
CRAG_LLM_PROVIDER=openai
CRAG_LLM_BASE_URL=http://localhost:1234/v1   # LM Studio default; llama.cpp: http://localhost:8080/v1
CRAG_LLM_MODEL=<model id the server reports at /v1/models>
```

Structured output uses `response_format=json_schema`, which all three servers enforce. The hosted
Gemini model is still available with `CRAG_LLM_PROVIDER=gemini`, `GEMINI_API_KEY` and
`pip install -e ".[gemini]"`.

## Building the index

The repository ships `data/processed/metadata.json` (480 papers) and the v0.1 text/chunk files,
but not the PDFs. Build the index in one of two ways:

```bash
# A. Full quality: download the exact paper versions listed in metadata.json (~25 min, polite 2 s delay),
#    then parse PDFs (pages + sections) and build the index (~10–15 min embedding on a 4-core CPU)
python -m src.ingestion.arxiv_downloader --from-metadata
python -m src.vectorstore.faiss_store --build

# B. Quick: no downloads; chunk the committed v0.1 text files (no page numbers or reliable sections)
python -m src.vectorstore.faiss_store --build --text-only
```

`--build` parses every PDF found in `data/raw/` (cached in `data/processed/structured/`), falls back
to the `.txt` file for papers without a usable PDF, embeds all chunks and writes
`data/index/{manifest.json, faiss.index, chunks.jsonl}` atomically. The manifest records the
embedding model, dimension, chunking parameters and a checksum; loading refuses an index whose
files disagree or that was built with a different embedding model. Rebuild after changing
`CRAG_EMBEDDING_MODEL` or chunking settings. `python -m src.vectorstore.faiss_store` (no flag)
prints index statistics.

To add papers, run `python -m src.ingestion.arxiv_downloader` (searches the queries in that file and
appends to `metadata.json`), then rebuild. Rebuilding is a full rebuild by design (~10 min on CPU for
~25k chunks); incremental appends were the source of stale/misaligned indexes in v0.1.

## Running the API and UI

```bash
uvicorn src.api.server:app --port 8000      # API docs at http://localhost:8000/docs
cd web && npm install && npm run dev         # UI at http://localhost:3000 (proxies /api to port 8000)
```

The UI (`web/`, Next.js + Tailwind + shadcn) has three panels: chats, the chat itself and the
notebook. A follow-up question is condensed into a standalone query using the chat history and the
notes recalled for it. After each answer a notes agent decides, in the background, whether to
create a note, add to an existing one or skip, with a one-line reason; every note keeps its history
(created/updated by the agent or edited by you) and can be pinned, edited, deleted with undo and
exported as Markdown. Chats and notes are stored in SQLite (`data/app.db`). Gold rings show the
pipeline stages and fly into the notebook when a note is saved; with reduced motion they snap
instead of moving. `cd web && npm test` runs the unit tests, `npm run e2e` the Playwright suite
(mocked API, including axe checks on phone, tablet and desktop with and without reduced motion).

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness |
| `GET /ready` | 200 when the index is loaded and the LLM server is reachable with the model available, else 503 with the reason (`llm.problem`) |
| `GET /papers` | indexed papers (used by the UI's paper filter) |
| `POST /chat` | `{"query", "paper_ids"?, "allow_web_search"?}` → JSON result |
| `POST /chat/stream` | same input; SSE `node_update`* → `result` → `done`, with `answer_draft` (the answer before its grounding check) after each generation (or `error` → `done`); `: keepalive` comments every 15 s |
| `POST/GET /sessions`, `GET/PATCH/DELETE /sessions/{id}` | chats |
| `POST /sessions/{id}/messages/stream` | ask in a chat; SSE `memory_used` → `rewritten_query`? → `node_update`*, `answer_draft`* → `result` (with `message_id`) → `done` |
| `GET /messages/{id}/note-decision` | what the notes agent did for an answer (`pending`, `create`, `update`, `skip`, `failed`) |
| `GET /notes`, `PATCH/DELETE /notes/{id}`, `POST /notes/{id}/restore`, `GET /notes/{id}/events`, `GET /notes/export.md` | notebook |

The `result` payload contains `answer_text`, `citations` (paper/web, title, arXiv id, section,
pages, URL), `evidence` (all passages given to the generator, with grade, similarity and whether
cited), `grounding` (`unsupported_claims`, `unsupported_numbers`, `invalid_citations`, `checked`),
`warnings`, `trace`, `llm_calls`, `retry_count` and `web_search_used`.

Limits: query length (`CRAG_MAX_QUERY_CHARS`), ≤50 paper ids, 64 KB request body, a per-client rate
limit (`CRAG_RATE_LIMIT`, in-memory per process), a concurrency cap (`CRAG_MAX_CONCURRENT_REQUESTS`,
excess requests get 503 + `Retry-After`) and a per-request deadline (`CRAG_REQUEST_TIMEOUT_S`).
Error responses never include exception text.

## Configuration

All settings live in `src/config.py` and are read from the environment or `.env` as `CRAG_<NAME>`
(API keys use their usual names).

| Variable | Default | Meaning |
|---|---|---|
| `CRAG_LLM_PROVIDER` | `ollama` | `ollama`, `openai` (any OpenAI-compatible local server) or `gemini` (hosted) |
| `CRAG_LLM_MODEL` | `qwen3.5:9b` | model name as the server knows it |
| `CRAG_LLM_BASE_URL` | provider default | `http://localhost:11434` (Ollama), `http://localhost:1234/v1` (openai) |
| `CRAG_LLM_NUM_CTX` | 8192 | Ollama context window (its 2048 default would truncate the evidence) |
| `CRAG_LLM_THINK` | false | Ollama "thinking" for qwen3 / qwen3.5 / deepseek-r1 (much slower per call); unset = model default |
| `CRAG_LLM_API_KEY` | – | only if your OpenAI-compatible server requires one |
| `GEMINI_API_KEY` | – | only for `CRAG_LLM_PROVIDER=gemini` |
| `TAVILY_API_KEY` | – | enables the web-search fallback |
| `CRAG_LLM_TIMEOUT_S` / `CRAG_LLM_MAX_RETRIES` | 120 / 2 | per-call timeout (with Ollama, a hard limit on the whole streamed answer) and retries on transient errors (raise the timeout for large models on CPU) |
| `CRAG_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | `hashing` = offline test embedder. After changing it, `python -m src.vectorstore.faiss_store --reembed` re-embeds the existing chunks (~5 min for bge-small on an M4) |
| `CRAG_CHUNK_MAX_WORDS` / `_OVERLAP_WORDS` / `_MIN_WORDS` | 170 / 30 / 25 | chunk sizing (fits a 256-token window, so MiniLM can still be used) |
| `CRAG_INDEX_REFERENCES` | false | index bibliography sections |
| `CRAG_CONTEXTUAL_HEADERS` | false | embed "title \| section" with each chunk (did not help on the benchmark) |
| `CRAG_TOP_K` | 5 | passages retrieved per round |
| `CRAG_HYBRID_SEARCH` / `CRAG_HYBRID_CANDIDATES` | true / 50 | fuse dense and TF-IDF keyword rankings by reciprocal rank fusion, over the top 50 of each. Paper hit@1 0.745 → 0.824, evidence recall@5 0.504 → 0.592, +5 ms per search (`reports/retrieval_hybrid.md`) |
| `CRAG_RERANK_MODEL` / `CRAG_RERANK_CANDIDATES` | `cross-encoder/ms-marco-MiniLM-L-6-v2` / 30 | cross-encoder (88 MB, downloaded on first use) that reorders the top 30 fused passages; empty = off. Paper hit@5 0.961 → 1.000, evidence recall@5 0.651 → 0.697, search p50 84 → 522 ms (`reports/retrieval_rerank.md`) |
| `CRAG_MIN_AMBIGUOUS_RERANK_SCORE` | -2.0 | with no relevant passage, on-topic ones scoring below this are not used (specific to the rerank model) |
| `CRAG_DRAFT_FIRST` | false | answer from the top passages ungraded, and run the corrective steps only if that answer says the passages do not cover the question. As good as the default, but only ~4 s faster on the benchmark and slower on hard questions (see [Evaluation](#evaluation)) |
| `CRAG_MAX_REWRITES` | 2 | query rewrites before falling back to the web (0–5) |
| `CRAG_MAX_REGENERATIONS` | 1 | rewrites of an answer the verifier flagged (0–2). On the golden set it halved the flag rate (4/12 → 2/12) at an unchanged median time (82 → 74 s) |
| `CRAG_WEB_SEARCH_ENABLED` | true | global switch for Tavily |
| `CRAG_WEB_MAX_RESULTS` / `CRAG_WEB_TIMEOUT_S` | 3 / 15 | Tavily request |
| `CRAG_MAX_EVIDENCE_DOCS` / `CRAG_MAX_EVIDENCE_CHARS` | 6 / 1500 | evidence given to the generator and verifier |
| `CRAG_VERIFY_GROUNDING` | true | run the LLM grounding check |
| `CRAG_CORS_ORIGINS` | `["http://localhost:8501"]` | JSON list |
| `CRAG_RATE_LIMIT` | `20/minute` | per client IP |
| `CRAG_REQUEST_TIMEOUT_S` | 180 | per request |
| `CRAG_MAX_CONCURRENT_REQUESTS` | 4 | pipeline runs in parallel |
| `CRAG_INDEX_DIR` | `data/index` | index location |

Queries are logged at INFO level (truncated). LangSmith tracing is off unless you enable it in `.env`.

## Testing

```bash
pytest                                  # hermetic: no network, keys or model downloads (~10 s)
pytest -m network tests/test_pipeline.py  # downloads the CRAG paper + the embedding model; real parse → index → search
pytest -m llm                           # tests that call the configured LLM (skipped if it is not running)
```

The default suite runs the real LangGraph graph over a real FAISS index with a deterministic
hashing embedder, a fake LLM at the LangChain boundary and a fake Tavily client; PDFs are generated
with PyMuPDF. It covers parsing (columns, headers, hyphenation, run-in headings, malformed and
encrypted files), chunking, index consistency and corruption detection, routing and loop
termination, failure paths, citation validation, the API/SSE contract, chat sessions, follow-up
condensing, note recall and the notes agent's tool limits.

## Evaluation

**Offline retrieval benchmark** (no API key; needs the embedding model):

```bash
python -m src.evaluation.retrieval_benchmark --build     # builds data/benchmark/*, writes reports/retrieval_benchmark.json
```

It runs the 51 questions in `data/processed/eval_dataset.json` against several index configurations
with the same embedding model and reports paper hit@k, MRR, evidence recall@k (share of the gold
span's word 5-grams present in the passages *as delivered to the generator*), words delivered,
bibliography share and search latency. Metric definitions and known biases are in the module
docstring; full results are in [`reports/retrieval_benchmark.md`](reports/retrieval_benchmark.md).
Summary (51 questions, same embedding model, no LLM):

| | v0.1 chunks | current default |
|---|---|---|
| Paper hit@1 / MRR@10 | 0.608 / 0.690 | 0.745 / 0.778 |
| Evidence recall@2 (v0.1 used top-k = 2) | 0.199 | 0.422 |
| Evidence recall@5 | 0.299 | 0.504 |
| Bibliography share in top 5 | 0.184 | 0.071 |

The questions were generated by an LLM from v0.1 chunks and are single-paper and extractive, so
these numbers measure retrieval of a known span, not answer quality; see `docs/AUDIT.md`.

Hybrid search on the live index (`--configs live_dense live_hybrid --out reports/retrieval_hybrid.json`):
paper hit@1 0.745 → 0.824, hit@5 0.824 → 0.941, evidence recall@5 0.504 → 0.592, bibliography
share @5 0.071 → 0.035, search p50 5 → 10 ms. Keyword search is favoured here because the
questions were written from the chunks' own wording.

**End-to-end evaluation** (local LLM, no judge model):

```bash
python -m src.evaluation.e2e_eval            # 18 golden questions, ~25 min on an M4 with qwen3.5:9b
```

It runs 12 answerable and 6 unanswerable questions from `src/evaluation/golden.jsonl` through the
whole pipeline with web search off and scores each run deterministically (metric definitions are
in the module docstring). Results append to `reports/e2e_<model>.jsonl`, so an interrupted run
resumes. Results, `qwen3.5:9b` on an M4 (16 GB), 2026-12-06:

| Run | Answered (answerable) | Abstained (unanswerable) | Citation precision | Gold paper cited | Flagged by verifier | p50 / p95 s |
|---|---|---|---|---|---|---|
| Baseline | 12/12 | 5/6 | 0.73 | 0.75 | 5/12 | 75 / 100 |
| + attribution rule (Task 2) | 12/12 | 4/6 | 0.75 | 0.75 | 4/12 | 82 / 178 |
| + regenerate once from verifier feedback (Task 3) | 12/12 | 4/6 | 0.73 | 0.75 | 2/12 | 74 / 174 |
| + hybrid search and bge-small (Task 4) | 12/12 | 3/6 | **0.96** | **1.00** | 4/12 | 101 / 215 |
| + abstain when only off-topic passages remain (Task 5) | 12/12 | **6/6** | **0.96** | **1.00** | 6/12 | 83 / 174 |
| + reranker, on-topic passages as evidence, score floor (current) | 12/12 | 5/6 | 0.79 | **1.00** | 4/12 | 58 / 96 |

Per-run reports are `reports/e2e_qwen3-5-9b_{baseline,task2,task3,task4,task5}.md` and `reports/e2e_qwen3-5-9b.md`.
The flag count moves by 2–4 between runs of the same answers (the verifier is an LLM at temperature 0
on a 9B model), so read it as a trend over runs, not per row. Citation precision fell because CRAG now also cites
on-topic passages from other papers; without the score floor, only 3/6 unanswerable questions were refused.

**Grader benchmark** (local LLM, ~12 min):

```bash
python -m src.evaluation.grader_benchmark --n 20 --label "my change"
```

Runs the production grader on the top 5 passages of 20 retrieval-benchmark questions and the 6
unanswerable golden questions, and appends a row to `reports/grader_benchmark.md`: gold-passage
recall 1.0, other-paper passages accepted 0.04, unanswerable questions with any passage accepted 0/6,
27.6 s and 294 output tokens per call for the current grader.

Mean seconds per question: grader 47.1, verifier 13.5, generator 11.3, rewriter 4.0, retrieval 0.7.

**Notes-agent evaluation** (local LLM, ~10 min; `--reuse-answers` skips the pipeline on reruns):

```bash
python -m src.evaluation.notes_eval [--reuse-answers] [--approach both|A|B]   # writes reports/notes_eval.md
```

Six scripted chats (21 turns, `src/evaluation/notes_sessions.jsonl`) are played on a fresh notebook
by the tool-using notes agent (B: `search_notes`, `create_note`, `update_note`, `skip`, at most 3
calls) and by a single structured call (A). Both decide on the same answers. Latest run, qwen3.5:9b:

| | decision acc. | on turns citing the gold paper | notes | memory recall@3 | rewrite hit@5 | s/turn |
|---|---|---|---|---|---|---|
| A: single call | 0.33 | 0.38 | 8 | 0.00 | 0.67 | 10.5 |
| B: tool agent | 0.29 | 0.38 | 4 | 0.20 | 0.67 | 10.0 |

Neither approach is reliable yet with a 9B model. B is cautious: 10 of its 15 misses are skips
where a note was expected. A over-creates (it never updates) and fails more turns outright. Both
average 0.24 rejected tool calls per turn (length and reason limits). Note recall (key facts
found in notes by 5-gram overlap) is 0 for both, which says more about the strict metric than the
notes. Results are from one run.

**RAGAS evaluation, CRAG vs naive RAG** (local LLM as generator and judge, ~9 h for all four):

```bash
python -m src.evaluation.ragas_eval [--limit N] [--modes naive naive-rerank crag crag-draft]   # writes reports/ragas_<model>.md
```

Runs the 51 questions in `data/processed/eval_dataset.json` through CRAG and through a naive
baseline, without and with the reranker, that uses the same index, `top_k`, passage cut and generator model (retrieve, then
answer from the context; no grading, rewriting, web search or verification). It scores the four RAGAS
metrics, implemented in the module with RAGAS's definitions and schema-constrained judge calls:
faithfulness, answer relevancy, context precision and context recall. Gold paper retrieved and
gold paper cited are scored without a judge. Abstentions are counted, not scored, and the report
also compares the two on the questions both answered. Answers and scores are saved per question
(`reports/ragas_<model>_{naive,naive-rerank,crag,crag-draft}.jsonl`), so an interrupted run resumes.

Results with qwen3.5:9b as generator and judge (`reports/ragas_qwen3-5-9b.md`, 2026-12-10):

| run | answered | faithfulness | answer relevancy | context precision | context recall | gold paper retrieved | p50 |
|---|---|---|---|---|---|---|---|
| Naive RAG | 51/51 | 0.961 | 0.768 | 0.719 | 0.744 | 49/51 | 16 s |
| Naive RAG + reranker | 51/51 | **0.975** | **0.814** | 0.785 | **0.795** | **51/51** | **15 s** |
| CRAG before (2026-12-09) | 49/51 | 0.958 | 0.791 | **0.888** | **0.810** (on 49) | 47/51 | 71 s |
| CRAG + on-topic passages, looser grader | 51/51 | 0.939 | 0.808 | 0.837 | 0.758 | 49/51 | 62 s |
| **CRAG + reranker (current)** | 51/51 | 0.955 | 0.796 | 0.873 | 0.786 | 49/51 | 57 s |
| CRAG, draft first (`CRAG_DRAFT_FIRST`) | 51/51 | 0.962 | 0.810 | 0.785 | 0.803 | **51/51** | 53 s |

How to read it (differences are per question, with 95% bootstrap intervals):

* **CRAG's context is cleaner.** Precision is +0.15 [+0.06, +0.25] over naive RAG and +0.09
  [+0.02, +0.16] over naive RAG with the same reranker, because the grader drops passages that do not help.
* **The answers are not better.** Against naive RAG with the reranker, faithfulness (-0.02) and recall
  (-0.01) are level and relevancy is slightly lower (-0.02 [-0.04, 0.00]), at about 4x the latency.
  Against plain naive RAG, the small gains in relevancy and recall are within noise.
* **Most of the improvement comes from the reranker**, which helps naive RAG just as much.
* The grader discarded the gold paper on 2 questions; both ask about "this study" or "the proposed
  model" without naming it.

Every question is answerable from the corpus, so this comparison does not test refusing to answer,
the grounding check or web search (which never ran). The judge is the same 9B model as the
generator, each run was done once, and the settings were tuned on these same 51 questions.
The v0.1 Gemini numbers (CRAG faithfulness 0.918 vs naive 0.961) came from a different judge,
retrieval and context-precision cut, so they are listed in the report for context only.

**Hard questions** (`src/evaluation/hard.jsonl`, 32 questions, written before any run) cover what the
51 do not: papers missing from the corpus, facts newer than it, false premises, and vague wording.

```bash
python -m src.evaluation.hard_eval   # writes reports/hard_<model>.md
```

| run | correct | declined | wrong | p50 |
|---|---|---|---|---|
| Naive RAG + reranker | 10 | 19 | 3 | 12 s |
| **CRAG (current)** | **24** | 5 | 3 | 65 s |
| CRAG, draft first | 24 | 6 | 2 | 85 s |

* **CRAG is much better when the corpus does not hold the answer**: 13/14 correct against 1/14 on
  missing papers and recent facts, because it can search the web. On the other 18 it is 11 against 9,
  too close to call.
* **Draft-first routing is not worth turning on.** Timed stage by stage on 9 of the 51 questions, the
  grader it skips costs about 20 s, but with 5 ungraded passages instead of the 3 or so that pass the
  grader, writing and checking the answer both take longer. It also had more answers flagged by the
  grounding check (10 against 6 of 51), and each can trigger a rewrite and a second check.

Answers were graded by hand, by one grader: naive and CRAG without showing which system wrote them,
draft first knowing it. The 9B model as a judge marked many honest "not found" answers as wrong.


## Project layout

```text
src/
  config.py               settings (pydantic-settings) + v0.1 constant aliases
  ingestion/              arxiv_downloader, pdf_parser, sections, chunker
  vectorstore/            embeddings (sentence-transformers / hashing), lexical (TF-IDF, RRF), faiss_store (build, load, search)
  pipeline/               state, graph, llm_factory, evidence (prompt delimiting, citations,
                          numeric check), nodes/ (retriever, grader, rewriter, web_search,
                          generator, hallucination)
  api/server.py           FastAPI app + SSE
  evaluation/             e2e_eval + golden.jsonl (end to end), retrieval_benchmark, grader_benchmark,
                          ragas_eval (RAGAS metrics, CRAG vs naive), hard_eval + hard.jsonl, notes_eval
  notebook/               SQLite store (chats, notes, note history), recall, condense, notes_agent
web/                      Next.js UI (app/, components/, components/rings/, lib/, tests/)
tests/                    hermetic suite (+ opt-in network/LLM tests)
reports/                  benchmark results
docs/AUDIT.md             audit findings and their status
docs/interview-prep/      architecture deep dive and interview notes
CHANGELOG.md              what changed, with measured results
data/processed/           metadata.json, v0.1 texts/chunks, eval set (data/raw, data/index are git-ignored)
```

## Known limitations

* **Section labels are heuristic.** Unrecognised top-level headings are treated as subsections of
  the previous section; a few papers have no detectable headings. Section labels are used for
  display and for excluding bibliography/front matter, not for ranking.
* **Bibliography detection** found a references section in 83% of the parsed papers; in the rest,
  reference lists can still be indexed as body text.
* **No OCR.** Scanned/image-only PDFs are rejected; such papers fall back to their `.txt` file if one exists.
* **De-hyphenation** cannot tell `large-` + `scale` (compound) from `abili-` + `ties`; the hyphen of a
  compound split at its only hyphen is dropped.
* **Off-topic questions are refused by a score threshold.** With no relevant passage, on-topic ones
  are used only above a reranker score of -2, tuned on 51 answerable and 6 unanswerable questions.
  A question whose topic is covered but whose answer is not ("How many parameters does GPT-7 have?")
  can pass it; the model then says the sources do not contain the answer.
* **CRAG is about 4x slower than naive RAG** and, on the benchmark, answers no better than naive RAG
  with the same reranker when the corpus holds the answer (see [Evaluation](#evaluation)). Grading,
  writing and checking cost about 20 s each on qwen3.5:9b.
* **Stateless conversations.** Each question is answered independently.
* **Rate limiting and the concurrency cap are per process**; run behind a shared limiter if you
  start several workers.
* On client disconnect or timeout the stream stops and no further pipeline step starts, but an LLM
  call already in flight completes in its worker thread.
* Grading, generation and verification quality with the current prompts has **not** been measured
  with a local model yet; it depends heavily on the model you choose. See `docs/AUDIT.md`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `/ready` → `index not built`, UI warning | build the index (see above) |
| `IndexConsistencyError` on startup | the index files disagree or were built with another embedding model: rebuild |
| Answer says the language model is not available | `/ready` shows why in `llm.problem`: start the server (`ollama serve`), `ollama pull <model>`, or fix `CRAG_LLM_BASE_URL` |
| Answers are slow or time out | use a smaller model, a GPU, or raise `CRAG_LLM_TIMEOUT_S` / `CRAG_REQUEST_TIMEOUT_S` |
| "Relevance grading failed" warnings | the model is not following the JSON schema: use a larger instruction-tuned model |
| "Web search fallback is unavailable" warning | set `TAVILY_API_KEY`, or ignore (answers use the papers only) |
| `pip install` fails building NumPy | use Python 3.10–3.12 |
| 503 "Server busy" | raise `CRAG_MAX_CONCURRENT_REQUESTS` or retry |

## License

This project is licensed under the MIT License.
