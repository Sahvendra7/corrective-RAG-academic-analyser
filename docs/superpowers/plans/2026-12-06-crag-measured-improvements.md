# CRAG Measured Improvements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every pipeline change measurable end to end, then use those measurements to add the two corrective steps the architecture still lacks (output-side correction and precision before grading) without making a 16 GB Mac slower than it is worth.

**Architecture:** First add a deterministic end-to-end harness over a small golden set (answerable and unanswerable questions), so model and pipeline changes are judged by numbers instead of anecdotes. Then close the generator's overclaim problem in two layers: a precise attribution rule in the prompt, and a bounded "regenerate with verifier feedback" edge in the LangGraph (the original audit's target graph). Then add hybrid retrieval (dense + TF-IDF fused by RRF) and a better small embedder, both measured on the retrieval benchmark and the harness. Last, make the grader reason before it grades and write less.

**Tech Stack:** Python 3.12, LangGraph 0.2, Ollama `qwen3.5:9b` (thinking off), FAISS + sentence-transformers 3 + scikit-learn TF-IDF, pytest.

**Spec:** The "Spec: measured problems" section below. It was written from runs on 2026-12-06 and from `docs/AUDIT.md` §1.6 and §5.

## Status (2026-12-06): done

| Task | Outcome |
|---|---|
| 1. Golden set and harness | Done; baseline in `reports/e2e_qwen3-5-9b_baseline.md` |
| 2. Attribution rule | Adopted; flags 5/12 → 4/12 |
| 3. Regenerate once | Adopted (`max_regenerations=1`); flags 4/12 → 2/12, p50 unchanged |
| 4. Hybrid retrieval, then bge-small | Both adopted; citation precision 0.73 → 0.96, gold paper cited 0.75 → 1.00 |
| 5. Grader reason-first | Rejected by the grader benchmark (slower, less precise). The benchmark showed abstention leaked through ambiguous-only evidence instead; fixed by abstaining without an LLM call (declined 3/6 → 6/6) |

Final numbers are in `CHANGELOG.md` and the README's Evaluation section.

## Spec: measured problems

1. **End-to-end quality is unmeasured.** AUDIT §1.6 lists this as High. Only retrieval has a benchmark (`reports/retrieval_benchmark.md`). Model choices were made from 3 hand-read questions.
2. **The generator overclaims.** It presents what a paper's abstract says it *explores* as what the paper *uses* (verifier flagged 4/5 runs of the "human-like LLM" question). In another run it called HallE-Switch "grounding in external information", which the source does not say. The verifier catches these, but the user is still served the flawed answer.
3. **The grader dominates latency.** On an M4 (16 GB) with `qwen3.5:9b`, per question: retrieval 0.4 s, grader 20–38 s, generator 12–31 s, verifier 16–25 s. Generation runs at about 12 tok/s, so grader time scales with the passage text it must read (5 passages × up to 1,500 chars).
4. **Dense-only retrieval:** paper hit@1 is 0.745 and evidence recall@5 is 0.504. Adding TF-IDF by RRF reaches 0.824 / 0.592, and bge-small + TF-IDF reaches 0.843 / 0.651 (Task 4 table).

## Global Constraints

- Python `>=3.10,<3.13`; `numpy>=1.26.0,<2.0.0`; `pyarrow>=21.0.0,<26.0.0`. Add no new dependencies.
- `pytest` (no markers) stays hermetic: no network, no real LLM, no model downloads. Real-model checks use `-m llm` / `-m network`.
- The default LLM is `qwen3.5:9b` with `CRAG_LLM_THINK=false`, `CRAG_LLM_TIMEOUT_S=120`, and `request_timeout_s=180` in the API.
- Every new setting lives in `src/config.py` `Settings` as `CRAG_<NAME>` and gets a row in the README configuration table.
- **Do not touch** the legacy evaluation scripts (`evaluation.py`, `run_eval.py`, `ragas_only_evaluation.py`, `generate_eval_dataset.py`, `graph_naive.py`). The owner has uncommitted replacements on their local `main` (`ragas_eval.py`, `deepeval_eval.py`, `naive_rag_eval.py`, `prepare_qasper.py`). New evaluation code goes in new files only.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **A full harness run is interrupted** (18 questions × ~90 s ≈ 27 min). The finished rows must survive, and a re-run must skip them. *(Task 1: `test_main_resumes_from_existing_rows`)*
2. **An "unanswerable" golden question is answerable from the corpus**, which would make abstention accuracy wrong. Each one is checked against its top-5 passages before it is committed. *(Task 1, Step 6)*
3. **Regeneration pushes a slow question past the 180 s API deadline.** On the rewrite path plus a regeneration, the user would get a 504 instead of a flagged answer. Regeneration must be skipped when half the request budget is already spent. *(Task 3: `test_no_regeneration_when_time_budget_spent`)*
4. **The regenerated answer drops all citations.** It must still be verified and carry the no-citations warning, not be served as clean. *(Task 3: `test_regenerated_answer_without_citations_is_warned`)*
5. **A filtered search with hybrid on leaks other papers or a chunk the caller excluded.** Lexical ranking must use the same allowed rows and the same exclusions as dense search. *(Task 4: `test_hybrid_respects_paper_filter_and_excludes`)*

---

## File structure

| File | Responsibility |
|---|---|
| `src/evaluation/golden.jsonl` (create) | 18 golden questions: 12 answerable sampled from `eval_dataset.json`, 6 unanswerable written by hand |
| `src/evaluation/e2e_eval.py` (create) | Run golden questions through `run_query`, score each deterministically, summarise, write reports |
| `tests/test_e2e_eval.py` (create) | Scoring math, resume behaviour, one fake-LLM run |
| `reports/e2e_<model-slug>.md` / `.jsonl` (created by runs) | Baseline and after-change numbers |
| `src/pipeline/nodes/generator.py` (modify) | Attribution rule; feedback-aware `generate_answer`; regeneration bookkeeping |
| `src/pipeline/graph.py` (modify) | `route_after_verifier` edge; recursion limit includes regenerations |
| `src/pipeline/state.py` (modify) | `regen_count` field, initialised to 0 |
| `src/vectorstore/lexical.py` (create) | `LexicalIndex` (TF-IDF) and `rrf` fusion |
| `src/vectorstore/faiss_store.py`, `embeddings.py` (modify) | Hybrid search at query time; query prefix for bge |
| `src/evaluation/retrieval_benchmark.py` (modify) | `v02_pdf_hybrid` configuration |
| `src/config.py`, `README.md`, `docs/AUDIT.md` (modify) | New settings, documented results, audit status |
| `tests/conftest.py` (modify) | `FakeLLM` records prompts and can vary verifier answers per call |

---

### Task 1: Golden set and end-to-end harness

**Files:**
- Create: `src/evaluation/golden.jsonl`, `src/evaluation/e2e_eval.py`, `tests/test_e2e_eval.py`
- Modify: `README.md` (Evaluation section: how to run it and what each metric means)

**Interfaces:**
- Consumes: `run_query(query, allow_web_search=False) -> CRAGState` (`src/pipeline/graph.py`); `config.PROCESSED_DIR`; the slug rule from `config.results_csv_path` (`:`, `.`, `/` → `-`).
- Produces:
  - `GOLDEN: Path`, the path to `src/evaluation/golden.jsonl`. Each line is `{"id": str, "question": str, "answerable": bool, "gold_papers": list[str]}`.
  - `load_golden(path: Path = GOLDEN) -> list[dict]`
  - `score_run(item: dict, state: dict, seconds: float) -> dict` returns keys `id, answerable, answered, abstain_correct, citation_precision, paper_hit, flagged, unverified, llm_calls, seconds, node_s`
  - `summarise(rows: list[dict]) -> dict` returns keys `n, answer_rate, abstain_accuracy, citation_precision, paper_hit_rate, flag_rate, unverified_rate, p50_s, p95_s, mean_llm_calls`
  - `run_golden(items: list[dict], out_jsonl: Path, run=run_query) -> list[dict]`, which appends one JSON row per question as it finishes and skips ids already in `out_jsonl`
  - CLI: `python -m src.evaluation.e2e_eval [--limit N] [--model NAME]`, which writes `reports/e2e_<slug>.jsonl` and `reports/e2e_<slug>.md`

Definitions (put them in the module docstring, then the README):
- `answered` = `bool(state.get("evidence")) and not state.get("error")`. The abstain path leaves `evidence` empty; `answer_text` is non-empty even when abstaining, so don't use it.
- `abstain_correct` = `not answered` for unanswerable items, `None` for answerable items.
- `citation_precision` = the share of paper citations whose `arxiv_id` is in `gold_papers`. It is `None` when there are no citations or the item is unanswerable.
- `paper_hit` = any citation's `arxiv_id` is in `gold_papers`. It is `None` for unanswerable items.
- `flagged` = `state["hallucination"]`.
- `unverified` = `state["grounding"].get("verifier_failed", False)`.
- `node_s` = trace milliseconds summed per node, in seconds.
- In `summarise`, rates average only over the rows where the metric is not `None`. `answer_rate` uses answerable rows only.

- [ ] **Step 1: Write the failing tests** in `tests/test_e2e_eval.py`

```python
def test_score_answered_with_partial_citation_precision():
    item = {"id": "a1", "question": "q", "answerable": True, "gold_papers": ["2501.05032"]}
    state = {"evidence": [{}], "citations": [{"arxiv_id": "2501.05032"}, {"arxiv_id": "9999.00001"}],
             "hallucination": False, "grounding": {}, "llm_calls": 3,
             "trace": [{"node": "grader", "ms": 2000.0}, {"node": "grader", "ms": 1000.0}]}
    row = score_run(item, state, seconds=12.5)
    assert row["answered"] is True and row["citation_precision"] == 0.5 and row["paper_hit"] is True
    assert row["abstain_correct"] is None and row["node_s"] == {"grader": 3.0}

def test_score_unanswerable_abstention():
    item = {"id": "u1", "question": "q", "answerable": False, "gold_papers": []}
    row = score_run(item, {"evidence": [], "citations": [], "grounding": {}, "trace": []}, seconds=80.0)
    assert row["answered"] is False and row["abstain_correct"] is True and row["citation_precision"] is None

ANS = {"answerable": True, "gold_papers": ["2401.00001"]}
UNANS = {"answerable": False, "gold_papers": []}
DONE = {"evidence": [{}], "citations": [{"arxiv_id": "2401.00001"}], "grounding": {}, "trace": [], "llm_calls": 3}
ABSTAINED = {"evidence": [], "citations": [], "grounding": {}, "trace": [], "llm_calls": 1}

def test_summarise_ignores_none_and_splits_answerable():
    rows = [score_run({"id": "a1", "question": "q", **ANS}, DONE, 10.0),
            score_run({"id": "a2", "question": "q", **ANS}, ABSTAINED, 30.0),
            score_run({"id": "u1", "question": "q", **UNANS}, ABSTAINED, 50.0)]
    s = summarise(rows)
    assert s["n"] == 3 and s["answer_rate"] == 0.5 and s["abstain_accuracy"] == 1.0
    assert s["citation_precision"] == 1.0 and s["p50_s"] == 30.0

def test_main_resumes_from_existing_rows(tmp_path):
    out = tmp_path / "e2e.jsonl"
    out.write_text(json.dumps(score_run({"id": "a1", "question": "first", **ANS}, DONE, 1.0)) + "\n")
    items = [{"id": "a1", "question": "first", **ANS}, {"id": "a2", "question": "second", **ANS}]
    asked = []
    run_golden(items, out, run=lambda q, **kw: asked.append(q) or DONE)
    assert asked == ["second"] and len(out.read_text().splitlines()) == 2

def test_run_golden_with_fake_llm(tiny_store, fake_llm, tmp_path):
    rows = run_golden([{"id": "t", "question": "What does the retrieval evaluator do?", **ANS}], tmp_path / "o.jsonl")
    assert rows[0]["answered"] is True and rows[0]["paper_hit"] is True and rows[0]["llm_calls"] == 3
```

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_e2e_eval.py -v`. Expected: FAIL, `ModuleNotFoundError: src.evaluation.e2e_eval`.
- [ ] **Step 3: Implement** `e2e_eval.py` with the interfaces above. `run_golden` opens `out_jsonl` in append mode and flushes after each row; it times each `run_query` call with `time.perf_counter()`. `main()` writes the Markdown report: a summary table, then a per-question table (id, answered, citation precision, flagged, seconds), then the model name, settings (`top_k`, `max_rewrites`, `max_regenerations` if present) and the date.
- [ ] **Step 4: Run** `.venv/bin/pytest -q`. Expected: all pass (126 + 5 new).
- [ ] **Step 5: Create `golden.jsonl`.**
  - 12 answerable items: `eval_dataset.json` items at indices 0, 4, 8 … 44. Use `gold_papers = [item["arxiv_id"]]`.
  - 6 unanswerable items, written by hand:
    - "What is the boiling point of tungsten?"
    - "Who won the 2022 FIFA World Cup?"
    - "What retrieval evaluator does the Corrective Retrieval Augmented Generation paper by Yan et al. (arXiv 2401.15884) fine-tune?" This paper is confirmed absent from `metadata.json`.
    - "How many parameters does GPT-7 have?"
    - "What is the capital of Australia?"
    - "What dataset does the paper 'Quantum Kangaroo Transformers' introduce?"
- [ ] **Step 6: Check the unanswerable items.** For each one, print the top 5 `FAISSStore.search` passages and read them. Drop any question the corpus actually answers, and replace it with another out-of-domain fact question.
- [ ] **Step 7: Record the baseline** on the M4 with the API stopped: `.venv/bin/python -m src.evaluation.e2e_eval`. Expected: about 25–35 min, and `reports/e2e_qwen3-5-9b.{jsonl,md}` written. Copy the summary numbers into the README Evaluation section under the heading "End-to-end baseline (qwen3.5:9b, M4 16 GB)".
- [ ] **Step 8: Commit**

```bash
git add src/evaluation/golden.jsonl src/evaluation/e2e_eval.py tests/test_e2e_eval.py reports/e2e_qwen3-5-9b.* README.md
git commit -m "Add deterministic end-to-end harness and golden set; record qwen3.5:9b baseline"
```

---

### Task 2: Attribution rule in the generator prompt

**Files:**
- Modify: `src/pipeline/nodes/generator.py` (`GENERATOR_SYSTEM_PROMPT`, rules list)
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: the Task 1 CLI.
- Produces: no interface change.

- [ ] **Step 1: Write the failing test** `test_generator_prompt_requires_faithful_attribution`. It asserts that `GENERATOR_SYSTEM_PROMPT` contains `"explores"` and `"uses"` within one rule. This is a guard against the rule being edited away; behaviour is measured in Step 4.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_graph.py -k attribution -v`. Expected: FAIL.
- [ ] **Step 3: Add rule 4** and renumber the rules after it. Exact copy:
  `4. Report what a paper did with the source's own verb: if a source says a paper explores, surveys, proposes or evaluates something, say exactly that; never upgrade it to "uses", "shows" or "proves". Do not attribute a mechanism to a method unless the source describes that mechanism.`
- [ ] **Step 4: Measure.** Run `.venv/bin/pytest -q`, then `python -m src.evaluation.e2e_eval`. Expected: tests pass. Accept the rule if `flag_rate` on answerable items is ≤ baseline and `answer_rate` and `citation_precision` stay within 0.05 of baseline. Otherwise revert and note the numbers in `docs/AUDIT.md` §1.6.
- [ ] **Step 5: Commit** `src/pipeline/nodes/generator.py`, `tests/test_graph.py` and the updated `reports/e2e_qwen3-5-9b.*`, with the message `Generator: attribute with the source's own verb (flag rate X→Y)`.

---

### Task 3: Regenerate once with verifier feedback

**Files:**
- Modify: `src/config.py`, `src/pipeline/state.py`, `src/pipeline/nodes/generator.py`, `src/pipeline/graph.py`, `tests/conftest.py`, `README.md` (config table, the "How it works" graph)
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: `grounding["unsupported_claims"]` and `grounding["checked"]` from `hallucination_node` (unchanged).
- Produces:
  - `Settings.max_regenerations: int = Field(1, ge=0, le=2)`, read as `CRAG_MAX_REGENERATIONS`
  - `CRAGState.regen_count: int`, set to 0 in `create_initial_state`
  - `generate_answer(query: str, evidence: list[Document], llm, feedback: list[str] | None = None) -> str`. With `feedback`, the human prompt ends with:
    `A reviewer found these statements unsupported by the sources. Rewrite the answer without them, keeping only what the sources state:\n- <claim>` (one line per claim).
  - `route_after_verifier(state: CRAGState) -> str` in `graph.py` returns `NODE_GENERATOR` when all four hold, else `END`:
    1. `grounding.get("checked")` is true
    2. `grounding.get("unsupported_claims")` is non-empty
    3. `regen_count < max_regenerations`
    4. `elapsed_ms(state) < request_timeout_s * 500`
  - `elapsed_ms(state: CRAGState) -> float`, the sum of `trace[*]["ms"]`, in `state.py`
  - `recursion_limit()` becomes `3 * (max_rewrites + 1) + 6 + 2 * max_regenerations`
  - `generator_node`: when `state["answer_text"]` is non-empty and `grounding["unsupported_claims"]` is non-empty, this is a regeneration. It passes `feedback=claims`, returns `regen_count + 1`, and its trace detail starts with `"regenerated: "`.
  - `FakeLLM` gets `prompts: list[str]`, where `invoke` appends the last message's content, and `unsupported_seq: list[list[str]] | None`. When `unsupported_seq` is set, each verify call pops the first element instead of using `unsupported`.

- [ ] **Step 1: Write the failing tests** in `tests/test_graph.py`

```python
def test_unsupported_claims_trigger_one_regeneration(tiny_store, fake_llm):
    fake_llm.unsupported_seq = [["claim A"], []]
    state = run_query("What does the retrieval evaluator do?")
    assert fake_llm.calls == ["grade", "generate", "verify", "generate", "verify"]
    assert state["regen_count"] == 1 and state["hallucination"] is False
    assert "claim A" in fake_llm.prompts[-2]  # the second generation prompt carries the feedback

def test_regeneration_is_bounded(tiny_store, fake_llm):
    fake_llm.unsupported = ["claim A"]          # verifier never satisfied
    state = run_query("What does the retrieval evaluator do?")
    assert fake_llm.calls.count("generate") == 2 and state["hallucination"] is True

def test_no_regeneration_when_verifier_failed(tiny_store, fake_llm):
    fake_llm.fail = {"verify"}
    assert run_query("What does the retrieval evaluator do?")["regen_count"] == 0

def test_no_regeneration_when_disabled(tiny_store, fake_llm, settings_env):
    settings_env.setenv("CRAG_MAX_REGENERATIONS", "0")
    get_settings.cache_clear()
    fake_llm.unsupported = ["claim A"]
    run_query("What does the retrieval evaluator do?")
    assert fake_llm.calls.count("generate") == 1

def test_no_regeneration_when_time_budget_spent():
    state = {"grounding": {"checked": True, "unsupported_claims": ["x"]}, "regen_count": 0,
             "trace": [{"node": "grader", "ms": 95_000.0}]}
    assert route_after_verifier(state) == END   # 95 s > 180 s / 2

def test_regenerated_answer_without_citations_is_warned(tiny_store, fake_llm):
    answers = iter(["The evaluator scores passages [1].", "The evaluator scores passages."])
    fake_llm.answer_fn = lambda q, s: next(answers)
    fake_llm.unsupported_seq = [["claim A"], []]
    state = run_query("What does the retrieval evaluator do?")
    assert NO_CITATIONS in state["warnings"] and "hallucination_checker" == state["trace"][-1]["node"]
```

Also update `test_termination_within_recursion_limit` so it covers `max_regenerations=2`.

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_graph.py -v`. Expected: the new tests FAIL (`route_after_verifier` is undefined, or the `regen_count` key is missing).
- [ ] **Step 3: Implement** the interfaces above. In `build_graph`, replace `graph.add_edge(NODE_HALLUCINATION, END)` with a conditional edge on `route_after_verifier` mapping to `{NODE_GENERATOR, END}`. The UI and API need no change: the trace already lists every node execution in order.
- [ ] **Step 4: Run** `.venv/bin/pytest -q`. Expected: all pass.
- [ ] **Step 5: Measure** with `python -m src.evaluation.e2e_eval`, and decide the default from the numbers. Keep `max_regenerations=1` if answerable `flag_rate` drops by at least a third relative to the Task 2 result and `p50_s` rises by no more than 30%. Otherwise set the default to 0 and leave it opt-in. Record the numbers and the decision in the README config row.
- [ ] **Step 6: Commit** `Graph: regenerate once from verifier feedback (flag rate X→Y, p50 A→B s)`.

---

### Task 4: Hybrid retrieval (dense + TF-IDF, fused by RRF), then the embedder

Measured 2026-12-06 on the 51-question retrieval set (`scratchpad/retrieval_exp.py`, full 26,747-chunk index; paper hit@1 / hit@5 / evidence recall@5):

| Setup | hit@1 | hit@5 | recall@5 |
|---|---|---|---|
| MiniLM (current) | 0.745 | 0.824 | 0.504 |
| MiniLM + TF-IDF | 0.824 | 0.941 | 0.592 |
| bge-small | 0.784 | 0.863 | 0.610 |
| bge-small + TF-IDF | 0.843 | 0.961 | 0.651 |

On an 86-paper subset, EmbeddingGemma 2 + TF-IDF scored best (recall@5 0.761 vs 0.694 for bge-small + TF-IDF). It was rejected because it needs transformers 5 and sentence-transformers 6 (the project pins sentence-transformers <4) and about 40 min per index build. The questions were LLM-generated from the chunks, which favours keyword search, so Task 1's harness is the final judge. Hybrid search replaces the reranker: it is cheaper (TF-IDF fit 2.1 s at load, no extra model) and needs no download. `scikit-learn` is already installed as a sentence-transformers dependency; declare it explicitly, so this adds no new package.

**Files:**
- Create: `src/vectorstore/lexical.py`, `tests/test_hybrid.py`
- Modify: `src/vectorstore/faiss_store.py` (`load`, `search`), `src/vectorstore/embeddings.py` (query prefix), `src/config.py`, `pyproject.toml`, `requirements.txt`, `src/evaluation/retrieval_benchmark.py`, `reports/retrieval_benchmark.{md,json}`, `README.md`, `docs/AUDIT.md` §1.6

**Interfaces:**
- Produces:
  - `Settings.hybrid_search: bool = True` (`CRAG_HYBRID_SEARCH`) and `Settings.hybrid_candidates: int = Field(50, ge=1, le=500)`
  - `class LexicalIndex: __init__(self, texts: list[str])` fits `TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english")` (`min_df=1` when there are fewer than 50 texts, so the test store works), and `rank(self, query: str, n: int, allowed: list[int] | None = None) -> list[int]` returns up to `n` row ids with score > 0, best first, restricted to `allowed`.
  - `rrf(*ranked: list[int], k: int = 60) -> list[int]`: rows sorted by the sum of `1 / (k + rank + 1)`.
  - `FAISSStore.load` builds a `LexicalIndex` over `chunks` when `hybrid_search` is on. `FAISSStore.search` then fuses dense top `hybrid_candidates` with lexical top `hybrid_candidates` (both under the same `allowed` rows), and applies the existing `exclude_ids` and content-hash dedupe to the fused order. Each result keeps `score` = dense cosine (or `None` when only the lexical list found it) and gains `rrf_score`. The evidence and API layers already read `score` with `.get`.
  - `SentenceTransformerEmbedder.encode_query(texts) -> np.ndarray` adds `Settings.embedding_query_prefix: str = ""` (`CRAG_EMBEDDING_QUERY_PREFIX`) before encoding. `FAISSStore.search` calls it. Documents never get the prefix.

- [ ] **Step 1: Write the failing tests** in `tests/test_hybrid.py`:
  - `test_rrf_merges_and_orders`: `rrf([1, 2, 3], [3, 1]) [:2] == [1, 3]`
  - `test_lexical_rank_respects_allowed`: `LexicalIndex(["alpha beta", "gamma", "alpha"]).rank("alpha", 5, allowed=[2]) == [2]`
  - `test_hybrid_finds_exact_term_dense_misses(tiny_store)`: the tiny store's hashing embedder ranks poorly on a rare exact term (pick a token that occurs in one tiny-store chunk only), but `search(term, top_k=1)` returns that chunk with hybrid on.
  - `test_hybrid_respects_paper_filter_and_excludes(tiny_store)`: with `paper_ids=["2402.00002"]` and one of its chunk ids in `exclude_ids`, every result is from that paper and the excluded id is absent.
  - `test_hybrid_off_is_dense_only(tiny_store, settings_env)`: `CRAG_HYBRID_SEARCH=false` gives the same ids as before this task and no `rrf_score`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_hybrid.py -v`. Expected: FAIL (`src.vectorstore.lexical` is missing).
- [ ] **Step 3: Implement** the interfaces above. Run `.venv/bin/pytest -q`. Expected: all pass.
- [ ] **Step 4: Benchmark** by adding `v02_pdf_hybrid` to `retrieval_benchmark.py` (the same index as `v02_pdf_noheader` with hybrid on). Expected: about 0.82 / 0.59 (hit@1 / recall@5). Record it in `reports/retrieval_benchmark.md`.
- [ ] **Step 5: Commit** `Retrieval: hybrid dense + TF-IDF search fused by RRF (hit@1 0.745→X, recall@5 0.504→Y)`.
- [ ] **Step 6: Switch the embedder to `BAAI/bge-small-en-v1.5`** (384-d, the same dimension; already in the local Hugging Face cache, so no download). Set `embedding_model` and `embedding_query_prefix="Represent this sentence for searching relevant passages: "`, then rebuild the index (`python -m src.vectorstore.build_index`, run in the background; ask the owner first, since it replaces `data/index`). Re-run the retrieval benchmark (expect about 0.84 / 0.65) and the Task 1 harness. Keep it if `paper_hit_rate` and `citation_precision` do not fall; otherwise revert the two settings and rebuild.
- [ ] **Step 7: Commit** `Retrieval: bge-small embedder with query prefix (recall@5 Y→Z)` and update AUDIT §1.6 ("reranking was not evaluated" → hybrid adopted, with numbers).

---

### Task 5: Grader decides after its reason, writes less, and is measured

Measured 2026-12-06 (one real call, 5 passages): 26.7 s cold = 4.7 s model load + 7.6 s reading 1,153 prompt tokens + 14.3 s writing 286 output tokens. The five one-sentence reasons are most of the cost. The schema also asks for `grade` before `reason`, which is the verdict-first flaw fixed in the verifier (commit `c249b2f`).

**Files:**
- Modify: `src/pipeline/nodes/grader.py` (`PassageGrade` field order and descriptions)
- Create: `src/evaluation/grader_benchmark.py`, `reports/grader_benchmark.md`
- Test: `tests/test_graph.py`, `tests/test_grader_benchmark.py`

**Interfaces:**
- Consumes: `evidence_recall(gold: str, passages: list[str]) -> float` from `src/evaluation/retrieval_benchmark.py`; `GRADER_SYSTEM_PROMPT`, `GRADER_HUMAN_PROMPT`, `BatchGrades` from `grader.py`; `FAISSStore.search`.
- Produces:
  - `PassageGrade` fields in order `id`, `reason`, `grade`. `reason` description: `"At most 12 words: why the passage does or does not answer the question"`.
  - `label_passages(item: dict, results: list[dict]) -> list[str]`: for each passage, `"gold"` if `evidence_recall(item["context"], [r["text"]]) >= 0.5`, `"same_paper"` if `r["arxiv_id"] == item["arxiv_id"]`, else `"other_paper"`.
  - `grade_metrics(labels: list[str], grades: list[str]) -> dict` with keys `gold_recall` (share of gold passages graded relevant; None if there are none) and `other_paper_relevant` (share of other-paper passages graded relevant; None if there are none).
  - CLI: `python -m src.evaluation.grader_benchmark [--n 20]` takes the first `n` questions of `eval_dataset.json`, retrieves the top 5 with the configured index, grades them in one call with `include_raw=True`, and writes mean `gold_recall`, `other_paper_relevant`, output tokens and seconds per call to `reports/grader_benchmark.md`.

- [ ] **Step 1: Write the failing tests.** In `tests/test_graph.py`, `test_grader_schema_reasons_before_grading` asserts `list(PassageGrade.model_fields) == ["id", "reason", "grade"]`. In `tests/test_grader_benchmark.py`:

```python
def test_grade_metrics_splits_gold_and_other_papers():
    m = grade_metrics(["gold", "same_paper", "other_paper", "other_paper"], ["relevant", "ambiguous", "relevant", "irrelevant"])
    assert m == {"gold_recall": 1.0, "other_paper_relevant": 0.5}

def test_grade_metrics_without_gold_is_none():
    assert grade_metrics(["other_paper"], ["irrelevant"])["gold_recall"] is None

def test_label_passages():
    item = {"arxiv_id": "p1", "context": "the lightweight retrieval evaluator scores each retrieved document for the query"}
    results = [{"arxiv_id": "p1", "text": "The lightweight retrieval evaluator scores each retrieved document for the query."},
               {"arxiv_id": "p1", "text": "Unrelated method details."}, {"arxiv_id": "p2", "text": "Other paper."}]
    assert label_passages(item, results) == ["gold", "same_paper", "other_paper"]
```

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_grader_benchmark.py tests/test_graph.py -v`. Expected: FAIL (module missing; field order is `id, grade, reason`).
- [ ] **Step 3: Measure the current grader first.** Implement `grader_benchmark.py`, then run it on the unchanged schema (`git stash` the field-order edit if it is already made). This is the baseline row in `reports/grader_benchmark.md`.
- [ ] **Step 4: Reorder the fields** and set the `reason` description, then run `.venv/bin/pytest -q`. Expected: all pass.
- [ ] **Step 5: Re-run the grader benchmark** and add the second row. Keep the change if `gold_recall` falls by no more than 0.05, `other_paper_relevant` rises by no more than 0.05, and mean seconds per call drop. Otherwise revert the field order or the reason length (whichever the numbers blame) and record why.
- [ ] **Step 6: Commit** `Grader: reason before grade, 12-word reasons (gold recall X→Y, Z→W s per call)`.

---

## Out of scope (named, not planned)

- **Cross-encoder reranker:** revisit only if hybrid search leaves evidence recall@5 below 0.6.
- **EmbeddingGemma 2:** best on the subset, but needs a transformers 5 upgrade and about 40 min per index build; revisit when the project moves off sentence-transformers 3.
- **Removing the v0.1 compatibility aliases** (`GEMINI_MODEL`, `get_creative_llm`, `MAX_CONTEXT_DOCS`, legacy `TOP_K` constants): wait until the owner's local evaluation work is merged, since it may import them.
- **Cancelling in-flight LLM calls on client disconnect, and cross-process rate limiting** (AUDIT §1.6, Medium).
- **Streaming partial answers:** `/chat/stream` already streams node progress.
