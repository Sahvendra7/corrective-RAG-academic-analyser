# Plan-then-act research agent: design (second take)

Status: draft for comparison with `2026-12-06-research-agent-design.md` (the "first take").
Written from a blank page; the owner asked for an independent design and handed the choices to Claude,
so every choice below is Claude's call unless marked otherwise.

## 1. Why

The owner is preparing for AI agent engineer roles (example: Lexsi Labs / AryaXAI, AI Agent Engineer Intern)
after an interview where they could not explain:

- precision and recall in a RAG system;
- how an LLM with hundreds of tools avoids a bloated context;
- how an agent is evaluated.

Today's project is a fixed LangGraph flowchart (retrieve → grade → rewrite or web search → generate → verify).
The LLM never decides what to do next, so it is not an agent. The project needs a real agent whose every
claim in an interview is backed by a number the owner measured.

**What success looks like:** in an interview the owner can

1. run one question live and show the plan the agent wrote, each tool it ran and why, and a cited answer;
2. show one table that answers "500 tools?" with measured tool recall, tokens and speed at 10, 100 and 500 tools;
3. say "I measure precision and recall at three layers: passages, tools and claims" and point at the numbers.

## 2. Goals, non-goals, anti-goals

Goals
- An agent that answers questions needing **more than one lookup**, mainly comparisons across papers,
  which the fixed CRAG pipeline cannot do well (it retrieves once for one query).
- A visible, explainable trace: the plan, a one-line reason per step, every tool result id, every citation.
  (Explainability is Lexsi Labs' main topic.)
- A tool catalogue of 10 / 100 / 500 tools and two ways of keeping it out of the prompt, measured.
- A deterministic evaluation (no LLM judge) with precision and recall at three layers, pass^k and failure labels.

Non-goals (v1)
- A web UI. The demo is a CLI and the API's JSON; the existing UI can show the trace later.
- Tools with side effects, and so no human-approval step (all tools only read the index). The interview guide
  covers approval patterns in words.
- Several cooperating agents.
- Web search inside the agent: it makes runs non-repeatable and needs keys. `ask_crag` keeps web search off.

Anti-goals (would be a failure even if it runs)
- An agent that calls tools for a question one CRAG call answers ("over-agenting"). Measured: steps on
  single-paper tasks.
- Numbers that depend on an LLM judge the owner cannot explain.
- A demo that takes more than about 2 minutes per question on the local model.

## 3. Constraints (measured in this project)

- Local model `qwen3.5:9b` through Ollama: about 12 tokens/s, `num_ctx` 8192. One LLM call takes 20–30 s.
- Index: 480 papers, 26,747 chunks, bge-small embeddings + TF-IDF hybrid search (`FAISSStore.search`).
  Chunks carry `title`, `authors`, `published`, `section`.
- Eval questions: `data/processed/eval_dataset.json`, 51 questions over 26 papers, each with `arxiv_id` and the
  gold `context`; `src/evaluation/golden.jsonl` has 6 unanswerable questions.
- LangGraph 0.2.76 and langchain-ollama 0.3.10 are installed; no new dependencies.
- Laptop memory is tight (earlier runs swapped at 10 GB): one model loaded at a time, runs resumable.

## 4. Approaches considered

| | How it works | LLM calls per question | Trade-off |
|---|---|---|---|
| **A. Plan then act (chosen)** | One call writes a short plan (up to 4 tool steps, each with a reason). Code runs the steps with no LLM in between. One call writes the answer; the existing verifier checks it. At most one replan if steps come back empty. | 3 (+1 on replan) | Fast and bounded on a slow model; the plan is a readable artefact. Less adaptive: it cannot change course after every result, only once. |
| B. Step-by-step loop (ReAct) | The LLM picks one tool, sees the result, picks the next, until it answers. The first take uses this. | 1 per step, usually 4–7 | Adapts after each result. On this model about 2–3.5 min per question, harder to bound, and every step re-sends the growing history. |
| C. Several agents (planner, researcher, critic) | Separate prompts and roles talking to each other. | 6+ | All agents share one slow local model, so it is slower with no gain; hard to justify when asked "why multi-agent?" |

**Why A:** the deciding constraint is the 20–30 s per LLM call. A plan-then-act agent does the same
multi-paper work in about 3 calls instead of 5–7, its plan is the explainable trace for free, and it gives the
owner a strong interview answer to "ReAct or plan-and-execute, and why?" grounded in measured latency.
B is the better choice with a fast hosted model; that comparison is an optional experiment (§9).

## 5. Design

### 5.1 Graph

```
planner ──► executor ──► (replan? at most once) ──► synthesizer ──► verifier ──► END
                └──────────────── planner ◄─────────────┘
```

New package `src/agent/`, separate from `src/pipeline/` (the CRAG graph stays unchanged and becomes a tool).

- **planner** (LLM, structured output): input = question, the shortlisted tool schemas, and on replan the
  previous plan plus one line per step result. Output:
  ```
  Plan: steps: list[Step] (0–4)
  Step: tool: str, args: dict, why: str (≤ 15 words)
  ```
  Zero steps means "cannot be answered from these tools" → abstain.
  (`why` comes after `tool`: this project measured that reasoning-first structured output cost more time and
  was less accurate for the grader.)
- **executor** (no LLM): validates each step against the tool's Pydantic args model, runs it, stores the result.
  Invalid args, unknown tool or a synthetic (fake) tool → the step is recorded as failed with a label, not raised.
  Results are truncated to 1,500 characters per step and keep chunk ids.
- **replan rule:** replan once if every step failed or returned nothing; otherwise go on.
- **synthesizer** (LLM): reuses the generator's prompt rules (cite chunk ids, use the source's own verbs) and
  the exact abstain sentence "The indexed papers do not contain the answer."
- **pass-through:** if the plan was exactly one `ask_crag` step and it succeeded, its answer, citations and
  verifier result are returned as they are (CRAG already generated and verified it). This keeps single-paper
  questions near CRAG's own latency (p50 83 s) plus one planner call.
- **verifier:** the existing hallucination checker, run once on the final answer, no regeneration (keeps the
  budget at 3–4 calls). Flags are reported, not hidden.

Limits: 4 steps, 1 replan, the existing per-call deadline (`DeadlineTransport`), and `request_timeout_s` for
the whole agent run; past it the agent synthesizes from what it has, or abstains with label `timeout`.
Synthesizer evidence = all step results (at most 4 × 1,500 characters, about 1,500 tokens).

### 5.2 Real tools (wrap existing code)

| Tool | Args | Wraps | Returns |
|---|---|---|---|
| `find_papers` | `query: str, k: int = 5` | `FAISSStore.search(top_k=50)` grouped by `arxiv_id` | ids, titles, years |
| `search_passages` | `query: str, paper_ids: list[str] \| None, k: int = 5` | `FAISSStore.search` | chunk ids, paper id, section, text |
| `ask_crag` | `question: str, paper_ids: list[str] \| None` | `run_query(..., allow_web_search=False)` | answer + citations |

`paper_ids` are checked against the index; unknown ids are a failed step. The planner is told `ask_crag` is
the right single step for a question about one paper, and `search_passages` per paper for comparisons
(`ask_crag` costs 3–4 LLM calls inside).

### 5.3 Tool catalogue and the 500-tool problem

`src/agent/catalog.py` builds a seeded, deterministic catalogue of size N ∈ {10, 100, 500}:

- the 3 real tools;
- **lookalikes** (about 10% of N): research-sounding tools the project cannot serve, for example
  `search_patents`, `get_citation_count`, `search_github_code`, `summarise_pdf_url`. They test whether
  selection is precise, not just broad;
- **fillers**: tools from about 25 everyday domains (calendar, weather, invoices, HR, maps…) generated from
  templates, each with a name, a one-sentence description and 1–3 typed args (about 60–100 tokens per schema).

Synthetic tools never run; calling one is a `wrong_tool` failure.

Three ways to give the planner its tools (`CRAG_AGENT_TOOL_MODE`):

- `all`: every schema in the prompt. At 500 tools that is about 40k tokens and does not fit 8,192; the run
  records "does not fit" — that row is itself the answer to the interview question.
- `retrieve` (default): rank tools by the existing hybrid search over `name: description` (the same
  `LexicalIndex` + embedder used for passages) and give the planner the top `CRAG_AGENT_TOOL_K` = 5. The query is the user's question.
  This is RAG applied to tools.
- `two_stage`: first pick 1–2 domains from a list of domain names (one short LLM call), then retrieve tools
  inside them. The hierarchy answer, measured against `retrieve`. Costs one extra LLM call.

Whether a mode fits is measured, not assumed: any planner prompt over `num_ctx` is recorded as
`does_not_fit` without calling the model. At about 80 tokens per schema, `all` probably stops fitting
already at 100 tools.

### 5.4 Interfaces

- CLI: `python -m src.agent "Compare how 2404.16891 and 2504.16021 evaluate their methods"` prints the plan,
  each step (tool, why, result ids, seconds), the answer, the citations and the verifier flags.
- API: `POST /agent {question, paper_ids?}` returns the same as JSON (`plan`, `steps`, `answer`, `citations`,
  `flags`, `llm_calls`, `seconds`).

## 6. Evaluation

### 6.1 Task set: `src/evaluation/agent_tasks.jsonl` (20 tasks, built by a script from existing data)

| Type | Count | Source | Expected |
|---|---|---|---|
| single-paper | 6 | `eval_dataset.json` | 1 step; gold paper cited |
| cross-paper | 8 | two `eval_dataset.json` items from different papers joined by a template ("Two questions about different papers: (1) … (2) …"); wording may be hand-edited, gold stays | both gold papers cited; ≥ 2 retrieval steps |
| find-then-answer | 2 | question names a topic, not a paper | `find_papers` then a retrieval step; gold paper cited |
| unanswerable | 4 | `golden.jsonl` | the abstain sentence; no citations |

Each row: `id, type, question, gold_papers, gold_contexts, expected_tools, answerable`.

### 6.2 Precision and recall at three layers (the interview table)

| Layer | Precision | Recall |
|---|---|---|
| Passages | share of retrieved chunks from a gold paper | share of gold contexts found (existing `evidence_recall` ≥ 0.5) |
| Tools | real, valid, non-wrong calls ÷ all calls | expected tools called ÷ expected tools; plus tool-shortlist recall@5 |
| Claims / citations | cited papers that are gold ÷ cited papers | gold papers cited ÷ gold papers |

Also: success (answerable: every gold paper cited and no wrong-paper citation; unanswerable: abstained),
steps, LLM calls, prompt tokens, seconds, verifier flags, and a failure label per failed task:
`wrong_tool`, `invalid_args`, `missed_paper`, `over_agenting` (> 1 step on single-paper), `false_abstain`,
`answered_unanswerable`, `timeout`, `does_not_fit`.

### 6.3 Runs (sized for the slow model)

1. **Tool retrieval, no LLM** (seconds): shortlist recall@5 for all 20 tasks × 3 sizes × `retrieve`.
2. **Planner only** (one LLM call per task, about 30 s): plan tool precision/recall for 3 sizes × 3 modes,
   minus configs that do not fit ≈ at most 8 configs × 20 tasks ≈ 80 min. This is the 500-tools table.
3. **Full agent** on the default (`retrieve`, 500 tools): 20 tasks × about 1.5 min ≈ 30 min; with
   `--repeats 3` for pass^3 ≈ 1.5 h (overnight-friendly, resumable JSONL like `e2e_eval.py`).
4. **Baseline:** the same 20 questions through plain `run_query` (from the existing e2e harness), so the
   report says what the agent adds over CRAG, especially on comparisons.

Report: `reports/agent_eval.md` with the three tables (layers, tool scaling, agent vs CRAG) and failure counts.

## 7. Testing (hermetic, no Ollama)

`FakeLLM` (already in `tests/conftest.py`) returns scripted `Plan` objects. Tests cover: a valid plan runs in
order; invalid args, unknown tool and synthetic tool become labelled failures; replan happens once and only
when all steps fail; zero steps → abstain without a synthesis call; the catalogue is identical across runs with
the same seed and always contains the 3 real tools; `retrieve` puts `search_passages` in the top 5 for a
passage question; metrics on hand-made rows (including the 0.40 / 0.67 example from the interview guide).

## 8. How this differs from the first take

| | First take | This take |
|---|---|---|
| Control loop | ReAct, LLM decides every step | Plan once, code executes, one replan |
| LLM calls / question | ~4–7 | 3–4 |
| Fewer tools in the prompt | retrieve top-k; `find_tools` on demand | retrieve top-k; two-stage by domain |
| Synthetic tools | distractors incl. near-duplicates | fillers + lookalikes |
| Human approval | `save_note` with interrupt | none (read-only tools), non-goal |
| Main task | general research questions | multi-paper comparisons + baseline vs plain CRAG |
| Eval cost | full sweep ~3.5 h | planner-only sweep ~80 min + full default run ~30 min (pass^3 ~1.5 h) |
| Interview story | "how a ReAct agent copes with 500 tools" | "why plan-and-execute on a slow model; precision/recall at three layers" |

The two can be combined later: ReAct as a second agent mode on the same tools and task set, compared head to head.

## 9. Open question for the owner

- **Hosted-model comparison (optional).** Running the planner sweep with a hosted model (the `.env` has
  OpenAI and Gemini keys) would show how a small local model and a large one degrade differently as tools
  grow — a strong interview result. It costs API money (estimated under a few dollars for the planner sweep)
  and sends questions and paper snippets to that provider. Default in this design: local only.

## 10. Left to the builder

Prompt wording; exact filler domains and templates; how `two_stage` names domains; JSONL resume details
(follow `e2e_eval.py`); report formatting.
