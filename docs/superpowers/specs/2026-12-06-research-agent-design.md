# Research agent with tool retrieval and trajectory evaluation: design

Status: **draft for the owner's approval** (2026-12-06).

## Intent and why

The owner was rejected after an interview for an AI Agent Engineer Intern role (Lexsi Labs /
AryaXAI). They could not explain two things in depth:

* precision and recall in the context of RAG;
* how an LLM with hundreds of tools avoids a bloated context.

The project today is a strong, measured CRAG **workflow**: the code fixes the steps. It contains
no agent that chooses tools, so the owner has no first-hand experience of tool selection, agent
failure modes or agent evaluation to talk about.

This design adds a research agent over the same 480-paper corpus, built so that every decision
becomes something the owner has measured and can explain. The role's posting asks for exactly
these:

* agents that use tools over multi-step workflows;
* evaluation frameworks and harnesses;
* benchmarks of tool use and planning;
* studies of failure modes;
* human-in-the-loop systems;
* transparency and auditability.

Success means the owner can answer, from their own numbers:

* what happened to task success, tool-selection recall and prompt tokens as the tool catalogue
  grew from 10 to 500 tools, with and without tool retrieval;
* how they evaluated the agent's path (the trajectory), not only its final answer;
* which failure modes the agent showed, and how often.

The interview guide (`docs/interview-prep/AGENTIC_AND_EVAL_INTERVIEW_GUIDE.md`) is the companion.
Each phase below ends by filling in its numbers there.

## Goals

1. **A research agent** that answers multi-step questions about the papers by choosing tools:
   * find a paper by title;
   * search passages;
   * read a section;
   * ask the existing CRAG pipeline;
   * save a note (a side effect, used for human approval).
   It cites passages the same way the pipeline does.
2. **Tool retrieval**: a tool registry, searched with the project's own hybrid search, so the
   model sees only a shortlist of tools.
3. **A tool-scaling experiment**: the agent with 10, 100 and 500 tools, under three ways of
   presenting them:
   * all tools in the prompt;
   * a retrieved shortlist;
   * the agent fetching tools itself with `find_tools`.
   It records success, tool-selection recall, prompt tokens and seconds.
4. **A trajectory evaluation harness**:
   * a task set with known requirements;
   * outcome and path metrics;
   * pass^k on a subset;
   * automatic failure labels;
   * a resumable report, like `e2e_eval.py`.
5. **Human-in-the-loop**: the side-effect tool pauses the graph for approval (a LangGraph
   interrupt), and the run resumes or is cancelled.
6. **Auditability**: a full step log per run (tool, arguments, result size, tokens, seconds),
   returned by the API and kept in the reports.

## Non-goals

* A multi-agent system. It would add debugging cost the owner doesn't need to show the concepts.
  Named as a possible follow-up.
* Long-term memory across sessions.
* A UI redesign. The Streamlit app may get an "Agent" tab only if time allows (builder's call,
  last phase).
* Replacing the CRAG pipeline: it stays the default for `/chat` and becomes one of the agent's
  tools.

## Anti-goals (a failure even if it works)

* An agent that is slower **and** no better than the pipeline, presented as an improvement.
  Every claim needs its number, including bad ones.
* Code the owner cannot explain. Prefer the plain LangGraph pattern (agent node ↔ tool node)
  over clever abstractions. Every phase ends with a short "explain it back" section in the guide.
* Numbers from one lucky run. Report spread and pass^k where it matters.
* Hiding the latency cost of a local 9B model.

## Constraints

* **Local model:** `qwen3.5:9b` through Ollama on a 16 GB M4.
  * It writes about 12 tokens per second, so each agent step costs 10–30 s.
  * It supports tool calling (`ollama show`: capabilities include `tools`).
  * The project runs it with `num_ctx=8192` to fit in memory.
* **No new dependencies.** LangGraph 0.2.76 already has `interrupt`, `Command`, `MemorySaver`
  and `ToolNode`; langchain-ollama 0.3.10 has `bind_tools`.
* **Hermetic tests:** `pytest` (no markers) needs no network, model or download. The fake LLM
  learns to emit tool calls.
* **Existing contracts:**
  * `/chat` and `/chat/stream` and the CRAG graph keep their behaviour;
  * new settings live in `Settings` as `CRAG_<NAME>` with a README row;
  * the legacy evaluation scripts stay untouched.
* **Time budget:**
  * a full experiment must run overnight at most;
  * each harness run is resumable.
  * Estimate: 24 tasks × ~4 steps × ~20 s ≈ 30 min per condition. The scaling experiment has
    7 runnable conditions, about 3.5 hours.

## Approaches considered

1. **ReAct tool-calling loop in LangGraph, with the CRAG pipeline as one tool (chosen).**
   * **How it works:** an `agent` node calls the model with the current tool set bound. A
     `tools` node runs the requested calls. The loop ends when the model answers or a limit is
     hit.
   * **For:**
     * it reuses retrieval, grading and citations;
     * it's the pattern interviewers expect;
     * every step is an explicit, loggable decision, which is what trajectory evaluation needs.
   * **Against:** it can wander or loop, so it needs step limits and loop detection, which the
     evaluation then measures.
2. **Plan-and-execute.**
   * **How it works:** a planner writes a step list, an executor runs it, and a re-planner fixes
     failures.
   * **For:** better on long tasks.
   * **Against:**
     * at least 2 extra LLM calls per task, at 10–30 s each locally;
     * the plan becomes a second thing to evaluate.
   * **Verdict:** kept as a measured variant for later; it isn't needed to show the concepts.
3. **Multi-agent supervisor.**
   * **How it works:** a researcher, a reader and a critic, coordinated by a supervisor.
   * **Verdict:** rejected for now. It's the slowest option, failures are hard to attribute,
     and it doesn't help explain tool selection or evaluation.

The owner asked for a plan and handed over the how; approach 1 is the designer's call, and
the owner can override it.

## Design

### Tools (`src/agent/tools.py`)

| Tool | Arguments | Returns | Notes |
|---|---|---|---|
| `find_papers` | `query: str`, `k: int = 5` | arXiv id, title, year for the best matches on title and abstract | New: a small TF-IDF index over `FAISSStore.papers()` metadata, built with `LexicalIndex` |
| `search_passages` | `query: str`, `arxiv_ids: list[str] \| None`, `k: int = 5` | passages with `chunk_id`, paper, section, pages, text (truncated) | Wraps `FAISSStore.search` (hybrid). No grading, so it's cheap |
| `read_section` | `arxiv_id: str`, `section: str` | that section's chunks in order, truncated to a budget | Uses the index's chunk metadata (`section`) |
| `ask_crag` | `question: str`, `arxiv_ids: list[str] \| None` | the pipeline's cited answer and its citations | Wraps `run_query(…, allow_web_search=False)`. Expensive, so its description says so |
| `save_note` | `title: str`, `text: str` | path written under `data/notes/` | **Side effect**: pauses for human approval |

The model gives its final answer as a normal message.

**Citations:** the agent cites `chunk_id`s, which the code renders into a source list, so the
model can never invent a source. This is the same principle as the pipeline.

**Tool outputs:**
* truncated to `agent_observation_chars` (default 2,000);
* every result carries ids, so the agent can fetch more.

### Tool registry and retrieval (`src/agent/registry.py`)

* **`ToolSpec`:**
  * name, description, argument schema;
  * a callable;
  * `side_effect: bool`;
  * `domain: str`.
* **The registry:** the 5 real tools plus **distractors**.
* **Distractors:**
  * **Count:** `CRAG_AGENT_DISTRACTORS`, default 0; used only by the experiment.
  * **Generated deterministically from templates** across domains such as CRM, finance, HR,
    devops, weather, calendar, e-commerce and legal.
  * **Near-duplicates of the real tools** are deliberately included (`search_patents`,
    `search_news_articles`, `read_document_section`, `find_customers`), because similar names
    are what make selection hard in real catalogues.
  * **When called,** they return `"not applicable to this corpus"`. Calling one counts as a
    wrong-tool step.
* **`select_tools(task, k)`:**
  * hybrid search (bge-small embeddings + TF-IDF, RRF) over `name + description`;
  * returns the top `k` (`CRAG_AGENT_TOOL_K`, default 5).
  * Uses the project's existing `get_embedder` and `LexicalIndex`; tool vectors are computed
    once and cached in memory.

### Three tool-presentation strategies (`CRAG_AGENT_TOOL_MODE`)

| Mode | What the model sees | Interview point |
|---|---|---|
| `all` | every registered tool on every step | the baseline that bloats |
| `retrieved` | the top-k tools for the task, chosen once before the first step | tool retrieval = RAG for tools |
| `on_demand` | `find_tools(query)` plus any tools it has loaded so far | dynamic loading, as MCP clients and coding agents do |

### Agent graph (`src/agent/graph.py`)

```text
START → select_tools → agent ⇄ tools → END
                         │        └─ save_note → interrupt (approve / reject) → tools
                         └─ final answer, step limit, deadline or loop detected → END
```

**State:**
* messages;
* bound tool names;
* step count;
* a trace with one entry per model call and per tool call;
* citations;
* a stop reason (`answered`, `step_limit`, `deadline`, `loop`, `rejected`, `error`).

**Limits:**
* `CRAG_AGENT_MAX_STEPS` (default 6);
* a deadline of `request_timeout_s`;
* the same tool called with the same arguments twice in a row ends the run with `loop`.

**Arguments** are validated against the tool's schema before running. A bad call returns an
error message to the model, counts as an invalid call, and costs a step.

**Checkpointing:** a `MemorySaver` keyed by a `thread_id`, so an interrupted run can resume after
approval.

**Prompt:**
* a system prompt with the same untrusted-content notice as the pipeline;
* the rule "cite chunk ids";
* the rule "if the papers don't contain the answer, reply with exactly: `The indexed papers do not
  contain the answer.`", so abstention can be checked by a rule.

### Evaluation harness (`src/evaluation/agent_eval.py`, `agent_tasks.jsonl`)

**About 24 tasks** across six types:
* single fact;
* find-then-read (paper named by title);
* cross-paper comparison;
* section-specific;
* unanswerable;
* save-a-note (approval path; the harness approves automatically and records that it was asked).

Each task lists:
* `required_papers`;
* `required_tools`;
* `should_abstain`;
* `min_steps`.

Tasks are written from the corpus, and each is checked by hand against the index before it's
committed, as was done for the golden set.

**Per run, scored by rules:**

| Metric | Definition |
|---|---|
| `abstained` | the final answer contains the exact sentence the system prompt prescribes, `The indexed papers do not contain the answer.`, and cites nothing |
| `success` | answerable: cites every required paper and did not abstain; unanswerable: abstained |
| `tool_recall` | required tools called ÷ required tools |
| `tool_precision` | calls to real (non-distractor) tools that ran without error ÷ all calls |
| `invalid_calls` | unknown tool names plus schema failures |
| `wrong_tool_calls` | calls to distractors |
| `steps`, `loops` | model calls; repeated identical calls |
| `prompt_tokens`, `seconds` | summed per task, from `usage_metadata` |
| `shortlist_recall` | `retrieved` mode: required tools in the shortlist ÷ required tools |
| `stop_reason`, `failure_label` | the label is automatic: `wrong_tool`, `bad_arguments`, `stopped_early`, `loop_or_step_limit`, `missed_required_paper`, `should_have_abstained`, `answered_unanswerable` |

**pass^k:** with `--repeats 3`, every task runs 3 times. The report gives pass^3 and the spread
of success.

**Results** append to `reports/agent_<mode>_<n>tools.jsonl` and resume like `e2e_eval.py`. A
summary table goes to `reports/agent_eval.md`.

### Scaling experiment (`python -m src.evaluation.agent_eval --sweep`)

Conditions: `all` / `retrieved` / `on_demand` × 10 / 100 / 500 tools.

* **`all` at 500 tools** is expected not to fit the 8,192-token context. The harness measures
  the prompt size, records the condition as "does not fit (N tokens)" and skips it. That is
  itself a result worth reporting.
* **`all` at 100 tools** may also overflow; the same rule applies.

**Outputs:**
* a table and one chart: success and prompt tokens against tool count, one line per mode;
* the chart is a Mermaid `xychart-beta` block inside `reports/agent_eval.md`, which GitHub
  renders, so no plotting dependency is added (matplotlib isn't installed in this venv).

**Baseline row:** the existing CRAG pipeline on the same tasks.
* For single-fact tasks it's the fair comparison.
* For multi-step tasks it shows what the fixed workflow can't do.

### API (`src/api/server.py`)

* `POST /agent` → `{thread_id, answer, citations, trace, stop_reason}`, or
  `{thread_id, pending_approval: {tool, args}}` when interrupted.
* `POST /agent/{thread_id}/approve` with `{approved: bool}` resumes the run.
* Same rate limits, deadline and validation as `/chat`. The in-memory checkpointer means
  pending approvals are lost on restart (documented).

### Tests (hermetic)

* `FakeLLM` gains `bind_tools` and a scripted list of tool calls per test.
* Tests cover:
  * the loop ends on an answer;
  * the step limit holds;
  * loop detection;
  * an invalid tool name and bad arguments are reported back and counted;
  * `save_note` interrupts and resumes on approve, and stops on reject;
  * citations are rendered from chunk ids, and unknown ids are dropped;
  * observations are truncated;
  * `select_tools` puts the real tool first for a matching task with 500 distractors (hashing
    embedder);
  * each harness metric and failure label is checked on a hand-built trace;
  * `all` mode reports "does not fit" when the measured prompt exceeds `num_ctx`.

## Phases (each ends with numbers in the guide)

1. **Agent, real tools, trace, CLI.** `python -m src.agent "…"` prints the answer and the step log.
2. **Task set and trajectory evaluation** of the agent with the 5 real tools, plus the pipeline
   baseline.
3. **Registry, distractors, tool retrieval, `on_demand` mode, scaling sweep and chart.**
4. **Human approval** for `save_note`, plus the API endpoints.
5. **Docs:**
   * README "Agent" section;
   * CHANGELOG;
   * the guide's Parts 5–6 filled with real numbers;
   * interview "explain it back" notes for each phase.

## What is left to the builder

* Exact wording of tool descriptions and the system prompt (keep them short, then measure).
* The distractor templates, as long as they are deterministic and include near-duplicates.
* How to count prompt tokens when `usage_metadata` is missing (fall back to a characters-to-tokens
  estimate, and label it as an estimate).
* Whether the Streamlit "Agent" tab fits in phase 5.

## Open questions for the owner

1. Approach 1 (ReAct loop, CRAG as a tool) is the designer's call. Override it if you'd rather
   learn plan-and-execute first.
2. The full sweep is about 3.5 hours of local model time. Fine to run overnight, or should the
   experiment use a smaller task subset (about 12 tasks, about 2 hours)?
