# Research Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Persistent chat sessions over the CRAG pipeline, a small tool-using notes agent that keeps a notebook (and is the app's long-term memory), its evaluation, and a Next.js front-end whose motion is the approved gold-ring system.

**Architecture:** A new `src/notebook/` package holds SQLite storage, note recall, follow-up condensing, the notes agent (a two-node LangGraph) and a priority gate that keeps one model call at a time. Two FastAPI routers (`sessions`, `notes`) wrap it and reuse the existing SSE streaming; `/chat` and `/chat/stream` stay as they are. `web/` is a Next.js client app that rewrites `/api/*` to FastAPI and ports the ring mockup into React components.

**Tech Stack:** Python 3 standard `sqlite3`, FastAPI, LangGraph, langchain-ollama tool calling, scikit-learn TF-IDF + the existing embedder; Next.js 16, React 19, TypeScript, Tailwind 4, shadcn/ui, Motion, Lucide, TanStack Query, Sonner, cmdk, Vitest, Playwright + axe-core.

**Spec:** `docs/superpowers/specs/2026-12-06-research-notebook-design.md`, with the ring reference `docs/superpowers/specs/2026-12-06-ring-motion-reference.html` (open it, press Play).

## Global Constraints

- Work on branch `claude/zen-galileo-9q2krz` in `/Users/sahvendraz/Desktop/CRAG-zen`. Never open a PR to `main` without asking the owner.
- Never print or commit `.env` secrets.
- No new Python dependencies; SQLite through the standard library `sqlite3`.
- Every `npm install`, `npx create-next-app`, `npx shadcn` and `npx playwright install` is a download: ask the owner before running it, and say roughly how large it is.
- `/chat` and `/chat/stream` keep their current behaviour; the legacy evaluation scripts in `src/evaluation/` are not edited.
- Notes are never evidence: recalled notes reach only the condense prompt, never the generator.
- The agent never changes text the user edited (`user_edited = 1`).
- Limits: at most 3 tool calls per notes run; note title ≤ 60 characters, body ≤ 600, append ≤ 400; reason ≤ 20 words; chat title = first question cut to 48 characters; condense uses the last 3 turns with answers cut to 400 characters; recall returns at most 3 notes; the UI polls a pending note decision every 3 s.
- Tests are hermetic: no Ollama, no network, no real `data/` folder.
- Rings are an original motif: no logos, glyphs, names or characters from any film.
- Front-end: only `transform`, `opacity` and `filter` animate; under `prefers-reduced-motion` nothing spins or flies. No `dangerouslySetInnerHTML`; notes and answers render as text.

## Review Focus

1. **A chat is deleted while its note job runs.** The job finishes without an exception, its decision row is saved, and the note it creates has `source_session_id = NULL`. Test in Task 6.
2. **The client disconnects mid-stream.** The user message is saved with no assistant reply; the next question in that chat still condenses (history skips a user turn that has no reply). Tests in Tasks 3 and 6.
3. **The model emits a malformed tool call** (unknown tool, missing or wrong-typed arguments). The error goes back to the model as a tool message, the call counts toward the 3-call cap, and nothing raises. Test in Task 4.
4. **The user edits a note after the agent read it, before the agent appends.** `user_edited` is checked at write time, so the append is refused. Test in Task 4.
5. **The server restarts while a note job is queued.** The message would otherwise stay "pending" forever and the UI would poll for ever; on startup it gets a `failed` decision labelled `interrupted`, and Retry works. Test in Task 5.

---

## File structure

```
src/config.py                         + app_db, notes_recall_min_cosine, note_job_timeout_s
src/notebook/__init__.py
src/notebook/db.py                    NotebookDB: schema and every read/write (sessions, messages, notes, note_events)
src/notebook/recall.py                NoteIndex (TF-IDF + embedder, rrf) and recall()
src/notebook/condense.py              needs_condense(), condense()
src/notebook/notes_agent.py           NoteContext, NoteDecision, tools, graph, run_notes_agent(), run_single_call()
src/notebook/gate.py                  LLMGate: one model call at a time, questions first
src/notebook/export.py                export_markdown()
src/api/routes/sessions.py            /sessions router incl. the message stream
src/api/routes/notes.py               /notes and /messages/{id}/note-decision|notes/retry router
src/api/server.py                     lifespan opens the DB, includes the routers; stream_events gets a finish hook
src/evaluation/notes_sessions.jsonl   6 scripted chats, about 22 turns
src/evaluation/notes_eval.py          the notes-agent evaluation (B vs A)
tests/conftest.py                     + notebook_db fixture, FakeToolLLM, CRAG_APP_DB in settings_env
tests/test_notebook_db.py, test_recall.py, test_condense.py, test_notes_agent.py, test_gate.py,
tests/test_sessions_api.py, test_notes_api.py, test_notes_eval.py
web/                                  Next.js app (Tasks 9–13)
```

Decision this plan adds to the spec: the UI learns that a note job finished from `GET /messages/{id}/note-decision` (`{status: pending|create|update|skip|failed, reason, note_id, label}`), polled every 3 s, then refetches `/notes`. `note_job_id` in the `result` event is the assistant message id.

---

### Task 1: Storage

**Files:**
- Modify: `src/config.py` (Settings paths block), `tests/conftest.py`
- Create: `src/notebook/__init__.py`, `src/notebook/db.py`, `src/notebook/export.py`
- Test: `tests/test_notebook_db.py`

**Interfaces:**
- Produces, in `src/config.py`: `Settings.app_db: Path = DATA_DIR / "app.db"`, `Settings.notes_recall_min_cosine: float = 0.55`, `Settings.note_job_timeout_s: float = 180.0`.
- Produces `class NotebookDB(path: Path)`. All ids are `uuid4().hex`, all times are ISO-8601 UTC strings, rows come back as `dict`s, and JSON columns are decoded (`paper_ids: list[str]`, `result: dict | None`). One connection with `check_same_thread=False`, a `threading.Lock` around every statement, and `PRAGMA foreign_keys=ON`. `version: int` goes up on every note write.
  - `create_session(title="New chat") -> dict`, `list_sessions() -> list[dict]` (newest `updated_at` first), `get_session(id) -> dict | None` (adds `messages`, oldest first), `rename_session(id, title) -> bool`, `delete_session(id) -> bool`. Deleting removes the session's messages and sets the notes' `source_session_id` and `source_message_id` to NULL.
  - `add_message(session_id, role, content, standalone_query=None, result=None) -> dict`. Touches the session's `updated_at`. The first user message renames a session still titled "New chat" to its content cut to 48 characters.
  - `get_message(id) -> dict | None`, `recent_turns(session_id, n=3) -> list[tuple[str, str]]`: the last n (question, answer) pairs, skipping user messages that have no reply.
  - `create_note(title, body, paper_ids, session_id, message_id) -> dict`, `append_note(note_id, text) -> dict` (body + "\n\n" + text), `edit_note(note_id, *, title=None, body=None, pinned=None) -> dict | None` (title or body sets `user_edited = 1`), `delete_note(note_id) -> bool` (sets `deleted_at`), `get_note(id) -> dict | None`, `list_notes(session_id=None, q=None, since=None) -> list[dict]` (not deleted; pinned first, then newest `updated_at`; `q` is a case-insensitive substring of title or body; `since` filters `updated_at > since`).
  - `add_event(message_id, action, reason, note_id=None, actor="agent", label=None) -> dict`, `note_events(note_id) -> list[dict]`, `message_decision(message_id) -> dict | None` (the latest event for that message), `fail_orphans() -> int`.
- Produces `export_markdown(notes: list[dict]) -> str` in `src/notebook/export.py`: one `## title` section per note with the body and a line `Papers: [id](https://arxiv.org/abs/id), …`.
- Produces, in conftest: `settings_env` also sets `CRAG_APP_DB=tmp_path/"app.db"`; fixture `notebook_db` yields `NotebookDB(tmp_path / "app.db")`.

- [ ] **Step 1: Write the failing tests** in `tests/test_notebook_db.py`:
  - `test_first_question_titles_the_chat`: add a user message of 60 characters, then `get_session(id)["title"] == content[:48]`. A second user message does not change the title.
  - `test_recent_turns_skips_unanswered_question`: messages u1, a1, u2 (no reply), u3, a3 → `recent_turns(s, 3) == [("u1","a1"), ("u3","a3")]`.
  - `test_delete_session_keeps_notes`: create a note from a message, delete the session → `get_note(n)["source_session_id"] is None` and `list_notes()` still contains it.
  - `test_edit_sets_user_edited_but_pin_does_not`: `edit_note(n, pinned=True)` leaves `user_edited == 0`; `edit_note(n, body="x")` sets it to 1.
  - `test_soft_delete_hides_note`: after `delete_note`, `list_notes()` excludes it and `get_note` returns it with `deleted_at` set.
  - `test_list_notes_order_and_filters`: pinned first; `q="ATTACK"` matches "attack" in a body; `session_id` filters.
  - `test_version_increments_on_note_writes`.
  - `test_message_decision_is_latest_event`.
  - `test_export_markdown_links_papers`: `"[2401.00001](https://arxiv.org/abs/2401.00001)" in export_markdown([...])`.
- [ ] **Step 2:** Run `python -m pytest tests/test_notebook_db.py -q`. Expected: fails with `ModuleNotFoundError: src.notebook`.
- [ ] **Step 3:** Implement the settings, `NotebookDB` and `export_markdown` with the schema from spec §5.1. Add a `label` column to `note_events` for failure labels.
- [ ] **Step 4:** Run `python -m pytest tests/test_notebook_db.py -q` and then the full `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `git add src/config.py src/notebook tests/conftest.py tests/test_notebook_db.py && git commit -m "feat(notebook): SQLite storage for sessions, messages, notes and decisions"`

### Task 2: Note recall

**Files:**
- Create: `src/notebook/recall.py`
- Test: `tests/test_recall.py`

**Interfaces:**
- Consumes: `NotebookDB.list_notes`, `NotebookDB.version`, `LexicalIndex`, `rrf` from `src/vectorstore/lexical.py`, and an `Embedder` (`encode`, `encode_query`) from `src/vectorstore/embeddings.py`.
- Produces `class NoteIndex(db: NotebookDB, embedder: Embedder)`:
  - `search(query: str, k: int = 5) -> list[tuple[dict, float]]`: notes ranked by `rrf(dense_order, lexical_order)`, each with its dense cosine. The index is rebuilt over `title + "\n" + body` when `db.version` changed since the last build (*shortcut: full rebuild; fine for a few thousand notes, make it incremental above that*).
  - `recall(question: str, previous_question: str | None, min_cosine: float, k: int = 3) -> list[dict]`: searches `question + " " + previous_question` and keeps up to k notes whose cosine is at least `min_cosine`.
- In the app the embedder is `get_store().embedder`; tests use `HashingEmbedder`.

- [ ] **Step 1: Write the failing tests:**
  - `test_recall_finds_note_by_exact_term`: notes "QM9 molecules" and "CRAG evaluator"; `recall("results on QM9", None, min_cosine=0.0)[0]["title"] == "QM9 molecules"`.
  - `test_recall_threshold_drops_weak_matches`: with `min_cosine=0.99`, the result is `[]`.
  - `test_recall_caps_at_three`.
  - `test_index_rebuilds_after_note_change`: a note added after the first search is found by the next one.
  - `test_empty_notebook_returns_empty`.
- [ ] **Step 2:** Run `python -m pytest tests/test_recall.py -q`. Expected: fails with an ImportError.
- [ ] **Step 3:** Implement `NoteIndex` in `src/notebook/recall.py`.
- [ ] **Step 4:** Run `python -m pytest tests/test_recall.py -q`. Expected: pass.
- [ ] **Step 5:** Commit: `git commit -m "feat(notebook): hybrid note recall"`.

### Task 3: Condensing follow-up questions

**Files:**
- Create: `src/notebook/condense.py`
- Test: `tests/test_condense.py`

**Interfaces:**
- Produces `POINTING_BACK: tuple[str, ...]`, a fixed list matched as whole words, case-insensitive: "it", "its", "they", "them", "this paper", "that paper", "the paper", "same paper", "first paper", "second paper", "earlier", "previous", "above", "yesterday", "last time".
- Produces `needs_condense(question: str, has_history: bool) -> bool`. It returns true when there is history or a pointing-back word.
- Produces `condense(question: str, turns: list[tuple[str, str]], notes: list[dict], llm: Any) -> str`.
  - The prompt carries the last 3 turns (answers cut to 400 characters) and, for each recalled note, its title and `paper_ids` only.
  - It returns `response_text(...)` stripped and cut to its first line.
  - If that result is empty or longer than `get_settings().max_query_chars`, it falls back to `question`.
  - An LLM exception also falls back to `question`; log a warning.

- [ ] **Step 1: Write the failing tests:**
  - `test_first_question_without_pointing_words_is_not_condensed`: `needs_condense("What is CRAG?", False) is False`.
  - `test_pointing_word_triggers_condense`: `needs_condense("How was it evaluated?", False) is True`.
  - `test_word_match_is_whole_word`: `needs_condense("Explain iterative retrieval", False) is False`.
  - `test_condense_prompt_uses_three_turns_and_cuts_answers`: give 5 turns with 1000-character answers. The fake LLM's prompt contains turns 3–5 only, and no answer is longer than 400 characters.
  - `test_notes_only_contribute_titles_and_ids`: a note body string is absent from the prompt.
  - `test_condense_falls_back_on_blank_or_error`.
- [ ] **Step 2:** Run `python -m pytest tests/test_condense.py -q`. Expected: fails.
- [ ] **Step 3:** Implement `src/notebook/condense.py` and use `llm_factory.response_text`.
- [ ] **Step 4:** Run the tests. Expected: pass.
- [ ] **Step 5:** Commit: `git commit -m "feat(notebook): condense follow-up questions"`.

### Task 4: The notes agent

**Files:**
- Create: `src/notebook/notes_agent.py`
- Modify: `tests/conftest.py` (add `FakeToolLLM`)
- Test: `tests/test_notes_agent.py`

**Interfaces:**
- Consumes: `NotebookDB`, `NoteIndex.search`.
- Produces:
  - `@dataclass NoteContext(message_id: str, session_id: str | None, question: str, answer: str, citations: list[dict], similar: list[dict])`. `citations` holds `{arxiv_id, title}` from the result's `citations`, keeping only those with `source == "paper"`.
  - `build_note_context(db, message_id, index) -> NoteContext`. `question` is the assistant message's `standalone_query`; `similar` is the top 3 of `index.search(question)`, each `{id, title, body, user_edited}`.
  - `@dataclass NoteDecision(action: Literal["create","update","skip","failed"], reason: str, note_id: str | None, tool_calls: int, invalid_calls: int, label: str | None = None)`.
  - `MAX_TOOL_CALLS = 3`.
  - `run_notes_agent(db, ctx, llm=None) -> NoteDecision`, which writes exactly one `note_events` row.
  - `run_single_call(db, ctx, llm=None) -> NoteDecision`, approach A: one `with_structured_output` call returning `{action, note_id?, title?, body?, append?, paper_ids?, reason}`, then the same validators.
- Tools, from spec §5.3. Build them as LangChain `StructuredTool`s with closures over `db` and `ctx`:
  - `search_notes(query)`: top 5 notes, each as id, title and the first 200 characters.
  - `create_note(title, body, paper_ids, reason)`: `paper_ids` must be a subset of `ctx.citations`' ids.
  - `update_note(note_id, append, reason)`: re-reads the note and refuses if `user_edited`. The refusal message says "refused: the user edited this note; create a new note instead".
  - `skip(reason)`.
  - Over-long title, body or append, and reasons over 20 words, return an error string; they are not truncated.
- Graph: `StateGraph` with an `agent` node (`llm.bind_tools(tools).invoke(messages)`) and a `tools` node.
  - A final tool that succeeds ends the run.
  - An AI message with no tool calls ends it as `failed`, label `no_decision`.
  - Reaching `MAX_TOOL_CALLS` without a final tool ends it as `failed`, label `call_cap`.
  - Unknown tools and invalid arguments return a `ToolMessage` error and count in both `tool_calls` and `invalid_calls`.
  - Model exceptions end the run as `failed`, label `model_error`.
- Deterministic shortcut before any LLM call: `not ctx.citations` returns `skip` with reason "nothing to note" and `tool_calls = 0`.
- The system prompt holds the spec's prompt rules: the source's own verbs, one idea per note, prefer updating a note on the same paper and topic. The wording is the builder's.
- `FakeToolLLM` in conftest:
  - `script: list[list[dict]]`, one list of `{"name", "args"}` per turn.
  - `bind_tools(tools)` returns self.
  - `invoke(messages)` returns `AIMessage(content="", tool_calls=[{..., "id": "call_i"}])` and records `messages`.
  - An exhausted script returns `AIMessage(content="done")`.

- [ ] **Step 1: Write the failing tests:**
  - `test_uncited_answer_skips_without_llm`: `FakeToolLLM(script=[])` sees no calls; the decision is `skip`.
  - `test_create_note_happy_path`: the note exists with the given `paper_ids`; the event `action == "create"` and has the reason.
  - `test_paper_ids_outside_citations_rejected_then_skip`: the script is `create_note` with id "9999.00000", then `skip`. The decision is `skip`, `invalid_calls == 1`, and no note exists.
  - `test_update_refused_on_user_edited_note_then_create`.
  - `test_update_refused_when_user_edits_after_context_built` (Review Focus 4): build the context, then `db.edit_note(n, body="mine")`, then run a script calling `update_note(n)`. The note body is still "mine".
  - `test_malformed_and_unknown_tool_calls_count_toward_cap` (Review Focus 3): `{"name":"delete_all","args":{}}`, then `{"name":"create_note","args":{"title":5}}`, then `search_notes`. The decision is `failed`, label `call_cap`, `tool_calls == 3`, `invalid_calls == 2`.
  - `test_no_tool_call_is_failed_no_decision`.
  - `test_model_exception_is_failed_and_answer_untouched`: the assistant message's content is unchanged afterwards.
  - `test_title_over_60_chars_is_rejected_not_truncated`.
  - `test_single_call_baseline_creates_note` (approach A).
- [ ] **Step 2:** Run `python -m pytest tests/test_notes_agent.py -q`. Expected: fails.
- [ ] **Step 3:** Implement `src/notebook/notes_agent.py` and `FakeToolLLM`.
- [ ] **Step 4:** Run `python -m pytest tests/test_notes_agent.py -q`, then `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `git commit -m "feat(notebook): notes agent with search/create/update/skip tools"`.

### Task 5: One model call at a time, and note jobs

**Files:**
- Create: `src/notebook/gate.py`
- Test: `tests/test_gate.py`

**Interfaces:**
- Produces `class LLMGate`:
  - `hold(priority: int)`, an async context manager. 0 = question, 1 = note job.
  - On release, the waiting holder with the lowest priority goes next, then first-come.
  - Nothing that already holds the gate is interrupted.
- Produces `async def run_note_job(db, index, gate, message_id: str, agent=run_notes_agent) -> NoteDecision`:
  - It holds the gate at priority 1 and runs `build_note_context` + `agent` in `run_in_threadpool` under `asyncio.wait_for(..., settings.note_job_timeout_s)`.
  - A timeout writes a `failed` event, label `timeout`.
  - Any exception writes `failed`, label `internal`.
  - It never raises.
- `NotebookDB.fail_orphans()` (Task 1) is called on startup. It adds `failed` events, label `interrupted`, for assistant messages that have a `result` with citations but no event.

- [ ] **Step 1: Write the failing tests:**
  - `test_question_waiting_goes_before_note_job`: hold the gate, queue a note job (1) and then a question (0), release. The order is `["question", "note"]`.
  - `test_same_priority_is_first_come`.
  - `test_note_job_timeout_writes_failed`: use an agent that sleeps longer than a 0.05 s timeout.
  - `test_note_job_exception_writes_failed_internal`.
  - `test_fail_orphans_marks_interrupted` (Review Focus 5): an assistant message with citations and no event gives `fail_orphans() == 1`, and `message_decision(...)["label"] == "interrupted"`.
- [ ] **Step 2:** Run `python -m pytest tests/test_gate.py -q`. Expected: fails.
- [ ] **Step 3:** Implement `src/notebook/gate.py`.
- [ ] **Step 4:** Run the tests. Expected: pass.
- [ ] **Step 5:** Commit: `git commit -m "feat(notebook): priority gate and background note jobs"`.

### Task 6: Sessions API and the message stream

**Files:**
- Create: `src/api/routes/sessions.py`
- Modify: `src/api/server.py` (`create_app` lifespan, router includes, `stream_events` signature)
- Test: `tests/test_sessions_api.py`

**Interfaces:**
- Consumes everything from Tasks 1–5.
- `create_app` lifespan:
  - sets `app.state.db = NotebookDB(settings.app_db)`, `app.state.gate = LLMGate()` and `app.state.note_jobs: set[asyncio.Task]`;
  - sets `app.state.note_index = NoteIndex(db, get_store().embedder)`, created lazily on first use because the store may fail to load;
  - calls `db.fail_orphans()`.
- `stream_events(graph, state, slots, request_id, finish=None)`. The new optional `finish: Callable[[dict], dict]` takes the final state and returns extra fields merged into the `result` event. The existing `/chat/stream` passes nothing, so its output is byte-identical.
- Routes (spec §5.4): `POST /sessions`, `GET /sessions`, `GET /sessions/{id}`, `PATCH /sessions/{id}` `{title}` (1–80 characters), `DELETE /sessions/{id}` (404 for unknown ids).
- `POST /sessions/{id}/messages/stream` takes a `ChatRequest` body (`thread_id` ignored) and streams SSE in this order:
  1. Save the user message.
  2. `memory_used {notes: [{id, title}]}`, always sent and possibly empty.
  3. If `needs_condense`: hold the gate (0), condense in the threadpool, send `rewritten_query {query}`.
  4. Hold the gate (0) around the pipeline. The `stream_events` output is unchanged except that `finish` saves the assistant message (`standalone_query`, `result = serialise_result(final)`), schedules `run_note_job` as a task kept in `app.state.note_jobs`, and returns `{message_id, note_job_id: message_id}`.
  5. `done`.
- The SSE `error` events keep the existing codes.

- [ ] **Step 1: Write the failing tests** (`tiny_store` + `fake_llm`; the note agent is replaced through a fixture that swaps `run_note_job`'s agent for a recording stub):
  - `test_session_crud`: create, list, rename, get, delete; deleting again gives 404.
  - `test_first_message_stream_event_order`: the events are `memory_used`, then `node_update`+, then `result`, then `done`. There is no `rewritten_query`. The `result` has `message_id` and `note_job_id`.
  - `test_follow_up_is_condensed_and_pipeline_gets_standalone_query`: the second question in the same chat yields `rewritten_query`, and the saved user message has that `standalone_query`.
  - `test_recalled_notes_never_reach_generator`: seed a note whose body holds a marker string; ask a matching question. The marker appears in no generator prompt (`fake_llm.prompts`).
  - `test_disconnect_mid_stream_then_next_question_works` (Review Focus 2): call the route's generator directly and close it after `memory_used`. The session has one user message and no reply; a second question streams to `done`.
  - `test_delete_chat_while_note_job_runs` (Review Focus 1): the stub agent waits on an event; delete the session; release it. The job's decision is saved and the created note has `source_session_id is None`.
  - `test_chat_stream_endpoint_unchanged`: the existing `/chat/stream` events carry no `message_id`.
- [ ] **Step 2:** Run `python -m pytest tests/test_sessions_api.py -q`. Expected: fails.
- [ ] **Step 3:** Implement the router and the `server.py` changes.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: everything passes, including the old `tests/test_api.py`.
- [ ] **Step 5:** Commit: `git commit -m "feat(api): chat sessions with memory recall, condensing and note jobs"`.

### Task 7: Notes API

**Files:**
- Create: `src/api/routes/notes.py`
- Modify: `src/api/server.py` (include the router)
- Test: `tests/test_notes_api.py`

**Interfaces:**
- `GET /notes?session_id=&q=&since=` → `list[note]`.
- `GET /notes/export.md?session_id=` → `text/markdown`, attachment name `notes.md`. It is declared before `/notes/{id}`.
- `PATCH /notes/{id}` `{title?: ≤60, body?: ≤4000, pinned?}`. A user edit of the body has a larger limit than the agent's.
- `DELETE /notes/{id}`.
- `POST /notes/{id}/restore` clears `deleted_at`. It backs the Undo toast and is not in the spec's route list; this plan adds it.
- `GET /notes/{id}/events`.
- `GET /messages/{id}/note-decision` → `{status, reason, note_id, label}`. `status` is `pending` while no event exists and a job task for that message is alive.
- `POST /messages/{id}/notes/retry`:
  - 409 unless the latest decision is `failed`;
  - otherwise it queues `run_note_job` and returns 202;
  - user edits (`PATCH`) add an event with `actor="user"`, `action="update"`.

- [ ] **Step 1: Write the failing tests:**
  - `test_patch_body_sets_user_edited_and_logs_user_event`.
  - `test_pin_does_not_set_user_edited`.
  - `test_delete_then_restore`.
  - `test_export_md_route_not_shadowed_by_note_id`.
  - `test_note_decision_pending_then_done`: poll with a stub agent until the status is not `pending`, within 2 s.
  - `test_retry_only_after_failure`: 409 on `create`; 202 on `failed`, and then a new decision.
  - `test_patch_rejects_title_over_60`: 422.
- [ ] **Step 2:** Run `python -m pytest tests/test_notes_api.py -q`. Expected: fails.
- [ ] **Step 3:** Implement the router.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: everything passes.
- [ ] **Step 5:** Commit: `git commit -m "feat(api): notes routes, decisions, retry and Markdown export"`.

### Task 8: Notes-agent evaluation

**Files:**
- Create: `src/evaluation/notes_sessions.jsonl`, `src/evaluation/notes_eval.py`
- Test: `tests/test_notes_eval.py`
- Output (by running): `reports/notes_eval.md`, `reports/notes_eval_answers.jsonl`

**Interfaces:**
- `notes_sessions.jsonl` has one turn per line: `{"chat": "c1", "turn": 1, "question": str, "expected_action": "create"|"update"|"skip", "key_facts": [str], "gold_paper": str | null, "expect_recall_of": "c1:1" | null}`.
  - 6 chats, about 22 turns, built from `eval_dataset.json` and `golden.jsonl`, with the composition from spec §6:
    - same-paper consecutive questions;
    - one repeated question;
    - one unanswerable question;
    - "it" / "that paper" follow-ups;
    - a later chat that returns to an earlier paper.
- Pure metric functions, all unit tested:
  - `decision_confusion(rows) -> dict[str, dict[str, int]]`;
  - `note_recall(notes, key_facts) -> float` (a fact counts if `evidence_recall(fact, [note bodies]) >= 0.5`);
  - `duplicate_pairs(notes, embedder, threshold=0.9) -> int`;
  - `memory_recall_at_3(rows) -> float`;
  - `rewrite_hit_at_5(rows) -> float`;
  - `cost(rows) -> dict` (mean tool calls, invalid calls, seconds per turn).
- CLI: `python -m src.evaluation.notes_eval [--reuse-answers] [--approach both|A|B]`.
  - It runs each chat through a fresh temporary `NotebookDB`, using the real pipeline and the same code paths as the API, without HTTP.
  - It saves answers to `reports/notes_eval_answers.jsonl` so `--reuse-answers` skips the pipeline.
  - Note precision uses `check_hallucination` and is labelled "LLM-judged" in the report.
  - It writes `reports/notes_eval.md` with one row per approach.

- [ ] **Step 1: Write the failing tests** for each metric function on hand-made rows, for example `decision_confusion` counting `create→skip` once, and `note_recall == 0.5` for 1 of 2 facts. Add `test_sessions_file_is_valid`: every line parses, the actions are valid, 6 chats, 18–26 turns, and every `expect_recall_of` points at an earlier turn.
- [ ] **Step 2:** Run `python -m pytest tests/test_notes_eval.py -q`. Expected: fails.
- [ ] **Step 3:** Write the JSONL file and `notes_eval.py`.
- [ ] **Step 4:** Run `python -m pytest -q`. Expected: pass. Then run the real evaluation in the background (Ollama up, about 45 min): `python -m src.evaluation.notes_eval`. Expected: `reports/notes_eval.md` exists with rows A and B.
- [ ] **Step 5:** Commit the code, the data and the report: `git commit -m "feat(eval): notes-agent evaluation, agent vs single call"`.

### Task 9: Front-end scaffold

**Files:**
- Create: `web/` (create-next-app output), `web/app/globals.css`, `web/app/layout.tsx`, `web/next.config.ts`, `web/vitest.config.ts`, `web/playwright.config.ts`, `web/tests/smoke.spec.ts`
- Modify: `.gitignore` (`web/node_modules`, `web/.next`, `web/test-results`, `web/playwright-report`)

**Interfaces:**
- `next.config.ts` rewrites `/api/:path*` to `http://127.0.0.1:8000/:path*`.
- Tokens in `@theme` (spec §5.5):
  - colours `--color-ink #121a2b`, `--color-panel #172238`, `--color-line #26324d`, `--color-paper #ebe6d9`, `--color-muted #8f98ad`, `--color-gold #f2b631`, `--color-gold-hi #fff0b8`, `--color-gold-lo #7a4a10`;
  - `--glow rgba(255,186,56,.65)`;
  - radii 6 and 10 px.
- Fonts through `next/font/google`: `Instrument_Sans` → `--font-sans`, `Newsreader` → `--font-serif`.
- npm scripts: `dev`, `build`, `test` (Vitest), `e2e` (Playwright).

- [ ] **Step 1: Ask the owner** before downloading. List what will be installed:
  - `create-next-app@latest` with TypeScript, Tailwind and the App Router;
  - `shadcn` init;
  - `motion lucide-react @tanstack/react-query sonner cmdk`;
  - dev dependencies `vitest @playwright/test @axe-core/playwright`;
  - Playwright Chromium, about 150 MB.
- [ ] **Step 2:** After the owner says yes, scaffold with `npx create-next-app@latest web --ts --tailwind --app --eslint --no-src-dir --import-alias "@/*"`, then `npx shadcn@latest init`, then install the packages above.
- [ ] **Step 3:** Write `tests/smoke.spec.ts`: page `/` has title "Paper notebook" and a "New chat" button. Run `cd web && npm run e2e`. Expected: fails until the layout exists.
- [ ] **Step 4:** Add the tokens, fonts, rewrite and an empty three-column layout. Run `npm run build && npm run e2e`. Expected: pass.
- [ ] **Step 5:** Commit: `git commit -m "feat(web): Next.js scaffold with tokens, fonts and API rewrite"`.

### Task 10: API client, SSE parser, stage mapping

**Files:**
- Create: `web/lib/api.ts`, `web/lib/sse.ts`, `web/lib/stages.ts`, `web/lib/types.ts`
- Test: `web/lib/sse.test.ts`, `web/lib/stages.test.ts`

**Interfaces:**
- `types.ts` mirrors the backend JSON: `Session`, `Message`, `Note`, `NoteEvent`, `NoteDecision`, `Result` (the `serialise_result` fields + `message_id`, `note_job_id`), and `StreamEvent`. `StreamEvent` is a union on `event`: `memory_used | rewritten_query | node_update | result | error | done`.
- `sse.ts`:
  - `createSSEParser(onEvent: (e: StreamEvent) => void): (chunk: string) => void` buffers across chunks, ignores `:` comment lines and passes JSON from `data:` lines.
  - `streamMessage(sessionId: string, body: {query: string; paper_ids?: string[]; allow_web_search?: boolean}, onEvent, signal: AbortSignal): Promise<void>` uses `fetch` with a `ReadableStream` reader.
- `stages.ts`:
  - `STAGES = ["Searching papers", "Checking relevance", "Writing answer", "Checking claims"] as const`;
  - `stageOf(node: string): 0 | 1 | 2 | 3 | null`, mapping `retriever|rewriter|web_search → 0`, `grader → 1`, `generator → 2`, `hallucination_checker → 3`, anything else → `null`.
- `api.ts`: typed fetchers for every route in Tasks 6–7, each throwing `ApiError(status, message)` on a non-2xx response.

- [ ] **Step 1: Write the failing Vitest tests:**
  - an event split across three chunks is emitted once;
  - a keepalive comment emits nothing;
  - two events in one chunk emit two;
  - malformed JSON is skipped without throwing;
  - `stageOf("rewriter") === 0`;
  - `stageOf("unknown") === null`.
- [ ] **Step 2:** Run `cd web && npm test`. Expected: fails.
- [ ] **Step 3:** Implement the four files.
- [ ] **Step 4:** Run `npm test`. Expected: pass.
- [ ] **Step 5:** Commit: `git commit -m "feat(web): typed API client, SSE parser and stage mapping"`.

### Task 11: App shell, chats and chat view (no ring motion yet)

**Files:**
- Create: `web/app/page.tsx`, `web/components/ChatsSidebar.tsx`, `web/components/ChatView.tsx`, `web/components/Composer.tsx`, `web/components/AnswerBlock.tsx`, `web/components/CommandMenu.tsx`, `web/lib/useChatStream.ts`, `web/tests/mock-api.ts`, `web/tests/chat.spec.ts`

**Interfaces:**
- `useChatStream(sessionId)` returns `{send(query), state}`, where `state = {streaming, memory: {id,title}[], rewritten?: string, stages: ("idle"|"running"|"done")[4], result?: Result, error?: {code,message}}`. It aborts on unmount.
- A send creates a session first when none is selected, then puts it in the URL as `?chat=<id>`.
- `mock-api.ts` exports `mockApi(page, fixtures)`. It uses `page.route("**/api/**")` to serve sessions and notes, and serves the stream as one SSE body built from a fixture event list. Every Playwright test uses it; none needs the backend.
- Copy, from the mockup:
  - empty chat: "Ask about any of the 480 indexed papers. Notes from your earlier chats are used to understand follow-ups.";
  - composer placeholder: "Ask a question or a follow-up";
  - recall chip: "Used your note “{title}”";
  - errors: show the server's `message` with a "Try again" button.
- Behaviour the spec asks for:
  - the sidebar footer "Notebook, {n} notes" opens the All notes tab;
  - clicking a recall chip opens that note in the notes panel;
  - hovering or focusing a citation chip shows its passage (`evidence[n-1].text`, section and pages) in a shadcn `HoverCard`.

- [ ] **Step 1: Write the failing Playwright tests:**
  - `sends a question and shows stages then the answer`: the stage labels appear in order, then the answer in the serif face with citation chips `[1]`.
  - `follow-up shows the rewritten question`.
  - `chats are grouped by day and can be renamed and deleted`: delete asks for confirmation.
  - `composer is disabled while streaming`.
  - `cmd+k finds a chat by title`.
  - `under 900px the chat fills the screen and chats open as a sheet`.
  - `an error event shows the message and Try again`.
  - `a citation number beyond the evidence list renders as plain text`.
  - `citation chip shows its passage on hover and focus`.
- [ ] **Step 2:** Run `npm run e2e -- chat.spec.ts`. Expected: fails.
- [ ] **Step 3:** Implement the components with TanStack Query for sessions (invalidate after a stream ends) and shadcn `Sheet`, `DropdownMenu`, `Dialog` and `Command`.
- [ ] **Step 4:** Run `npm run e2e -- chat.spec.ts && npm test`. Expected: pass.
- [ ] **Step 5:** Commit: `git commit -m "feat(web): chats sidebar, streaming chat view and command menu"`.

### Task 12: Notes panel

**Files:**
- Create: `web/components/NotesPanel.tsx`, `web/components/NoteCard.tsx`, `web/components/NoteTrail.tsx`, `web/lib/useNoteDecision.ts`, `web/tests/notes.spec.ts`

**Interfaces:**
- `useNoteDecision(messageId: string | undefined)` polls `/messages/{id}/note-decision` every 3000 ms while the status is `pending`. When it resolves, it invalidates the notes query and returns the decision.
- The chat shows the agent's line:
  - "Taking notes…" while pending;
  - "Added note “{title}”" for create;
  - "Added to “{title}”" for update;
  - "No note: {reason}" for skip;
  - "Couldn't save a note" plus a Retry button for failed.
- Notes panel:
  - tabs "This chat" and "All notes", and a search box (`q`);
  - pin;
  - edit in place in a Markdown textarea, saved on blur or ⌘Enter;
  - delete, with a Sonner toast "Note deleted" and an Undo action that calls `POST /notes/{id}/restore`;
  - "History" shows `NoteTrail` (the events with actor and reason);
  - "Export notes as Markdown" downloads `/api/notes/export.md?session_id=…`.
- Empty, loading, error, long-text and one-item states, per spec §5.5.

- [ ] **Step 1: Write the failing Playwright tests:**
  - `pending decision polls then shows the new note`;
  - `skip shows the reason`;
  - `failed shows Retry and retry posts`;
  - `edit in place saves and marks the note as edited`;
  - `delete shows Undo and Undo restores`;
  - `note text with HTML renders literally`: a body `<img src=x onerror=alert(1)>` is visible as text and no `img` element exists;
  - `export link points at the session`.
- [ ] **Step 2:** Run `npm run e2e -- notes.spec.ts`. Expected: fails.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `npm run e2e && npm test`. Expected: pass.
- [ ] **Step 5:** Commit: `git commit -m "feat(web): notes panel with decisions, edit, undo and export"`.

### Task 13: Ring motion system

**Files:**
- Create: `web/components/rings/tween.ts`, `web/components/rings/Band.tsx`, `web/components/rings/HeroStack.tsx`, `web/components/rings/StageRing.tsx`, `web/components/rings/Dock.tsx`, `web/components/rings/FxLayer.tsx`, `web/components/rings/flights.ts`, `web/components/rings/rings.css`
- Modify: `ChatView.tsx`, `Composer.tsx`, `NotesPanel.tsx`, `ChatsSidebar.tsx` (to mount the rings)
- Test: `web/components/rings/tween.test.ts`, `web/tests/rings.spec.ts`

**Interfaces** (a port of `docs/superpowers/specs/2026-12-06-ring-motion-reference.html`; numbers come from the spec's ring table, not re-derived):
- `tween.ts`:
  - exports `E` (`expoOut`, `inOut`, `in3`, `out3`, `linear`) and `lerp`;
  - `tween(ms, update, {delay, ease}): Promise<void>` calls `update(1, 1)` at once under reduced motion;
  - `prefersReducedMotion(): boolean`.
- `Band({size, tilt?, spin?: "idle"|"fast"|"coin"|"none", duration?})` draws the solid cylinder:
  - facets `clamp(round(size/3.2), 12, 40)`;
  - height `max(2.5, .17·size)`;
  - inner radius `.8`;
  - a notch on every 5th outer facet;
  - top-face grooves and 10 ticks when size ≥ 24;
  - a glow when size ≥ 40.
  - It is memoised; the facet styles are computed once per size.
- `HeroStack()` draws 5 bands of 130 px, 30 px apart, tilted 74°, spinning in `5 + 1.3·i` s, with the rAF wave (±3.5 px, ±4°, 1.7 rad/s, 0.75 rad phase step). It exposes `ref.current.bands()` for the launch.
- `StageRing({state: "empty"|"running"|"done"})`: `empty` is a dashed slot.
- `FxLayer` is a fixed overlay with a `trails` SVG. `flights.ts` exports `launch(stack, stageSlots, noteSlot)`, `goHome(stageSlots, dock)`, `noteFlight(fromSlot, card)` and `memoryFlight(fromNote, toChip)`. Each returns a Promise, and each follows the mockup's functions of the same name, with streaks and off-screen parking.
- Wiring to `useChatStream` / `useNoteDecision`:
  - `memory_used` with notes starts `memoryFlight`;
  - the first `node_update` starts `launch`;
  - the stage states come from `stageOf`;
  - `result` starts `goHome`;
  - a decision of `create` or `update` starts `noteFlight`.
  - Flights never block input, and a new send cancels the flights in progress.

- [ ] **Step 1: Write the failing tests:**
  - Vitest: `tween resolves immediately with update(1,1) under reduced motion`; `expoOut covers ≥ 70% of the distance at t = 1/3`.
  - Playwright `rings.spec.ts`:
    - `hero stack has 5 bands with 40 outer facets each`;
    - `stage rings follow node_update events`;
    - `a saved note triggers a flight into the notes panel` (a `#fx` child exists during the flight and is removed afterwards);
    - `reduced motion: no running animations` (`emulateMedia({reducedMotion: "reduce"})`, then `document.getAnimations().length === 0` after a full mocked stream, with the final states visible).
- [ ] **Step 2:** Run `npm test && npm run e2e -- rings.spec.ts`. Expected: fails.
- [ ] **Step 3:** Implement by porting the reference file function by function.
- [ ] **Step 4:** Run the tests. Expected: pass. Then verify the timing against the spec table with the reanimate skill:
  - capture the app at `/?demo=1` (a mocked stream that runs only with `demo=1` in dev) using `capture.ts --clock virtual --fps 30 --track` on the flyer ids;
  - check a 33 ms launch stagger, 100 ms between settles, and an 870 ms fold home, each ±80 ms;
  - look at the filmstrip sheets.
- [ ] **Step 5:** Commit: `git commit -m "feat(web): gold ring motion system ported from the approved reference"`.

### Task 14: Quality bar, docs, retire Streamlit

**Files:**
- Create: `web/tests/a11y.spec.ts`
- Modify: `web/playwright.config.ts` (projects), `README.md`, `docs/interview-prep/AGENTIC_AND_EVAL_INTERVIEW_GUIDE.md`, `requirements.txt` (remove `streamlit`), `CHANGELOG.md`
- Delete: `ui/`, `tests/test_ui.py`

- [ ] **Step 1:** Write the tests and Playwright projects:
  - projects at 375×812, 768×1024 and 1440×900, each in the default and reduced-motion modes;
  - `a11y.spec.ts` runs axe on the empty chat, a finished answer and the notes panel, and asserts zero `serious` or `critical` violations;
  - `keyboard walkthrough`: Tab to the composer, send with Enter, reach the new note, pin it with Space, and open History, all without the mouse, with focus visible at each step.
- [ ] **Step 2:** Run `cd web && npm run e2e`. Fix what fails until it passes.
- [ ] **Step 3:** Update the docs:
  - README: how to run FastAPI plus `web/` (`npm run dev`), plus the notes evaluation command and its latest numbers from `reports/notes_eval.md`;
  - the interview guide: a section on short-term vs long-term memory, the notes agent's tools, limits and audit trail, and how its evaluation reads.
- [ ] **Step 4:** Retire the old UI. Delete `ui/` and `tests/test_ui.py`, and remove `streamlit` from `requirements.txt` and from the CORS default if it is only used there. Run `python -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `git commit -m "chore: quality bar for web/, docs, retire the Streamlit UI"`. Ask the owner before any PR to `main`.
