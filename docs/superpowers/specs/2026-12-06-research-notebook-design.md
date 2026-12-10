# Research notebook: chat sessions, a note-taking agent and a ring-motion front-end

Status: approved by the owner (look and motion approved on v5 of the mockup, 2026-12-07). Supersedes the agent part of
`2026-12-06-research-agent-design.md` and `2026-12-06-plan-act-agent-design.md`, which the owner found forced;
those stay for reference. Decisions marked "owner" were made by the owner; everything else is Claude's call.

## 1. Why

The owner is preparing for AI agent engineer roles after an interview where agent and evaluation questions
went badly. The earlier agent designs invented tasks and fake tools to have something to measure. This one
starts from real use: while you chat with the papers, an agent keeps notes for you, and remembers them in
later chats. That gives the project, without inventing anything:

- an agent that makes real decisions with tools that change state (write, update, skip);
- short-term memory (the chat) and long-term memory (notes across chats);
- a natural evaluation story: precision and recall of notes, memory recall, decision accuracy;
- a front-end worth demoing.

**Success:** in an interview the owner opens the app, asks two questions and a follow-up, and the interviewer
sees the answer with citations, the stages as they run, the note the agent wrote (and why), and a note from an
earlier chat being recalled. The owner can then show the notes-agent evaluation table and explain every number.

## 2. Goals, non-goals, anti-goals

Goals
- Chat sessions that persist: a list of chats, reopen any of them, rename, delete.
- Follow-up questions that use earlier turns ("what about the second paper?").
- **Both (owner):** notes are a notebook for the user, and the agent's long-term memory.
- **Approach B (owner):** a small tool-using notes agent runs after each answer.
- A new web front-end built on the owner's Frontend Engineering Ecosystem Report (default stack, Part 6).
- **Ring motion (owner):** the front-end's motion is built around flowing, orbiting rings.
- A deterministic-first evaluation of the notes agent.

Non-goals
- Several users, accounts or sign-in (one local user).
- Sharing notes, syncing between machines.
- A rich-text editor (notes are plain Markdown text).
- Changing how the CRAG pipeline answers a standalone question.

Anti-goals
- Notes quoted as evidence. Answers still cite papers only; a wrong note must not become a confident wrong answer.
- The agent changing text the user edited.
- Waiting for notes before seeing the answer.
- Motion that decorates instead of showing state, or that runs when the user asked for reduced motion.
- Copying any film's design. The rings are an original motif inspired by spinning energy rings: no logos,
  glyphs, names or characters from Shang-Chi or Marvel.

## 3. Constraints

- Local `qwen3.5:9b` via Ollama: about 12 tokens/s, 20–30 s per call, `num_ctx` 8192, supports tool calling
  (`ChatOllama.bind_tools`, langchain-ollama 0.3.10). One model loaded at a time.
- Existing backend: FastAPI with `/chat/stream` sending SSE `node_update`, `result`, `error` events; the API
  accepts `thread_id` but ignores it.
- Existing UI: Streamlit (`ui/app.py`); history lives only in the browser tab.
- Search: `FAISSStore` (bge-small + TF-IDF hybrid); `LexicalIndex` and `rrf` are reusable for notes.
- No new Python dependencies (SQLite through the standard library `sqlite3`).
- Front-end per the report: Next.js 16 App Router, React 19, TypeScript, Tailwind CSS 4, shadcn/ui on Radix,
  Motion, Lucide, TanStack Query, Sonner, cmdk, Playwright + axe-core, Vitest. Node 22.16 is installed.
- Every package install and skill install is a download: ask the owner first.

## 4. Approaches (notes agent)

| | How | Cost | Verdict |
|---|---|---|---|
| A. One fixed note step | One structured call: create / append to note X / skip | 1 call | Cheap, but a classifier, not an agent |
| **B. Small agent with note tools (owner's choice)** | Tool loop with `search_notes`, `create_note`, `update_note`, `skip`; 3 calls max; runs in the background | 1–3 calls, not waited on | A real agent with state-changing tools, limits and an audit trail |
| C. Notes at the end of a chat | One summary call per chat | 1 call per chat | No live notes; memory too coarse |

A stays in the evaluation as the baseline row ("does the agent beat one call?").

## 5. Design

### 5.1 Storage: `data/app.db` (SQLite)

```
sessions    id (uuid) · title · created_at · updated_at
messages    id · session_id · role (user|assistant) · content · standalone_query · result_json · created_at
notes       id · title · body · paper_ids (json) · source_session_id · source_message_id
            · pinned · user_edited · created_at · updated_at · deleted_at
note_events id · note_id (nullable) · message_id · action (create|update|skip|failed) · reason · actor (agent|user) · created_at
```

`note_events` is the audit trail: every agent decision with its one-line reason, shown in the UI.
Deleting a chat keeps its notes (their source link becomes null). Deleting a note is a soft delete.

Notes search: `LexicalIndex` + the bge embedder over `title + body`, fused with `rrf`, rebuilt in memory when
notes change. *shortcut: full rebuild on every change; fine for a few thousand notes, switch to incremental
updates above that.*

### 5.2 One question, step by step

1. Save the user message. A new chat's title is its first question cut to 48 characters (no LLM call).
2. **Recall** (no LLM): search notes with the question plus the previous user turn; keep up to 3 above a score
   threshold. Send SSE `memory_used` with their ids and titles.
3. **Condense** (1 LLM call, only when the chat has earlier turns, or the question points back with words such as
   "it", "that paper", "earlier", "yesterday", "last time" — a fixed word list, no LLM): rewrite the question
   into a standalone one, using the last 3 turns (answers cut to 400 characters) and the recalled notes'
   titles and paper ids. Send SSE `rewritten_query`. Recalled notes go nowhere else; the generator never sees them.
4. Run the existing CRAG pipeline on the standalone question, streaming its `node_update` events unchanged.
5. Save the assistant message and send `result`, which now also carries `message_id` and `note_job_id`.
6. Queue the note job (5.3). The UI polls `GET /notes?session_id=…&since=…` every 3 s while a job is pending.

LLM work goes through one worker so only one model call runs at a time. Questions jump ahead of waiting
note jobs; a note call already running is not interrupted (at most about 30 s delay).

### 5.3 The notes agent

Input: the standalone question, the answer, its citations (paper ids and titles), and the 3 most similar
notes (id, title, body, whether the user edited it).

Tools (every write takes `reason`, at most 20 words, stored in `note_events`):

| Tool | Args | Rules |
|---|---|---|
| `search_notes` | `query` | top 5 notes: id, title, first 200 characters |
| `create_note` | `title` (≤ 60 chars), `body` (≤ 600 chars), `paper_ids`, `reason` | `paper_ids` must be a subset of the answer's citations |
| `update_note` | `note_id`, `append` (≤ 400 chars), `reason` | append only; refused for notes the user edited (the agent gets the error and may create instead) |
| `skip` | `reason` | ends the run |

Limits: at most 3 tool calls; the run must end with `create_note`, `update_note` or `skip`, otherwise it is
logged as `failed`. Built as a two-node LangGraph (agent ↔ tools), like the existing pipeline.

Deterministic shortcut (no LLM call): the answer has no citations → `skip` with reason "nothing to note".
This covers the generator's abstain message (`generator.ABSTAIN_MESSAGE`, which has no citations), a failed
generation and an uncited answer.

Prompt rules: a note states only what the answer says, in the source's own verbs (same rule as the generator),
one idea per note, and prefers updating a note on the same paper and topic over creating a near-duplicate.

Failures (timeout, invalid tool call, model error) are logged as `failed` with a label; the answer is untouched;
the UI shows "Couldn't save a note" with a Retry button.

### 5.4 API (new router; `/chat` and `/chat/stream` stay unchanged)

```
POST   /sessions                              → {id}
GET    /sessions                              → [{id, title, updated_at}]
GET    /sessions/{id}                         → session + messages
PATCH  /sessions/{id}            {title}
DELETE /sessions/{id}                         (notes are kept)
POST   /sessions/{id}/messages/stream  {query, paper_ids?, allow_web_search?}
       SSE: memory_used · rewritten_query · node_update · result · error
POST   /messages/{id}/notes/retry
GET    /notes?session_id=&q=&since=
PATCH  /notes/{id}               {title?, body?, pinned?}     (title/body edits set user_edited)
DELETE /notes/{id}
GET    /notes/{id}/events                     → the note's audit trail
GET    /notes/export.md?session_id=           → Markdown with citations
```

### 5.5 Front-end (`web/`)

Stack (from the report, Part 6): Next.js 16 App Router, TypeScript, Tailwind 4 with tokens in `@theme`,
shadcn/ui on Radix, Motion, Lucide, TanStack Query (data and polling), Sonner (toasts), cmdk (⌘K to search
chats and notes), fonts through `next/font`. The app is one interactive page, so it is client components;
Next rewrites `/api/*` to FastAPI on port 8000, so no CORS setup is needed.

Layout (see the mockup): chats on the left, the chat in the middle, notes on the right. Under 900 px the chat
fills the screen and chats and notes open as sheets.

- Chats: New chat, grouped by day, rename and delete from a menu, Notebook link with the note count.
- Chat: user turns; "Used your note …" chips (click to open the note); one ring per stage while it runs;
  the answer in a serif face with citation chips (hover shows the passage); sources line; the notes agent's
  status and decision with its reason.
- Notes: tabs "This chat" and "All notes", search, pin, edit in place (Markdown textarea), delete with an Undo
  toast, the audit trail of a note, Export as Markdown.
- Empty, loading, error, long-text and one-item states exist for every list (report, Part 7, stage 4).

**Tokens (from the approved mockup v5):** ink `#121a2b` page, panel `#172238`, line `#26324d`, paper `#ebe6d9`
text, muted `#8f98ad`; gold only for rings and actions: gold `#f2b631`, gold-hi `#fff0b8`, gold-lo `#7a4a10`,
glow `rgba(255,186,56,.65)`. Radii 6 and 10 px. Instrument Sans for interface text, Newsreader for answers and
notes. The reference implementation of every ring move is `2026-12-06-ring-motion-reference.html` (open it and
press Play); the front-end ports it, it does not re-derive it.

**Ring motion system.** Rings are the only things that move; they always show state.

A ring is a solid gold band: a short cylinder with an outer wall (polished gradient, lit from the upper left),
a darker inner wall, a top face with two grooves and ten tick marks, a bottom face, and a blurred glow
(rings ≥ 40 px). Walls are 12–40 CSS-3D facets (`size / 3.2`, clamped); band height is `max(2.5, 0.17·size)` px,
inner radius 0.8 of the outer. Every fifth outer facet carries a notch so the spin is visible edge-on.

| Ring | Where | Meaning |
|---|---|---|
| Hero stack (5 rings, 130 px, 30 px apart, tilted 74°) | empty chat | waiting; each spins on its axis (5 + 1.3·i s) and a slow wave runs up the stack (bob ±3.5 px, tilt ±4°, 1.7 rad/s, 0.75 rad phase step) |
| Stage ring (22 px) | one per pipeline stage | coin-spin = running; still and glowing = done; dashed empty slot = not started |
| Memory flight | recalled note → question | a note was recalled for this question |
| Note flight | answer → notes panel | the agent saved a note |
| Dock (4 small rings) | composer | the stage rings came home after the answer |
| Small rings | New chat, Notebook, note icons | identity only, static |

Timings, measured from the reference reel and verified on the mockup (±80 ms):

| Move | Timing | Easing |
|---|---|---|
| Charge: the stack tightens to 60 % spacing and brightens 1.5× | 200 ms | cubic in |
| Chain launch: rings leave on a straight line toward the first stage, scale 0.42, spacing 1.4 ring widths | 140 ms each, 33 ms apart | expo out |
| Hold with a 6 px drift; the tether fades over 300 ms | 230 ms | linear |
| Settle: each ring curves (quadratic, 60 px sideways) into its stage slot, its plane following the path | 600 ms each, 100 ms apart | cubic in-out |
| Fold home: stage rings bunch to 11 px spacing and fly into the dock as one move | 870 ms (spacing over the first 370 ms, in-out; travel cubic in) | as stated |
| Note flight to the new card, with a straight tether | 300 ms | expo out |
| Spark burst (16 sparks, 46 px) and ring flash at the card | 800 ms | cubic out |
| Giant ring: grows to 0.95, topples to 78°, fades | 200 + 150 + 400 ms | cubic out, cubic out, linear |
| Memory flight + small burst (8 sparks, 18 px) | 300 ms + 500 ms | expo out |

Flying rings leave a light streak through their last 7 positions (width 0.16 of the drawn ring). Flyers start
off-screen until their first pose, so nothing flashes at the corner.

Implementation: plain CSS 3D transforms driven by one `requestAnimationFrame` tween helper (the mockup's
`tween`), wrapped in React components; the CSS keyframes handle the idle spins. Only `transform`, `opacity` and
`filter` animate; flights never block input. Under `prefers-reduced-motion` nothing spins or flies: tweens jump
to their end, the stack stands still, and state is shown by brightness and an outline.

Quality bar (report, Part 7): Playwright at 375, 768 and 1440 px in the default and reduced-motion modes;
axe with zero serious or critical issues; keyboard-only walkthrough; Vitest for the SSE parser and the
stage-to-ring mapping.

## 6. Evaluation of the notes agent: `src/evaluation/notes_eval.py`

Data: `src/evaluation/notes_sessions.jsonl`, 6 scripted chats of 3–5 turns (about 22 turns) built from
`eval_dataset.json` and `golden.jsonl`:
- consecutive questions on the same paper (should update);
- a repeated question (should skip);
- an unanswerable question (should skip, deterministic);
- follow-ups with "it" / "that paper" (tests condensing and recall);
- a later chat that returns to an earlier paper (tests long-term memory).

Each turn carries the expected action and the key facts (from `ground_truth`).

| Metric | How | LLM? |
|---|---|---|
| Decision accuracy | create / update / skip vs expected, as a confusion matrix | no |
| Note recall | share of key facts found in the notes (`evidence_recall` ≥ 0.5) | no |
| Note precision | share of note sentences supported by the answer (the project's own verifier) | yes, labelled |
| Duplicates | note pairs with cosine > 0.9 | no |
| Memory recall@3 | expected note among recalled notes on follow-up turns | no |
| Follow-up rewrite | the standalone question finds the gold paper at hit@5 | no |
| Cost | tool calls, invalid calls, seconds per turn | no |

Rows: approach B (agent) and approach A (one call) on the same saved answers. Run time: about 45 min end to
end, or about 15 min for notes only, reusing saved answers. Report: `reports/notes_eval.md`.

## 7. Tests (hermetic, no Ollama)

`FakeLLM` scripts tool calls. Covered: abstained answer skips with no LLM call; update refused on a
user-edited note; `paper_ids` outside the citations rejected; the 3-call cap; a run without a final decision
logged as `failed`; failure leaves the answer untouched; session CRUD; condensing skipped on a first question
with no pointing-back words; recall threshold; deleting a chat keeps notes; Markdown export.

## 8. Phases

1. Storage, sessions API, recall and condensing (backend + tests).
2. Notes agent, notes API, evaluation harness and first report.
3. Front-end shell: chats, chat with streaming stages, notes panel (no ring motion yet).
4. Ring motion system, reduced motion, Playwright + axe.
5. Docs: README, interview guide section on memory and the notes agent; remove the Streamlit UI once the new
   one works (Claude's call).

## 9. Open for the owner

- Package installs at build time (npm packages for `web/`, and the report's project skills): asked when reached.

## 10. Left to the builder

Prompt wording, component structure, exact copy, the recall score threshold (tune on the eval chats).
