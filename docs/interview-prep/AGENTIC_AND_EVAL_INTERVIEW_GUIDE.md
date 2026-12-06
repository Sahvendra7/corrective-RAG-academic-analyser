# Interview guide: RAG evaluation and agentic AI

Written 2026-12-06 for interviews like the AI Agent Engineer Intern role at Lexsi Labs
(AryaXAI): agents that use tools over many steps, evaluation of agents, and transparency.

How to use it:

* Read one part a day. For each question, say the short answer **out loud** before reading it.
* Every good answer has the same shape: **the idea in one sentence → a number from your project
  → the trade-off**. Interviewers stop probing when they hear a real number and a trade-off.
* Numbers marked *(this project)* are yours: they come from `reports/` and the README.
  Numbers for the agent come later (Part 6); until then, answer those from the design.

Contents

1. [Retrieval and RAG basics](#part-1-retrieval-and-rag-basics)
2. [Precision and recall in RAG](#part-2-precision-and-recall-in-rag) ← the question you missed
3. [Evaluating a RAG system](#part-3-evaluating-a-rag-system)
4. [Agents: the basics](#part-4-agents-the-basics)
5. [500 tools without a bloated context](#part-5-500-tools-without-a-bloated-context) ← the other one
6. [Evaluating agents](#part-6-evaluating-agents)
7. [Reliability, safety and transparency](#part-7-reliability-safety-and-transparency)
8. [Questions about your project](#part-8-questions-about-your-project)
9. [One-page cheat sheet](#part-9-one-page-cheat-sheet)

---

## Part 1: Retrieval and RAG basics

**Q1. What is RAG, in one breath?**
The model answers from documents we fetch for each question, instead of only from what it
memorised in training. Fetch (retrieve) → put the passages in the prompt (augment) → answer
(generate). It lets the model use private or recent data and lets us show sources.

**Q2. Why split documents into chunks? How big?**
The search finds passages, not whole papers, and the embedding model reads a limited number of
tokens. Too big: one vector blurs many topics and the end of the chunk is never embedded. Too
small: a chunk loses its context. *This project:* chunks of at most 170 words with 30 words of
overlap, never crossing a section boundary, and the bibliography is skipped. The old version had
535-word chunks; most of each was cut off by the embedding model's 256-token window.

**Q3. What is an embedding, and why cosine similarity?**
An embedding turns text into a list of numbers (a vector) so that texts with similar meaning
end up close together. Cosine similarity measures the angle between two vectors. If every vector
is scaled to length 1, cosine similarity equals the plain dot product, which is what FAISS
`IndexFlatIP` computes. *This project:* 384-number vectors from `bge-small-en-v1.5`.

**Q4. Dense vs sparse (keyword) retrieval?**
* **Dense** (embeddings) understands meaning: "car" finds "automobile". It is weak on exact
  strings: dataset names (QM9), acronyms, version numbers.
* **Sparse** (TF-IDF, BM25) counts shared words, weighted by how rare they are. Great on exact
  terms, blind to synonyms.
* **Hybrid** runs both and merges the two ranked lists.

**Q5. How do you merge two ranked lists? (Reciprocal Rank Fusion)**
Each document gets `1 / (60 + its rank)` from each list, and the scores are added. A document
near the top of both lists wins. It uses **only ranks**, so you never have to make a cosine score
and a TF-IDF score comparable. The 60 stops the very top rank from dominating.
*This project:* hybrid search lifted "right paper ranked first" from 0.745 to 0.824, and
"evidence in the top 5" from 0.504 to 0.592; with bge-small, 0.843 and 0.651.

**Q6. Exact or approximate nearest-neighbour search?**
Exact (`IndexFlatIP`) compares the query with every vector. With 26,747 vectors that takes about
5 ms, so approximation (HNSW, IVF) would add error for no gain. Switch to approximate search at
millions of vectors, and measure the recall you lose.

**Q7. What is Corrective RAG?**
Plain RAG trusts whatever the search returns. CRAG adds a **grader** that judges the passages:
if they are relevant, answer; if they are unclear, rewrite the question and search again; if they
are irrelevant, search the web; if nothing works, say "not found". *This project* adds a
**verifier** after the answer that lists claims the sources don't support, and one rewrite of
the answer when it finds some.

---

## Part 2: Precision and recall in RAG

This is the part to know cold. Start from the general definitions, then place them at each stage.

### The two definitions

Imagine 5 passages retrieved, and the corpus holds 3 passages that really answer the question.
2 of the 5 retrieved are among those 3.

* **Precision** = of what I picked, how much was right? → 2 / 5 = **0.40**
* **Recall** = of what was right, how much did I pick? → 2 / 3 = **0.67**

Memory trick: **P**recision is about what you **P**icked; **R**ecall is about what you
**R**eally needed.

They pull against each other. Retrieve more passages (bigger k) and recall goes up (more chances
to catch the right ones) but precision goes down (more junk). **F1** combines them:
`2 × P × R / (P + R)` = 2 × 0.40 × 0.67 / 1.07 ≈ 0.50.

### Where they appear in a RAG system

| Stage | Precision asks | Recall asks | This project |
|---|---|---|---|
| **Retrieval** | Of the top k passages, how many are relevant? (precision@k) | Did the relevant passages make it into the top k? (recall@k, hit@k) | Evidence recall@5: 0.504 → **0.651**; right paper ranked first (hit@1): 0.745 → **0.843** |
| **Grading / filtering** | Of the passages the grader kept, how many deserved it? | Of the good passages, how many did the grader keep? | Grader kept **100 %** of answer-holding passages (recall) and let **4 %** of wrong-paper passages through (a precision error) |
| **Answer (citations)** | Of the sources the answer cites, how many are right? | Did the answer cite the sources it needed? | Citation precision 0.73 → **0.96**; gold paper cited 0.75 → **1.00** |
| **Answer (claims)** | Of the answer's claims, how many are supported by the sources? (this is *faithfulness*) | Does the answer cover everything the reference answer says? | Verifier flags; regenerate-once cut flags 4/12 → 2/12 |

### Ranking metrics you may be asked about

* **hit@k**: 1 if at least one relevant item is in the top k. Easy to read.
* **MRR** (mean reciprocal rank): 1 / rank of the first relevant item, averaged. Rank 1 → 1.0,
  rank 2 → 0.5. Rewards putting the right thing first. *This project:* 0.778 → 0.894.
* **nDCG**: like precision, but items lower in the list count less, and items can be partly
  relevant. Use it when relevance has grades.

### The RAGAS names (common in interviews)

* **Context precision**: are the relevant passages ranked near the top?
* **Context recall**: does the retrieved context contain everything the reference answer needs?
* **Faithfulness**: are the answer's claims supported by the retrieved context?
* **Answer relevancy**: does the answer address the question?

### The trade-off story (say this)

"Raising top_k improves recall but adds noise, and noise hurts the generator: it cites wrong
papers and pads the answer. So I keep k at 5, use hybrid search to raise recall *without* raising
k, and use the grader to win precision back. I measured each part separately: retrieval recall on
a 51-question benchmark, grader precision and recall on its own benchmark, and citation precision
end to end."

### Practice questions

1. *Your recall@5 is high but answers are still wrong. Where do you look?* → Generation or
   filtering: maybe the grader drops the good passage, or the model ignores it. Check the grader's
   recall and the answer's faithfulness separately.
2. *How do you know which passages are "relevant" without a human?* → Ours: each benchmark
   question was written from a known passage, so we check overlap of 5-word sequences with that
   gold passage (evidence recall). Weakness: questions written from the text favour keyword search.
3. *Why not just measure the final answer?* → Because when it fails you can't tell which stage
   failed. Stage metrics localise the problem; end-to-end metrics confirm the user sees the gain.

---

## Part 3: Evaluating a RAG system

**Q1. How did you evaluate it?** *(this project)*
Three layers, none needs an LLM judge:
1. **Retrieval benchmark**: 51 questions, each with its source paper and passage; hit@k, MRR,
   evidence recall@k.
2. **Grader benchmark**: the real grader on 26 questions; recall on answer-holding passages,
   acceptance of wrong-paper passages, acceptance on unanswerable questions, seconds and tokens
   per call.
3. **End-to-end golden set**: 12 answerable questions with their gold paper and 6 that the corpus
   cannot answer (World Cup winner, a fake paper). Scored by rules: answered? abstained correctly?
   citation precision? gold paper cited? flagged? seconds per step.

**Q2. Why include unanswerable questions?**
A RAG system that answers everything looks great on answerable questions and is dangerous in use.
Abstention accuracy catches that. *This project:* it went 5/6 → 3/6 after better retrieval (the
answers were built from off-topic passages and said "not found" anyway), then 6/6 after a policy
fix that also saves two LLM calls.

**Q3. LLM-as-judge: pros and problems?**
Pros: scores open-ended answers, cheap at scale. Problems: the judge has its own biases (prefers
long answers, its own style), results vary between runs, and a judge from the same model family
as the generator grades its own homework. Use it with a rubric, check it against human labels on
a sample, and prefer rule-based checks where they exist.

**Q4. How do you know a change really helped and isn't noise?**
Run the baseline and the change on the same questions; look at which rows changed, not only the
average. With 12 questions, one or two flips can be chance: *this project's* verifier flag count
moved by 2–4 between runs of the same answers. More questions, repeated runs, and paired
comparisons fix that.

**Q5. Tell me about a change your evaluation rejected.** *(this project — strong answer)*
"I asked the grader to write a short reason before its grade, because the same idea fixed my
verifier. The grader benchmark showed it got slower (27.6 → 30.3 s per call), the output didn't
shrink (294 → 284 tokens) and it accepted more wrong-paper passages (4 % → 8 %). So I kept the old
version. The same idea can help one component and hurt another; that's why each change is measured."

**Q6. Offline vs online evaluation?**
Offline: fixed test sets before release (what this project does). Online: real users: thumbs
up/down, how often people click citations, how often they rephrase. Offline catches regressions;
online tells you whether it matters to users.

---

## Part 4: Agents: the basics

**Q1. What makes something an agent and not a workflow?**
In a **workflow**, the developer fixes the steps in code: retrieve → grade → answer. In an
**agent**, the model decides the next step at run time: which tool to call, with what arguments,
and when it is done. *This project's* CRAG pipeline is a workflow with a loop; the research agent
(Part 6) is an agent. Good answer: "Use a workflow when the steps are known; use an agent when
the path depends on what you find."

**Q2. How does tool calling actually work?**
1. You describe each tool to the model: a name, a description and a JSON schema for its arguments.
2. The model replies with a structured request: "call `search_papers` with `{query: ...}`".
3. **Your code** runs the tool (the model never runs code itself) and sends the result back.
4. Repeat until the model answers instead of calling a tool.

**Q3. What is ReAct?**
Reason + Act: the model alternates thinking about what it knows, calling a tool, and reading the
result (an "observation"). It's the basic agent loop. Its weaknesses: it can loop, wander, or
stop too early, so it needs a step limit and evaluation of its path.

**Q4. Planning: what options exist?**
* **ReAct**: decide one step at a time. Flexible, can wander.
* **Plan-and-execute**: write a plan first, then run it, re-planning if something fails. Better for
  long tasks, costs extra LLM calls.
* **Multi-agent**: specialised agents (researcher, critic) coordinated by a supervisor. Useful when
  sub-tasks need different tools or context; harder to debug and evaluate.

**Q5. What kinds of memory does an agent have?**
* **Working memory**: the current conversation and tool results, inside the context window.
* **Scratchpad**: notes the agent writes for itself during a task.
* **Long-term memory**: facts saved across sessions, usually retrieved like RAG.
The hard part is deciding what to keep in the context and what to store and fetch later.

**Q6. How does an agent know when to stop?**
It answers instead of calling a tool, or calls a `finish` tool. Always add hard limits too:
maximum steps, a time budget, and detection of repeated identical calls. *This project* already
bounds its loops (rewrites ≤ 2, regenerations ≤ 1, half the request time) and passes a recursion
limit so a routing bug fails loudly instead of looping.

**Q7. Human in the loop: when and how?**
Before any action with side effects (sending, writing, paying, deleting) or low confidence, pause
and ask a person. In LangGraph this is an **interrupt**: the graph saves its state, waits for
approval, then resumes.

**Q8. When should you NOT use an agent?**
When the steps are known, latency matters, or mistakes are costly. Agents are slower (one LLM
call per step), less predictable and harder to test. *This project:* on a local 9B model each
step costs 10–30 s, so a 6-step agent takes minutes; the fixed pipeline answers in about 80 s.

---

## Part 5: 500 tools without a bloated context

### The problem

Every tool's name, description and argument schema goes into the prompt. A typical tool costs
80–150 tokens, so 500 tools cost roughly **40,000–75,000 tokens on every step**. That causes:

1. **Cost and latency**: the model re-reads all of it on every call.
2. **Worse choices**: with many similar tools (`search_papers`, `search_patents`,
   `search_news`), models pick the wrong one more often.
3. **It may not fit**: *this project* runs the model with an 8,192-token context window to fit in
   16 GB of memory; 500 tools simply don't fit.
4. **Less room for evidence**: tokens spent on tool descriptions can't hold retrieved passages.

### The solutions (from simplest)

1. **Tool retrieval** (the main answer): treat the tool catalogue as a corpus. Embed each tool's
   description, retrieve the top 5–10 tools for the current task, and show only those. It's RAG
   for tools, and the same precision/recall thinking applies: **tool recall@k** = was the needed
   tool in the shortlist?
2. **Let the agent search for tools**: give it one `find_tools(query)` tool; it loads tool
   definitions only when it needs them. This is how MCP clients with many servers, and coding
   agents, keep their context small.
3. **Hierarchy / routing**: group tools (papers, CRM, finance); first pick a group, then a tool.
4. **Sub-agents**: each specialist agent gets its own small toolset; a supervisor delegates.
5. **Shorter descriptions and good names**: clear, distinct names reduce confusion and tokens.
6. **Prompt caching**: if the tool list is fixed, providers can cache it so it isn't re-processed
   each call. Cheaper, but it doesn't fix confusion between similar tools.

### What to say

"I'd retrieve tools like documents. I'd measure tool recall@k, so I know the right tool is in the
shortlist, and task success and prompt tokens as the catalogue grows. If the agent needs tools it
didn't expect, I'd give it a `find_tools` tool so it can fetch more. I ran this experiment at 10,
100 and 500 tools: …" ← fill in from Part 6 once the experiment runs.

### Related: managing the context window in long tasks

* **Truncate tool outputs**: keep the useful part and an id to fetch the rest.
* **Summarise or compact old steps** when the conversation grows.
* **Store, then retrieve**: put notes and earlier results in memory, fetch them when needed.
* **Lost in the middle**: models use information at the start and end of a long context better
  than in the middle, so long contexts aren't free even when they fit.

---

## Part 6: Evaluating agents

An agent can reach the right answer by a bad path (ten wasted calls) or fail despite a good
path (one bad argument). So measure both the **outcome** and the **trajectory** (the path).

**Outcome metrics**
* **Task success rate**: did it complete the task? Check with rules where possible (cited the
  required papers, abstained when it should).
* **pass@k vs pass^k**: pass@k = at least one of k tries succeeds (fine for coding with retries);
  pass^k = all k tries succeed (what you need for reliability). An agent at 80 % success has
  pass^3 ≈ 0.8³ ≈ 0.51.
* **Cost and latency**: steps, tokens and seconds per task.

**Trajectory metrics**
* **Tool-selection recall**: of the tools the task needed, how many did it call?
* **Tool-call precision**: of its calls, how many were useful?
* **Invalid calls**: unknown tool names, arguments that fail the schema.
* **Efficiency**: steps compared with a reasonable minimum; repeated identical calls (loops).

**Failure taxonomy** (label every failed task with one cause, then count):
wrong tool · right tool, wrong arguments · stopped too early · looped / ran out of steps ·
ignored the evidence it fetched · hallucinated a tool or a citation · should have abstained.
Counting causes tells you what to fix next; a single success rate doesn't.

**How to build an agent benchmark**
1. Write tasks with known requirements: which papers must be cited, which tools are needed, and
   whether it should abstain.
2. Keep the environment fixed (same index, same tool outputs) so runs are comparable.
3. Log every step: tool, arguments, result size, tokens, time.
4. Score with rules first; use an LLM judge only for what rules can't check, and check the judge.
5. Re-run important comparisons several times; report the spread, not one number.

**Practice question**: *Your agent's success rate went up but users complain it's slow. What do
you report?* → Success **and** cost per task together (steps, tokens, seconds), plus pass^k for
reliability. A change that adds 30 % success at 5× the cost may not be worth it.

---

## Part 7: Reliability, safety and transparency

Lexsi Labs lists transparency, auditability, robustness and controllability as first-class.
Map each to something concrete:

* **Transparency / auditability**: *this project* logs a trace entry per step (node, time,
  detail); citations are rendered from passage metadata, not written by the model, so a source
  can't be invented.
* **Robustness**:
  * every loop is bounded;
  * a failed LLM call degrades to a warning instead of a crash;
  * a hard deadline on each LLM call. **Story:** "the client timeout was per read, so a model
    streaming tokens slowly under memory pressure never timed out. One call ran 85 minutes. I
    added a transport-level deadline that closes the stream, and Ollama stops generating."
* **Controllability**: every behaviour has a setting (`CRAG_MAX_REWRITES`,
  `CRAG_MAX_REGENERATIONS`, `CRAG_HYBRID_SEARCH`) with a measured default.
* **Prompt injection**: retrieved text is untrusted. It's wrapped in `<source>` tags and the
  prompt says to ignore instructions inside. For an agent, add tool allowlists, argument
  validation and approval before side effects; never let retrieved text choose a tool by itself.
* **Structured output order** *(this project)*: the model writes JSON fields in order, so a
  verdict written first can't depend on reasoning written after it. Moving the verdict last fixed
  false hallucination flags.

---

## Part 8: Questions about your project

**"Walk me through what happens when I ask a question."**
Hybrid search finds 5 passages → one LLM call grades them all → relevant: answer; unclear:
rewrite the question and search again (at most twice); nothing relevant: web search, or say "not
found" → the answer cites passages by number → a verifier lists unsupported claims → if it finds
some, the answer is rewritten once without them → the response carries citations, a trace and
warnings.

**"What was the hardest bug?"**
Pick one and tell it as *symptom → diagnosis → fix → number*:
* *False hallucination flags*: the verifier gave its verdict before listing claims → reordered
  the schema → real overclaims only.
* *Unanswerable questions "answered"*: the grader benchmark showed the grader was fine; the
  evidence policy answered from off-topic passages → abstain without an LLM call → 6/6 declined,
  p50 101 → 83 s.
* *The 85-minute hang*: see Part 7.

**"Why a local model?"**
No API cost, data stays on the machine, and it forces efficiency: at about 12 tokens per second,
output tokens dominate time, which is why the grader grades all passages in one call. Trade-off:
slower and weaker than hosted models, so the pipeline needs more checks.

**"Why LangGraph?"**
The pipeline is a state machine with loops and conditional routing. LangGraph makes the graph
explicit, bounds it with a recursion limit, and supports interrupts for human approval and
checkpointing, which the agent needs.

**"What would you do next?"**
"Make it agentic and measure the agent: a research agent that chooses tools over the papers,
tool retrieval for large tool catalogues with a scaling experiment, trajectory evaluation with a
failure taxonomy, and human approval before side effects." (This is the plan in
`docs/superpowers/specs/2026-12-06-research-agent-design.md`.)

**"What are its limits?"**
Small test sets (18 golden, 51 retrieval questions); retrieval questions were written from the
chunks, which favours keyword search; the verifier is a 9B model whose flags vary between runs;
the agent part isn't built yet.

---

## Part 9: One-page cheat sheet

* **Precision** = right among picked. **Recall** = picked among right. Bigger k → recall ↑, precision ↓.
* **hit@k**: any right item in top k. **MRR**: 1 / rank of first right item. **F1**: balance of P and R.
* **RAGAS**: context precision, context recall, faithfulness, answer relevancy.
* **RRF**: sum of 1 / (60 + rank) across lists; ranks only, no score calibration.
* **Agent vs workflow**: the model chooses the next step vs the code does.
* **Tool calling**: schema in → structured call out → your code runs it → result back.
* **500 tools**: retrieve tools like documents; measure tool recall@k; `find_tools` for on-demand loading.
* **Agent evaluation**: outcome (success, pass^k, cost) + trajectory (tool recall, invalid calls,
  loops) + failure taxonomy.
* **Your numbers**: hit@1 0.745 → 0.843 · evidence recall@5 0.504 → 0.651 · citation precision
  0.73 → 0.96 · gold paper cited 0.75 → 1.00 · unanswerable declined 6/6 · grader recall 1.0, 4 %
  wrong-paper accepted · p50 83 s on a 16 GB M4.
* **Your stories**: verdict-last schema · rejected reason-first grader · abstention leak found by
  the grader benchmark · 85-minute hang and the transport deadline.

---

## Part 10: Memory and the notes agent (the research notebook)

**Q1. Short-term vs long-term memory in this project?**
* **Short-term** is the chat: the last few turns of a session (`recent_turns`). It is used only to
  turn a follow-up ("and on which dataset?") into a standalone query (`condense`), so retrieval
  never sees "it" or "that paper".
* **Long-term** is the notebook: notes stored in SQLite and embedded with the same model as the
  papers. Before each question the top notes are recalled (cosine ≥ 0.55) and shown to the user
  (`memory_used`) and to the condenser. Notes outlive the chat they came from.

**Q2. What can the notes agent do, and what stops it from doing damage?**
Four tools: `search_notes`, `create_note`, `update_note` (append only, never rewrite) and `skip`.
Limits are enforced in code, not in the prompt: at most 3 tool calls, title ≤ 60 chars, body ≤ 600,
append ≤ 400, a reason of 1–20 words on every write. A call that breaks a limit is rejected with an
error the model can read and retry; running out of calls ends in `failed`, not in a half-written
note. It runs after the answer is shown, in the background, so a slow or failed decision never
delays the user.

**Q3. How does a user trust or correct it?**
Every decision is visible ("Added to “X”: reason", "No note: reason"). Every change is an event in
`note_events` (created/updated by the agent or edited by the user, with the reason and the message
it came from), shown as the note's history. Users can pin, edit, delete (with undo) and export.
User edits always win: the agent never rewrites a note and refuses to append to one the user has
edited (checked atomically). A note may only cite papers the answer cited.

**Q4. How do you evaluate a memory-writing agent?**
Script conversations where you know the right action per turn (create, update or skip) and the
facts a good note should hold, then measure:
* **decision accuracy / confusion matrix**: did it create, update or skip when it should?
* **note recall** (key facts present) and **note precision** (notes supported by the sources,
  checked with the same grounding check as answers);
* **duplicates** (near-identical notes, cosine > 0.9);
* **memory recall@3**: when a later turn needs an earlier paper, is it in the top-3 recalled notes?
* **rewrite hit@5**: does the condensed follow-up retrieve the gold paper?
* **cost**: tool calls, rejected calls and seconds per turn.
Compare against a baseline (here, a single structured call), on identical answers so only the
decision differs.

**Q5. How do you read this project's numbers?**
On qwen3.5:9b, neither approach is good: decision accuracy 0.29 (agent) vs 0.33 (single call). The
interesting part is *how* they fail. The agent is cautious (most misses are skips), writes half as
many notes and has some memory recall (0.20 vs 0.00); the single call over-creates and never
updates. Accuracy rises to 0.38 for both when you only count turns whose answer cites the gold
paper, so part of the error is upstream (a weak answer gives the agent nothing to note). Note recall
is 0 for both because the 5-gram overlap metric is too strict for paraphrased notes: a metric
problem to fix before drawing conclusions. 21 turns and one run is a small sample; say so.

**Q6. What would you improve next?**
A larger model or few-shot examples for the decision, a softer note-recall metric (embedding or
LLM-judged with a check on a sample), keeping the condenser from pulling in note titles from other
chats, and more scripted chats so differences are measurable.
