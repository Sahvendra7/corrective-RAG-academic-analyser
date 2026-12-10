"""
Notes agent: after an answer, a small tool-using agent decides whether to create a
note, append to one, or skip. One ``note_events`` row is written per run, and no
path raises into the caller.

Tools: search_notes, create_note, update_note, skip. At most MAX_TOOL_CALLS calls;
over-long values are rejected with an error to the model, never truncated; notes
the user edited are never touched (re-checked at write time).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

MAX_TOOL_CALLS = 3
MAX_TITLE, MAX_BODY, MAX_APPEND, MAX_REASON_WORDS = 60, 600, 400, 20

SYSTEM_PROMPT = f"""You keep a research notebook for a user reading arXiv papers.
After each answer, decide: create a note, append to an existing note, or skip.
Rules:
- Write notes in the source's own verbs ("the paper reports", "they show"), never as established fact.
- One idea per note. Title <= {MAX_TITLE} chars, body <= {MAX_BODY}, append <= {MAX_APPEND}.
- Prefer update_note on an existing note about the same paper and topic over a new note.
- If no similar note covers this paper and topic and the answer reports a finding from a cited paper, create_note.
- Skip answers that say the sources do not cover the question.
- Skip chit-chat, answers with no new finding, and anything already noted.
- Use search_notes if the similar notes shown are not enough. You have at most {MAX_TOOL_CALLS} tool calls.
- End with exactly one of create_note, update_note or skip, each with a reason of at most {MAX_REASON_WORDS} words."""


@dataclass
class NoteContext:
    message_id: str
    session_id: str | None
    question: str
    answer: str
    citations: list[dict]
    similar: list[dict] = field(default_factory=list)


@dataclass
class NoteDecision:
    action: Literal["create", "update", "skip", "failed"]
    reason: str
    note_id: str | None
    tool_calls: int
    invalid_calls: int
    label: str | None = None


def build_note_context(db, message_id: str, index) -> NoteContext:
    msg = db.get_message(message_id) or {}
    question = msg.get("standalone_query") or ""
    cites = ((msg.get("result") or {}).get("citations")) or []
    papers = {c["arxiv_id"]: c.get("title", "") for c in cites if c.get("source") == "paper" and c.get("arxiv_id")}
    similar = [
        {"id": n["id"], "title": n["title"], "body": n["body"], "user_edited": n["user_edited"]}
        for n, _ in index.search(question)[:3]
    ]
    return NoteContext(
        message_id=message_id,
        session_id=msg.get("session_id"),
        question=question,
        answer=msg.get("content") or "",
        citations=[{"arxiv_id": a, "title": t} for a, t in papers.items()],
        similar=similar,
    )


class _Rejected(ValueError):
    """A tool refused the call; the message goes back to the model."""


class _SearchArgs(BaseModel):
    query: str


class _CreateArgs(BaseModel):
    title: str
    body: str
    paper_ids: list[str]
    reason: str


class _UpdateArgs(BaseModel):
    note_id: str
    append: str
    reason: str


class _SkipArgs(BaseModel):
    reason: str


class _Choice(BaseModel):
    """Single-call (approach A) output."""

    action: Literal["create", "update", "skip"]
    note_id: str | None = None
    title: str | None = None
    body: str | None = None
    append: str | None = None
    paper_ids: list[str] = Field(default_factory=list)
    reason: str


def _check(value: str, limit: int, what: str) -> None:
    if not value.strip():
        raise _Rejected(f"error: {what} is empty")
    if len(value) > limit:
        raise _Rejected(f"error: {what} is {len(value)} chars, max {limit}; shorten it")


def _check_reason(reason: str) -> None:
    n = len(reason.split())
    if not 0 < n <= MAX_REASON_WORDS:
        raise _Rejected(f"error: reason must be 1-{MAX_REASON_WORDS} words, got {n}")


def _make_tools(db, ctx: NoteContext, index, out: dict) -> dict[str, StructuredTool]:
    """Tool name -> StructuredTool. A final tool that succeeds sets ``out['decision']``."""
    allowed = {c["arxiv_id"] for c in ctx.citations}

    def search_notes(query: str) -> str:
        notes = [n for n, _ in index.search(query, k=5)]
        return "\n".join(f"{n['id']} | {n['title']} | {n['body'][:200]}" for n in notes) or "no matching notes"

    def create_note(title: str, body: str, paper_ids: list[str], reason: str) -> str:
        _check(title, MAX_TITLE, "title")
        _check(body, MAX_BODY, "body")
        _check_reason(reason)
        bad = [p for p in paper_ids if p not in allowed]
        if bad:
            raise _Rejected(f"error: paper_ids {bad} are not cited in this answer; allowed: {sorted(allowed)}")
        note = db.create_note(title, body, list(dict.fromkeys(paper_ids)), ctx.session_id, ctx.message_id)
        out["decision"] = ("create", reason, note["id"])
        return f"created note {note['id']}"

    def update_note(note_id: str, append: str, reason: str) -> str:
        _check(append, MAX_APPEND, "append")
        _check_reason(reason)
        note = db.get_note(note_id)  # re-read: the user may have edited since the context was built
        if note is None or note.get("deleted_at"):
            raise _Rejected("error: note not found")
        if note["user_edited"]:
            raise _Rejected("refused: the user edited this note; create a new note instead")
        if db.append_note(note_id, append, only_if_unedited=True) is None:  # atomic: a concurrent user edit wins
            raise _Rejected("refused: the user edited this note; create a new note instead")
        out["decision"] = ("update", reason, note_id)
        return f"updated note {note_id}"

    def skip(reason: str) -> str:
        _check_reason(reason)
        out["decision"] = ("skip", reason, None)
        return "skipped"

    specs = [
        (search_notes, _SearchArgs, "Search existing notes. Returns id | title | first 200 chars."),
        (create_note, _CreateArgs, "Create a note. paper_ids must be arXiv ids cited in this answer. Final."),
        (update_note, _UpdateArgs, "Append text to an existing note. Final."),
        (skip, _SkipArgs, "Do not write a note. Final."),
    ]
    return {
        f.__name__: StructuredTool.from_function(f, name=f.__name__, description=d, args_schema=s)
        for f, s, d in specs
    }


def _prompt(ctx: NoteContext) -> list:
    sources = "\n".join(f"- {c['arxiv_id']}: {c['title']}" for c in ctx.citations)
    similar = "\n".join(
        f"- {s['id']} | {s['title']} | {s['body'][:200]}" + (" (edited by user)" if s["user_edited"] else "")
        for s in ctx.similar
    ) or "(none)"
    human = (
        f"Question: {ctx.question}\n\nAnswer:\n{ctx.answer}\n\nCited papers:\n{sources}\n\n"
        f"Similar notes (do not update ones marked \"edited by user\"):\n{similar}"
    )
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=human)]


class _State(TypedDict, total=False):
    messages: list
    tool_calls: int
    invalid: int
    done: bool


def _run_graph(tools: dict[str, StructuredTool], out: dict, ctx: NoteContext, llm) -> dict:
    bound = llm.bind_tools(list(tools.values()))

    def agent(state: _State) -> _State:
        reply = bound.invoke(state["messages"])
        if not getattr(reply, "tool_calls", None):
            out["failed"] = "no_decision"
            return {"messages": state["messages"] + [reply], "done": True}
        return {"messages": state["messages"] + [reply]}

    def run_tools(state: _State) -> _State:
        messages, n, bad = list(state["messages"]), state["tool_calls"], state["invalid"]
        for call in messages[-1].tool_calls:
            if n >= MAX_TOOL_CALLS:
                break
            n += 1
            tool = tools.get(call["name"])
            try:
                if tool is None:
                    raise _Rejected(f"error: unknown tool {call['name']!r}")
                args = tool.args_schema.model_validate(call["args"]).model_dump()
                text = tool.func(**args)
            except ValidationError as exc:
                bad, text = bad + 1, f"error: invalid arguments: {exc.errors()[0]['msg']} ({exc.errors()[0]['loc']})"
            except _Rejected as exc:
                bad, text = bad + 1, str(exc)
            messages.append(ToolMessage(content=text, tool_call_id=call["id"]))
            if "decision" in out:
                break
        done = "decision" in out
        if not done and n >= MAX_TOOL_CALLS:
            out["failed"], done = "call_cap", True
        out["calls"], out["bad"] = n, bad  # survive a later model exception
        return {"messages": messages, "tool_calls": n, "invalid": bad, "done": done}

    g = StateGraph(_State)
    g.add_node("agent", agent)
    g.add_node("tools", run_tools)
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", lambda s: END if s.get("done") else "tools")
    g.add_conditional_edges("tools", lambda s: END if s["done"] else "agent")
    return g.compile().invoke(
        {"messages": _prompt(ctx), "tool_calls": 0, "invalid": 0, "done": False},
        {"recursion_limit": 4 * MAX_TOOL_CALLS + 4},
    )


def _finish(db, ctx: NoteContext, d: NoteDecision) -> NoteDecision:
    try:
        db.add_event(ctx.message_id, d.action, d.reason, note_id=d.note_id, label=d.label)
    except Exception:  # never raise into the caller
        logger.exception("could not log notes decision for %s", ctx.message_id)
    return d


def _decide(db, ctx, index, llm, runner: Callable[..., tuple[dict, int, int]]) -> NoteDecision:
    if not ctx.citations:
        return _finish(db, ctx, NoteDecision("skip", "nothing to note", None, 0, 0))
    out: dict = {}
    calls = bad = 0
    try:
        if llm is None:
            from src.pipeline.llm_factory import get_llm

            llm = get_llm()
        tools = _make_tools(db, ctx, index, out)
        calls, bad = runner(tools, out, ctx, llm)
    except Exception as exc:
        logger.exception("notes agent failed for %s", ctx.message_id)
        if "decision" not in out:
            return _finish(db, ctx, NoteDecision("failed", f"{type(exc).__name__}: {exc}"[:200], None, out.get("calls", calls), out.get("bad", bad), "model_error"))
    if "decision" in out:
        action, reason, note_id = out["decision"]
        return _finish(db, ctx, NoteDecision(action, reason, note_id, calls, bad))
    label = out.get("failed", "no_decision")
    return _finish(db, ctx, NoteDecision("failed", label.replace("_", " "), None, calls, bad, label))


def run_notes_agent(db, ctx: NoteContext, index, llm=None) -> NoteDecision:
    def runner(tools, out, ctx, llm):
        final = _run_graph(tools, out, ctx, llm)
        return final["tool_calls"], final["invalid"]

    return _decide(db, ctx, index, llm, runner)


def run_single_call(db, ctx: NoteContext, index, llm=None) -> NoteDecision:
    """Approach A baseline: one structured-output call, then the same validators."""

    def runner(tools, out, ctx, llm):
        choice = llm.with_structured_output(_Choice).invoke(_prompt(ctx))
        c = choice if isinstance(choice, dict) else choice.model_dump()
        args = {
            "create": {"title": c.get("title") or "", "body": c.get("body") or "", "paper_ids": c.get("paper_ids") or [], "reason": c["reason"]},
            "update": {"note_id": c.get("note_id") or "", "append": c.get("append") or "", "reason": c["reason"]},
            "skip": {"reason": c["reason"]},
        }[c["action"]]
        try:
            tools[{"create": "create_note", "update": "update_note", "skip": "skip"}[c["action"]]].func(**args)
        except _Rejected:
            out["failed"] = "rejected"
            return 1, 1
        return 1, 0

    return _decide(db, ctx, index, llm, runner)
