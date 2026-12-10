import pytest

from src.notebook.notes_agent import build_note_context, run_notes_agent, run_single_call
from src.notebook.recall import NoteIndex
from src.vectorstore.embeddings import HashingEmbedder
from tests.conftest import FakeToolLLM

CITES = [
    {"n": 1, "source": "paper", "arxiv_id": "2401.00001", "title": "CRAG"},
    {"n": 2, "source": "web", "arxiv_id": None, "title": "Blog"},
]


def run_agent(db, ctx, llm):
    return run_notes_agent(db, ctx, NoteIndex(db, HashingEmbedder()), llm)


def run_single(db, ctx, llm):
    return run_single_call(db, ctx, NoteIndex(db, HashingEmbedder()), llm)


@pytest.fixture
def setup(notebook_db):
    db = notebook_db
    s = db.create_session()
    m = db.add_message(s["id"], "assistant", "CRAG grades passages [1].", "what does CRAG do", {"citations": CITES})
    ctx = build_note_context(db, m["id"], NoteIndex(db, HashingEmbedder()))
    return db, ctx


def create(**kw):
    return {"name": "create_note", "args": {"title": "CRAG grader", "body": "The paper reports a grader.", "paper_ids": ["2401.00001"], "reason": "new finding", **kw}}


def skip():
    return {"name": "skip", "args": {"reason": "nothing new"}}


def test_context_keeps_only_paper_citations(setup):
    _, ctx = setup
    assert ctx.citations == [{"arxiv_id": "2401.00001", "title": "CRAG"}]
    assert ctx.question == "what does CRAG do"


def test_uncited_answer_skips_without_llm(notebook_db):
    s = notebook_db.create_session()
    m = notebook_db.add_message(s["id"], "assistant", "hi", "q", {"citations": CITES[1:]})
    llm = FakeToolLLM(script=[])
    d = run_agent(notebook_db, build_note_context(notebook_db, m["id"], NoteIndex(notebook_db, HashingEmbedder())), llm)
    assert (d.action, d.tool_calls, llm.seen) == ("skip", 0, [])
    assert notebook_db.message_decision(m["id"])["action"] == "skip"


def test_create_note_happy_path(setup):
    db, ctx = setup
    d = run_agent(db, ctx, FakeToolLLM(script=[[create()]]))
    assert d.action == "create" and d.tool_calls == 1 and d.invalid_calls == 0
    note = db.get_note(d.note_id)
    assert note["paper_ids"] == ["2401.00001"]
    ev = db.message_decision(ctx.message_id)
    assert (ev["action"], ev["reason"], ev["note_id"]) == ("create", "new finding", d.note_id)


def test_paper_ids_outside_citations_rejected_then_skip(setup):
    db, ctx = setup
    d = run_agent(db, ctx, FakeToolLLM(script=[[create(paper_ids=["9999.00000"])], [skip()]]))
    assert (d.action, d.invalid_calls) == ("skip", 1)
    assert db.list_notes() == []


def test_update_refused_on_user_edited_note_then_create(setup):
    db, ctx = setup
    n = db.create_note("Mine", "b", [], None, None)
    db.edit_note(n["id"], body="mine")
    upd = {"name": "update_note", "args": {"note_id": n["id"], "append": "more", "reason": "same topic"}}
    d = run_agent(db, ctx, FakeToolLLM(script=[[upd], [create()]]))
    assert (d.action, d.invalid_calls, d.tool_calls) == ("create", 1, 2)
    assert db.get_note(n["id"])["body"] == "mine"


def test_update_appends_to_agent_note(setup):
    db, ctx = setup
    n = db.create_note("A", "b", [], None, None)
    upd = {"name": "update_note", "args": {"note_id": n["id"], "append": "more", "reason": "same topic"}}
    d = run_agent(db, ctx, FakeToolLLM(script=[[upd]]))
    assert d.action == "update" and db.get_note(n["id"])["body"].endswith("more")


def test_update_refused_when_user_edits_after_context_built(setup):
    db, ctx = setup
    n = db.create_note("A", "b", [], None, None)
    db.edit_note(n["id"], body="mine")
    upd = {"name": "update_note", "args": {"note_id": n["id"], "append": "more", "reason": "r"}}
    d = run_agent(db, ctx, FakeToolLLM(script=[[upd]]))
    assert d.action == "failed" and db.get_note(n["id"])["body"] == "mine"


def test_malformed_and_unknown_tool_calls_count_toward_cap(setup):
    db, ctx = setup
    script = [[{"name": "delete_all", "args": {}}], [{"name": "create_note", "args": {"title": 5}}], [{"name": "search_notes", "args": {"query": "x"}}]]
    d = run_agent(db, ctx, FakeToolLLM(script=script))
    assert (d.action, d.label, d.tool_calls, d.invalid_calls) == ("failed", "call_cap", 3, 2)


def test_no_tool_call_is_failed_no_decision(setup):
    db, ctx = setup
    d = run_agent(db, ctx, FakeToolLLM(script=[]))
    assert (d.action, d.label) == ("failed", "no_decision")
    assert db.message_decision(ctx.message_id)["label"] == "no_decision"


def test_model_exception_is_failed_and_answer_untouched(setup):
    db, ctx = setup
    d = run_agent(db, ctx, FakeToolLLM(raises=RuntimeError("boom")))
    assert (d.action, d.label) == ("failed", "model_error")
    assert db.get_message(ctx.message_id)["content"] == "CRAG grades passages [1]."


def test_title_over_60_chars_is_rejected_not_truncated(setup):
    db, ctx = setup
    d = run_agent(db, ctx, FakeToolLLM(script=[[create(title="x" * 61)], [skip()]]))
    assert (d.action, d.invalid_calls) == ("skip", 1)
    assert db.list_notes() == []


def test_long_reason_is_rejected(setup):
    db, ctx = setup
    d = run_agent(db, ctx, FakeToolLLM(script=[[create(reason="word " * 21)], [skip()]]))
    assert d.invalid_calls == 1 and db.list_notes() == []


def test_single_call_baseline_creates_note(setup):
    db, ctx = setup
    llm = FakeToolLLM(structured={"action": "create", "title": "T", "body": "B", "paper_ids": ["2401.00001"], "reason": "why"})
    d = run_single(db, ctx, llm)
    assert d.action == "create" and db.get_note(d.note_id)["title"] == "T"


def test_edited_marker_in_prompt_only_for_edited_notes(setup):
    db, _ = setup
    a = db.create_note("CRAG grader edited", "crag grader", [], None, None)
    db.edit_note(a["id"], body="crag grader mine")
    db.create_note("CRAG grader plain", "crag grader", [], None, None)
    ctx = build_note_context(db, _.message_id, NoteIndex(db, HashingEmbedder()))
    llm = FakeToolLLM(script=[[skip()]])
    run_agent(db, ctx, llm)
    lines = {l for l in llm.seen[0][-1].content.splitlines() if l.startswith("- ") and "CRAG grader" in l}
    assert len(lines) == 2
    assert all(l.endswith("(edited by user)") == ("edited" in l.split("|")[1]) for l in lines)


def test_model_error_keeps_tool_counts(setup):
    db, ctx = setup

    class Boom(FakeToolLLM):
        def invoke(self, messages):
            if self.script:
                return super().invoke(messages)
            raise RuntimeError("boom")

    d = run_agent(db, ctx, Boom(script=[[{"name": "search_notes", "args": {"query": "x"}}]]))
    assert (d.label, d.tool_calls) == ("model_error", 1)
