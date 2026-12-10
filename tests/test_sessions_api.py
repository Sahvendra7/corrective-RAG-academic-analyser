"""Chat sessions API: CRUD, the message stream, recall, condensing and note jobs."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from fastapi.testclient import TestClient

from src.api.routes.sessions import message_events
from src.api.server import ChatRequest, create_app
from src.config import get_settings
from src.notebook.notes_agent import NoteDecision
from tests.conftest import keyword_grader
from tests.test_api import events

STANDALONE = "What does the CRAG retrieval evaluator do?"


class StubAgent:
    """Stands in for the notes agent; optionally blocks until released, then creates a note."""

    def __init__(self, block: bool = False):
        self.calls, self.started, self.release = [], threading.Event(), threading.Event()
        if not block:
            self.release.set()

    def __call__(self, db, ctx, index):
        self.calls.append(ctx.message_id)
        self.started.set()
        self.release.wait(5)
        note = db.create_note("Stub note", "body", [], ctx.session_id, ctx.message_id)
        db.add_event(ctx.message_id, "create", "stub", note_id=note["id"])
        return NoteDecision("create", "stub", note["id"], 1, 0)


@pytest.fixture
def app(tiny_store, fake_llm):
    fake_llm.grade_fn = keyword_grader({"retrieval evaluator": "relevant"})
    # The condense prompt has no "Question:" line, so the fake sees an empty question there.
    fake_llm.answer_fn = lambda q, s: "The answer is X [1]." if q else STANDALONE
    return create_app()


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        app.state.note_agent = StubAgent()
        yield c


def _ask(client, sid, query):
    r = client.post(f"/sessions/{sid}/messages/stream", json={"query": query})
    assert r.status_code == 200
    return events(r)


def _wait_jobs(app, timeout=5.0):
    end = time.monotonic() + timeout
    while app.state.note_jobs and time.monotonic() < end:
        time.sleep(0.02)
    assert not app.state.note_jobs


def test_session_crud(client):
    sid = client.post("/sessions").json()["id"]
    assert [s["id"] for s in client.get("/sessions").json()] == [sid]
    assert client.patch(f"/sessions/{sid}", json={"title": "Renamed"}).status_code == 200
    assert client.patch(f"/sessions/{sid}", json={"title": ""}).status_code == 422
    assert client.patch(f"/sessions/{sid}", json={"title": "x" * 81}).status_code == 422
    got = client.get(f"/sessions/{sid}").json()
    assert got["title"] == "Renamed" and got["messages"] == []
    assert client.delete(f"/sessions/{sid}").status_code == 200
    assert client.delete(f"/sessions/{sid}").status_code == 404
    assert client.get(f"/sessions/{sid}").status_code == 404
    assert client.patch(f"/sessions/{sid}", json={"title": "x"}).status_code == 404


def test_first_message_stream_event_order(client, app):
    sid = client.post("/sessions").json()["id"]
    evs = _ask(client, sid, "What does the retrieval evaluator do?")
    kinds = [e["event"] for e in evs]
    assert kinds[0] == "memory_used" and evs[0]["notes"] == []
    assert kinds[-2:] == ["result", "done"] and "rewritten_query" not in kinds
    assert set(kinds[1:-2]) == {"node_update", "answer_draft"}
    result = evs[-2]
    assert result["message_id"] and result["note_job_id"] == result["message_id"]
    _wait_jobs(app)
    assert app.state.note_agent.calls == [result["message_id"]]
    msgs = client.get(f"/sessions/{sid}").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["id"] == result["message_id"] and msgs[1]["result"]["citations"]


def test_follow_up_is_condensed_and_pipeline_gets_standalone_query(client, fake_llm):
    sid = client.post("/sessions").json()["id"]
    _ask(client, sid, "What does the retrieval evaluator do?")
    evs = _ask(client, sid, "And how is it trained?")
    rewritten = [e for e in evs if e["event"] == "rewritten_query"]
    assert [e["query"] for e in rewritten] == [STANDALONE]
    assert any(f"Question: {STANDALONE}" in p for p in fake_llm.prompts)
    msgs = client.get(f"/sessions/{sid}").json()["messages"]
    assert msgs[2]["role"] == "user" and msgs[2]["standalone_query"] == STANDALONE
    assert msgs[3]["standalone_query"] == STANDALONE
    assert msgs[0]["standalone_query"] == "What does the retrieval evaluator do?"


def test_recalled_notes_never_reach_generator(client, app, fake_llm, settings_env):
    settings_env.setenv("CRAG_NOTES_RECALL_MIN_COSINE", "-1")
    get_settings.cache_clear()
    marker = "ZZMARKER-7731"
    note = app.state.db.create_note("Retrieval evaluator", f"retrieval evaluator {marker}", [], None, None)
    sid = client.post("/sessions").json()["id"]
    evs = _ask(client, sid, "What does it say about the retrieval evaluator?")
    assert evs[0]["notes"] == [{"id": note["id"], "title": "Retrieval evaluator"}]
    assert "rewritten_query" in [e["event"] for e in evs]  # "it" triggers condensing with notes
    assert fake_llm.prompts and not any(marker in p for p in fake_llm.prompts)


def test_disconnect_mid_stream_then_next_question_works(client, app):
    sid = client.post("/sessions").json()["id"]

    async def first_then_close():
        gen = message_events(app, sid, ChatRequest(query="What does the retrieval evaluator do?"), "rid")
        first = await gen.__anext__()
        await gen.aclose()
        return first

    assert '"memory_used"' in asyncio.run(first_then_close())
    msgs = client.get(f"/sessions/{sid}").json()["messages"]
    assert [m["role"] for m in msgs] == ["user"]
    evs = _ask(client, sid, "What does the retrieval evaluator do?")
    assert [e["event"] for e in evs][-2:] == ["result", "done"]


def test_delete_chat_while_note_job_runs(client, app):
    agent = app.state.note_agent = StubAgent(block=True)
    sid = client.post("/sessions").json()["id"]
    mid = _ask(client, sid, "What does the retrieval evaluator do?")[-2]["message_id"]
    assert agent.started.wait(5)
    assert client.delete(f"/sessions/{sid}").status_code == 200
    agent.release.set()
    _wait_jobs(app)
    decision = app.state.db.message_decision(mid)
    assert decision["action"] == "create"
    assert app.state.db.get_note(decision["note_id"])["source_session_id"] is None


def test_chat_stream_endpoint_unchanged(client):
    evs = events(client.post("/chat/stream", json={"query": "What does the retrieval evaluator do?"}))
    assert [e["event"] for e in evs][-2:] == ["result", "done"]
    assert all("message_id" not in e and "note_job_id" not in e for e in evs)


def test_unknown_session_stream_is_404(client):
    assert client.post("/sessions/nope/messages/stream", json={"query": "q"}).status_code == 404


def test_db_error_before_pipeline_ends_with_error_and_done(client, app):
    sid = client.post("/sessions").json()["id"]

    def boom(*a, **k):
        raise RuntimeError("chat gone")

    app.state.db.add_message = boom
    evs = _ask(client, sid, "What does the retrieval evaluator do?")
    assert [e["event"] for e in evs] == ["error", "done"] and evs[0]["code"] == "internal"


def test_failure_after_done_sends_no_second_error(client, monkeypatch):
    import src.api.server as server

    async def done_then_boom(*a, **k):
        yield server.sse({"event": "done", "request_id": "x"})
        raise RuntimeError("late failure")

    monkeypatch.setattr(server, "stream_events", done_then_boom)
    sid = client.post("/sessions").json()["id"]
    evs = _ask(client, sid, "What does the retrieval evaluator do?")
    assert [e["event"] for e in evs] == ["memory_used", "done"]


def test_streams_forbid_proxy_compression(client):
    # gzip in a proxy (Next's rewrite, nginx) buffers SSE until the stream ends; no-transform turns it off
    sid = client.post("/sessions").json()["id"]
    for r in (
        client.post(f"/sessions/{sid}/messages/stream", json={"query": STANDALONE}),
        client.post("/chat/stream", json={"query": STANDALONE}),
    ):
        assert "no-transform" in r.headers["cache-control"]
