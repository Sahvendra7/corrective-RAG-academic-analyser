# ruff: noqa: F811 - pytest fixtures imported below are also parameter names
"""Notes API: edits, pin, delete/restore, export, decisions and retry."""

from __future__ import annotations

import time

import pytest

from tests.test_sessions_api import StubAgent, _ask, _wait_jobs, app, client  # noqa: F401 - fixtures


@pytest.fixture
def note(app, client):  # noqa: F811
    s = app.state.db.create_session()
    return app.state.db.create_note("Title", "Body", ["1706.03762"], s["id"], None)


def test_patch_body_sets_user_edited_and_logs_user_event(app, client, note):
    r = client.patch(f"/notes/{note['id']}", json={"body": "Edited", "title": "T2"})
    assert r.status_code == 200 and r.json()["user_edited"] == 1 and r.json()["body"] == "Edited"
    (ev,) = client.get(f"/notes/{note['id']}/events").json()
    assert (ev["actor"], ev["action"], ev["note_id"], ev["message_id"]) == ("user", "update", note["id"], None)


def test_pin_does_not_set_user_edited(client, note):
    r = client.patch(f"/notes/{note['id']}", json={"pinned": True})
    assert r.json()["pinned"] == 1 and r.json()["user_edited"] == 0
    assert client.get(f"/notes/{note['id']}/events").json() == []


def test_delete_then_restore(client, note):
    nid = note["id"]
    assert client.delete(f"/notes/{nid}").status_code == 200
    assert client.get("/notes").json() == []
    assert client.delete(f"/notes/{nid}").status_code == 404
    assert client.patch(f"/notes/{nid}", json={"pinned": True}).status_code == 404
    assert client.post(f"/notes/{nid}/restore").json()["deleted_at"] is None
    assert [n["id"] for n in client.get("/notes").json()] == [nid]
    assert client.post("/notes/nope/restore").status_code == 404


def test_export_md_route_not_shadowed_by_note_id(client, note):
    r = client.get("/notes/export.md")
    assert r.status_code == 200
    assert r.headers["content-type"] == "text/markdown; charset=utf-8"
    assert r.headers["content-disposition"] == 'attachment; filename="notes.md"'
    assert "## Title" in r.text


def test_note_decision_pending_then_done(app, client):
    app.state.note_agent = agent = StubAgent(block=True)
    sid = client.post("/sessions").json()["id"]
    mid = _ask(client, sid, "What does the retrieval evaluator do?")[-2]["message_id"]
    assert agent.started.wait(5)
    assert client.get(f"/messages/{mid}/note-decision").json()["status"] == "pending"
    agent.release.set()
    end = time.monotonic() + 2
    while time.monotonic() < end:
        d = client.get(f"/messages/{mid}/note-decision").json()
        if d["status"] != "pending":
            break
        time.sleep(0.02)
    assert d["status"] == "create" and d["note_id"]
    assert client.get("/messages/unknown/note-decision").status_code == 404


def test_retry_only_after_failure(app, client):
    sid = client.post("/sessions").json()["id"]
    mid = _ask(client, sid, "What does the retrieval evaluator do?")[-2]["message_id"]
    _wait_jobs(app)
    assert client.post(f"/messages/{mid}/notes/retry").status_code == 409
    app.state.db.add_event(mid, "failed", "boom", label="timeout")
    assert client.post(f"/messages/{mid}/notes/retry").status_code == 202
    _wait_jobs(app)
    assert client.get(f"/messages/{mid}/note-decision").json()["status"] == "create"


def test_patch_rejects_title_over_60(client, note):
    assert client.patch(f"/notes/{note['id']}", json={"title": "x" * 61}).status_code == 422
    assert client.patch(f"/notes/{note['id']}", json={"body": "x" * 4001}).status_code == 422


def test_retry_shows_pending_until_new_decision(app, client):
    sid = client.post("/sessions").json()["id"]
    mid = _ask(client, sid, "What does the retrieval evaluator do?")[-2]["message_id"]
    _wait_jobs(app)
    app.state.db.add_event(mid, "failed", "boom", label="timeout")  # the first run failed
    assert client.get(f"/messages/{mid}/note-decision").json()["status"] == "failed"
    app.state.note_agent = agent = StubAgent(block=True)
    assert client.post(f"/messages/{mid}/notes/retry").status_code == 202
    assert agent.started.wait(5)
    assert client.get(f"/messages/{mid}/note-decision").json()["status"] == "pending"
    agent.release.set()
    end = time.monotonic() + 2
    while time.monotonic() < end:
        d = client.get(f"/messages/{mid}/note-decision").json()
        if d["status"] != "pending":
            break
        time.sleep(0.02)
    assert d["status"] == "create"
