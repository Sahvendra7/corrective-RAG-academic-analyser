from src.notebook.export import export_markdown


def _note(db, sid=None, mid=None, title="T", body="b", papers=("2401.00001",)):
    return db.create_note(title, body, list(papers), sid, mid)


def test_first_question_titles_the_chat(notebook_db):
    s = notebook_db.create_session()
    content = "q" * 60
    notebook_db.add_message(s["id"], "user", content)
    assert notebook_db.get_session(s["id"])["title"] == content[:48]
    notebook_db.add_message(s["id"], "user", "another question")
    assert notebook_db.get_session(s["id"])["title"] == content[:48]


def test_recent_turns_skips_unanswered_question(notebook_db):
    s = notebook_db.create_session()["id"]
    for role, text in [("user", "u1"), ("assistant", "a1"), ("user", "u2"), ("user", "u3"), ("assistant", "a3")]:
        notebook_db.add_message(s, role, text)
    assert notebook_db.recent_turns(s, 3) == [("u1", "a1"), ("u3", "a3")]


def test_delete_session_keeps_notes(notebook_db):
    s = notebook_db.create_session()["id"]
    m = notebook_db.add_message(s, "assistant", "a")["id"]
    n = _note(notebook_db, s, m)["id"]
    assert notebook_db.delete_session(s) is True
    note = notebook_db.get_note(n)
    assert note["source_session_id"] is None and note["source_message_id"] is None
    assert [x["id"] for x in notebook_db.list_notes()] == [n]
    assert notebook_db.get_message(m) is None


def test_edit_sets_user_edited_but_pin_does_not(notebook_db):
    n = _note(notebook_db)["id"]
    assert notebook_db.edit_note(n, pinned=True)["user_edited"] == 0
    assert notebook_db.edit_note(n, body="x")["user_edited"] == 1


def test_soft_delete_hides_note(notebook_db):
    n = _note(notebook_db)["id"]
    assert notebook_db.delete_note(n) is True
    assert notebook_db.list_notes() == []
    assert notebook_db.get_note(n)["deleted_at"]


def test_list_notes_order_and_filters(notebook_db):
    s1 = notebook_db.create_session()["id"]
    a = _note(notebook_db, s1, None, "a", "plain")["id"]
    b = _note(notebook_db, None, None, "b", "an attack on x")["id"]
    c = _note(notebook_db, None, None, "c", "zzz")["id"]
    notebook_db.edit_note(a, pinned=True)
    assert [n["id"] for n in notebook_db.list_notes()] == [a, c, b]
    assert [n["id"] for n in notebook_db.list_notes(q="ATTACK")] == [b]
    assert [n["id"] for n in notebook_db.list_notes(session_id=s1)] == [a]
    assert notebook_db.list_notes(since="9999") == []


def test_version_increments_on_note_writes(notebook_db):
    v0 = notebook_db.version
    n = _note(notebook_db)["id"]
    notebook_db.append_note(n, "more")
    notebook_db.edit_note(n, title="t2")
    notebook_db.delete_note(n)
    assert notebook_db.version == v0 + 4
    assert notebook_db.get_note(n)["body"] == "b\n\nmore"
    assert notebook_db.get_note(n)["paper_ids"] == ["2401.00001"]


def test_message_decision_is_latest_event(notebook_db):
    s = notebook_db.create_session()["id"]
    m = notebook_db.add_message(s, "assistant", "a")["id"]
    assert notebook_db.message_decision(m) is None
    n = _note(notebook_db, s, m)["id"]
    notebook_db.add_event(m, "create", "new", note_id=n)
    notebook_db.add_event(m, "update", "again", note_id=n)
    assert notebook_db.message_decision(m)["action"] == "update"
    assert [e["action"] for e in notebook_db.note_events(n)] == ["create", "update"]


def test_set_standalone_query(notebook_db):
    s = notebook_db.create_session()["id"]
    m = notebook_db.add_message(s, "user", "q")["id"]
    notebook_db.set_standalone_query(m, "standalone")
    assert notebook_db.get_message(m)["standalone_query"] == "standalone"


def test_fail_orphans_marks_cited_answers_without_events(notebook_db):
    s = notebook_db.create_session()["id"]
    cited = notebook_db.add_message(s, "assistant", "a", result={"citations": [{"id": 1}]})["id"]
    decided = notebook_db.add_message(s, "assistant", "a", result={"citations": [{"id": 1}]})["id"]
    notebook_db.add_message(s, "assistant", "a", result={"citations": []})
    notebook_db.add_event(decided, "skip", "nothing new")
    assert notebook_db.fail_orphans() == 1
    ev = notebook_db.message_decision(cited)
    assert (ev["action"], ev["label"]) == ("failed", "interrupted")
    assert notebook_db.fail_orphans() == 0


def test_export_markdown_links_papers():
    md = export_markdown([{"title": "T", "body": "B", "paper_ids": ["2401.00001"]}])
    assert "## T" in md and "[2401.00001](https://arxiv.org/abs/2401.00001)" in md


def test_append_guard_is_atomic(notebook_db):
    n = notebook_db.create_note("A", "body", [], None, None)
    notebook_db._write_note("UPDATE notes SET user_edited=1 WHERE id=?", (n["id"],))
    assert notebook_db.append_note(n["id"], "x", only_if_unedited=True) is None
    assert notebook_db.get_note(n["id"])["body"] == "body"


def test_note_for_deleted_chat_keeps_no_dangling_source(notebook_db):
    s = notebook_db.create_session()["id"]
    m = notebook_db.add_message(s, "assistant", "a")["id"]
    notebook_db.delete_session(s)
    note = _note(notebook_db, s, m)
    assert note["source_session_id"] is None and note["source_message_id"] is None


def test_restore_note_clears_deleted_at_and_bumps_version(notebook_db):
    n = _note(notebook_db)["id"]
    notebook_db.delete_note(n)
    v = notebook_db.version
    assert notebook_db.restore_note(n)["deleted_at"] is None
    assert notebook_db.version > v and [x["id"] for x in notebook_db.list_notes()] == [n]
    assert notebook_db.restore_note("nope") is None
