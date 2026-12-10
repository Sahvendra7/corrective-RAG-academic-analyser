import asyncio

from src.config import get_settings
from src.notebook.gate import LLMGate, run_note_job


def _order(priorities):
    async def main():
        gate, seen = LLMGate(), []

        async def use(name, prio):
            async with gate.hold(prio):
                seen.append(name)

        async with gate.hold(0):
            tasks = []
            for name, prio in priorities:
                tasks.append(asyncio.create_task(use(name, prio)))
                await asyncio.sleep(0)
        await asyncio.gather(*tasks)
        return seen

    return asyncio.run(main())


def test_question_waiting_goes_before_note_job():
    assert _order([("note", 1), ("question", 0)]) == ["question", "note"]


def test_same_priority_is_first_come():
    assert _order([("a", 1), ("b", 1), ("c", 1)]) == ["a", "b", "c"]


def _msg(db):
    s = db.create_session()["id"]
    return db.add_message(s, "assistant", "a", result={"citations": [{"id": 1}]})["id"]


def _run(db, agent):
    return asyncio.run(run_note_job(db, None, LLMGate(), _msg_id(db), agent))


def _msg_id(db):
    return db._test_mid


def _setup(db, monkeypatch):
    db._test_mid = _msg(db)
    monkeypatch.setattr("src.notebook.gate.build_note_context", lambda *a: None)


def test_note_job_timeout_writes_failed(notebook_db, settings_env, monkeypatch):
    import time

    settings_env.setenv("CRAG_NOTE_JOB_TIMEOUT_S", "0.05")
    get_settings.cache_clear()
    _setup(notebook_db, monkeypatch)
    d = _run(notebook_db, lambda *a: time.sleep(0.3))
    assert (d.action, d.label) == ("failed", "timeout")
    ev = notebook_db.message_decision(notebook_db._test_mid)
    assert (ev["action"], ev["label"]) == ("failed", "timeout")


def test_note_job_exception_writes_failed_internal(notebook_db, monkeypatch):
    _setup(notebook_db, monkeypatch)

    def boom(*a):
        raise RuntimeError("x")

    d = _run(notebook_db, boom)
    assert d.label == "internal"
    assert notebook_db.message_decision(notebook_db._test_mid)["label"] == "internal"


def test_exception_after_agent_decision_adds_no_second_row(notebook_db, monkeypatch):
    _setup(notebook_db, monkeypatch)

    def late(db, ctx, index):
        db.add_event(db._test_mid, "skip", "nothing new")
        raise RuntimeError("late")

    _run(notebook_db, late)
    assert notebook_db.message_decision(notebook_db._test_mid)["action"] == "skip"


def test_fail_orphans_marks_interrupted(notebook_db):
    mid = _msg(notebook_db)
    assert notebook_db.fail_orphans() == 1
    assert notebook_db.message_decision(mid)["label"] == "interrupted"
