"""SQLite storage for chat sessions, messages, notes and the notes agent's decisions."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

# Notes and note_events reference sessions/messages as plain text (no FK) so deleting a
# chat never cascades into notes or audit history.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user','assistant')),
    content TEXT NOT NULL, standalone_query TEXT, result_json TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL, paper_ids TEXT NOT NULL,
    source_session_id TEXT, source_message_id TEXT,
    pinned INTEGER NOT NULL DEFAULT 0, user_edited INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, deleted_at TEXT);
CREATE TABLE IF NOT EXISTS note_events (
    id TEXT PRIMARY KEY, note_id TEXT, message_id TEXT,
    action TEXT NOT NULL CHECK (action IN ('create','update','skip','failed')),
    reason TEXT NOT NULL, actor TEXT NOT NULL DEFAULT 'agent', label TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_events_message ON note_events(message_id);
CREATE INDEX IF NOT EXISTS idx_events_note ON note_events(note_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _id() -> str:
    return uuid4().hex


class NotebookDB:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self.version = 0  # bumped on every note write
        self._run("PRAGMA foreign_keys=ON")
        with self._lock:
            self._conn.executescript(_SCHEMA)

    def _run(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            with self._conn:
                rows = self._conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def _rowcount(self, sql: str, args: tuple = ()) -> int:
        with self._lock:
            with self._conn:
                return self._conn.execute(sql, args).rowcount

    # ── sessions ──────────────────────────────────────────────────────────────
    def create_session(self, title: str = "New chat") -> dict:
        now = _now()
        s = {"id": _id(), "title": title, "created_at": now, "updated_at": now}
        self._run("INSERT INTO sessions VALUES (:id,:title,:created_at,:updated_at)", s)
        return s

    def list_sessions(self) -> list[dict]:
        return self._run("SELECT * FROM sessions ORDER BY updated_at DESC")

    def get_session(self, id: str) -> dict | None:
        rows = self._run("SELECT * FROM sessions WHERE id=?", (id,))
        if not rows:
            return None
        rows[0]["messages"] = self._messages(id)
        return rows[0]

    def rename_session(self, id: str, title: str) -> bool:
        return self._rowcount("UPDATE sessions SET title=? WHERE id=?", (title, id)) > 0

    def delete_session(self, id: str) -> bool:
        # One transaction: notes lose their source ids and messages go (cascade) together.
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "UPDATE notes SET source_session_id=NULL, source_message_id=NULL WHERE source_session_id=?", (id,)
                )
                return self._conn.execute("DELETE FROM sessions WHERE id=?", (id,)).rowcount > 0

    # ── messages ──────────────────────────────────────────────────────────────
    @staticmethod
    def _message(row: dict) -> dict:
        raw = row.pop("result_json")
        row["result"] = json.loads(raw) if raw else None
        return row

    def _messages(self, session_id: str) -> list[dict]:
        rows = self._run("SELECT * FROM messages WHERE session_id=? ORDER BY rowid", (session_id,))
        return [self._message(r) for r in rows]

    def add_message(self, session_id, role, content, standalone_query=None, result=None) -> dict:
        m_id, now = _id(), _now()
        self._run(
            "INSERT INTO messages VALUES (?,?,?,?,?,?,?)",
            (m_id, session_id, role, content, standalone_query, json.dumps(result) if result is not None else None, now),
        )
        self._run("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))
        if role == "user":
            self._run(
                "UPDATE sessions SET title=? WHERE id=? AND title='New chat'", (content[:48], session_id)
            )
        return self.get_message(m_id)  # type: ignore[return-value]

    def get_message(self, id: str) -> dict | None:
        rows = self._run("SELECT * FROM messages WHERE id=?", (id,))
        return self._message(rows[0]) if rows else None

    def set_standalone_query(self, message_id: str, query: str) -> None:
        self._run("UPDATE messages SET standalone_query=? WHERE id=?", (query, message_id))

    def recent_turns(self, session_id: str, n: int = 3) -> list[tuple[str, str]]:
        turns, pending = [], None
        for m in self._messages(session_id):
            if m["role"] == "user":
                pending = m["content"]
            elif pending is not None:
                turns.append((pending, m["content"]))
                pending = None
        return turns[-n:] if n > 0 else []

    # ── notes ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _note(row: dict) -> dict:
        row["paper_ids"] = json.loads(row["paper_ids"])
        return row

    def _write_note(self, sql: str, args: tuple) -> int:
        with self._lock:
            with self._conn:
                n = self._conn.execute(sql, args).rowcount
            if n:
                self.version += 1
        return n

    def create_note(self, title, body, paper_ids, session_id, message_id) -> dict:
        n_id, now = _id(), _now()
        with self._lock:
            with self._conn:
                # The chat may have been deleted while the note job ran: keep the note, drop the dangling source.
                if not self._conn.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone():
                    session_id = None
                if not self._conn.execute("SELECT 1 FROM messages WHERE id=?", (message_id,)).fetchone():
                    message_id = None
                self._conn.execute(
                    "INSERT INTO notes (id,title,body,paper_ids,source_session_id,source_message_id,created_at,updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (n_id, title, body, json.dumps(list(paper_ids)), session_id, message_id, now, now),
                )
            self.version += 1
        return self.get_note(n_id)  # type: ignore[return-value]

    def append_note(self, note_id: str, text: str, *, only_if_unedited: bool = False) -> dict | None:
        guard = " AND user_edited=0 AND deleted_at IS NULL" if only_if_unedited else ""
        if not self._write_note(
            f"UPDATE notes SET body=body || char(10) || char(10) || ?, updated_at=? WHERE id=?{guard}",
            (text, _now(), note_id),
        ):
            return None
        return self.get_note(note_id)

    def edit_note(self, note_id, *, title=None, body=None, pinned=None) -> dict | None:
        sets, args = [], []
        for col, val in (("title", title), ("body", body)):
            if val is not None:
                sets.append(f"{col}=?")
                args.append(val)
        if title is not None or body is not None:
            sets.append("user_edited=1")
        if pinned is not None:
            sets.append("pinned=?")
            args.append(int(pinned))
        sets.append("updated_at=?")
        args += [_now(), note_id]
        if not self._write_note(f"UPDATE notes SET {', '.join(sets)} WHERE id=?", tuple(args)):
            return None
        return self.get_note(note_id)

    def delete_note(self, note_id: str) -> bool:
        now = _now()
        return self._write_note(
            "UPDATE notes SET deleted_at=?, updated_at=? WHERE id=? AND deleted_at IS NULL", (now, now, note_id)
        ) > 0

    def restore_note(self, note_id: str) -> dict | None:
        self._write_note("UPDATE notes SET deleted_at=NULL, updated_at=? WHERE id=? AND deleted_at IS NOT NULL", (_now(), note_id))
        return self.get_note(note_id)

    def get_note(self, id: str) -> dict | None:
        rows = self._run("SELECT * FROM notes WHERE id=?", (id,))
        return self._note(rows[0]) if rows else None

    def list_notes(self, session_id=None, q=None, since=None) -> list[dict]:
        where, args = ["deleted_at IS NULL"], []
        if session_id:
            where.append("source_session_id=?")
            args.append(session_id)
        if q:
            where.append("(title LIKE ? ESCAPE '\\' OR body LIKE ? ESCAPE '\\')")
            like = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            args += [like, like]
        if since:
            where.append("updated_at > ?")
            args.append(since)
        rows = self._run(f"SELECT * FROM notes WHERE {' AND '.join(where)} ORDER BY pinned DESC, updated_at DESC", tuple(args))
        return [self._note(r) for r in rows]

    # ── events ────────────────────────────────────────────────────────────────
    def add_event(self, message_id, action, reason, note_id=None, actor="agent", label=None) -> dict:
        e_id = _id()
        self._run(
            "INSERT INTO note_events (id,note_id,message_id,action,reason,actor,label,created_at) VALUES (?,?,?,?,?,?,?,?)",
            (e_id, note_id, message_id, action, reason, actor, label, _now()),
        )
        return self._run("SELECT * FROM note_events WHERE id=?", (e_id,))[0]

    def note_events(self, note_id: str) -> list[dict]:
        return self._run("SELECT * FROM note_events WHERE note_id=? ORDER BY rowid", (note_id,))

    def message_decision(self, message_id: str) -> dict | None:
        rows = self._run("SELECT * FROM note_events WHERE message_id=? ORDER BY rowid DESC LIMIT 1", (message_id,))
        return rows[0] if rows else None

    def fail_orphans(self) -> int:
        """Mark cited answers that never got a decision (e.g. a crash mid-job) as failed."""
        rows = self._run(
            "SELECT id, result_json FROM messages WHERE role='assistant' AND result_json IS NOT NULL"
            " AND id NOT IN (SELECT message_id FROM note_events WHERE message_id IS NOT NULL)"
        )
        orphans = [r["id"] for r in rows if json.loads(r["result_json"]).get("citations")]
        for m_id in orphans:
            self.add_event(m_id, "failed", "Interrupted before a decision was recorded", label="interrupted")
        return len(orphans)
