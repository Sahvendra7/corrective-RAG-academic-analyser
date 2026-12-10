"""Notes API: list, edit, pin, delete/restore, events, Markdown export, and note-agent decisions."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from src.api.routes.sessions import _queue_note_job
from src.notebook.export import export_markdown


class NotePatch(BaseModel):
    title: str | None = Field(None, min_length=1, max_length=60)
    body: str | None = Field(None, max_length=4000)
    pinned: bool | None = None


def router() -> APIRouter:
    r = APIRouter()

    def _db(request: Request):
        return request.app.state.db

    def _live_note(request: Request, note_id: str) -> dict[str, Any]:
        note = _db(request).get_note(note_id)
        if note is None or note["deleted_at"]:
            raise HTTPException(status_code=404, detail="Note not found")
        return note

    @r.get("/notes")
    async def list_notes(request: Request, session_id: str | None = None, q: str | None = None, since: str | None = None):
        return _db(request).list_notes(session_id, q, since)

    # Declared before /notes/{note_id} so "export.md" is not read as an id.
    @r.get("/notes/export.md")
    async def export_notes(request: Request, session_id: str | None = None) -> Response:
        return Response(
            export_markdown(_db(request).list_notes(session_id)),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="notes.md"'},
        )

    @r.patch("/notes/{note_id}")
    async def patch_note(request: Request, note_id: str, body: NotePatch) -> dict[str, Any]:
        note = _live_note(request, note_id)
        db = _db(request)
        updated = db.edit_note(note_id, title=body.title, body=body.body, pinned=body.pinned)
        if updated is None:
            raise HTTPException(status_code=404, detail="Note not found")
        if body.title is not None or body.body is not None:
            db.add_event(note["source_message_id"], "update", "edited by you", note_id=note_id, actor="user")
        return updated

    @r.delete("/notes/{note_id}")
    async def delete_note(request: Request, note_id: str) -> dict[str, bool]:
        if not _db(request).delete_note(note_id):
            raise HTTPException(status_code=404, detail="Note not found")
        return {"deleted": True}

    @r.post("/notes/{note_id}/restore")
    async def restore_note(request: Request, note_id: str) -> dict[str, Any]:
        note = _db(request).restore_note(note_id)
        if note is None:
            raise HTTPException(status_code=404, detail="Note not found")
        return note

    @r.get("/notes/{note_id}/events")
    async def note_events(request: Request, note_id: str) -> list[dict[str, Any]]:
        _live_note(request, note_id)
        return _db(request).note_events(note_id)

    @r.get("/messages/{message_id}/note-decision")
    async def note_decision(request: Request, message_id: str) -> dict[str, Any]:
        job = request.app.state.note_jobs.get(message_id)
        if job is not None and not job.done():  # a live job wins over any older event (e.g. a failed one being retried)
            return {"status": "pending", "reason": None, "note_id": None, "label": None}
        event = _db(request).message_decision(message_id)
        if event is None:
            raise HTTPException(status_code=404, detail="No note decision for this message")
        return {"status": event["action"], "reason": event["reason"], "note_id": event["note_id"], "label": event["label"]}

    @r.post("/messages/{message_id}/notes/retry", status_code=202)
    async def retry_note(request: Request, message_id: str) -> dict[str, str]:
        event = _db(request).message_decision(message_id)
        if event is None or event["action"] != "failed" or message_id in request.app.state.note_jobs:
            raise HTTPException(status_code=409, detail="Only a failed note decision can be retried")
        _queue_note_job(request.app, message_id)
        return {"status": "pending"}

    return r
