"""
Chat sessions: CRUD and the message stream.

``POST /sessions/{id}/messages/stream`` saves the question, recalls notes
(``memory_used``), condenses a follow-up into a standalone query
(``rewritten_query``), runs the pipeline exactly like ``/chat/stream``, saves
the answer and queues a background notes-agent job. Recalled notes only reach
the condense prompt; they are never evidence for the generator.
"""

import asyncio
import contextlib
import logging
import uuid
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.config import get_settings
from src.notebook.condense import condense, needs_condense
from src.notebook.gate import run_note_job
from src.notebook.recall import NoteIndex
from src.pipeline.llm_factory import get_llm
from src.pipeline.nodes.retriever import get_store
from src.pipeline.state import create_initial_state

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from src.api.server import ChatRequest


class RenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)


def note_index(app: FastAPI) -> NoteIndex:
    """Blocking (may load the store); call from the threadpool."""
    if app.state.note_index is None:
        app.state.note_index = NoteIndex(app.state.db, get_store().embedder)
    return app.state.note_index


def _condense(question: str, turns: list, notes: list[dict]) -> str:
    try:
        llm = get_llm()
    except Exception:  # noqa: BLE001 - the pipeline reports a missing model with its own error code
        return question
    return condense(question, turns, notes, llm)


async def _note_job(app: FastAPI, message_id: str) -> None:
    db = app.state.db
    try:
        index = await run_in_threadpool(note_index, app)
    except Exception:  # noqa: BLE001 - a note job must never crash the app
        logger.exception("note index unavailable")
        db.add_event(message_id, "failed", "note index unavailable", label="internal")
        return
    await run_note_job(db, index, app.state.gate, message_id, agent=app.state.note_agent)


def _queue_note_job(app: FastAPI, message_id: str) -> None:
    jobs: dict[str, asyncio.Task] = app.state.note_jobs
    task = asyncio.ensure_future(_note_job(app, message_id))
    jobs[message_id] = task
    task.add_done_callback(lambda _: jobs.pop(message_id, None))


async def message_events(app: FastAPI, session_id: str, body: "ChatRequest", request_id: str) -> AsyncIterator[str]:
    from src.api.server import serialise_result, sse, stream_events  # server imports this module

    db, gate = app.state.db, app.state.gate
    ended = False  # stream_events sends its own error/done; never send a second pair
    try:
        history = (db.get_session(session_id) or {}).get("messages", [])
        previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), None)
        turns = db.recent_turns(session_id)
        user = db.add_message(session_id, "user", body.query, standalone_query=body.query)

        try:
            notes = await run_in_threadpool(
                lambda: note_index(app).recall(body.query, previous, get_settings().notes_recall_min_cosine)
            )
        except Exception:  # noqa: BLE001 - memory is optional; answer without it
            logger.exception("note recall failed")
            notes = []
        yield sse(
            {"event": "memory_used", "notes": [{"id": n["id"], "title": n["title"]} for n in notes], "request_id": request_id}
        )

        query = body.query
        if needs_condense(query, bool(turns)):
            async with gate.hold(0):
                query = await run_in_threadpool(_condense, body.query, turns, notes)
            if query != body.query:
                db.set_standalone_query(user["id"], query)
            yield sse({"event": "rewritten_query", "query": query, "request_id": request_id})

        def finish(final: dict[str, Any]) -> dict[str, Any]:
            result = serialise_result(final)
            msg = db.add_message(session_id, "assistant", result["answer"], standalone_query=query, result=result)
            _queue_note_job(app, msg["id"])
            return {"message_id": msg["id"], "note_job_id": msg["id"]}

        state = create_initial_state(query, body.paper_ids, body.allow_web_search)
        async with gate.hold(0):
            async with contextlib.aclosing(
                stream_events(app.state.graph, state, app.state.slots, request_id, finish=finish)
            ) as events:
                async for chunk in events:
                    ended = ended or chunk.startswith('data: {"event": "done"')
                    yield chunk
    except Exception:  # noqa: BLE001 - e.g. the chat was deleted mid-request; never end the stream silently
        logger.exception("message stream failed")
        if ended:
            return
        yield sse({"event": "error", "code": "internal", "message": "An internal error occurred. Please try again."})
        yield sse({"event": "done", "request_id": request_id})


def router(limiter, admit: Callable[[Request], Any], graph: Callable[[Request], Any]) -> APIRouter:
    from src.api.server import ChatRequest  # server imports this module

    r = APIRouter()

    def _db(request: Request):
        return request.app.state.db

    @r.post("/sessions")
    async def create_session(request: Request) -> dict[str, Any]:
        return _db(request).create_session()

    @r.get("/sessions")
    async def list_sessions(request: Request) -> list[dict[str, Any]]:
        return _db(request).list_sessions()

    @r.get("/sessions/{session_id}")
    async def get_session(request: Request, session_id: str) -> dict[str, Any]:
        session = _db(request).get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        return session

    @r.patch("/sessions/{session_id}")
    async def rename_session(request: Request, session_id: str, body: RenameRequest) -> dict[str, Any]:
        if not _db(request).rename_session(session_id, body.title):
            raise HTTPException(status_code=404, detail="Chat not found")
        return {"id": session_id, "title": body.title}

    @r.delete("/sessions/{session_id}")
    async def delete_session(request: Request, session_id: str) -> dict[str, bool]:
        if not _db(request).delete_session(session_id):
            raise HTTPException(status_code=404, detail="Chat not found")
        return {"deleted": True}

    @r.post("/sessions/{session_id}/messages/stream")
    @limiter.limit(lambda: get_settings().rate_limit)
    async def message_stream(request: Request, session_id: str, body: ChatRequest) -> StreamingResponse:
        graph(request)
        admit(request)
        if _db(request).get_session(session_id) is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        return StreamingResponse(
            message_events(request.app, session_id, body, request_id=uuid.uuid4().hex[:12]),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    return r
