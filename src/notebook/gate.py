"""One local-model call at a time; questions (0) go ahead of waiting note jobs (1)."""

from __future__ import annotations

import asyncio
import heapq
import itertools
import logging
from contextlib import asynccontextmanager

from starlette.concurrency import run_in_threadpool

from src.config import get_settings
from src.notebook.notes_agent import NoteDecision, build_note_context, run_notes_agent

log = logging.getLogger(__name__)


class LLMGate:
    def __init__(self) -> None:
        self._held = False
        self._waiters: list = []  # heap of (priority, seq, future)
        self._seq = itertools.count()

    @asynccontextmanager
    async def hold(self, priority: int):
        if self._held:
            fut = asyncio.get_running_loop().create_future()
            heapq.heappush(self._waiters, (priority, next(self._seq), fut))
            try:
                await fut  # the releaser hands the gate over, so _held stays True
            except asyncio.CancelledError:
                if fut.done() and not fut.cancelled():
                    self._release()  # we were handed the gate but are leaving
                raise
        else:
            self._held = True
        try:
            yield
        finally:
            self._release()

    def _release(self) -> None:
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(None)
                return
        self._held = False


def _fail(db, message_id: str, reason: str, label: str) -> NoteDecision:
    # Never two rows for one run: the agent may have decided before a late error.
    if db.message_decision(message_id) is None:
        db.add_event(message_id, "failed", reason, label=label)
    return NoteDecision("failed", reason, None, 0, 0, label)


async def run_note_job(db, index, gate: LLMGate, message_id: str, agent=run_notes_agent) -> NoteDecision:
    """Run the notes agent under the gate at priority 1. Never raises."""

    def work() -> NoteDecision:
        return agent(db, build_note_context(db, message_id, index), index)

    try:
        async with gate.hold(1):
            # shortcut: a timed-out thread keeps running (Python can't kill it), so the
            # agent's own late write may land after our failed row; add cancellation if it matters.
            return await asyncio.wait_for(run_in_threadpool(work), get_settings().note_job_timeout_s)
    except asyncio.TimeoutError:
        return _fail(db, message_id, "note job timed out", "timeout")
    except Exception as exc:  # noqa: BLE001 - a note job must never crash the app
        log.exception("note job failed")
        return _fail(db, message_id, f"note job error: {type(exc).__name__}", "internal")
