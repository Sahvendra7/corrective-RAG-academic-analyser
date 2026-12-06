"""Rewrite a follow-up question into a standalone one before the RAG pipeline runs."""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_settings
from src.pipeline.llm_factory import response_text

logger = logging.getLogger(__name__)

POINTING_BACK: tuple[str, ...] = (
    "it", "its", "they", "them", "this paper", "that paper", "the paper", "same paper",
    "first paper", "second paper", "earlier", "previous", "above", "yesterday", "last time",
)
_POINTING_RE = re.compile(r"\b(?:" + "|".join(map(re.escape, POINTING_BACK)) + r")\b", re.I)

_SYSTEM = (
    "Rewrite the user's follow-up question as one standalone question that can be understood "
    "without the conversation. Resolve pronouns and references using the turns and note titles. "
    "Reply with the question only."
)


def needs_condense(question: str, has_history: bool) -> bool:
    return has_history or bool(_POINTING_RE.search(question))


def condense(question: str, turns: list[tuple[str, str]], notes: list[dict], llm: Any) -> str:
    lines = [f"Q: {q}\nA: {a[:400]}" for q, a in turns[-3:]]
    # Notes are never evidence: titles and paper ids only, no bodies.
    lines += [f"Note: {n['title']} (papers: {', '.join(n.get('paper_ids', []))})" for n in notes]
    prompt = "\n".join(lines) + f"\n\nFollow-up question: {question}"
    try:
        reply = response_text(llm.invoke([SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)]))
    except Exception as exc:  # noqa: BLE001 - any LLM failure falls back to the raw question
        logger.warning("condense failed, using original question: %s", exc)
        return question
    first = (reply.strip().splitlines() or [""])[0].strip()
    return first if first and len(first) <= get_settings().max_query_chars else question
