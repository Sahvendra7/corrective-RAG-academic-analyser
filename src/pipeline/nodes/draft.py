"""
Draft-first routing (``Settings.draft_first``): answer from the top passages without grading them,
and start the corrective steps (grading, rewriting, web search) only when the draft says the
passages do not hold the answer.

On the benchmark, grading made CRAG about 4x slower than naive RAG without better answers when
retrieval had worked. A low reranker score was not a reliable sign that it had not: passages about a
paper that only *mentions* the right one score as high as real evidence. The model's own "the
sources do not contain this" was. An accepted draft still goes through the grounding check.

Off by default: measured on 2026-12-10, the answers were as good but it saved only about 4 s (README).
"""

from __future__ import annotations

import re
import time

from src.pipeline.nodes.generator import generator_node
from src.pipeline.state import CRAGState, trace_entry

# Only the opening counts: a full answer may end by naming what the sources leave out.
OPENING_CHARS = 400
DECLINE = re.compile(
    r"\b(context|sources?|text|passages?|papers?)( provided)? (do|does) not (\w+ )?"
    r"(contain|mention|include|provide|describe|address|state|specify|discuss)"
    r"|there is no (mention|information)|not (\w+ )?(stated|mentioned|described) in"
    r"|\bnot explicitly stated|cannot be (found|determined|answered)",
    re.IGNORECASE,
)


def declines(answer: str) -> bool:
    return bool(DECLINE.search(answer[:OPENING_CHARS]))


def draft_node(state: CRAGState) -> dict:
    started = time.perf_counter()
    out = generator_node({**state, "draft_accepted": True})
    accepted = bool(out["evidence"] and out["answer_text"]) and not declines(out["answer_text"])
    detail = out["trace"][-1]["detail"] if accepted else "the passages do not answer it: starting the corrective steps"
    trace = trace_entry(state, "draft", started, detail)
    if accepted:
        return {**out, "draft_accepted": True, "trace": trace}
    return {"llm_calls": out.get("llm_calls", state.get("llm_calls", 0)), "trace": trace}
