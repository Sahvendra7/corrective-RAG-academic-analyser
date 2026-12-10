"""
CRAG vs naive RAG (both with the reranker) on questions where retrieval alone is not enough.

``hard.jsonl`` was written and committed before either system was run on it. Four groups:

    missing_paper  about a paper that is not in the corpus (CRAG may search the web)
    recent_fact    outside the corpus altogether (CRAG may search the web)
    false_premise  assumes something a corpus paper contradicts
    vague_wording  everyday wording, no paper name or technical terms

Each answer gets one outcome, from the LLM judge:

    correct   gives the reference answer's main point (false_premise: says the premise is wrong)
    declined  says the answer was not found, without stating a wrong one
    wrong     anything else: a wrong answer, or one that accepts the false premise

The 9B judge is unreliable here, so a row's ``hand`` grade, when present, replaces its ``outcome``
in the report (graded without seeing the run or the judge's verdict).

Naive RAG has no web search, so ``missing_paper`` and ``recent_fact`` measure what the web
fallback adds; ``false_premise`` and ``vague_wording`` compare the two on the same corpus.

Usage::

    python -m src.evaluation.hard_eval      # reports/hard_<model>.{jsonl,md}; resumes after an interruption
"""

from __future__ import annotations

import logging
import statistics
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

import src.config as config
from src.evaluation.e2e_eval import model_slug
from src.evaluation.ragas_eval import NAMES, REPORTS_DIR, _ask, _load, _save, crag_row, naive_answer, use_mode

logger = logging.getLogger(__name__)

HARD = Path(__file__).with_name("hard.jsonl")
MODES = ("naive-rerank", "crag", "crag-draft")
OUTCOMES = ("correct", "declined", "wrong")

JUDGE_PROMPT = (
    "You grade an answer against a reference. Choose one outcome:\n"
    '- "correct": the answer gives the main point of the reference. Extra detail is fine. If the reference says '
    "the question's premise is false, the answer must say or clearly imply that the premise is wrong.\n"
    '- "declined": the answer says the information was not found or not covered, and does not state a wrong answer. '
    "Not finding information that the reference has is declined, not wrong.\n"
    '- "wrong": anything else, including an answer that contradicts the reference or goes along with a false premise.'
)


class _Outcome(BaseModel):
    reason: str = Field(description="one short sentence")
    outcome: Literal["correct", "declined", "wrong"]


def judge(llm, row: dict[str, Any]) -> str | None:
    if not row["answered"]:
        return "declined"  # CRAG's fixed abstention message
    human = f"Question: {row['question']}\n\nReference: {row['reference']}\n\nAnswer to grade:\n{row['answer']}"
    try:
        return _ask(llm, _Outcome, JUDGE_PROMPT, human).outcome
    except Exception as exc:  # noqa: BLE001 - left unscored; a rerun retries it
        logger.warning("judge failed: %s", exc)
        return None


def graded(row: dict[str, Any]) -> str | None:
    return row.get("hand") or row["outcome"]


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        **{o: sum(graded(r) == o for r in rows) for o in OUTCOMES},
        "unscored": sum(graded(r) is None for r in rows),
        "web": sum(r["web_search"] for r in rows),
        "p50_s": statistics.median(r["seconds"] for r in rows) if rows else None,
    }


def to_markdown(model: str, rows: list[dict[str, Any]]) -> str:
    groups = list(dict.fromkeys(r["group"] for r in rows))
    lines = [
        f"# Hard questions: CRAG vs naive RAG ({model})",
        "",
        "Questions: `src/evaluation/hard.jsonl`. Definitions and caveats are in `src/evaluation/hard_eval.py`.",
        f"Graded by hand: {sum('hand' in r for r in rows)} of {len(rows)} answers; the rest by the LLM judge.",
        "",
        "| group | run | n | correct | declined | wrong | unscored | web search used | p50 s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for g in [*groups, "all"]:
        for mode in MODES:
            part = [r for r in rows if r["mode"] == mode and g in (r["group"], "all")]
            if part:
                s = summarise(part)
                cells = [g, NAMES[mode], s["n"], *(s[o] for o in OUTCOMES), s["unscored"], s["web"], f"{s['p50_s']:.0f}"]
                lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from src.pipeline.graph import run_query
    from src.pipeline.llm_factory import get_llm
    from src.pipeline.nodes.retriever import get_store

    model = config.get_settings().llm_model
    out = REPORTS_DIR / f"hard_{model_slug(model)}.jsonl"
    rows = _load(out)
    done = {(r["id"], r["mode"]) for r in rows}
    for item in _load(HARD):
        for mode in MODES:
            if (item["id"], mode) in done:
                continue
            if mode.startswith("crag"):
                use_mode(mode)
                start = time.perf_counter()
                row = crag_row(item, run_query(item["question"]), time.perf_counter() - start)
            else:
                row = naive_answer(item, rerank=True)
            top = get_store().search(item["question"], top_k=1)
            row = {"id": item["id"], "group": item["group"], "mode": mode, **row}
            row["top_rerank_score"] = top[0].get("rerank_score") if top else None
            row["outcome"] = None
            rows.append(row)
            _save(out, rows)
            print(f"  {item['id']} {mode} web={row['web_search']} {row['seconds']:.0f}s", flush=True)
    llm = get_llm()
    for row in rows:
        if row["outcome"] is None:
            row["outcome"] = judge(llm, row)
            _save(out, rows)
    report = to_markdown(model, rows)
    out.with_suffix(".md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
