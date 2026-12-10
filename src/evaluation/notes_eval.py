"""
Notes-agent evaluation: approach B (tool-using agent) against approach A (one
structured call), on six scripted chats (``notes_sessions.jsonl``).

Each approach gets a fresh temporary notebook and plays the chats in order,
through the same steps as ``POST /sessions/{id}/messages/stream`` without HTTP:
recall notes, condense a follow-up, run the pipeline (web search off), save the
answer, then run the notes agent on it.

The pipeline answer for a turn is computed once and shared by both approaches
(and saved to ``reports/notes_eval_answers.jsonl`` for ``--reuse-answers``), so
the two approaches decide on identical answers. The standalone query of a
follow-up therefore comes from the first approach that ran.

Metrics (pure functions below, unit tested):
    decision confusion   expected create/update/skip against what the agent did
    note recall          share of a turn's key facts found in the notes on its paper
    note precision       share of notes the grounding check accepts (LLM-judged)
    duplicates           note pairs with cosine > 0.9
    memory recall@3      a turn that should recall an earlier paper has it in its top-3 recalled notes
    rewrite hit@5        a condensed follow-up retrieves the gold paper in its top-5 passages
    cost                 mean tool calls, invalid calls and seconds per notes decision

Usage::

    python -m src.evaluation.notes_eval [--reuse-answers] [--approach both|A|B]
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

import numpy as np

import src.config as config
from src.evaluation.retrieval_benchmark import evidence_recall

SESSIONS = Path(__file__).with_name("notes_sessions.jsonl")
REPORTS_DIR = config.PROJECT_ROOT / "reports"
ANSWERS = REPORTS_DIR / "notes_eval_answers.jsonl"
ACTIONS = ("create", "update", "skip", "failed")


# ---------------------------------------------------------------- metrics


def decision_confusion(rows: list[dict]) -> dict[str, dict[str, int]]:
    m = {e: {a: 0 for a in ACTIONS} for e in ("create", "update", "skip")}
    for r in rows:
        m[r["expected_action"]][r["action"]] += 1
    return m


def note_recall(notes: list[dict], key_facts: list[str]) -> float | None:
    if not key_facts:
        return None
    bodies = [n["title"] + "\n" + n["body"] for n in notes]
    return sum(evidence_recall(f, bodies) >= 0.5 for f in key_facts) / len(key_facts)


def duplicate_pairs(notes: list[dict], embedder, threshold: float = 0.9) -> int:
    if len(notes) < 2:
        return 0
    vecs = embedder.encode([n["title"] + "\n" + n["body"] for n in notes])
    sims = vecs @ vecs.T
    return int(np.sum(np.triu(sims > threshold, k=1)))


def _share(hits: list[bool]) -> float | None:
    return sum(hits) / len(hits) if hits else None


def memory_recall_at_3(rows: list[dict]) -> float | None:
    return _share(
        [any(r["gold_paper"] in p for p in r["recalled_papers"][:3]) for r in rows if r.get("expect_recall_of")]
    )


def rewrite_hit_at_5(rows: list[dict]) -> float | None:
    return _share([r["gold_paper"] in r["retrieved_papers"][:5] for r in rows if r.get("rewritten") and r.get("gold_paper")])


def cost(rows: list[dict]) -> dict[str, float]:
    return {k: statistics.mean(r[k] for r in rows) for k in ("tool_calls", "invalid_calls", "seconds")}


# ---------------------------------------------------------------- runner


def load_sessions(path: Path = SESSIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _answer(query: str) -> dict:
    from src.api.server import serialise_result
    from src.pipeline.graph import run_query

    return serialise_result(run_query(query, allow_web_search=False))


def play(agent: Callable, turns: list[dict], answers: dict[str, dict], embedder, llm) -> tuple[list[dict], list[dict]]:
    """Play every chat on a fresh notebook; fill ``answers`` for turns it had to answer."""
    from src.notebook.condense import condense, needs_condense
    from src.notebook.db import NotebookDB
    from src.notebook.notes_agent import build_note_context
    from src.notebook.recall import NoteIndex

    min_cos = config.get_settings().notes_recall_min_cosine
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        db = NotebookDB(Path(tmp) / "notes_eval.db")
        index = NoteIndex(db, embedder)
        sessions: dict[str, str] = {}
        previous: dict[str, str] = {}
        for t in turns:
            key = f'{t["chat"]}:{t["turn"]}'
            sid = sessions.setdefault(t["chat"], db.create_session(t["chat"])["id"])
            history = db.recent_turns(sid)
            user = db.add_message(sid, "user", t["question"], standalone_query=t["question"])
            recalled = index.recall(t["question"], previous.get(t["chat"]), min_cos)
            previous[t["chat"]] = t["question"]
            if key not in answers:
                query = t["question"]
                if needs_condense(query, bool(history)):
                    query = condense(query, history, recalled, llm)
                answers[key] = {"key": key, "query": query, "result": _answer(query)}
            query, result = answers[key]["query"], answers[key]["result"]
            if query != t["question"]:
                db.set_standalone_query(user["id"], query)
            msg = db.add_message(sid, "assistant", result["answer"], standalone_query=query, result=result)
            start = time.perf_counter()
            d = agent(db, build_note_context(db, msg["id"], index), index, llm)
            rows.append(
                {
                    **t,
                    "action": d.action,
                    "reason": d.reason,
                    "tool_calls": d.tool_calls,
                    "invalid_calls": d.invalid_calls,
                    "seconds": round(time.perf_counter() - start, 2),
                    "recalled_papers": [n["paper_ids"] for n in recalled],
                    "rewritten": query != t["question"],
                    "cited_papers": sorted({c["arxiv_id"] for c in result["citations"] if c.get("arxiv_id")}),
                    "retrieved_papers": [e["arxiv_id"] for e in result["evidence"] if e["arxiv_id"]],
                }
            )
            print(f"  {key} expected={t['expected_action']} got={d.action}", flush=True)
        notes = db.list_notes()
    return rows, notes


def note_precision(notes: list[dict], answers: dict[str, dict], llm) -> float | None:
    from src.pipeline.nodes.hallucination import check_hallucination

    ok = []
    for n in notes:
        passages = [
            e["text"]
            for a in answers.values()
            for e in a["result"]["evidence"]
            if e["arxiv_id"] and e["arxiv_id"] in n["paper_ids"]
        ]
        if not passages:
            continue
        verdict = check_hallucination(n["title"], n["body"], "\n\n".join(dict.fromkeys(passages))[:12000], llm)
        if verdict["checked"]:
            ok.append(not verdict["hallucination"])
    return _share(ok)


def _accuracy(rows: list[dict]) -> float | None:
    return _share([r["action"] == r["expected_action"] for r in rows])


def summarise(rows: list[dict], notes: list[dict], answers: dict[str, dict], embedder, llm) -> dict[str, Any]:
    m = decision_confusion(rows)
    recalls = [
        note_recall([n for n in notes if r["gold_paper"] in n["paper_ids"]], r["key_facts"])
        for r in rows
        if r["key_facts"] and r["gold_paper"]
    ]
    recalls = [x for x in recalls if x is not None]
    return {
        "decision_accuracy": sum(m[e][e] for e in m) / len(rows),
        # turns whose answer cites the gold paper: the expected action assumes a usable answer
        "decision_accuracy_usable": _accuracy([r for r in rows if r["gold_paper"] is None or r["gold_paper"] in r["cited_papers"]]),
        "confusion": m,
        "notes": len(notes),
        "note_recall": statistics.mean(recalls) if recalls else None,
        "note_precision": note_precision(notes, answers, llm),
        "duplicates": duplicate_pairs(notes, embedder),
        "memory_recall_at_3": memory_recall_at_3(rows),
        "rewrite_hit_at_5": rewrite_hit_at_5(rows),
        **cost(rows),
    }


def _fmt(x: Any) -> str:
    if x is None:
        return "n/a"
    return f"{x:.2f}" if isinstance(x, float) else str(x)


def to_markdown(model: str, results: dict[str, tuple[dict, list[dict]]]) -> str:
    cols = [
        ("decision_accuracy", "decision acc."),
        ("decision_accuracy_usable", "decision acc. (gold paper cited)"),
        ("note_recall", "note recall"),
        ("note_precision", "note precision (LLM-judged)"),
        ("notes", "notes"),
        ("duplicates", "duplicates"),
        ("memory_recall_at_3", "memory recall@3"),
        ("rewrite_hit_at_5", "rewrite hit@5"),
        ("tool_calls", "tool calls/turn"),
        ("invalid_calls", "invalid calls/turn"),
        ("seconds", "s/turn"),
    ]
    names = {"A": "A: single call", "B": "B: tool agent"}
    out = [
        f"# Notes-agent evaluation ({model}, {date.today().isoformat()})",
        "",
        "Six scripted chats from `src/evaluation/notes_sessions.jsonl`, one fresh notebook per approach. "
        "Both approaches decide on the same pipeline answers. Note precision is LLM-judged with the "
        "pipeline's grounding check; every other number is deterministic.",
        "",
        "| approach | " + " | ".join(c[1] for c in cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name, (s, _) in results.items():
        out.append(f"| {names[name]} | " + " | ".join(_fmt(s[c[0]]) for c in cols) + " |")
    for name, (s, rows) in results.items():
        out += ["", f"## {names[name]}", "", "| expected \\ got | " + " | ".join(ACTIONS) + " |", "|---|" + "---|" * len(ACTIONS)]
        out += [f"| {e} | " + " | ".join(str(s["confusion"][e][a]) for a in ACTIONS) + " |" for e in s["confusion"]]
        out += ["", "| turn | expected | got | tool calls | reason |", "|---|---|---|---|---|"]
        out += [
            f'| {r["chat"]}:{r["turn"]} | {r["expected_action"]} | {r["action"]} | {r["tool_calls"]} | {r["reason"].replace("|", "/")} |'
            for r in rows
        ]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Notes-agent evaluation: tool agent (B) vs single call (A)")
    ap.add_argument("--reuse-answers", action="store_true", help=f"reuse pipeline answers saved in {ANSWERS.name}")
    ap.add_argument("--approach", choices=("both", "A", "B"), default="both")
    args = ap.parse_args()

    from src.notebook.notes_agent import run_notes_agent, run_single_call
    from src.pipeline.llm_factory import get_llm
    from src.pipeline.nodes.retriever import get_store

    turns = load_sessions()
    answers: dict[str, dict] = {}
    if args.reuse_answers and ANSWERS.exists():
        answers = {a["key"]: a for a in map(json.loads, ANSWERS.read_text(encoding="utf-8").splitlines()) if a}
    embedder, llm = get_store().embedder, get_llm()
    agents = {"B": run_notes_agent, "A": run_single_call}
    chosen = ["B", "A"] if args.approach == "both" else [args.approach]
    results: dict[str, tuple[dict, list[dict]]] = {}
    for name in chosen:
        print(f"approach {name}", flush=True)
        rows, notes = play(agents[name], turns, answers, embedder, llm)
        REPORTS_DIR.mkdir(exist_ok=True)
        ANSWERS.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers.values()), encoding="utf-8")
        results[name] = (summarise(rows, notes, answers, embedder, llm), rows)
    results = dict(sorted(results.items()))
    (REPORTS_DIR / "notes_eval.md").write_text(to_markdown(config.get_settings().llm_model, results), encoding="utf-8")
    print(f"wrote {REPORTS_DIR / 'notes_eval.md'}")


if __name__ == "__main__":
    main()
