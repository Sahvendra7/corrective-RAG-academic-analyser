"""
Deterministic end-to-end evaluation of the CRAG pipeline on a small golden set.

Every golden question goes through ``run_query`` (web search off) and is scored
without an LLM judge, so two runs on the same model are comparable and a
change to the pipeline can be judged by numbers:

    answered          the pipeline answered from evidence (``evidence`` non-empty, no error);
                      the answer may still say the sources cover only part of the question
    abstain_correct   unanswerable item and the pipeline abstained (None for answerable items)
    citation_precision share of cited passages whose paper is a gold paper
                      (None when unanswerable or nothing was cited)
    paper_hit         at least one citation comes from a gold paper (None when unanswerable)
    flagged           the grounding check reported a possible hallucination
    unverified        the grounding check could not run
    node_s            seconds spent per pipeline node (summed over loops)

Rates in the summary average only over rows where the metric applies;
``answer_rate`` uses answerable items only.

Results are appended to a JSONL file one question at a time, so an interrupted
run keeps its finished rows and a re-run skips them.

Usage::

    python -m src.evaluation.e2e_eval                 # all 18 questions, configured model
    python -m src.evaluation.e2e_eval --limit 3 --model qwen3.5:9b
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

import src.config as config

GOLDEN = Path(__file__).with_name("golden.jsonl")
REPORTS_DIR = config.PROJECT_ROOT / "reports"


def load_golden(path: Path = GOLDEN) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_run(item: dict[str, Any], state: dict[str, Any], seconds: float) -> dict[str, Any]:
    answerable = item["answerable"]
    answered = bool(state.get("evidence")) and not state.get("error")
    cited = [c.get("arxiv_id") for c in state.get("citations", []) if c.get("arxiv_id")]
    gold = set(item["gold_papers"])
    node_s: dict[str, float] = {}
    for step in state.get("trace", []):
        node_s[step["node"]] = round(node_s.get(step["node"], 0.0) + step["ms"] / 1000, 2)
    return {
        "id": item["id"],
        "answerable": answerable,
        "answered": answered,
        "abstain_correct": None if answerable else not answered,
        "citation_precision": round(sum(c in gold for c in cited) / len(cited), 4) if answerable and cited else None,
        "paper_hit": any(c in gold for c in cited) if answerable else None,
        "flagged": bool(state.get("hallucination")),
        "unverified": bool(state.get("grounding", {}).get("verifier_failed")),
        "llm_calls": state.get("llm_calls", 0),
        "seconds": round(seconds, 1),
        "node_s": node_s,
    }


def _mean(values: list[Any]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return round(statistics.mean(present), 4) if present else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["answerable"]]
    seconds = [r["seconds"] for r in rows]
    return {
        "n": len(rows),
        "answer_rate": _mean([r["answered"] for r in answerable]),
        "abstain_accuracy": _mean([r["abstain_correct"] for r in rows]),
        "citation_precision": _mean([r["citation_precision"] for r in rows]),
        "paper_hit_rate": _mean([r["paper_hit"] for r in rows]),
        "flag_rate": _mean([r["flagged"] for r in answerable if r["answered"]]),
        "unverified_rate": _mean([r["unverified"] for r in rows if r["answered"]]),
        "p50_s": _percentile(seconds, 0.5),
        "p95_s": _percentile(seconds, 0.95),
        "mean_llm_calls": _mean([r["llm_calls"] for r in rows]),
    }


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_golden(items: list[dict[str, Any]], out_jsonl: Path, run: Callable[..., dict] | None = None) -> list[dict[str, Any]]:
    """Score every item not already in ``out_jsonl``; append each row as soon as it finishes."""
    if run is None:
        from src.pipeline.graph import run_query as run
    rows = _read_rows(out_jsonl)
    done = {r["id"] for r in rows}
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for item in items:
            if item["id"] in done:
                continue
            started = time.perf_counter()
            state = run(item["question"], allow_web_search=False)
            row = score_run(item, state, time.perf_counter() - started)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            rows.append(row)
    return rows


def model_slug(model: str) -> str:
    return model.replace(":", "-").replace(".", "-").replace("/", "-")


def to_markdown(model: str, summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    s = config.get_settings()
    lines = [
        f"# End-to-end evaluation: {model}",
        "",
        f"{summary['n']} golden questions from `src/evaluation/golden.jsonl`, web search off, "
        f"`top_k={s.top_k}`, `max_rewrites={s.max_rewrites}`, run {date.today().isoformat()}. "
        "Metric definitions are in `src/evaluation/e2e_eval.py`.",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in summary.items()],
        "",
        "| id | answerable | answered | citation precision | flagged | seconds |",
        "|---|---|---|---|---|---|",
        *[
            f"| {r['id']} | {r['answerable']} | {r['answered']} | {r['citation_precision']} | {r['flagged']} | {r['seconds']} |"
            for r in rows
        ],
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end CRAG evaluation on the golden set")
    ap.add_argument("--limit", type=int, default=None, help="only the first N golden questions")
    ap.add_argument("--model", default=None, help="LLM model (default: CRAG_LLM_MODEL)")
    args = ap.parse_args()
    if args.model:
        os.environ["CRAG_LLM_MODEL"] = args.model
        config.get_settings.cache_clear()
    model = config.get_settings().llm_model
    items = load_golden()[: args.limit]
    out = REPORTS_DIR / f"e2e_{model_slug(model)}.jsonl"
    rows = [r for r in run_golden(items, out) if r["id"] in {i["id"] for i in items}]
    summary = summarise(rows)
    (REPORTS_DIR / f"e2e_{model_slug(model)}.md").write_text(to_markdown(model, summary, rows), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
