"""
Grader benchmark: how well the LLM relevance grader judges retrieved passages.

For each question, the configured index returns the top ``top_k`` passages and
the production grader (``grade_documents``) grades them in one call. Each
passage is labelled without an LLM:

    gold         answerable question, the passage holds the gold span (evidence recall >= 0.5)
    same_paper   from the gold paper, but not the gold span
    other_paper  from another paper; every passage of an unanswerable question

Metrics (means over questions):

    gold_recall           share of gold passages graded relevant (higher is better)
    other_paper_relevant  share of other-paper passages graded relevant (lower is better)
    unanswerable_accepted share of unanswerable questions with any passage graded relevant;
                          that passage would be used to answer instead of abstaining (lower is better)
    mean_seconds / mean_output_tokens  cost of one grading call

Questions: the first ``--n`` of ``data/processed/eval_dataset.json`` (answerable) plus the
unanswerable items of ``src/evaluation/golden.jsonl``.

Usage::

    python -m src.evaluation.grader_benchmark --n 20 --label "reason before grade"
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

import src.config as config
from src.evaluation.e2e_eval import load_golden
from src.evaluation.retrieval_benchmark import DATASET, evidence_recall

REPORT = config.PROJECT_ROOT / "reports" / "grader_benchmark.md"


def label_passages(item: dict[str, Any], results: list[dict[str, Any]]) -> list[str]:
    if not item.get("answerable", True):
        return ["other_paper"] * len(results)
    labels = []
    for r in results:
        if r["arxiv_id"] == item["arxiv_id"] and evidence_recall(item["context"], [r["text"]]) >= 0.5:
            labels.append("gold")
        elif r["arxiv_id"] == item["arxiv_id"]:
            labels.append("same_paper")
        else:
            labels.append("other_paper")
    return labels


def _share(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


def grade_metrics(labels: list[str], grades: list[str]) -> dict[str, Any]:
    relevant = [g == "relevant" for g in grades]
    return {
        "gold_recall": _share([r for r, lab in zip(relevant, labels) if lab == "gold"]),
        "other_paper_relevant": _share([r for r, lab in zip(relevant, labels) if lab == "other_paper"]),
        "any_relevant": any(relevant),
    }


def summarise_grading(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(values: list[Any]) -> float | None:
        present = [float(v) for v in values if v is not None]
        return round(statistics.mean(present), 4) if present else None

    return {
        "questions": len(rows),
        "gold_recall": mean([r["gold_recall"] for r in rows]),
        "other_paper_relevant": mean([r["other_paper_relevant"] for r in rows]),
        "unanswerable_accepted": mean([r["any_relevant"] for r in rows if not r["answerable"]]),
        "mean_seconds": mean([r["seconds"] for r in rows]),
        "mean_output_tokens": mean([r["output_tokens"] for r in rows]),
    }


class _CountingLLM:
    """Wraps the pipeline LLM so the production grader runs unchanged while output tokens are recorded."""

    def __init__(self, llm: Any) -> None:
        self.llm, self.output_tokens = llm, 0

    def with_structured_output(self, schema: Any) -> Any:
        outer = self

        class _Runner:
            def invoke(self, messages: Any) -> Any:
                out = outer.llm.with_structured_output(schema, include_raw=True).invoke(messages)
                outer.output_tokens = (getattr(out["raw"], "usage_metadata", None) or {}).get("output_tokens", 0)
                return out["parsed"]

        return _Runner()


def run(n: int) -> list[dict[str, Any]]:
    from src.pipeline.llm_factory import get_llm
    from src.pipeline.nodes.grader import grade_documents
    from src.pipeline.nodes.retriever import get_store, to_document

    items = [{**q, "answerable": True} for q in json.loads(DATASET.read_text(encoding="utf-8"))[:n]]
    items += [i for i in load_golden() if not i["answerable"]]
    store, llm, top_k = get_store(), _CountingLLM(get_llm()), config.get_settings().top_k
    rows = []
    for item in items:
        results = store.search(item["question"], top_k=top_k)
        started = time.perf_counter()
        graded = grade_documents(item["question"], [to_document(r) for r in results], llm)
        seconds = time.perf_counter() - started
        grades = [g for g, _ in graded] if graded else ["ungraded"] * len(results)
        rows.append(
            {
                "question": item["question"],
                "answerable": item["answerable"],
                "labels": label_passages(item, results),
                "grades": grades,
                **grade_metrics(label_passages(item, results), grades),
                "seconds": round(seconds, 1),
                "output_tokens": llm.output_tokens,
            }
        )
        print(f"{len(rows)}/{len(items)} {seconds:5.1f}s {grades}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark the LLM relevance grader")
    ap.add_argument("--n", type=int, default=20, help="answerable questions from eval_dataset.json")
    ap.add_argument("--label", required=True, help="row label in reports/grader_benchmark.md")
    args = ap.parse_args()
    rows = run(args.n)
    summary = summarise_grading(rows)
    slug = args.label.lower().replace(" ", "_")
    (REPORT.parent / f"grader_benchmark_{slug}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if not REPORT.exists():
        REPORT.write_text(
            "# Grader benchmark\n\nGenerated by `python -m src.evaluation.grader_benchmark`; definitions in its docstring. "
            f"Model `{config.get_settings().llm_model}`, top_k={config.get_settings().top_k}.\n\n"
            "| Variant | Questions | Gold recall ↑ | Other-paper relevant ↓ | Unanswerable accepted ↓ | Seconds per call | Output tokens |\n"
            "|---|---|---|---|---|---|---|\n",
            encoding="utf-8",
        )
    with REPORT.open("a", encoding="utf-8") as fh:
        fh.write(
            f"| {args.label} | {summary['questions']} | {summary['gold_recall']} | {summary['other_paper_relevant']} | "
            f"{summary['unanswerable_accepted']} | {summary['mean_seconds']} | {summary['mean_output_tokens']} |\n"
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
