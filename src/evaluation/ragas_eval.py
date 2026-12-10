"""
RAGAS-style evaluation of the CRAG pipeline against a naive RAG baseline.

Replaces the v0.1 scripts (``evaluation.py``, ``graph_naive.py``, ``ragas_only_evaluation.py``,
``run_eval.py``, ``visualisation.py``). What changed and why:

* **Fair baselines.** Naive RAG uses the same hybrid search, ``top_k``, passage cut and
  generator model as CRAG, with a plain "answer from the context" prompt and no grading,
  rewriting, web search or verification. ``naive-rerank`` adds CRAG's reranker, which
  separates what the reranker contributes from what the corrective steps contribute.
* **What CRAG is scored on.** The answer without the appended source list (``answer_text``)
  and the evidence passages its generator was given, not every retrieved passage.
* **The four RAGAS metrics, implemented here** with RAGAS's definitions:
    faithfulness       share of the answer's claims the passages support
    answer relevancy   mean cosine between the question and 3 questions written from the answer
                       (0 if the answer is noncommittal), with the pipeline's embedding model
    context precision  average precision of the passages judged useful for the reference answer
                       (all passages, not the first 3)
    context recall     share of the reference answer's statements the passages support
  Every judge call uses schema-constrained output (Ollama ``json_schema``). Under the ragas
  library's plain JSON prompts the local 9B judge sometimes echoed the schema instead of
  filling it, and the library's repair retries failed too, leaving rows unscored.
* **Two judge-free checks** from the dataset's gold ``arxiv_id``: gold paper among the
  contexts, and (CRAG only) gold paper cited.
* **Abstentions** are counted, not scored: answer relevancy would score "I could not find
  evidence" as 0. The report also compares the two on the questions both answered.
* **Resumable:** answers and scores are saved per question in
  ``reports/ragas_<model>_<mode>.jsonl``; a rerun skips what is done.

The judge is the configured LLM (a local 9B model by default). Judge scores from
different models are not comparable, so the v0.1 Gemini numbers are shown for context only.

Usage::

    python -m src.evaluation.ragas_eval [--limit N] [--modes naive naive-rerank crag] [--skip-answers] [--skip-scores]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

import src.config as config
from src.evaluation.e2e_eval import model_slug

logger = logging.getLogger(__name__)

DATASET = config.PROCESSED_DIR / "eval_dataset.json"
REPORTS_DIR = config.PROJECT_ROOT / "reports"
NAMES = {"naive": "Naive RAG", "naive-rerank": "Naive RAG + reranker", "crag": "CRAG", "crag-draft": "CRAG, draft first"}
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
# v0.1 pipeline (MiniLM, top-2, no hybrid search), Gemini 3.1 Flash Lite as generator and judge,
# 50 questions, context precision over the first 3 passages only; frozen from the retired CSVs.
EARLIER: dict[str, dict[str, Any]] = {
    "naive": {"n": 50, "answered": 50, "faithfulness": 0.961, "answer_relevancy": 0.760,
              "context_precision": 0.490, "context_recall": None, "web_rate": 0.0, "p50_s": 1.8},
    "crag": {"n": 50, "answered": 50, "faithfulness": 0.918, "answer_relevancy": 0.675,
             "context_precision": 0.482, "context_recall": None, "web_rate": 0.46, "p50_s": 24.6},
}

NAIVE_SYSTEM = "Answer the question using ONLY the context below. If it does not contain the answer, say so.\n\nContext:\n{context}"


# ---------------------------------------------------------------- answering


def crag_row(item: dict, state: dict, seconds: float) -> dict[str, Any]:
    cut = config.get_settings().max_evidence_chars
    evidence = state.get("evidence", [])
    cited = sorted({c["arxiv_id"] for c in state.get("citations", []) if c.get("arxiv_id")})
    return {
        "question": item["question"],
        "reference": item["ground_truth"],
        "gold_paper": item.get("arxiv_id"),
        "answer": state.get("answer_text") or state.get("generation", ""),
        "contexts": [d.get("text", "")[:cut] for d in evidence],
        "context_papers": [d.get("arxiv_id", "") for d in evidence],
        "cited_papers": cited,
        "answered": bool(evidence) and not state.get("error"),
        "web_search": bool(state.get("web_search_used")),
        "flagged": bool(state.get("hallucination")),
        "seconds": round(seconds, 1),
    }


def use_mode(mode: str) -> None:
    """Switch draft-first routing to match ``mode`` ("crag" = off, "crag-draft" = on)."""
    os.environ["CRAG_DRAFT_FIRST"] = str(mode == "crag-draft").lower()
    config.get_settings.cache_clear()


def naive_answer(item: dict, rerank: bool) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage, SystemMessage

    from src.pipeline.llm_factory import get_generator_llm, response_text
    from src.pipeline.nodes.retriever import get_store

    settings = config.get_settings()
    start = time.perf_counter()
    docs = get_store().search(item["question"], top_k=settings.top_k, rerank=rerank)
    contexts = [d.get("text", "")[: settings.max_evidence_chars] for d in docs]
    context = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))
    try:
        reply = get_generator_llm().invoke(
            [SystemMessage(content=NAIVE_SYSTEM.format(context=context)), HumanMessage(content=item["question"])]
        )
        answer, ok = response_text(reply).strip(), True
    except Exception as exc:  # noqa: BLE001 - recorded as unanswered, the run goes on
        logger.warning("naive answer failed: %s", exc)
        answer, ok = "", False
    return {
        "question": item["question"],
        "reference": item["ground_truth"],
        "gold_paper": item.get("arxiv_id"),
        "answer": answer,
        "contexts": contexts,
        "context_papers": [d.get("arxiv_id", "") for d in docs],
        "cited_papers": [],
        "answered": ok and bool(answer),
        "web_search": False,
        "flagged": False,
        "seconds": round(time.perf_counter() - start, 1),
    }


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def _save(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def answer_all(mode: str, items: list[dict], path: Path) -> None:
    from src.pipeline.graph import run_query

    rows = _load(path)
    done = {r["question"] for r in rows}
    for i, item in enumerate(items, 1):
        if item["question"] in done:
            continue
        if mode.startswith("crag"):
            use_mode(mode)
            start = time.perf_counter()
            row = crag_row(item, run_query(item["question"]), time.perf_counter() - start)
        else:
            row = naive_answer(item, rerank=mode == "naive-rerank")
        rows.append(row)
        _save(path, rows)
        print(f"  {mode} answer {i}/{len(items)} answered={row['answered']} {row['seconds']:.0f}s", flush=True)


# ---------------------------------------------------------------- scoring


class _Verdict(BaseModel):
    index: int = Field(description="number of the item being judged, starting at 1")
    reason: str = Field(description="one short sentence")
    verdict: bool


class _Verdicts(BaseModel):
    verdicts: list[_Verdict]


class _Statements(BaseModel):
    statements: list[str] = Field(description="self-contained factual statements, one fact each")


class _Questions(BaseModel):
    questions: list[str] = Field(description="exactly 3 questions")
    noncommittal: bool = Field(description="true if the answer is evasive, vague or declines to answer")


STATEMENTS_PROMPT = (
    "Break the text into short, self-contained factual statements, one fact each. Replace pronouns with "
    "what they refer to. Leave out citation markers like [1]. Return at most 20 statements."
)
VERIFY_PROMPT = (
    "For each numbered statement, decide whether the context passages support it. verdict=true only if the "
    "passages state it or it follows directly from them; outside knowledge does not count. Judge every statement."
)
QUESTIONS_PROMPT = (
    "Write 3 different questions that the answer below responds to. Also say whether the answer is "
    "noncommittal (evasive, vague, or says it cannot answer)."
)
USEFUL_PROMPT = (
    "Given a question and its reference answer, decide for each numbered passage whether it was useful in "
    "arriving at the reference answer. Judge every passage."
)


def _passages(contexts: list[str]) -> str:
    return "\n\n".join(f"<passage {i}>\n{c}\n</passage>" for i, c in enumerate(contexts, 1))


def _numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {s}" for i, s in enumerate(items, 1))


def _ask(llm, schema: type[BaseModel], system: str, human: str) -> BaseModel:
    from langchain_core.messages import HumanMessage, SystemMessage

    # schema-constrained decoding (Ollama json_schema): a 9B judge echoed the schema under RAGAS's plain JSON prompts
    return llm.with_structured_output(schema).invoke([SystemMessage(content=system), HumanMessage(content=human)])


def _verdicts(result: _Verdicts, n: int) -> list[bool] | None:
    """One verdict per item 1..n, or None when the judge skipped or invented items."""
    by_index = {v.index: v.verdict for v in result.verdicts}
    return [by_index[i] for i in range(1, n + 1)] if set(by_index) == set(range(1, n + 1)) else None


def faithfulness(llm, answer: str, contexts: list[str]) -> float | None:
    claims = _ask(llm, _Statements, STATEMENTS_PROMPT, f"Text:\n{answer}").statements
    if not claims:
        return None
    v = _verdicts(_ask(llm, _Verdicts, VERIFY_PROMPT, f"Context:\n{_passages(contexts)}\n\nStatements:\n{_numbered(claims)}"), len(claims))
    return None if v is None else sum(v) / len(v)


def answer_relevancy(llm, embedder, question: str, answer: str) -> float | None:
    out = _ask(llm, _Questions, QUESTIONS_PROMPT, f"Answer:\n{answer}")
    if not out.questions:
        return None
    if out.noncommittal:
        return 0.0
    vecs = embedder.encode_query([question, *out.questions])
    return float(np.mean(vecs[1:] @ vecs[0]))


def average_precision(useful: list[bool]) -> float:
    """RAGAS context precision: mean of precision@k over the ranks k that hold a useful passage."""
    hits, total = 0, 0.0
    for k, u in enumerate(useful, 1):
        if u:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def context_precision(llm, question: str, reference: str, contexts: list[str]) -> float | None:
    human = f"Question: {question}\nReference answer: {reference}\n\nPassages:\n{_passages(contexts)}"
    v = _verdicts(_ask(llm, _Verdicts, USEFUL_PROMPT, human), len(contexts))
    return None if v is None else average_precision(v)


def context_recall(llm, reference: str, contexts: list[str]) -> float | None:
    facts = _ask(llm, _Statements, STATEMENTS_PROMPT, f"Text:\n{reference}").statements
    if not facts:
        return None
    v = _verdicts(_ask(llm, _Verdicts, VERIFY_PROMPT, f"Context:\n{_passages(contexts)}\n\nStatements:\n{_numbered(facts)}"), len(facts))
    return None if v is None else sum(v) / len(v)


def score_row(llm, embedder, row: dict) -> dict[str, float | None]:
    metrics = {
        "faithfulness": lambda: faithfulness(llm, row["answer"], row["contexts"]),
        "answer_relevancy": lambda: answer_relevancy(llm, embedder, row["question"], row["answer"]),
        "context_precision": lambda: context_precision(llm, row["question"], row["reference"], row["contexts"]),
        "context_recall": lambda: context_recall(llm, row["reference"], row["contexts"]),
    }
    out: dict[str, float | None] = {}
    for name, fn in metrics.items():
        if row.get(name) is not None:  # kept from an earlier run
            out[name] = row[name]
            continue
        try:
            value = fn()
        except Exception as exc:  # noqa: BLE001 - one failed judgement leaves that metric unscored
            logger.warning("%s failed: %s", name, exc)
            value = None
        out[name] = None if value is None else round(value, 4)
    return out


def score_all(mode: str, path: Path) -> None:
    from src.pipeline.llm_factory import get_llm
    from src.pipeline.nodes.retriever import get_store

    llm, embedder = get_llm(), get_store().embedder
    rows = _load(path)
    for i, row in enumerate(rows, 1):
        if not row["answered"] or all(row.get(m) is not None for m in METRICS):  # a rerun retries failed scores
            continue
        start = time.perf_counter()
        row.update(score_row(llm, embedder, row))
        row["score_seconds"] = round(time.perf_counter() - start, 1)
        _save(path, rows)
        print(f"  {mode} score {i}/{len(rows)} " + " ".join(f"{m}={row[m]}" for m in METRICS) + f" {row['score_seconds']:.0f}s", flush=True)


# ---------------------------------------------------------------- report


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def summarise(rows: list[dict], only: set[str] | None = None) -> dict[str, Any]:
    """Means over answered rows (restricted to questions in ``only`` when given)."""
    if only is not None:
        rows = [r for r in rows if r["question"] in only]
    answered = [r for r in rows if r["answered"]]
    out: dict[str, Any] = {"n": len(rows), "answered": sum(r["answered"] for r in rows), "scored_on": len(answered)}
    for m in METRICS:
        out[m] = _mean([r.get(m) for r in answered])
        out[f"{m}_unscored"] = sum(r.get(m) is None for r in answered)
    out["gold_in_contexts"] = _mean([r["gold_paper"] in r["context_papers"] for r in rows if r.get("gold_paper")])
    cited = [r for r in rows if r.get("gold_paper") and r["cited_papers"]]
    out["gold_cited"] = _mean([r["gold_paper"] in r["cited_papers"] for r in cited]) if cited else None
    out["web_rate"] = _mean([r["web_search"] for r in rows]) or 0.0
    out["p50_s"] = statistics.median(r["seconds"] for r in rows) if rows else None
    return out


def _f(x: Any, pct: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:.0%}" if pct else f"{x:.3f}"


def to_markdown(model: str, results: dict[str, list[dict]], earlier: dict[str, dict] = EARLIER) -> str:
    names = NAMES
    both = None
    if len(results) > 1:
        both = set.intersection(*({r["question"] for r in rows if r["answered"]} for rows in results.values()))
    head = "| run | answered | " + " | ".join(m.replace("_", " ") for m in METRICS) + " | gold paper in contexts | gold paper cited | web search | p50 s |"
    sep = "|---" * (len(METRICS) + 6) + "|"

    def line(name: str, s: dict) -> str:
        return (
            f"| {name} | {s['answered']}/{s['n']} | " + " | ".join(_f(s.get(m)) for m in METRICS)
            + f" | {_f(s.get('gold_in_contexts'))} | {_f(s.get('gold_cited'))} | {_f(s.get('web_rate'), True)} | {s['p50_s']:.1f} |"
        )

    out = [
        f"# RAGAS: CRAG vs naive RAG ({model}, {date.today().isoformat()})",
        "",
        f"Questions: `{DATASET.relative_to(config.PROJECT_ROOT)}` ({max(len(r) for r in results.values())} questions; "
        "LLM-generated from v0.1 chunks, single-paper, extractive). Metrics follow the RAGAS definitions, "
        "implemented in `src/evaluation/ragas_eval.py` with schema-constrained judge calls; the judge is the "
        "same local model. Judged means are over answered questions; abstentions are counted, not scored. "
        "Gold paper columns are deterministic.",
        "",
        "## All answered questions",
        "",
        head,
        sep,
    ]
    out += [line(names[m], summarise(rows)) for m, rows in results.items()]
    if both is not None:
        out += ["", f"## Questions all runs answered ({len(both)})", "", head, sep]
        out += [line(names[m], summarise(rows, both)) for m, rows in results.items()]
    prior = [(m, s) for m, s in earlier.items() if s]
    if prior:
        out += ["", "## v0.1 results (not comparable: Gemini 3.1 Flash Lite as generator and judge via the ragas library, "
                "v0.1 retrieval, context precision over the first 3 passages, 50 questions)", "", head, sep]
        out += [line(f"{names[m]} (v0.1)", s) for m, s in prior]
    unscored = [
        f"{names[m]}: " + ", ".join(f"{k} {s[f'{k}_unscored']}" for k in METRICS if s[f"{k}_unscored"])
        for m, rows in results.items()
        if (s := summarise(rows)) and any(s[f"{k}_unscored"] for k in METRICS)
    ]
    if unscored:
        out += ["", "Answered rows the judge could not score (left out of the means): " + "; ".join(unscored) + "."]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="RAGAS evaluation: CRAG vs naive RAG")
    ap.add_argument("--limit", type=int, default=None, help="first N questions only")
    ap.add_argument("--modes", nargs="+", choices=tuple(NAMES), default=["naive", "naive-rerank", "crag"])
    ap.add_argument("--skip-answers", action="store_true")
    ap.add_argument("--skip-scores", action="store_true")
    args = ap.parse_args()

    from src.pipeline.nodes.retriever import get_store

    # load the embedder on the main thread before any graph or RAGAS worker thread needs it
    get_store().search("warm-up", top_k=1)
    model = config.get_settings().llm_model
    items = json.loads(DATASET.read_text(encoding="utf-8"))[: args.limit]
    REPORTS_DIR.mkdir(exist_ok=True)
    paths = {m: REPORTS_DIR / f"ragas_{model_slug(model)}_{m}.jsonl" for m in NAMES}
    for mode in args.modes:
        if not args.skip_answers:
            answer_all(mode, items, paths[mode])
        if not args.skip_scores:
            score_all(mode, paths[mode])
    results = {m: _load(p) for m, p in paths.items() if p.exists()}
    report = REPORTS_DIR / f"ragas_{model_slug(model)}.md"
    report.write_text(to_markdown(model, results), encoding="utf-8")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
