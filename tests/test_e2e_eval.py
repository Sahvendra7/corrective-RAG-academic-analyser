"""End-to-end harness: deterministic scoring, resume, and one fake-LLM run."""

from __future__ import annotations

import json

from src.evaluation.e2e_eval import GOLDEN, load_golden, run_golden, score_run, summarise

ANS = {"answerable": True, "gold_papers": ["2401.00001"]}
UNANS = {"answerable": False, "gold_papers": []}
DONE = {"evidence": [{}], "citations": [{"arxiv_id": "2401.00001"}], "grounding": {}, "trace": [], "llm_calls": 3}
ABSTAINED = {"evidence": [], "citations": [], "grounding": {}, "trace": [], "llm_calls": 1}


def test_score_answered_with_partial_citation_precision():
    item = {"id": "a1", "question": "q", "answerable": True, "gold_papers": ["2501.05032"]}
    state = {
        "evidence": [{}],
        "citations": [{"arxiv_id": "2501.05032"}, {"arxiv_id": "9999.00001"}],
        "hallucination": False,
        "grounding": {},
        "llm_calls": 3,
        "trace": [{"node": "grader", "ms": 2000.0}, {"node": "grader", "ms": 1000.0}],
    }
    row = score_run(item, state, seconds=12.5)
    assert row["answered"] is True and row["citation_precision"] == 0.5 and row["paper_hit"] is True
    assert row["abstain_correct"] is None and row["node_s"] == {"grader": 3.0}


def test_score_unanswerable_abstention():
    item = {"id": "u1", "question": "q", **UNANS}
    row = score_run(item, {"evidence": [], "citations": [], "grounding": {}, "trace": []}, seconds=80.0)
    assert row["answered"] is False and row["abstain_correct"] is True and row["citation_precision"] is None


def test_score_marks_unverified_and_errors():
    item = {"id": "a1", "question": "q", **ANS}
    row = score_run(item, {**DONE, "hallucination": True, "grounding": {"verifier_failed": True}}, seconds=1.0)
    assert row["flagged"] is True and row["unverified"] is True
    assert score_run(item, {**DONE, "error": "RuntimeError"}, seconds=1.0)["answered"] is False


def test_summarise_ignores_none_and_splits_answerable():
    rows = [
        score_run({"id": "a1", "question": "q", **ANS}, DONE, 10.0),
        score_run({"id": "a2", "question": "q", **ANS}, ABSTAINED, 30.0),
        score_run({"id": "u1", "question": "q", **UNANS}, ABSTAINED, 50.0),
    ]
    s = summarise(rows)
    assert s["n"] == 3 and s["answer_rate"] == 0.5 and s["abstain_accuracy"] == 1.0
    assert s["citation_precision"] == 1.0 and s["p50_s"] == 30.0


def test_main_resumes_from_existing_rows(tmp_path):
    out = tmp_path / "e2e.jsonl"
    out.write_text(json.dumps(score_run({"id": "a1", "question": "first", **ANS}, DONE, 1.0)) + "\n")
    items = [{"id": "a1", "question": "first", **ANS}, {"id": "a2", "question": "second", **ANS}]
    asked = []
    run_golden(items, out, run=lambda q, **kw: asked.append(q) or DONE)
    assert asked == ["second"] and len(out.read_text().splitlines()) == 2


def test_run_golden_with_fake_llm(tiny_store, fake_llm, tmp_path):
    rows = run_golden([{"id": "t", "question": "What does the retrieval evaluator do?", **ANS}], tmp_path / "o.jsonl")
    assert rows[0]["answered"] is True and rows[0]["paper_hit"] is True and rows[0]["llm_calls"] == 3


def test_golden_set_is_well_formed():
    items = load_golden(GOLDEN)
    assert len(items) == 18 and len({i["id"] for i in items}) == 18
    assert sum(i["answerable"] for i in items) == 12
    assert all(i["gold_papers"] for i in items if i["answerable"])
    assert not any(i["gold_papers"] for i in items if not i["answerable"])
