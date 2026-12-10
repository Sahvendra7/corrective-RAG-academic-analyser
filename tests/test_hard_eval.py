"""Hard-question evaluation: the question file, outcome counts and the abstention shortcut."""

from __future__ import annotations

from src.evaluation.hard_eval import HARD, judge, summarise, to_markdown
from src.evaluation.ragas_eval import _load


def _row(mode, outcome, group="vague_wording", web=False):
    return {"mode": mode, "group": group, "outcome": outcome, "web_search": web, "seconds": 10.0}


def test_question_file_is_complete():
    items = _load(HARD)
    assert len({i["id"] for i in items}) == len(items) == 32
    assert all(i["question"] and i["ground_truth"] for i in items)
    assert all(bool(i["arxiv_id"]) == (i["group"] in ("false_premise", "vague_wording")) for i in items)


def test_abstention_is_declined_without_a_judge_call():
    assert judge(None, {"answered": False}) == "declined"


def test_report_counts_outcomes_per_group_and_overall():
    rows = [_row("crag", "correct", web=True), _row("crag", "wrong", "recent_fact"), _row("naive-rerank", None)]
    s = summarise(rows[:2])
    assert (s["correct"], s["declined"], s["wrong"], s["web"]) == (1, 0, 1, 1)
    md = to_markdown("m", rows)
    assert "| all | CRAG | 2 | 1 | 0 | 1 | 0 | 1 | 10 |" in md
    assert "| vague_wording | Naive RAG + reranker | 1 | 0 | 0 | 0 | 1 | 0 | 10 |" in md
