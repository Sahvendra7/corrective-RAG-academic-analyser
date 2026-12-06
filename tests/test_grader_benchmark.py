"""Grader benchmark: passage labelling and grade metrics (no LLM)."""

from __future__ import annotations

from src.evaluation.grader_benchmark import grade_metrics, label_passages, summarise_grading


def test_grade_metrics_splits_gold_and_other_papers():
    m = grade_metrics(["gold", "same_paper", "other_paper", "other_paper"], ["relevant", "ambiguous", "relevant", "irrelevant"])
    assert m == {"gold_recall": 1.0, "other_paper_relevant": 0.5, "any_relevant": True}


def test_grade_metrics_without_gold_is_none():
    m = grade_metrics(["other_paper"], ["irrelevant"])
    assert m["gold_recall"] is None and m["any_relevant"] is False


def test_label_passages():
    item = {"arxiv_id": "p1", "context": "the lightweight retrieval evaluator scores each retrieved document for the query"}
    results = [{"arxiv_id": "p1", "text": "The lightweight retrieval evaluator scores each retrieved document for the query."},
               {"arxiv_id": "p1", "text": "Unrelated method details."}, {"arxiv_id": "p2", "text": "Other paper."}]
    assert label_passages(item, results) == ["gold", "same_paper", "other_paper"]


def test_unanswerable_passages_are_all_other_paper():
    assert label_passages({"answerable": False, "gold_papers": []}, [{"arxiv_id": "p1", "text": "x"}]) == ["other_paper"]


def test_summarise_counts_unanswerable_acceptance_separately():
    rows = [
        {"answerable": True, "gold_recall": 1.0, "other_paper_relevant": 0.0, "any_relevant": True, "seconds": 10.0, "output_tokens": 100},
        {"answerable": False, "gold_recall": None, "other_paper_relevant": 0.5, "any_relevant": True, "seconds": 20.0, "output_tokens": 300},
        {"answerable": False, "gold_recall": None, "other_paper_relevant": 0.0, "any_relevant": False, "seconds": 30.0, "output_tokens": 200},
    ]
    s = summarise_grading(rows)
    assert s["gold_recall"] == 1.0 and s["unanswerable_accepted"] == 0.5
    assert s["other_paper_relevant"] == 0.1667 and s["mean_seconds"] == 20.0 and s["mean_output_tokens"] == 200.0
