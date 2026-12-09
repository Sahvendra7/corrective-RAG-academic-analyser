from src.evaluation.ragas_eval import METRICS, crag_row, summarise, to_markdown

ITEM = {"question": "q", "ground_truth": "g", "arxiv_id": "p1"}


def test_crag_row_scores_plain_answer_on_delivered_evidence():
    state = {
        "answer_text": "A [1].",
        "generation": "A [1].\n\nSources:\n1. Paper",
        "evidence": [{"text": "x" * 5000, "arxiv_id": "p1"}],
        "documents": [{"text": "rejected", "arxiv_id": "p9"}, {"text": "x" * 5000, "arxiv_id": "p1"}],
        "citations": [{"arxiv_id": "p1"}, {"arxiv_id": ""}],
        "web_search_used": True,
    }
    row = crag_row(ITEM, state, 12.34)
    assert row["answer"] == "A [1]."
    assert len(row["contexts"]) == 1 and len(row["contexts"][0]) == 1500
    assert row["context_papers"] == ["p1"] and row["cited_papers"] == ["p1"]
    assert row["answered"] and row["web_search"] and row["seconds"] == 12.3


def test_crag_abstention_is_unanswered_with_no_contexts():
    row = crag_row(ITEM, {"answer_text": "I could not find evidence", "evidence": []}, 1.0)
    assert not row["answered"] and row["contexts"] == [] and row["answer"] == "I could not find evidence"


def _row(q, answered, score, gold_in=True, cited=(), web=False, s=1.0):
    r = {"question": q, "answered": answered, "gold_paper": "p1", "context_papers": ["p1"] if gold_in else ["p2"],
         "cited_papers": list(cited), "web_search": web, "seconds": s}
    if answered:
        r.update({m: score for m in METRICS})
    return r


def test_summarise_scores_answered_only_and_counts_unscored():
    rows = [_row("a", True, 1.0, cited=["p1"]), _row("b", True, 0.5, gold_in=False, cited=["p2"], web=True, s=3.0),
            _row("c", False, None, s=2.0)]
    rows[1]["context_recall"] = None
    s = summarise(rows)
    assert (s["n"], s["answered"], s["scored_on"]) == (3, 2, 2)
    assert s["faithfulness"] == 0.75 and s["context_recall"] == 1.0 and s["context_recall_unscored"] == 1
    assert abs(s["gold_in_contexts"] - 2 / 3) < 1e-9 and s["gold_cited"] == 0.5
    assert abs(s["web_rate"] - 1 / 3) < 1e-9 and s["p50_s"] == 2.0
    paired = summarise(rows, only={"a"})
    assert paired["faithfulness"] == 1.0 and paired["n"] == paired["answered"] == 1


def test_report_has_paired_section_and_earlier_rows():
    crag = [_row("a", True, 0.9), _row("b", False, None)]
    naive = [_row("a", True, 0.7), _row("b", True, 0.2)]
    md = to_markdown("m", {"naive": naive, "crag": crag})
    assert "## Questions all runs answered (1)" in md
    assert "| CRAG | 1/2 | 0.900" in md and "| Naive RAG | 2/2 | 0.450" in md
    assert "| CRAG (v0.1) | 50/50 | 0.918 | 0.675 | 0.482 | n/a" in md


class FakeEmbedder:
    def encode_query(self, texts):
        import numpy as np

        return np.array([[1.0, 0.0] if "cats" in t else [0.0, 1.0] for t in texts])


class FakeLLM:
    """Returns queued structured outputs in call order."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)

    def with_structured_output(self, schema):
        llm = self

        class R:
            def invoke(self, messages):
                out = llm.outputs.pop(0)
                return out if isinstance(out, schema) else schema.model_validate(out)

        return R()


def _v(*verdicts):
    return {"verdicts": [{"index": i, "reason": "r", "verdict": v} for i, v in enumerate(verdicts, 1)]}


def test_average_precision_rewards_useful_passages_ranked_first():
    from src.evaluation.ragas_eval import average_precision

    assert average_precision([True, False, True]) == (1 + 2 / 3) / 2
    assert average_precision([False, True]) == 0.5
    assert average_precision([False, False]) == 0.0


def test_faithfulness_is_share_of_supported_claims_and_none_on_skipped_items():
    from src.evaluation.ragas_eval import faithfulness

    assert faithfulness(FakeLLM({"statements": ["a", "b", "c", "d"]}, _v(True, True, False, True)), "ans", ["ctx"]) == 0.75
    skipped = {"verdicts": [{"index": 1, "reason": "r", "verdict": True}]}
    assert faithfulness(FakeLLM({"statements": ["a", "b"]}, skipped), "ans", ["ctx"]) is None
    assert faithfulness(FakeLLM({"statements": []}), "ans", ["ctx"]) is None


def test_answer_relevancy_uses_cosine_and_zero_when_noncommittal():
    from src.evaluation.ragas_eval import answer_relevancy

    llm = FakeLLM({"questions": ["about cats?", "cats again?", "dogs?"], "noncommittal": False})
    assert abs(answer_relevancy(llm, FakeEmbedder(), "cats", "ans") - 2 / 3) < 1e-9
    llm = FakeLLM({"questions": ["cats?"], "noncommittal": True})
    assert answer_relevancy(llm, FakeEmbedder(), "cats", "I cannot answer") == 0.0


def test_score_row_keeps_earlier_scores_and_survives_a_failed_metric():
    from src.evaluation.ragas_eval import score_row

    row = {"question": "cats", "answer": "a", "reference": "r", "contexts": ["c1", "c2"], "faithfulness": 0.5,
           "answer_relevancy": 1.0}
    llm = FakeLLM(_v(False, True), {"statements": ["x"]}, "not a valid output")
    out = score_row(llm, FakeEmbedder(), row)
    assert out == {"faithfulness": 0.5, "answer_relevancy": 1.0, "context_precision": 0.5, "context_recall": None}
