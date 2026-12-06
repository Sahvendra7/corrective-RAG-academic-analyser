import json
from pathlib import Path

from src.evaluation.notes_eval import (
    cost,
    decision_confusion,
    duplicate_pairs,
    memory_recall_at_3,
    note_recall,
    rewrite_hit_at_5,
)
from src.vectorstore.embeddings import HashingEmbedder

SESSIONS = Path(__file__).resolve().parents[1] / "src" / "evaluation" / "notes_sessions.jsonl"


def test_decision_confusion_counts_each_pair():
    rows = [
        {"expected_action": "create", "action": "skip"},
        {"expected_action": "create", "action": "create"},
        {"expected_action": "skip", "action": "skip"},
    ]
    m = decision_confusion(rows)
    assert m["create"]["skip"] == 1
    assert m["create"]["create"] == 1
    assert m["skip"]["skip"] == 1
    assert m["update"]["update"] == 0


def test_note_recall_counts_facts_found_in_notes():
    notes = [{"title": "T", "body": "The model is trained on QM9 molecules with a graph network."}]
    facts = ["The model is trained on QM9 molecules.", "Accuracy improves by twelve points on ImageNet."]
    assert note_recall(notes, facts) == 0.5


def test_note_recall_without_facts_is_none():
    assert note_recall([], []) is None


def test_duplicate_pairs_finds_identical_notes():
    a = {"title": "QM9", "body": "graph network on molecules"}
    b = {"title": "Retrieval", "body": "dense passage retrieval for questions"}
    assert duplicate_pairs([a, dict(a), b], HashingEmbedder()) == 1
    assert duplicate_pairs([a], HashingEmbedder()) == 0


def test_memory_recall_at_3_uses_only_rows_expecting_recall():
    rows = [
        {"expect_recall_of": "c1:1", "gold_paper": "p1", "recalled_papers": [["p9"], ["p1"]]},
        {"expect_recall_of": "c1:2", "gold_paper": "p2", "recalled_papers": [["p8"], ["p7"], ["p6"], ["p2"]]},
        {"expect_recall_of": None, "gold_paper": "p3", "recalled_papers": []},
    ]
    assert memory_recall_at_3(rows) == 0.5
    assert memory_recall_at_3([]) is None


def test_rewrite_hit_at_5_uses_only_rewritten_rows():
    rows = [
        {"rewritten": True, "gold_paper": "p1", "retrieved_papers": ["p2", "p1"]},
        {"rewritten": True, "gold_paper": "p1", "retrieved_papers": ["p2", "p3", "p4", "p5", "p6", "p1"]},
        {"rewritten": False, "gold_paper": "p1", "retrieved_papers": []},
        {"rewritten": True, "gold_paper": None, "retrieved_papers": []},
    ]
    assert rewrite_hit_at_5(rows) == 0.5


def test_cost_averages_per_turn():
    rows = [
        {"tool_calls": 2, "invalid_calls": 1, "seconds": 3.0},
        {"tool_calls": 0, "invalid_calls": 0, "seconds": 1.0},
    ]
    assert cost(rows) == {"tool_calls": 1.0, "invalid_calls": 0.5, "seconds": 2.0}


def test_sessions_file_is_valid():
    rows = [json.loads(line) for line in SESSIONS.read_text().splitlines() if line.strip()]
    assert {r["chat"] for r in rows} == {f"c{i}" for i in range(1, 7)}
    assert 18 <= len(rows) <= 26
    seen: set[str] = set()
    for r in rows:
        assert r["expected_action"] in {"create", "update", "skip"}
        assert r["question"].strip()
        if r["expect_recall_of"]:
            assert r["expect_recall_of"] in seen, r
        seen.add(f'{r["chat"]}:{r["turn"]}')
    assert len(seen) == len(rows)


def test_play_shares_answers_and_records_rows():
    from src.evaluation.notes_eval import load_sessions, play
    from src.notebook.notes_agent import NoteDecision

    turns = load_sessions()[:3]
    answers = {
        f'{t["chat"]}:{t["turn"]}': {
            "key": f'{t["chat"]}:{t["turn"]}',
            "query": t["question"],
            "result": {"answer": "a", "citations": [], "evidence": [{"arxiv_id": "p1", "text": "x"}]},
        }
        for t in turns
    }
    seen = []

    def agent(db, ctx, index, llm):
        seen.append(ctx.message_id)
        return NoteDecision("skip", "nothing to note", None, 0, 0)

    rows, notes = play(agent, turns, answers, HashingEmbedder(), llm=None)
    assert len(rows) == len(seen) == 3
    assert [r["action"] for r in rows] == ["skip"] * 3
    assert rows[0]["retrieved_papers"] == ["p1"] and rows[0]["rewritten"] is False
    assert notes == []
