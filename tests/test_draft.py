"""Draft-first routing: answer before grading, correct only when the draft says the passages fall short."""

from __future__ import annotations

import pytest

from src.config import get_settings
from src.pipeline.graph import run_query
from src.pipeline.nodes.draft import declines
from tests.conftest import keyword_grader


@pytest.fixture(autouse=True)
def draft_first(settings_env):
    settings_env.setenv("CRAG_DRAFT_FIRST", "true")
    get_settings.cache_clear()


def nodes(state):
    return [t["node"] for t in state["trace"]]


def test_an_answered_draft_skips_grading_but_is_still_verified(tiny_store, fake_llm):
    state = run_query("What does the retrieval evaluator do?")
    assert nodes(state) == ["retriever", "draft", "hallucination_checker"]
    assert fake_llm.calls == ["generate", "verify"] and state["llm_calls"] == 2
    assert state["evidence"] and state["citations"]


def test_a_flagged_draft_is_rewritten_from_the_same_passages(tiny_store, fake_llm):
    fake_llm.unsupported_seq = [["a made-up claim"], []]
    state = run_query("What does the retrieval evaluator do?")
    assert nodes(state) == ["retriever", "draft", "hallucination_checker", "generator", "hallucination_checker"]
    assert state["evidence"] and not state["hallucination"]


def test_a_declined_draft_runs_the_corrective_steps(tiny_store, fake_llm):
    answers = iter(["The provided sources do not contain the answer.", "It grades passages [1]."])
    fake_llm.answer_fn = lambda q, s: next(answers)
    fake_llm.grade_fn = keyword_grader({"retrieval evaluator": "relevant"})
    state = run_query("What does the retrieval evaluator do?")
    assert nodes(state)[:4] == ["retriever", "draft", "grader", "generator"]
    assert state["answer_text"] == "It grades passages [1]."
    assert [d["grade"] for d in state["evidence"]] == ["relevant"]
    assert state["llm_calls"] == 4  # draft, grade, generate, verify


def test_a_failed_draft_runs_the_corrective_steps(tiny_store, fake_llm):
    fake_llm.fail = {"generate"}
    fake_llm.grade_fn = lambda q, t: "relevant"
    state = run_query("What does the retrieval evaluator do?")
    assert nodes(state)[:3] == ["retriever", "draft", "grader"]


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("The provided context does not contain information about who won.", True),
        ("The sources do not explicitly mention WaveNet.", True),
        ("Based on the context, there is no mention of a NeRF network.", True),
        ("It uses relative attention [1], which does not need the full matrix.", False),
        ("PruneVid does not fine-tune the model; it is training-free [1].", False),
        ("It uses skewing [1]. " + "x" * 400 + " The sources do not mention the run time.", False),
    ],
)
def test_declines(answer, expected):
    assert declines(answer) is expected
