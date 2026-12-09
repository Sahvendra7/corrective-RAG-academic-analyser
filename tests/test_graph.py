"""Corrective control flow end to end: real graph + real FAISS index, fake LLM and fake Tavily."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import get_settings
from langgraph.graph import END

from src.pipeline.graph import recursion_limit, route_after_grader, route_after_verifier, run_query
from src.pipeline.nodes.generator import ABSTAIN_MESSAGE, NO_CITATIONS, PARTIAL_EVIDENCE, select_evidence
from src.pipeline.nodes.grader import GRADER_FAILED
from src.pipeline.nodes.retriever import INDEX_UNAVAILABLE, set_store
from src.pipeline.nodes.web_search import WEB_DISABLED, WEB_NO_KEY
from tests.conftest import keyword_grader

WEB_RESULT = {"title": "CRAG explained", "url": "https://example.com/crag", "content": "Corrective RAG uses a retrieval evaluator.", "score": 0.9}


def nodes(state):
    return [t["node"] for t in state["trace"]]


def test_relevant_path_generates_cited_answer(tiny_store, fake_llm):
    fake_llm.grade_fn = keyword_grader({"retrieval evaluator": "relevant"})
    state = run_query("What does the retrieval evaluator do?")
    assert nodes(state) == ["retriever", "grader", "generator", "hallucination_checker"]
    assert state["grade"] == "relevant" and state["source"] == "faiss"
    assert [d["grade"] for d in state["evidence"]] == ["relevant"]  # only relevant passages
    assert state["citations"][0]["chunk_id"] == "2401.00001_chunk_0"
    assert "**Sources**" in state["generation"] and "p. 3" in state["generation"]
    assert fake_llm.calls == ["grade", "generate", "verify"]  # one batched grading call
    assert state["llm_calls"] == 3


def test_ambiguous_loop_is_bounded_and_never_duplicates(tiny_store, fake_llm, settings_env):
    settings_env.setenv("CRAG_MAX_REWRITES", "2")
    settings_env.setenv("CRAG_TOP_K", "2")
    get_settings.cache_clear()
    fake_llm.grade_fn = lambda q, t: "ambiguous"
    state = run_query("Something only loosely covered")
    assert state["retry_count"] == 2
    assert nodes(state).count("rewriter") == 2
    ids = [d["chunk_id"] for d in state["documents"]]
    assert len(ids) == len(set(ids)) == 5  # retries fetched new passages only
    assert WEB_NO_KEY in state["warnings"]
    # Only ambiguous passages and no web results: answer from them, flagged as partial evidence.
    assert len(state["evidence"]) == 5 and "generate" in fake_llm.calls
    assert PARTIAL_EVIDENCE in state["warnings"]


def test_ambiguous_passages_below_the_rerank_floor_are_not_evidence():
    doc = lambda i, s, g="ambiguous": {"chunk_id": str(i), "grade": g, "source": "faiss", "rerank_score": s}
    ids = lambda docs: [d["chunk_id"] for d in select_evidence({"documents": docs})]
    assert ids([doc(1, 1.5), doc(2, -8.0), doc(3, None)]) == ["1", "3"]  # None: not reranked
    assert ids([doc(1, -8.0), doc(2, -9.0)]) == []  # off-topic question: abstain
    assert ids([doc(1, 2.0, "relevant"), doc(2, -8.0)]) == ["1", "2"]  # the floor is for the fallback only


def test_relevant_passages_come_first_with_ambiguous_neighbours(settings_env):
    settings_env.setenv("CRAG_MAX_EVIDENCE_DOCS", "3")
    get_settings.cache_clear()
    doc = lambda i, g, src="faiss": {"chunk_id": str(i), "grade": g, "source": src}
    docs = [doc(1, "ambiguous"), doc(2, "irrelevant"), doc(3, "relevant"), doc(4, "ambiguous"), doc(5, "ambiguous")]
    chosen = select_evidence({"documents": docs})
    assert [d["chunk_id"] for d in chosen] == ["3", "1", "4"]  # relevant first, irrelevant dropped, capped


def test_ambiguous_passages_join_usable_web_results(tiny_store, fake_llm, fake_web, settings_env):
    settings_env.setenv("CRAG_MAX_REWRITES", "0")
    get_settings.cache_clear()
    results, _ = fake_web
    results.append(WEB_RESULT)
    fake_llm.grade_fn = lambda q, t: "relevant" if t.startswith("Corrective RAG uses") else "ambiguous"
    state = run_query("What is corrective RAG?")
    sources = [d["source"] for d in state["evidence"]]
    assert "web" in sources and "faiss" in sources  # paper context kept next to the web answer
    assert all(d["grade"] == "ambiguous" for d in state["evidence"] if d["source"] == "faiss")
    assert "generate" in fake_llm.calls


@pytest.mark.parametrize("max_rewrites", [0, 1, 3, 5])
def test_termination_within_recursion_limit(tiny_store, fake_llm, settings_env, max_rewrites):
    settings_env.setenv("CRAG_MAX_REWRITES", str(max_rewrites))
    settings_env.setenv("CRAG_TOP_K", "1")
    settings_env.setenv("CRAG_MAX_REGENERATIONS", "2")
    get_settings.cache_clear()
    fake_llm.grade_fn = lambda q, t: "ambiguous"
    fake_llm.unsupported = ["never satisfied"]
    state = run_query("never good enough")
    assert state["retry_count"] == max_rewrites
    assert len(state["trace"]) <= recursion_limit()
    assert not state.get("error")


def test_irrelevant_goes_to_web_and_web_results_are_graded(tiny_store, fake_llm, fake_web):
    results, calls = fake_web
    results += [WEB_RESULT, {"title": "Spam", "url": "https://spam.example", "content": "Buy cheap watches.", "score": 0.5}]
    fake_llm.grade_fn = keyword_grader({"corrective rag": "relevant"})
    state = run_query("What is corrective RAG?")
    assert nodes(state)[:3] == ["retriever", "grader", "web_search"]
    assert state["retry_count"] == 0 and state["web_search_used"] and calls == ["What is corrective RAG?"]
    assert [d["url"] for d in state["evidence"]] == ["https://example.com/crag"]  # spam graded out
    assert state["source"] == "web" and state["citations"][0]["source"] == "web"


def test_no_evidence_abstains_without_generation_call(tiny_store, fake_llm):
    fake_llm.grade_fn = lambda q, t: "irrelevant"
    state = run_query("Who won the 1998 football world cup?", allow_web_search=False)
    assert state["generation"] == ABSTAIN_MESSAGE.format(web="")
    assert "generate" not in fake_llm.calls and "verify" not in fake_llm.calls
    assert WEB_DISABLED in state["warnings"] and state["source"] == "none"


def test_irrelevant_without_web_tries_rewrites_first(tiny_store, fake_llm, settings_env):
    settings_env.setenv("CRAG_MAX_REWRITES", "1")
    get_settings.cache_clear()
    fake_llm.grade_fn = lambda q, t: "irrelevant"
    state = run_query("unknown topic")
    assert "rewriter" in nodes(state) and state["retry_count"] == 1


def test_grader_failure_is_visible_and_does_not_loop(tiny_store, fake_llm):
    fake_llm.fail = {"grade"}
    state = run_query("What does the retrieval evaluator do?")
    assert "rewriter" not in nodes(state)
    assert GRADER_FAILED in state["warnings"]
    assert state["evidence"] and all(d["grade"] == "ungraded" for d in state["evidence"])


def test_verifier_failure_marks_answer_unverified(tiny_store, fake_llm):
    fake_llm.fail = {"verify"}
    state = run_query("What does the retrieval evaluator do?")
    assert state["hallucination"] is True and state["grounding"]["checked"] is False
    assert "Unverified" in state["generation"]


def test_unsupported_claims_and_numbers_are_annotated(tiny_store, fake_llm):
    fake_llm.grade_fn = keyword_grader({"popqa": "relevant"})
    fake_llm.answer_fn = lambda q, s: "CRAG improves PopQA by 42.7 points [1]."
    fake_llm.unsupported = ["improves PopQA by 42.7 points"]
    state = run_query("How much does CRAG improve PopQA?")
    assert state["hallucination"] is True
    assert state["grounding"]["unsupported_numbers"] == ["42.7"]
    assert "Possibly unsupported" in state["generation"] and "42.7" in state["generation"]


def test_flag_without_listed_claims_shows_the_reasoning(tiny_store, fake_llm):
    # qwen3.5:9b sometimes says hallucination=true but lists no claim; the user must still see why.
    fake_llm.verdict = {"hallucination": True, "reasoning": "Source 1 only says it explores X.", "unsupported_claims": []}
    state = run_query("What does the retrieval evaluator do?")
    assert state["hallucination"] is True
    assert "Source 1 only says it explores X." in state["generation"]


def test_fabricated_citations_are_removed(tiny_store, fake_llm):
    fake_llm.grade_fn = keyword_grader({"retrieval evaluator": "relevant"})
    fake_llm.answer_fn = lambda q, s: "It scores documents [1][4]. Sources: [4] Invented Paper, 2099"
    state = run_query("What does the retrieval evaluator do?")
    assert state["answer_text"] == "It scores documents [1]."
    assert state["grounding"]["invalid_citations"] == [4]
    assert "Invented Paper" not in state["generation"]


def test_generation_failure_is_reported(tiny_store, fake_llm):
    fake_llm.fail = {"generate"}
    state = run_query("What does the retrieval evaluator do?")
    assert "could not be generated" in state["generation"] and state["error"]
    assert "hallucination_checker" not in nodes(state)


def test_missing_index_is_reported_not_hidden(settings_env, fake_llm):
    from src.vectorstore.embeddings import HashingEmbedder
    from src.vectorstore.faiss_store import FAISSStore

    set_store(FAISSStore(index_dir=Path("/nonexistent"), embedder=HashingEmbedder()))
    try:
        state = run_query("anything", allow_web_search=False)
    finally:
        set_store(None)
    assert INDEX_UNAVAILABLE in state["warnings"]
    assert state["source"] == "none"


def test_paper_filter_restricts_retrieval(tiny_store, fake_llm):
    state = run_query("retrieval evaluator", paper_ids=["2402.00002"])
    assert {d["arxiv_id"] for d in state["documents"]} == {"2402.00002"}


def test_routing_table():
    base = {"retry_count": 0, "allow_web_search": True}
    assert route_after_grader({**base, "grade": "relevant"}) == "generator"
    assert route_after_grader({**base, "grade": "ambiguous"}) == "rewriter"
    assert route_after_grader({**base, "grade": "ambiguous", "grader_failed": True}) == "generator"
    assert route_after_grader({**base, "grade": "ambiguous", "retry_count": 99}) == "web_search"


def test_missing_api_key_gives_clean_error(tiny_store, settings_env):
    from src.pipeline import llm_factory
    from src.pipeline.graph import LLM_NOT_CONFIGURED

    llm_factory.reset_llms()
    state = run_query("What does the retrieval evaluator do?")
    assert state["error"] == "LLMNotConfiguredError"
    assert state["generation"] == LLM_NOT_CONFIGURED


def test_generator_prompt_requires_faithful_attribution():
    from src.pipeline.nodes.generator import GENERATOR_SYSTEM_PROMPT

    rule = next(line for line in GENERATOR_SYSTEM_PROMPT.splitlines() if "explores" in line)
    assert '"uses"' in rule


Q = "What does the retrieval evaluator do?"


def test_unsupported_claims_trigger_one_regeneration(tiny_store, fake_llm):
    fake_llm.unsupported_seq = [["claim A"], []]
    state = run_query(Q)
    assert fake_llm.calls == ["grade", "generate", "verify", "generate", "verify"]
    assert state["regen_count"] == 1 and state["hallucination"] is False
    assert "claim A" not in fake_llm.prompts[0] and "claim A" in fake_llm.prompts[1]  # feedback only on the rewrite
    assert "Possibly unsupported" not in state["generation"]
    assert any(t["detail"].startswith("regenerated: ") for t in state["trace"])


def test_regeneration_is_bounded(tiny_store, fake_llm):
    fake_llm.unsupported = ["claim A"]  # verifier never satisfied
    state = run_query(Q)
    assert fake_llm.calls.count("generate") == 2 and state["hallucination"] is True
    assert state["generation"].count("Possibly unsupported") == 1


def test_no_regeneration_when_verifier_failed(tiny_store, fake_llm):
    fake_llm.fail = {"verify"}
    assert run_query(Q)["regen_count"] == 0


def test_no_regeneration_when_disabled(tiny_store, fake_llm, settings_env):
    settings_env.setenv("CRAG_MAX_REGENERATIONS", "0")
    get_settings.cache_clear()
    fake_llm.unsupported = ["claim A"]
    run_query(Q)
    assert fake_llm.calls.count("generate") == 1


def test_no_regeneration_when_time_budget_spent(settings_env):
    state = {"grounding": {"checked": True, "unsupported_claims": ["x"]}, "regen_count": 0,
             "trace": [{"node": "grader", "ms": 95_000.0}]}
    assert route_after_verifier(state) == END  # 95 s > 180 s / 2


def test_regenerated_answer_without_citations_is_warned(tiny_store, fake_llm):
    answers = iter(["The evaluator scores passages [1].", "The evaluator scores passages."])
    fake_llm.answer_fn = lambda q, s: next(answers)
    fake_llm.unsupported_seq = [["claim A"], []]
    state = run_query(Q)
    assert NO_CITATIONS in state["warnings"] and state["trace"][-1]["node"] == "hallucination_checker"


def test_failed_regeneration_keeps_the_first_answer(tiny_store, fake_llm):
    fake_llm.unsupported = ["claim A"]
    real = fake_llm.invoke

    def invoke(messages):
        if "Rewrite the answer" in messages[-1].content:
            fake_llm.calls.append("generate")
            raise RuntimeError("simulated timeout")
        return real(messages)

    fake_llm.invoke = invoke
    state = run_query(Q)
    assert state["answer_text"] == "The answer is X [1]." and not state.get("error")
    assert state["hallucination"] is True and fake_llm.calls.count("verify") == 1
    assert state["generation"].count("Possibly unsupported") == 1

