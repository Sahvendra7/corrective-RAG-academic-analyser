"""Hybrid retrieval: TF-IDF ranking, RRF fusion, and how FAISSStore.search combines them."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import get_settings
from src.vectorstore.faiss_store import FAISSStore, build_index
from src.vectorstore.lexical import LexicalIndex, rrf
from tests.conftest import make_chunks

QM9_CHUNK = "2402.00002_chunk_1"  # the only chunk that mentions QM9


class ConstEmbedder:
    """Every text gets the same vector, so dense search cannot tell chunks apart."""

    name = "const"
    dim = 8

    def encode(self, texts, batch_size=64):
        return np.ones((len(texts), self.dim), dtype="float32") / np.sqrt(self.dim)


@pytest.fixture
def const_store(settings_env, tmp_path):
    build_index(make_chunks(), tmp_path / "const", embedder=ConstEmbedder())
    return FAISSStore(index_dir=tmp_path / "const", embedder=ConstEmbedder())


def test_rrf_merges_and_orders():
    assert rrf([1, 2, 3], [3, 1])[:2] == [1, 3]


def test_lexical_rank_respects_allowed_and_skips_zero_scores():
    index = LexicalIndex(["alpha beta", "gamma", "alpha"])
    assert index.rank("alpha", 5, allowed=[2]) == [2]
    assert set(index.rank("alpha", 5)) == {0, 2}
    assert index.rank("zeta", 5) == []


def test_hybrid_finds_an_exact_term_dense_cannot(const_store):
    results = const_store.search("QM9", top_k=1)
    assert results[0]["chunk_id"] == QM9_CHUNK and results[0]["rrf_score"] > 0


def test_hybrid_respects_paper_filter_and_excludes(const_store):
    results = const_store.search("molecules QM9", top_k=5, paper_ids=["2402.00002"], exclude_ids={QM9_CHUNK})
    assert results and {r["arxiv_id"] for r in results} == {"2402.00002"}
    assert QM9_CHUNK not in {r["chunk_id"] for r in results}


def test_keyword_only_hit_flows_through_the_pipeline(tiny_store, fake_llm, monkeypatch):
    """A chunk found only by TF-IDF has score None; retrieval, generation and citations must cope."""
    search = tiny_store.search
    monkeypatch.setattr(tiny_store, "search", lambda *a, **kw: [{**r, "score": None} for r in search(*a, **kw)])
    from src.pipeline.graph import run_query

    state = run_query("What does the retrieval evaluator do?")
    assert not state.get("error") and state["citations"]
    assert all(d["score"] is None for d in state["documents"])


def test_hybrid_off_is_dense_only(settings_env, tmp_path):
    settings_env.setenv("CRAG_HYBRID_SEARCH", "false")
    get_settings.cache_clear()
    build_index(make_chunks(), tmp_path / "dense", embedder=ConstEmbedder())
    store = FAISSStore(index_dir=tmp_path / "dense", embedder=ConstEmbedder())
    vector = ConstEmbedder().encode(["QM9"])
    dense_ids = [store.chunks[r]["chunk_id"] for r in store.index.search(vector, 5)[1][0]]
    results = store.search("QM9", top_k=5)
    assert store.lexical is None and [r["chunk_id"] for r in results] == dense_ids
    assert all("rrf_score" not in r for r in results)


def test_bge_queries_get_the_instruction_and_documents_do_not():
    from src.vectorstore.embeddings import QUERY_PREFIXES, SentenceTransformerEmbedder

    seen = []

    class FakeModel:
        def encode(self, texts, **kwargs):
            seen.append(list(texts))
            return np.ones((len(texts), 4), dtype="float32")

        def get_sentence_embedding_dimension(self):
            return 4

    bge = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    bge._model = FakeModel()
    bge.encode(["a passage"])
    bge.encode_query(["a question"])
    assert seen == [["a passage"], [QUERY_PREFIXES["BAAI/bge-small-en-v1.5"] + "a question"]]

    minilm = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    minilm._model = FakeModel()
    minilm.encode_query(["q"])
    assert seen[-1] == ["q"]


def test_reranker_reorders_a_wider_pool_then_cuts_to_top_k(const_store, settings_env, monkeypatch):
    import src.vectorstore.reranker as reranker

    settings_env.setenv("CRAG_RERANK_MODEL", "fake")
    get_settings.cache_clear()
    plain = const_store.search("QM9", top_k=5, rerank=False)
    last = plain[-1]
    assert len(plain) > 1
    monkeypatch.setattr(reranker, "rerank_scores", lambda m, q, texts: [float(t == last["text"]) for t in texts])
    assert [r["chunk_id"] for r in const_store.search("QM9", top_k=1)] == [last["chunk_id"]]
    excluded = const_store.search("QM9", top_k=5, exclude_ids={last["chunk_id"]})
    assert last["chunk_id"] not in [r["chunk_id"] for r in excluded]


def test_reranker_failure_keeps_the_retrieval_order(const_store, settings_env, monkeypatch):
    import src.vectorstore.reranker as reranker

    settings_env.setenv("CRAG_RERANK_MODEL", "fake")
    get_settings.cache_clear()

    def broken(name):
        raise OSError("not downloaded")

    monkeypatch.setattr(reranker, "_load", broken)
    ids = [r["chunk_id"] for r in const_store.search("QM9", top_k=3)]
    assert ids == [r["chunk_id"] for r in const_store.search("QM9", top_k=3, rerank=False)]
