"""
Keyword (TF-IDF) ranking over the index's chunks, and reciprocal rank fusion.

Dense embeddings miss exact terms such as dataset names, acronyms and model
names; TF-IDF catches them. ``FAISSStore.search`` fuses the two ranked lists
with :func:`rrf`, which needs ranks only, so the two score scales never mix.
On the 51-question retrieval set this lifted paper hit@1 from 0.745 to 0.824
and evidence recall@5 from 0.504 to 0.592 (MiniLM embeddings).
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class LexicalIndex:
    """TF-IDF over word unigrams and bigrams, fitted once per index load (about 2 s for 27k chunks)."""

    def __init__(self, texts: list[str]) -> None:
        self.vectorizer = TfidfVectorizer(
            sublinear_tf=True,
            ngram_range=(1, 2),
            min_df=2 if len(texts) >= 50 else 1,  # tiny test indexes have no repeated terms
            stop_words="english",
        )
        self.matrix = self.vectorizer.fit_transform(texts)

    def rank(self, query: str, n: int, allowed: list[int] | None = None) -> list[int]:
        """Up to ``n`` row ids with a positive score, best first, restricted to ``allowed``."""
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        rows = np.asarray(allowed, dtype="int64") if allowed is not None else np.arange(scores.size)
        rows = rows[scores[rows] > 0]
        if rows.size > n:
            rows = rows[np.argpartition(-scores[rows], n)[:n]]
        return rows[np.argsort(-scores[rows], kind="stable")].tolist()


def rrf(*ranked: list[int], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: rows sorted by the sum of ``1 / (k + rank + 1)`` over the lists."""
    return [row for row, _ in sorted(rrf_scores(*ranked, k=k).items(), key=lambda kv: -kv[1])]


def rrf_scores(*ranked: list[int], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for lst in ranked:
        for rank, row in enumerate(lst):
            scores[row] = scores.get(row, 0.0) + 1.0 / (k + rank + 1)
    return scores
