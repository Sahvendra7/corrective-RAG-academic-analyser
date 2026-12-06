"""Hybrid (keyword + embedding) recall over the notebook's notes."""

from __future__ import annotations

from src.notebook.db import NotebookDB
from src.vectorstore.embeddings import Embedder
from src.vectorstore.lexical import LexicalIndex, rrf


class NoteIndex:
    def __init__(self, db: NotebookDB, embedder: Embedder) -> None:
        self.db, self.embedder = db, embedder
        self._built = -1
        self._notes: list[dict] = []

    def _build(self) -> None:
        if self._built == self.db.version:
            return
        version = self.db.version
        self._notes = self.db.list_notes()
        texts = [n["title"] + "\n" + n["body"] for n in self._notes]
        # shortcut: full rebuild, fine for a few thousand notes, make it incremental above that
        self._vecs = self.embedder.encode(texts) if texts else None
        self._lex = LexicalIndex(texts) if texts else None
        self._built = version

    def search(self, query: str, k: int = 5) -> list[tuple[dict, float]]:
        self._build()
        if not self._notes:
            return []
        cos = self._vecs @ self.embedder.encode_query([query])[0]
        dense = cos.argsort()[::-1].tolist()
        order = rrf(dense, self._lex.rank(query, len(self._notes)))[:k]
        return [(self._notes[i], float(cos[i])) for i in order]

    def recall(self, question: str, previous_question: str | None, min_cosine: float, k: int = 3) -> list[dict]:
        hits = self.search(f"{question} {previous_question}" if previous_question else question, k)
        return [n for n, c in hits if c >= min_cosine][:k]
