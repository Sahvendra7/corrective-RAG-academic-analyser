"""Hybrid (keyword + embedding) recall over the notebook's notes."""

from __future__ import annotations

import threading

from src.notebook.db import NotebookDB
from src.vectorstore.embeddings import Embedder
from src.vectorstore.lexical import LexicalIndex, rrf


class NoteIndex:
    def __init__(self, db: NotebookDB, embedder: Embedder) -> None:
        self.db, self.embedder = db, embedder
        self._lock = threading.Lock()
        self._snap: tuple = (-1, [], None, None)  # (version, notes, vecs, lex), replaced whole

    def _snapshot(self) -> tuple:
        snap = self._snap
        if snap[0] == self.db.version:  # fast path: no lock while the index is current
            return snap
        with self._lock:
            version = self.db.version
            if self._snap[0] != version:
                notes = self.db.list_notes()
                texts = [n["title"] + "\n" + n["body"] for n in notes]
                # shortcut: full rebuild, fine for a few thousand notes, make it incremental above that
                vecs = self.embedder.encode(texts) if texts else None
                try:
                    lex = LexicalIndex(texts) if texts else None
                except ValueError:  # only stop words / empty vocabulary: dense-only recall
                    lex = None
                self._snap = (version, notes, vecs, lex)
            return self._snap

    def search(self, query: str, k: int = 5) -> list[tuple[dict, float]]:
        _, notes, vecs, lex = self._snapshot()
        if not notes:
            return []
        cos = vecs @ self.embedder.encode_query([query])[0]
        dense = cos.argsort()[::-1].tolist()
        order = rrf(dense, lex.rank(query, len(notes)) if lex is not None else [])[:k]
        return [(notes[i], float(cos[i])) for i in order]

    def recall(self, question: str, previous_question: str | None, min_cosine: float, k: int = 3) -> list[dict]:
        hits = self.search(f"{question} {previous_question}" if previous_question else question, k)
        return [n for n, c in hits if c >= min_cosine][:k]
