import threading

from src.notebook.recall import NoteIndex
from src.vectorstore.embeddings import HashingEmbedder


def _index(db, *titles):
    for t in titles:
        db.create_note(t, f"notes about {t}", [], None, None)
    return NoteIndex(db, HashingEmbedder())


def test_recall_finds_note_by_exact_term(notebook_db):
    idx = _index(notebook_db, "QM9 molecules", "CRAG evaluator")
    assert idx.recall("results on QM9", None, min_cosine=0.0)[0]["title"] == "QM9 molecules"


def test_recall_threshold_drops_weak_matches(notebook_db):
    idx = _index(notebook_db, "QM9 molecules", "CRAG evaluator")
    assert idx.recall("results on QM9", None, min_cosine=0.99) == []


def test_recall_caps_at_three(notebook_db):
    idx = _index(notebook_db, *[f"graph note {i}" for i in range(6)])
    assert len(idx.recall("graph note", None, min_cosine=0.0)) == 3


def test_index_rebuilds_after_note_change(notebook_db):
    idx = _index(notebook_db, "CRAG evaluator")
    idx.search("zebra")
    notebook_db.create_note("Zebra stripes", "body", [], None, None)
    assert idx.search("zebra")[0][0]["title"] == "Zebra stripes"


def test_empty_notebook_returns_empty(notebook_db):
    assert NoteIndex(notebook_db, HashingEmbedder()).recall("anything", None, 0.0) == []


def test_stop_word_only_notes_do_not_crash(notebook_db):
    notebook_db.create_note("It", "?", [], None, None)
    notebook_db.create_note("What is that", "it is", [], None, None)
    idx = NoteIndex(notebook_db, HashingEmbedder())
    assert idx.search("it is")
    assert idx.recall("it is", None, min_cosine=0.0)
    assert idx._snap[3] is None  # dense-only path ran


class _BlockingEmbedder(HashingEmbedder):
    """The first encode() call after `arm()` parks until `release` is set."""

    def __init__(self):
        super().__init__()
        self.entered, self.release, self._armed = threading.Event(), threading.Event(), False

    def arm(self):
        self._armed = True

    def encode(self, texts, batch_size=64):
        if self._armed:
            self._armed = False
            self.entered.set()
            assert self.release.wait(5)
        return super().encode(texts, batch_size)


def test_concurrent_search_during_rebuild_is_consistent(notebook_db):
    emb = _BlockingEmbedder()
    notebook_db.create_note("graph note 0", "body", [], None, None)
    idx = NoteIndex(notebook_db, emb)
    idx.search("graph")  # first build, not blocked
    notebook_db.create_note("graph note 1", "body", [], None, None)
    emb.arm()
    results, errors = {}, []

    def run(name):
        try:
            results[name] = idx.search("graph note")
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    a = threading.Thread(target=run, args=("a",), daemon=True)
    b = threading.Thread(target=run, args=("b",), daemon=True)
    try:
        a.start()
        assert emb.entered.wait(5)  # rebuild is in progress and parked
        b.start()
        b.join(0.3)  # b must wait for the rebuild, never read half-built state
        assert "b" not in results
    finally:
        emb.release.set()
        a.join(5)
        b.join(5)
    assert not errors
    for name in ("a", "b"):
        assert sorted(n["title"] for n, _ in results[name]) == ["graph note 0", "graph note 1"]
        assert all(isinstance(c, float) for _, c in results[name])
