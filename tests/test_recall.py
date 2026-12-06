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


def test_concurrent_search_during_rebuild_is_consistent(notebook_db):
    import threading

    idx = NoteIndex(notebook_db, HashingEmbedder())
    errors, stop = [], threading.Event()

    def reader():
        try:
            while not stop.is_set():
                for note, cos in idx.search("graph note"):
                    assert isinstance(note, dict) and isinstance(cos, float)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for i in range(30):
        notebook_db.create_note(f"graph note {i}", "body text", [], None, None)
    stop.set()
    for t in threads:
        t.join()
    assert not errors
