"""Cross-encoder reranking: reads (query, passage) together, unlike the embedder, which encodes each alone."""

from __future__ import annotations

import logging
import threading
from functools import lru_cache

logger = logging.getLogger(__name__)

_lock = threading.Lock()


@lru_cache(maxsize=2)
def _load(model_name: str):
    from sentence_transformers import CrossEncoder

    logger.info("Loading reranker %s", model_name)
    return CrossEncoder(model_name, max_length=512)


def rerank_scores(model_name: str, query: str, texts: list[str]) -> list[float] | None:
    """Relevance of each text to ``query``, or None when the model is unavailable (caller keeps its order)."""
    try:
        with _lock:
            scores = _load(model_name).predict([(query, t) for t in texts], show_progress_bar=False)
        return [float(s) for s in scores]
    except Exception as exc:  # noqa: BLE001 - not downloaded, offline, out of memory
        logger.warning("[RERANKER] unavailable, keeping the retrieval order: %s", exc)
        return None
