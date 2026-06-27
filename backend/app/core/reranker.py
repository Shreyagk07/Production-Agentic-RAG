"""Cross-encoder re-ranker.

A cross-encoder reads the query and a candidate chunk TOGETHER and outputs a
single relevance score — far more accurate than comparing independent
embeddings, at the cost of running once per candidate. We therefore re-rank only
a small fused candidate set (see ``services/retrieval.py``).

The raw model output is a logit; we squash it through a sigmoid so scores land
in (0, 1) for clean display and thresholding.
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from app.config import settings

logger = logging.getLogger("agentic_rag.reranker")


@lru_cache
def get_reranker() -> CrossEncoder:
    """Return a cached, CPU-bound cross-encoder model."""

    logger.info("Loading cross-encoder re-ranker: %s", settings.reranker_model)
    return CrossEncoder(settings.reranker_model, max_length=512, device="cpu")


def _sigmoid(x: float) -> float:
    """Map a logit to (0, 1)."""

    return 1.0 / (1.0 + math.exp(-x))


def rerank(
    query: str, docs: list[Document], top_n: int | None = None
) -> list[tuple[Document, float]]:
    """Re-rank ``docs`` for ``query`` and return (document, score) descending.

    Args:
        query: The user query.
        docs: Candidate documents to score.
        top_n: If set, keep only the top N after re-ranking.

    Returns:
        (Document, relevance_score) pairs sorted best-first; score in (0, 1).
    """

    if not docs:
        return []

    pairs = [[query, doc.page_content] for doc in docs]
    raw_scores = get_reranker().predict(pairs)  # numpy array of logits

    ranked = sorted(zip(docs, raw_scores), key=lambda pair: float(pair[1]), reverse=True)
    if top_n is not None:
        ranked = ranked[:top_n]
    return [(doc, _sigmoid(float(score))) for doc, score in ranked]
