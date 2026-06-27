"""Retrieval service.

Two strategies, same return shape — a list of (Document, score) best-first:

    retrieve_with_scores         -> dense vector search only
    hybrid_retrieve_with_scores  -> dense + BM25, fused with RRF, then re-ranked
                                    by a cross-encoder

``hybrid_retrieve_with_scores`` is the default path for /query (toggled by
``settings.enable_hybrid`` / ``settings.enable_rerank``). All callers depend
only on these functions.
"""

from __future__ import annotations

import logging

from langchain_core.documents import Document

from app.config import settings
from app.core.keyword_index import keyword_index
from app.core.reranker import rerank
from app.core.vectorstore import get_vectorstore

logger = logging.getLogger("agentic_rag.retrieval")


# --- Dense retrieval ---------------------------------------------------------
def retrieve_with_scores(query: str, k: int | None = None) -> list[tuple[Document, float]]:
    """Dense similarity search returning (document, relevance_score) pairs.

    Score is in [0, 1] (cosine), higher is better.
    """

    top_k = k or settings.retrieval_k
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search_with_relevance_scores(query, k=top_k)
    logger.info("Dense retrieval: %d chunks for %r", len(results), query)
    return results


def retrieve(query: str, k: int | None = None) -> list[Document]:
    """Convenience wrapper returning just dense documents (no scores)."""

    return [doc for doc, _score in retrieve_with_scores(query, k=k)]


# --- Fusion helpers ----------------------------------------------------------
def doc_key(doc: Document) -> str:
    """Stable identity for a chunk, used to dedupe across retrievers/sub-queries."""

    source = doc.metadata.get("source")
    chunk_index = doc.metadata.get("chunk_index")
    if source is not None and chunk_index is not None:
        return f"{source}::{chunk_index}"
    # Fallback when metadata is missing: a content prefix.
    return doc.page_content[:200]


def _reciprocal_rank_fusion(
    ranked_lists: list[list[Document]], rrf_constant: int = 60
) -> list[Document]:
    """Fuse multiple ranked lists with Reciprocal Rank Fusion.

    RRF score for a doc = sum over lists of 1 / (rrf_constant + rank). It rewards
    documents that rank highly in *either* retriever without needing the two
    score scales to be comparable — which is exactly why it's robust for mixing
    dense (cosine) and BM25 (term-frequency) results.
    """

    scores: dict[str, float] = {}
    docs_by_key: dict[str, Document] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            key = doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_constant + rank + 1)
            docs_by_key.setdefault(key, doc)

    ordered_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [docs_by_key[key] for key in ordered_keys]


# --- Hybrid retrieval --------------------------------------------------------
def hybrid_retrieve_with_scores(
    query: str, k: int | None = None
) -> list[tuple[Document, float]]:
    """Dense + BM25 → RRF fusion → cross-encoder re-rank → top-k.

    Falls back gracefully: if hybrid/rerank are disabled, or if one retriever
    returns nothing, the pipeline still produces sensible results.
    """

    top_k = k or settings.retrieval_k

    # 1) Gather a wide candidate set from each retriever.
    dense_docs = [doc for doc, _ in retrieve_with_scores(query, k=settings.hybrid_fetch_k)]

    if settings.enable_hybrid:
        keyword_docs = keyword_index.retrieve(query, k=settings.hybrid_fetch_k)
        fused = _reciprocal_rank_fusion([dense_docs, keyword_docs])
        logger.info(
            "Hybrid fusion: %d dense + %d bm25 -> %d fused",
            len(dense_docs),
            len(keyword_docs),
            len(fused),
        )
    else:
        fused = dense_docs

    if not fused:
        return []

    # 2) Re-rank the top fused candidates with the cross-encoder.
    if settings.enable_rerank:
        candidates = fused[: settings.rerank_candidates]
        reranked = rerank(query, candidates, top_n=top_k)
        logger.info("Re-ranked %d candidates -> top %d", len(candidates), len(reranked))
        return reranked

    # No re-ranking: return fused top-k without meaningful per-doc scores.
    return [(doc, None) for doc in fused[:top_k]]  # type: ignore[list-item]
