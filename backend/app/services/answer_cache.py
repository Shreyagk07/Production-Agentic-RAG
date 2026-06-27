"""Glue between the RAG result types and the semantic cache.

Provides a single, JSON-serializable "payload" shape that both the streamed and
non-streamed endpoints cache and reconstruct from, plus thin lookup/store
wrappers that respect the ``enable_semantic_cache`` toggle.
"""

from __future__ import annotations

from typing import Any

from app.config import settings
from app.core.semantic_cache import get_semantic_cache
from app.services.rag import QueryResult


def build_payload(result: QueryResult) -> dict[str, Any]:
    """Convert a QueryResult into a cacheable, JSON-safe payload."""

    return {
        "answer": result.answer,
        "sources": [
            {
                "content": chunk.document.page_content,
                "source": chunk.document.metadata.get("source", "unknown"),
                "page": chunk.document.metadata.get("page"),
                "chunk_index": chunk.document.metadata.get("chunk_index"),
                "score": round(float(chunk.score), 4) if chunk.score is not None else None,
            }
            for chunk in result.sources
        ],
        "provider": result.provider,
        "model": result.model,
        "grounding_score": result.grounding_score,
        "abstained": result.abstained,
        "attempts": result.attempts,
        "sub_queries": result.sub_queries,
        "usage": {
            "input_tokens": result.usage.input_tokens,
            "output_tokens": result.usage.output_tokens,
            "total_tokens": result.usage.total_tokens,
        },
    }


def lookup(question: str) -> tuple[dict[str, Any], float] | None:
    """Return (payload, similarity) on a cache hit, else None."""

    if not settings.enable_semantic_cache:
        return None
    return get_semantic_cache().get(question)


def store(question: str, payload: dict[str, Any]) -> None:
    """Cache an answer payload (no-op if caching is disabled)."""

    if not settings.enable_semantic_cache:
        return
    get_semantic_cache().put(question, payload)
