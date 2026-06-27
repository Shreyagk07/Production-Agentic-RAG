"""BM25 keyword index.

BM25 needs the whole corpus in memory, so we load every chunk out of the vector
store and build an in-memory ``BM25Retriever``. The index is built lazily and
cached; ``invalidate()`` (called after each ingestion) forces a rebuild on the
next query so newly-added documents become searchable.

This is fine for a single-process MVP. For a multi-worker deployment you'd move
the keyword index to a shared service (e.g. an OpenSearch/Elasticsearch BM25) —
another clean swap point.
"""

from __future__ import annotations

import logging
import threading

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from app.config import settings
from app.core.vectorstore import get_all_documents

logger = logging.getLogger("agentic_rag.keyword_index")


class KeywordIndex:
    """Lazily-built, thread-safe BM25 index over all stored chunks."""

    def __init__(self) -> None:
        self._retriever: BM25Retriever | None = None
        self._built: bool = False
        self._lock = threading.Lock()

    def _load_corpus(self) -> list[Document]:
        """Pull every chunk (text + metadata) out of the vector store."""

        return get_all_documents()

    def _build(self) -> None:
        """(Re)build the BM25 retriever from the current corpus."""

        corpus = self._load_corpus()
        if corpus:
            retriever = BM25Retriever.from_documents(corpus)
            retriever.k = settings.hybrid_fetch_k
            self._retriever = retriever
        else:
            self._retriever = None
        self._built = True
        logger.info("Built BM25 index over %d chunks", len(corpus))

    def retrieve(self, query: str, k: int | None = None) -> list[Document]:
        """Return up to ``k`` BM25-ranked documents (empty if corpus is empty)."""

        with self._lock:
            if not self._built:
                self._build()
            if self._retriever is None:
                return []
            self._retriever.k = k or settings.hybrid_fetch_k
            return self._retriever.invoke(query)

    def invalidate(self) -> None:
        """Mark the index stale so it rebuilds on the next retrieve()."""

        with self._lock:
            self._built = False
            self._retriever = None
        logger.info("BM25 index invalidated (will rebuild on next query).")


# Module-level singleton shared across the app.
keyword_index = KeywordIndex()
