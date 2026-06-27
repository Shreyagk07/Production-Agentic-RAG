"""Vector store factory — THE SWAP SEAM (FAISS implementation).

================================ IMPORTANT =================================
This is the single place the rest of the app talks to a vector database.
Callers use ``get_vectorstore()`` (a LangChain ``VectorStore``) plus the small
helpers below; nothing else imports FAISS directly.

We use FAISS here because it ships prebuilt wheels on all platforms (no C++
compiler needed) and keeps our dependency set small. FAISS is in-memory with
explicit save/load, so:
  * ``get_vectorstore()`` lazily loads the saved index (or creates an empty one)
  * ``persist_vectorstore()`` must be called after adding documents
  * ``get_all_documents()`` / ``vectorstore_count()`` expose the corpus for the
    BM25 index and startup checks

To migrate to pgvector / Qdrant / Chroma later, reimplement these functions to
return that backend's LangChain wrapper — no caller changes.
===========================================================================
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.config import settings
from app.core.embeddings import get_embeddings

logger = logging.getLogger("agentic_rag.vectorstore")

_store: FAISS | None = None
_lock = threading.Lock()


def _index_dir() -> Path:
    return Path(settings.faiss_persist_dir)


def _load_or_create() -> FAISS:
    """Load the persisted FAISS index, or create an empty one."""

    embeddings = get_embeddings()
    index_dir = _index_dir()

    # FAISS.load_local writes index.faiss + index.pkl into the directory.
    if (index_dir / "index.faiss").exists():
        logger.info("Loading FAISS index from '%s'", index_dir)
        return FAISS.load_local(
            str(index_dir),
            embeddings,
            allow_dangerous_deserialization=True,  # our own local, trusted file
        )

    # Create an empty index sized to the embedding dimension. We use L2 distance
    # over normalized embeddings (normalize_L2=True), so nearest-by-distance is
    # equivalent to highest cosine similarity.
    logger.info("Creating new empty FAISS index at '%s'", index_dir)
    dimension = len(embeddings.embed_query("dimension probe"))
    index = faiss.IndexFlatL2(dimension)
    return FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
        normalize_L2=True,
    )


def get_vectorstore() -> FAISS:
    """Return the cached, persistent FAISS vector store."""

    global _store
    if _store is None:
        with _lock:
            if _store is None:
                _store = _load_or_create()
    return _store


def persist_vectorstore() -> None:
    """Persist the in-memory FAISS index to disk (call after adding docs)."""

    index_dir = _index_dir()
    index_dir.mkdir(parents=True, exist_ok=True)
    get_vectorstore().save_local(str(index_dir))
    logger.info("Persisted FAISS index to '%s'", index_dir)


def get_all_documents() -> list[Document]:
    """Return every stored chunk (used to (re)build the BM25 keyword index)."""

    docstore = get_vectorstore().docstore
    # InMemoryDocstore keeps documents in a private dict keyed by id.
    return list(getattr(docstore, "_dict", {}).values())


def vectorstore_count() -> int:
    """Number of chunks currently indexed."""

    return len(getattr(get_vectorstore().docstore, "_dict", {}))


def reset_vectorstore() -> None:
    """Drop the cached store so the next call reloads/recreates it.

    Used by the eval harness to start from a clean, isolated index.
    """

    global _store
    with _lock:
        _store = None
