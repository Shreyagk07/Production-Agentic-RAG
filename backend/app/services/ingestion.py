"""Document ingestion pipeline.

Pipeline stages:
    load  -> chunk -> stamp citation metadata -> embed & index (in Chroma)

We support three sources:
    * PDF files       (per-page extraction, page numbers preserved)
    * text / markdown (.txt, .md)
    * web URLs        (HTML stripped to text)

Public entrypoints:
    ingest_file(path, source_name) -> IngestStats
    ingest_url(url)                 -> IngestStats
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.core.keyword_index import keyword_index
from app.core.semantic_cache import get_semantic_cache
from app.core.vectorstore import get_vectorstore, persist_vectorstore

logger = logging.getLogger("agentic_rag.ingestion")

# File extensions we know how to load.
SUPPORTED_TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
SUPPORTED_PDF_SUFFIXES = {".pdf"}


@dataclass
class IngestStats:
    """Summary of one ingestion run, returned to the API layer."""

    source: str
    documents_loaded: int  # raw docs from the loader (e.g. PDF pages)
    chunks_created: int
    chunks_indexed: int


class UnsupportedSourceError(ValueError):
    """Raised when we are asked to ingest a file type we don't support."""


# --- Loading -----------------------------------------------------------------
def load_file(path: Path) -> list[Document]:
    """Load a local file into LangChain ``Document`` objects by extension.

    Args:
        path: Path to a ``.pdf``, ``.txt``, ``.md``, or ``.markdown`` file.

    Returns:
        One or more documents (PDFs yield one document per page).

    Raises:
        UnsupportedSourceError: if the extension is not supported.
    """

    suffix = path.suffix.lower()
    if suffix in SUPPORTED_PDF_SUFFIXES:
        # PyPDFLoader yields one Document per page and sets metadata["page"]
        # (0-indexed). We normalize that to a 1-indexed page below.
        return PyPDFLoader(str(path)).load()
    if suffix in SUPPORTED_TEXT_SUFFIXES:
        return TextLoader(str(path), encoding="utf-8").load()
    raise UnsupportedSourceError(
        f"Unsupported file type '{suffix}'. "
        f"Supported: {sorted(SUPPORTED_PDF_SUFFIXES | SUPPORTED_TEXT_SUFFIXES)}"
    )


def load_url(url: str) -> list[Document]:
    """Fetch a web page and load its visible text as a single document."""

    return WebBaseLoader(url).load()


# --- Chunking + metadata -----------------------------------------------------
def _make_splitter() -> RecursiveCharacterTextSplitter:
    """Build the text splitter from configured chunk size/overlap.

    ``add_start_index=True`` records each chunk's character offset within its
    source document — useful later for precise citations / highlighting.
    """

    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )


def _clean_metadata(metadata: dict) -> dict:
    """Keep only Chroma-safe scalar metadata (str/int/float/bool, non-None).

    Chroma rejects ``None`` and complex values, so we drop them defensively.
    """

    return {
        key: value
        for key, value in metadata.items()
        if isinstance(value, (str, int, float, bool))
    }


def chunk_documents(docs: list[Document], source_name: str) -> list[Document]:
    """Split documents into chunks and stamp consistent citation metadata.

    Every chunk gets:
        source       -> human-readable source name (file name or URL)
        page         -> 1-indexed page number (PDFs only; omitted otherwise)
        chunk_index  -> position of this chunk within the whole source
        start_index  -> char offset within its parent document (from splitter)
    """

    chunks = _make_splitter().split_documents(docs)

    cleaned: list[Document] = []
    for index, chunk in enumerate(chunks):
        metadata = _clean_metadata(chunk.metadata)
        metadata["source"] = source_name
        metadata["chunk_index"] = index

        # Normalize the 0-indexed PDF page to a friendly 1-indexed page number.
        if "page" in metadata and isinstance(metadata["page"], int):
            metadata["page"] = metadata["page"] + 1

        chunk.metadata = metadata
        cleaned.append(chunk)

    return cleaned


# --- Indexing ----------------------------------------------------------------
def index_chunks(chunks: list[Document]) -> int:
    """Embed and store chunks in the vector store. Returns count indexed."""

    if not chunks:
        return 0
    vectorstore = get_vectorstore()
    ids = vectorstore.add_documents(chunks)
    # FAISS is in-memory; persist the updated index to disk.
    persist_vectorstore()
    # New chunks were added, so dependent indexes/caches are now stale:
    #  - BM25 keyword index must rebuild
    #  - cached answers may no longer be correct, so drop them
    keyword_index.invalidate()
    get_semantic_cache().clear()
    return len(ids)


# --- Public entrypoints ------------------------------------------------------
def ingest_file(path: Path, source_name: str | None = None) -> IngestStats:
    """Run the full pipeline for a local file."""

    source = source_name or path.name
    logger.info("Ingesting file: %s", source)

    docs = load_file(path)
    chunks = chunk_documents(docs, source_name=source)
    indexed = index_chunks(chunks)

    stats = IngestStats(
        source=source,
        documents_loaded=len(docs),
        chunks_created=len(chunks),
        chunks_indexed=indexed,
    )
    logger.info("Ingest complete: %s", stats)
    return stats


def ingest_url(url: str) -> IngestStats:
    """Run the full pipeline for a web URL."""

    logger.info("Ingesting URL: %s", url)

    docs = load_url(url)
    chunks = chunk_documents(docs, source_name=url)
    indexed = index_chunks(chunks)

    stats = IngestStats(
        source=url,
        documents_loaded=len(docs),
        chunks_created=len(chunks),
        chunks_indexed=indexed,
    )
    logger.info("Ingest complete: %s", stats)
    return stats
