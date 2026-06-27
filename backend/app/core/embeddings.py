"""Local embedding model.

We use a HuggingFace sentence-transformer (BGE-small by default) running on
CPU — free, private, and no API key. The model is loaded lazily and cached so
it is initialized exactly once per process (the first call triggers a one-time
~130 MB download that is then cached on disk).

``normalize_embeddings=True`` produces unit-length vectors so cosine similarity
is meaningful — we pair this with a cosine-distance Chroma collection in
``vectorstore.py``.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from app.config import settings

logger = logging.getLogger("agentic_rag.embeddings")


@lru_cache
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached, CPU-bound embedding model instance.

    Returns:
        A LangChain ``Embeddings`` object usable for both documents and queries.
    """

    logger.info("Loading embedding model: %s", settings.embedding_model)
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        # Force CPU so this works identically on any free machine / free tier.
        model_kwargs={"device": "cpu"},
        # Normalize so dot-product == cosine similarity.
        encode_kwargs={"normalize_embeddings": True},
    )
