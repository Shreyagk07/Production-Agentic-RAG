"""Semantic answer cache — a swap seam.

Caches answers keyed by the *embedding* of the question, so paraphrased repeats
hit the cache. Lookup is local cosine similarity over normalized embeddings
(dot product), reusing our existing embedding model — no API calls, microsecond
lookups.

This implementation persists to a local JSON file so the cache survives
restarts. The public surface (``get`` / ``put`` / ``clear``) is deliberately
small so it can be reimplemented over Redis or another store later without
touching callers — get_semantic_cache() is the only thing the app imports.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from app.core.embeddings import get_embeddings

logger = logging.getLogger("agentic_rag.semantic_cache")


class SemanticCache:
    """Embedding-similarity cache backed by a local JSON file."""

    def __init__(self, path: Path, threshold: float, max_entries: int) -> None:
        self._path = path
        self._threshold = threshold
        self._max_entries = max_entries
        self._lock = threading.Lock()

        # Parallel arrays: entries[i] corresponds to row i of the matrix.
        self._entries: list[dict[str, Any]] = []  # {"question": str, "payload": dict}
        self._matrix: np.ndarray | None = None     # shape (n, dim), normalized rows

        self._load()

    # --- Persistence ---------------------------------------------------------
    def _load(self) -> None:
        """Load entries + embeddings from disk, if present."""

        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._entries = raw.get("entries", [])
            embeddings = raw.get("embeddings", [])
            if embeddings:
                self._matrix = np.array(embeddings, dtype=np.float32)
            logger.info("Loaded %d semantic cache entries", len(self._entries))
        except Exception as exc:  # noqa: BLE001 - a corrupt cache must not crash startup
            logger.warning("Failed to load semantic cache (%s); starting empty.", exc)
            self._entries, self._matrix = [], None

    def _save(self) -> None:
        """Persist entries + embeddings to disk."""

        self._path.parent.mkdir(parents=True, exist_ok=True)
        embeddings = self._matrix.tolist() if self._matrix is not None else []
        payload = {"entries": self._entries, "embeddings": embeddings}
        self._path.write_text(json.dumps(payload), encoding="utf-8")

    # --- Public API ----------------------------------------------------------
    def get(self, question: str) -> tuple[dict[str, Any], float] | None:
        """Return (payload, similarity) for the nearest cached question, or None.

        A hit requires cosine similarity >= the configured threshold.
        """

        with self._lock:
            if self._matrix is None or not self._entries:
                return None

            query = np.array(get_embeddings().embed_query(question), dtype=np.float32)
            # Rows are normalized (BGE + normalize_embeddings), so dot == cosine.
            sims = self._matrix @ query
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])

            if best_sim >= self._threshold:
                logger.info("Semantic cache HIT (sim=%.3f)", best_sim)
                return self._entries[best_idx]["payload"], best_sim

            logger.info("Semantic cache MISS (best sim=%.3f)", best_sim)
            return None

    def put(self, question: str, payload: dict[str, Any]) -> None:
        """Store an answer payload keyed by the question's embedding."""

        with self._lock:
            vector = np.array(
                get_embeddings().embed_query(question), dtype=np.float32
            ).reshape(1, -1)

            self._entries.append({"question": question, "payload": payload})
            self._matrix = (
                vector if self._matrix is None else np.vstack([self._matrix, vector])
            )

            # FIFO eviction past the cap.
            if len(self._entries) > self._max_entries:
                overflow = len(self._entries) - self._max_entries
                self._entries = self._entries[overflow:]
                self._matrix = self._matrix[overflow:]

            self._save()
            logger.info("Semantic cache PUT (now %d entries)", len(self._entries))

    def clear(self) -> None:
        """Empty the cache (called when documents change)."""

        with self._lock:
            self._entries, self._matrix = [], None
            self._save()
            logger.info("Semantic cache cleared.")

    def size(self) -> int:
        return len(self._entries)


# --- Singleton factory -------------------------------------------------------
_cache_singleton: SemanticCache | None = None
_factory_lock = threading.Lock()


def get_semantic_cache() -> SemanticCache:
    """Return the process-wide SemanticCache (lazy singleton)."""

    global _cache_singleton
    if _cache_singleton is None:
        with _factory_lock:
            if _cache_singleton is None:
                path = Path(settings.cache_dir) / "semantic_cache.json"
                _cache_singleton = SemanticCache(
                    path=path,
                    threshold=settings.semantic_cache_threshold,
                    max_entries=settings.semantic_cache_max_entries,
                )
    return _cache_singleton
