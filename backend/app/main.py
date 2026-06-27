"""FastAPI application entrypoint.

Wires up the FastAPI app, logging, CORS (so our Streamlit frontend can call the
API), the health check, and the ingestion/search router. On startup we warm up
the embedding model so the first real request isn't penalized by a cold load.

Run locally with:
    uvicorn app.main:app --reload --app-dir backend
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app import __version__
from app.api.eval import router as eval_router
from app.api.ingestion import router as ingestion_router
from app.api.query import router as query_router
from app.config import settings
from app.core.embeddings import get_embeddings
from app.core.observability import flush as flush_traces
from app.core.observability import observability_enabled
from app.core.reranker import get_reranker

# --- Logging setup -----------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("agentic_rag")


def _seed_sample_if_empty() -> None:
    """Ingest the bundled sample document if the index is currently empty.

    Used for ephemeral deploys so the public demo can answer out of the box.
    """

    from pathlib import Path

    from app.core.vectorstore import vectorstore_count
    from app.services.ingestion import ingest_file

    try:
        if vectorstore_count() > 0:
            logger.info("Index already populated; skipping sample seed.")
            return
        path = Path(settings.seed_sample_path)
        if not path.exists():
            logger.warning("Seed sample not found at %s; skipping.", path)
            return
        stats = ingest_file(path)
        logger.info("Seeded sample: %s (%d chunks)", stats.source, stats.chunks_indexed)
    except Exception as exc:  # noqa: BLE001 - seeding must never block startup
        logger.warning("Sample seeding failed: %s", exc)


# --- Response models for meta endpoints --------------------------------------
class HealthResponse(BaseModel):
    """Schema returned by the health-check endpoint."""

    status: str
    app_name: str
    version: str
    environment: str


class RootResponse(BaseModel):
    """Schema returned by the root endpoint."""

    message: str
    docs_url: str


# --- Application lifecycle ----------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup/shutdown hook.

    On startup we eagerly load the embedding model (one-time cost) so the first
    ingest/search request is fast. Later phases will also warm the re-ranker.
    """

    logger.info("Starting %s v%s (%s)", settings.app_name, __version__, settings.environment)
    logger.info("Warming up embedding model (first run downloads ~130 MB)...")
    get_embeddings()  # cached singleton; subsequent calls are instant
    logger.info("Embedding model ready.")
    if settings.enable_rerank:
        logger.info("Warming up cross-encoder re-ranker (first run downloads ~80 MB)...")
        get_reranker()
        logger.info("Re-ranker ready.")
    logger.info(
        "Langfuse tracing: %s", "ENABLED" if observability_enabled() else "disabled"
    )
    if settings.seed_sample_on_startup:
        _seed_sample_if_empty()
    yield
    flush_traces()  # push any buffered traces before exit (no-op if disabled)
    logger.info("Shutting down %s", settings.app_name)


# --- App instance ------------------------------------------------------------
app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description="An agentic, corrective RAG system with hybrid retrieval, "
    "grounding-based abstention, semantic caching, and live evaluation.",
    lifespan=lifespan,
)

# Permissive CORS for local development. Tightened in Phase 11 (deployment).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Routers -----------------------------------------------------------------
app.include_router(ingestion_router)
app.include_router(query_router)
app.include_router(eval_router)


# --- Meta endpoints ----------------------------------------------------------
@app.get("/", response_model=RootResponse, tags=["meta"])
def root() -> RootResponse:
    """Friendly root endpoint pointing at the interactive API docs."""

    return RootResponse(
        message=f"{settings.app_name} API is running.",
        docs_url="/docs",
    )


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    """Liveness probe returning basic service metadata."""

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=__version__,
        environment=settings.environment,
    )
