"""Ingestion and (temporary) search endpoints.

Endpoints:
    POST /ingest/file  -> upload & ingest a PDF / .txt / .md file
    POST /ingest/url   -> ingest a web page by URL
    GET  /search       -> similarity search over the index (verification helper)

The /search endpoint is a verification helper so we can prove documents are
queryable. Full LLM-backed answering lives at /query (see app/api/query.py).
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status

from app.config import settings
from app.schemas import (
    IngestResponse,
    IngestUrlRequest,
    SearchResponse,
    SourceChunk,
)
from app.services.ingestion import (
    SUPPORTED_PDF_SUFFIXES,
    SUPPORTED_TEXT_SUFFIXES,
    UnsupportedSourceError,
    ingest_file,
    ingest_url,
)
from app.services.retrieval import hybrid_retrieve_with_scores, retrieve_with_scores

logger = logging.getLogger("agentic_rag.api.ingestion")
router = APIRouter(tags=["ingestion"])

ALLOWED_SUFFIXES = SUPPORTED_PDF_SUFFIXES | SUPPORTED_TEXT_SUFFIXES


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file_endpoint(file: UploadFile = File(...)) -> IngestResponse:
    """Upload and ingest a single PDF / text / markdown file."""

    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_SUFFIXES)}",
        )

    # Write the upload to a temp directory we control, then clean it up.
    tmp_dir = Path(tempfile.mkdtemp(prefix="rag_ingest_"))
    tmp_path = tmp_dir / filename
    try:
        with tmp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        stats = ingest_file(tmp_path, source_name=filename)
        return IngestResponse(**stats.__dict__)
    except UnsupportedSourceError as exc:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc))
    except Exception as exc:  # noqa: BLE001 - surface a clean 500 to the client
        logger.exception("File ingestion failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {exc}",
        )
    finally:
        await file.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.post("/ingest/url", response_model=IngestResponse)
def ingest_url_endpoint(request: IngestUrlRequest) -> IngestResponse:
    """Ingest a public web page by URL."""

    try:
        stats = ingest_url(str(request.url))
        return IngestResponse(**stats.__dict__)
    except Exception as exc:  # noqa: BLE001
        logger.exception("URL ingestion failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {exc}",
        )


@router.get("/search", response_model=SearchResponse)
def search_endpoint(
    query: str = Query(..., min_length=1, description="Natural-language query."),
    k: int = Query(default=settings.retrieval_k, ge=1, le=20),
    hybrid: bool = Query(
        default=False,
        description="If true, use hybrid (dense+BM25+rerank); else dense only. "
        "Great for comparing retrieval quality side by side.",
    ),
) -> SearchResponse:
    """Search the index. Set hybrid=true to compare against dense-only."""

    hits = (
        hybrid_retrieve_with_scores(query, k=k)
        if hybrid
        else retrieve_with_scores(query, k=k)
    )

    results = [
        SourceChunk(
            content=doc.page_content,
            source=doc.metadata.get("source", "unknown"),
            page=doc.metadata.get("page"),
            chunk_index=doc.metadata.get("chunk_index"),
            score=round(float(score), 4) if score is not None else None,
        )
        for doc, score in hits
    ]
    return SearchResponse(query=query, k=k, results=results)
