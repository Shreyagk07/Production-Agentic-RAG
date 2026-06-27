"""Question-answering endpoint.

POST /query -> retrieve relevant chunks, generate a grounded answer, and return
it with citations and transparency metadata (provider, model, latency, tokens).
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from app.agent.contextualize import contextualize_question
from app.config import settings
from app.core.llm import LLMNotConfiguredError
from app.schemas import (
    QueryRequest,
    QueryResponse,
    SourceChunk,
    TokenUsageModel,
)
from app.services.answer_cache import build_payload, lookup, store
from app.services.rag import answer_question, answer_question_agentic
from app.services.streaming import stream_query_events

logger = logging.getLogger("agentic_rag.api.query")
router = APIRouter(tags=["query"])


def _response_from_payload(
    question: str,
    payload: dict[str, Any],
    *,
    latency_ms: float,
    cache_hit: bool,
    cache_similarity: float | None,
) -> QueryResponse:
    """Build a QueryResponse from a cached/fresh payload.

    On a cache hit we report zero token usage — the whole point is that no LLM
    call was made, so the per-query cost is $0.
    """

    usage = payload.get("usage", {}) if not cache_hit else {}
    return QueryResponse(
        question=question,
        answer=payload["answer"],
        sources=[SourceChunk(**source) for source in payload["sources"]],
        provider=payload["provider"],
        model=payload["model"],
        latency_ms=round(latency_ms, 1),
        usage=TokenUsageModel(
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            total_tokens=usage.get("total_tokens"),
        ),
        sub_queries=payload.get("sub_queries"),
        grounding_score=payload.get("grounding_score"),
        abstained=payload.get("abstained", False),
        attempts=payload.get("attempts"),
        cache_hit=cache_hit,
        cache_similarity=round(cache_similarity, 4) if cache_similarity is not None else None,
    )


@router.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest) -> QueryResponse:
    """Answer a question grounded in the ingested documents.

    The agentic path is semantic-cache-aware: a paraphrased repeat returns the
    stored answer instantly at $0 cost.
    """

    use_agent = request.agentic and settings.enable_agent

    # Resolve follow-ups into a standalone question using conversation history.
    history = [turn.model_dump() for turn in request.history] if request.history else None
    question = contextualize_question(request.question, history)

    # 1) Semantic cache lookup (agentic path only).
    if use_agent:
        start = time.perf_counter()
        hit = lookup(question)
        if hit is not None:
            payload, similarity = hit
            latency_ms = (time.perf_counter() - start) * 1000.0
            return _response_from_payload(
                question,
                payload,
                latency_ms=latency_ms,
                cache_hit=True,
                cache_similarity=similarity,
            )

    # 2) Cache miss (or baseline path): run the pipeline.
    try:
        if use_agent:
            result = answer_question_agentic(question, k=request.k)
        else:
            result = answer_question(question, k=request.k)
    except LLMNotConfiguredError as exc:
        # No API key configured -> client/config error, not a server bug.
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        logger.exception("Query failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Answer generation failed: {exc}",
        )

    payload = build_payload(result)

    # 3) Store fresh agentic answers for future paraphrased repeats.
    if use_agent:
        store(question, payload)

    return _response_from_payload(
        question,
        payload,
        latency_ms=result.latency_ms,
        cache_hit=False,
        cache_similarity=None,
    )


@router.post("/query/stream")
async def query_stream_endpoint(request: QueryRequest) -> StreamingResponse:
    """Answer a question as a Server-Sent-Events stream.

    Always uses the agentic graph so progress (planning, retrieval attempts,
    grading, reformulation, grounding) can be streamed live, followed by the
    final answer token-by-token. Each SSE message is a JSON object on a single
    ``data:`` line (read it client-side via EventSource / fetch streaming).
    """

    history = [turn.model_dump() for turn in request.history] if request.history else None

    async def event_generator() -> AsyncIterator[str]:
        async for event in stream_query_events(
            request.question, k=request.k, history=history
        ):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Disable proxy buffering so events flush immediately (e.g. nginx).
            "X-Accel-Buffering": "no",
        },
    )
