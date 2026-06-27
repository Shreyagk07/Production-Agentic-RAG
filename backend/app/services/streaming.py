"""Streaming query service.

Produces a sequence of structured events for the /query/stream SSE endpoint:

    {"type": "status", "step": "planning"}
    {"type": "plan",   "sub_queries": [...]}
    {"type": "status", "step": "retrieved", "attempt": 1, "chunks": 6}
    {"type": "status", "step": "grading", "sufficient": true}
    {"type": "status", "step": "reformulating", "sub_queries": [...]}   # if retry
    {"type": "sources","sources": [ {content, source, page, ...}, ... ]}
    {"type": "token",  "text": "..."}                                   # repeated
    {"type": "done",   "answer": "...", "grounding_score": 0.9, ...}
    {"type": "error",  "detail": "..."}                                 # on failure

We drive the agent with ``astream(stream_mode="updates")`` so progress events are
emitted in real time, then stream the FINAL (grounding-decided) answer token by
token — so we never stream an answer we'd later retract via abstention.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, AsyncIterator

from langchain_core.documents import Document

from app.agent.contextualize import contextualize_question
from app.agent.graph import agent_graph
from app.config import settings
from app.core.llm import (
    LLMNotConfiguredError,
    active_model_name,
    active_provider,
)
from app.core.observability import trace_config
from app.services.answer_cache import lookup, store
from app.services.generation import TokenUsage

logger = logging.getLogger("agentic_rag.streaming")


def _tokenize(text: str) -> list[str]:
    """Split text into word-ish chunks (word + trailing whitespace) for typing."""

    return re.findall(r"\S+\s*", text) or ([text] if text else [])


def _sources_payload(
    scored: list[tuple[Document, float | None]]
) -> list[dict[str, Any]]:
    """Serialize scored chunks into JSON-safe citation objects."""

    payload: list[dict[str, Any]] = []
    for doc, score in scored:
        payload.append(
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page"),
                "chunk_index": doc.metadata.get("chunk_index"),
                "score": round(float(score), 4) if score is not None else None,
            }
        )
    return payload


async def _node_status_events(node: str, payload: dict[str, Any]) -> AsyncIterator[dict]:
    """Translate a graph node update into user-facing status events."""

    payload = payload or {}
    if node == "plan":
        yield {"type": "plan", "sub_queries": payload.get("sub_queries", [])}
        yield {"type": "status", "step": "retrieving"}
    elif node == "retrieve":
        yield {
            "type": "status",
            "step": "retrieved",
            "attempt": payload.get("attempts"),
            "chunks": len(payload.get("scored_sources", [])),
        }
    elif node == "grade":
        yield {
            "type": "status",
            "step": "grading",
            "sufficient": payload.get("retrieval_sufficient"),
        }
    elif node == "reformulate":
        yield {
            "type": "status",
            "step": "reformulating",
            "sub_queries": payload.get("sub_queries", []),
        }
    elif node == "synthesize":
        yield {"type": "status", "step": "synthesizing"}
    elif node == "ground":
        yield {"type": "status", "step": "grounding"}


async def stream_query_events(
    question: str, k: int | None = None, history: list[dict] | None = None
) -> AsyncIterator[dict]:
    """Yield the full event stream for one streamed query."""

    start = time.perf_counter()

    # Fail fast with a clean event if no LLM key is configured.
    try:
        active_provider()
    except LLMNotConfiguredError as exc:
        yield {"type": "error", "detail": str(exc)}
        return

    # Resolve follow-ups into a standalone question using conversation history.
    question = contextualize_question(question, history)

    # --- Semantic cache hit: stream the cached answer instantly, $0 cost. ---
    hit = lookup(question)
    if hit is not None:
        payload, similarity = hit
        yield {"type": "status", "step": "cache"}
        yield {"type": "sources", "sources": payload["sources"]}
        for token in _tokenize(payload["answer"]):
            yield {"type": "token", "text": token}
            if settings.stream_delay_seconds > 0:
                await asyncio.sleep(settings.stream_delay_seconds)
        yield {
            "type": "done",
            "answer": payload["answer"],
            "abstained": payload.get("abstained", False),
            "grounding_score": payload.get("grounding_score"),
            "attempts": payload.get("attempts"),
            "sub_queries": payload.get("sub_queries"),
            "provider": payload["provider"],
            "model": payload["model"],
            "latency_ms": round((time.perf_counter() - start) * 1000.0, 1),
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "cache_hit": True,
            "cache_similarity": round(similarity, 4),
        }
        return

    # Accumulate node updates to reconstruct the final state.
    final: dict[str, Any] = {}

    try:
        yield {"type": "status", "step": "planning"}
        async for update in agent_graph.astream(
            {"question": question, "k": k or settings.per_subquery_k},
            config=trace_config("agentic-rag-query-stream", {"question": question}),
            stream_mode="updates",
        ):
            for node, payload in update.items():
                final.update(payload or {})
                async for event in _node_status_events(node, payload):
                    yield event
    except Exception as exc:  # noqa: BLE001
        logger.exception("Streaming query failed")
        yield {"type": "error", "detail": f"Query failed: {exc}"}
        return

    answer: str = final.get("answer", "")
    scored: list[tuple[Document, float | None]] = final.get("scored_sources", [])
    sources = _sources_payload(scored)

    # Emit citations BEFORE the answer so the UI can render cards immediately.
    yield {"type": "sources", "sources": sources}

    # Stream the final, grounding-decided answer token by token.
    for token in _tokenize(answer):
        yield {"type": "token", "text": token}
        if settings.stream_delay_seconds > 0:
            await asyncio.sleep(settings.stream_delay_seconds)

    usage: TokenUsage = final.get("usage") or TokenUsage()
    grounding = final.get("grounding_score")
    latency_ms = (time.perf_counter() - start) * 1000.0
    provider = active_provider()
    model = active_model_name()

    # Cache this fresh answer for future paraphrased repeats.
    store(
        question,
        {
            "answer": answer,
            "sources": sources,
            "provider": provider,
            "model": model,
            "grounding_score": round(grounding, 3) if grounding is not None else None,
            "abstained": bool(final.get("abstained", False)),
            "attempts": final.get("attempts"),
            "sub_queries": final.get("sub_queries"),
            "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "total_tokens": usage.total_tokens,
            },
        },
    )

    yield {
        "type": "done",
        "answer": answer,
        "abstained": bool(final.get("abstained", False)),
        "grounding_score": round(grounding, 3) if grounding is not None else None,
        "attempts": final.get("attempts"),
        "sub_queries": final.get("sub_queries"),
        "provider": provider,
        "model": model,
        "latency_ms": round(latency_ms, 1),
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
        },
        "cache_hit": False,
        "cache_similarity": None,
    }
