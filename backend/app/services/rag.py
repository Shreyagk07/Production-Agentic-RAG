"""RAG orchestration.

Ties retrieval and generation together into one call, measures end-to-end
latency, and returns everything the API needs (answer, scored sources, usage,
provider/model). Retrieval uses the hybrid pipeline by default (Phase 3),
falling back to dense-only when ``settings.enable_hybrid`` is off.

This straight-line pipeline is what the agentic LangGraph replaces in Phase 4.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from langchain_core.documents import Document

from app.agent.graph import agent_graph
from app.config import settings
from app.core.llm import active_model_name, active_provider
from app.core.observability import trace_config
from app.services.generation import TokenUsage, generate_answer
from app.services.retrieval import hybrid_retrieve_with_scores, retrieve_with_scores

logger = logging.getLogger("agentic_rag.rag")


@dataclass
class ScoredChunk:
    """A retrieved chunk paired with its score (None if re-ranking is off)."""

    document: Document
    score: float | None


@dataclass
class QueryResult:
    """Everything we return for one answered query."""

    question: str
    answer: str
    sources: list[ScoredChunk]
    provider: str
    model: str
    latency_ms: float
    usage: TokenUsage
    # Populated by the agentic path (Phase 4); None for the baseline path.
    sub_queries: list[str] | None = None
    # Reliability fields (Phase 5; populated by the agentic path).
    grounding_score: float | None = None
    abstained: bool = False
    attempts: int | None = None


def answer_question(question: str, k: int | None = None) -> QueryResult:
    """Run RAG: (hybrid) retrieve, generate, and time the whole thing."""

    start = time.perf_counter()

    if settings.enable_hybrid or settings.enable_rerank:
        scored = hybrid_retrieve_with_scores(question, k=k)
    else:
        scored = retrieve_with_scores(question, k=k)

    docs = [doc for doc, _ in scored]
    generation = generate_answer(question, docs)

    latency_ms = (time.perf_counter() - start) * 1000.0

    return QueryResult(
        question=question,
        answer=generation.answer,
        sources=[ScoredChunk(document=doc, score=score) for doc, score in scored],
        provider=active_provider(),
        model=active_model_name(),
        latency_ms=round(latency_ms, 1),
        usage=generation.usage,
    )


def answer_question_agentic(question: str, k: int | None = None) -> QueryResult:
    """Run the LangGraph agent: plan -> retrieve-per-subquery -> synthesize."""

    start = time.perf_counter()

    final_state = agent_graph.invoke(
        {"question": question, "k": k or settings.per_subquery_k},
        config=trace_config("agentic-rag-query", {"question": question}),
    )

    latency_ms = (time.perf_counter() - start) * 1000.0

    scored = final_state.get("scored_sources", [])
    grounding = final_state.get("grounding_score")

    return QueryResult(
        question=question,
        answer=final_state.get("answer", ""),
        sources=[ScoredChunk(document=doc, score=score) for doc, score in scored],
        provider=active_provider(),
        model=active_model_name(),
        latency_ms=round(latency_ms, 1),
        usage=final_state.get("usage", TokenUsage()),
        sub_queries=final_state.get("sub_queries"),
        grounding_score=round(grounding, 3) if grounding is not None else None,
        abstained=bool(final_state.get("abstained", False)),
        attempts=final_state.get("attempts"),
    )
