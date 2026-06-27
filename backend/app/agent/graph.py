"""The agentic, corrective RAG graph.

    START -> plan -> retrieve -> grade
                                   |-- sufficient OR out of attempts --> synthesize
                                   |-- insufficient & attempts left ---> reformulate -> retrieve (loop)
    synthesize -> ground -> END

* plan        : decompose the question into sub-queries
* retrieve    : hybrid-retrieve per sub-query, merge + dedupe (keep best score)
* grade       : does the retrieved context actually support an answer?
* reformulate : rewrite the queries for better recall, then retry retrieval
* synthesize  : write one grounded, cited answer over the merged evidence
* ground      : score how well the answer is supported; abstain if too low

The graph is compiled once at import and reused for every request.
"""

from __future__ import annotations

import logging

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from app.agent.corrective import grade_context, grade_grounding, reformulate_query
from app.agent.planner import plan_query
from app.agent.state import AgentState
from app.config import settings
from app.services.generation import (
    INSUFFICIENT_CONTEXT_REPLY,
    TokenUsage,
    add_usage,
    generate_answer,
)
from app.services.retrieval import doc_key, hybrid_retrieve_with_scores

logger = logging.getLogger("agentic_rag.graph")

# Honest message shown to the user when the system declines to answer.
ABSTENTION_MESSAGE = (
    "I can't answer that confidently based on the provided documents."
)


def _accumulate_usage(state: AgentState, new: TokenUsage) -> TokenUsage:
    """Add ``new`` usage onto whatever is already in state."""

    return add_usage(state.get("usage") or TokenUsage(), new)


# --- Nodes -------------------------------------------------------------------
def plan_node(state: AgentState) -> dict:
    """Decompose the question into sub-queries."""

    sub_queries, usage = plan_query(state["question"])
    return {"sub_queries": sub_queries, "usage": _accumulate_usage(state, usage)}


def _merge_keep_best(
    scored: list[tuple[Document, float | None]]
) -> list[tuple[Document, float | None]]:
    """Dedupe chunks across sub-queries, keeping each chunk's best score."""

    best: dict[str, tuple[Document, float | None]] = {}
    for doc, score in scored:
        key = doc_key(doc)
        current = best.get(key)
        current_score = current[1] if current else None
        if current is None or (score or -1.0) > (current_score or -1.0):
            best[key] = (doc, score)
    return sorted(best.values(), key=lambda pair: (pair[1] or -1.0), reverse=True)


def retrieve_node(state: AgentState) -> dict:
    """Retrieve per sub-query (hybrid), then merge and dedupe the evidence."""

    k = state.get("k") or settings.per_subquery_k
    all_scored: list[tuple[Document, float | None]] = []
    for sub_query in state["sub_queries"]:
        all_scored.extend(hybrid_retrieve_with_scores(sub_query, k=k))

    merged = _merge_keep_best(all_scored)[: settings.agent_max_context_chunks]
    attempts = state.get("attempts", 0) + 1
    logger.info(
        "Retrieval attempt %d: merged to %d chunks across %d sub-quer(ies)",
        attempts,
        len(merged),
        len(state["sub_queries"]),
    )
    return {"scored_sources": merged, "attempts": attempts}


def grade_node(state: AgentState) -> dict:
    """Grade whether the retrieved context can support an answer."""

    docs = [doc for doc, _ in state.get("scored_sources", [])]
    sufficient, reason, usage = grade_context(state["question"], docs)
    return {
        "retrieval_sufficient": sufficient,
        "grade_reason": reason,
        "usage": _accumulate_usage(state, usage),
    }


def reformulate_node(state: AgentState) -> dict:
    """Rewrite the queries for better recall before retrying retrieval."""

    queries, usage = reformulate_query(
        state["question"], state.get("sub_queries", []), state.get("grade_reason", "")
    )
    return {"sub_queries": queries, "usage": _accumulate_usage(state, usage)}


def synthesize_node(state: AgentState) -> dict:
    """Generate one grounded answer over the merged evidence."""

    docs = [doc for doc, _ in state.get("scored_sources", [])]
    generation = generate_answer(state["question"], docs)
    return {
        "answer": generation.answer,
        "usage": _accumulate_usage(state, generation.usage),
    }


def ground_node(state: AgentState) -> dict:
    """Score grounding and abstain if the answer isn't well supported."""

    docs = [doc for doc, _ in state.get("scored_sources", [])]
    answer = state.get("answer", "")

    # If there was no usable context, or the model already declined, abstain.
    if not docs or answer.strip() == INSUFFICIENT_CONTEXT_REPLY:
        logger.info("Abstaining: no supporting context / model declined.")
        return {"grounding_score": 0.0, "abstained": True, "answer": ABSTENTION_MESSAGE}

    score, usage = grade_grounding(answer, docs)
    accumulated = _accumulate_usage(state, usage)

    if score < settings.grounding_threshold:
        logger.info(
            "Abstaining: grounding %.2f < threshold %.2f",
            score,
            settings.grounding_threshold,
        )
        return {
            "grounding_score": score,
            "abstained": True,
            "answer": ABSTENTION_MESSAGE,
            "usage": accumulated,
        }

    return {"grounding_score": score, "abstained": False, "usage": accumulated}


# --- Conditional routing -----------------------------------------------------
def route_after_grade(state: AgentState) -> str:
    """Decide whether to reformulate-and-retry or proceed to synthesis."""

    if state.get("retrieval_sufficient"):
        return "synthesize"
    if state.get("attempts", 0) >= settings.max_corrective_attempts:
        logger.info("Out of corrective attempts; proceeding to synthesize.")
        return "synthesize"
    return "reformulate"


# --- Graph assembly ----------------------------------------------------------
def _build_graph():
    """Construct and compile the corrective agent graph."""

    builder = StateGraph(AgentState)
    builder.add_node("plan", plan_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_node)
    builder.add_node("reformulate", reformulate_node)
    builder.add_node("synthesize", synthesize_node)
    builder.add_node("ground", ground_node)

    builder.add_edge(START, "plan")
    builder.add_edge("plan", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        route_after_grade,
        {"reformulate": "reformulate", "synthesize": "synthesize"},
    )
    builder.add_edge("reformulate", "retrieve")  # the corrective loop
    builder.add_edge("synthesize", "ground")
    builder.add_edge("ground", END)

    return builder.compile()


# Compiled once, reused for every request.
agent_graph = _build_graph()
