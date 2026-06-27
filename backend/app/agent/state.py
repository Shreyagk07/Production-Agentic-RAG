"""LangGraph state definition.

The state is a plain ``TypedDict`` threaded through every node. Our flow is
sequential (even the corrective loop runs one node at a time), so each node
reads what it needs, returns a partial dict, and LangGraph merges it in. Token
usage is accumulated manually (read previous + add) since there are no parallel
writers.

``total=False`` so nodes only populate the keys they produce.
"""

from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document

from app.services.generation import TokenUsage


class AgentState(TypedDict, total=False):
    """Shared state for the agentic, corrective RAG graph."""

    # --- Inputs ---
    question: str          # the original user question
    k: int                 # chunks to retrieve per sub-query

    # --- Planning ---
    sub_queries: list[str]

    # --- Retrieval (re-run by the corrective loop) ---
    scored_sources: list[tuple[Document, float | None]]
    attempts: int          # how many retrieval passes have run

    # --- Context grading (corrective loop) ---
    retrieval_sufficient: bool
    grade_reason: str

    # --- Synthesis ---
    answer: str

    # --- Grounding / abstention ---
    grounding_score: float
    abstained: bool

    # --- Accumulated token usage across ALL llm calls in this run ---
    usage: TokenUsage
