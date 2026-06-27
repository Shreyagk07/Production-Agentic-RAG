"""Corrective-RAG helpers: context grading, query reformulation, grounding.

Each function calls the LLM with *structured output* and returns its result plus
token usage. All three degrade gracefully — a failure here must never crash a
query, only make the system more conservative (treat as insufficient / low
grounding), which is the safe direction for a reliability feature.
"""

from __future__ import annotations

import logging

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from app.config import settings
from app.core.llm import get_llm
from app.services.generation import TokenUsage, extract_usage, format_context

logger = logging.getLogger("agentic_rag.corrective")


# --- 1. Context grading ------------------------------------------------------
class ContextGrade(BaseModel):
    """Whether the retrieved context can support an answer."""

    sufficient: bool = Field(
        ..., description="True only if the context contains enough information to answer."
    )
    reasoning: str = Field(..., description="One sentence explaining the judgment.")


_GRADE_SYSTEM = (
    "You are a strict retrieval grader for a document Q&A system.\n"
    "Given a QUESTION and retrieved CONTEXT, decide whether the context actually "
    "contains the information needed to answer the question.\n"
    "Be strict: if the context is only loosely related, off-topic, or missing key "
    "facts, mark it INSUFFICIENT. Do not use outside knowledge."
)


def grade_context(question: str, docs: list[Document]) -> tuple[bool, str, TokenUsage]:
    """Grade whether ``docs`` can support an answer to ``question``.

    Returns (sufficient, reasoning, usage). On failure returns
    (False, <reason>, empty-usage) — i.e. conservatively insufficient.
    """

    if not docs:
        return False, "No context was retrieved.", TokenUsage()

    llm = get_llm()
    grader = llm.with_structured_output(ContextGrade, include_raw=True)
    human = f"QUESTION:\n{question}\n\nCONTEXT:\n{format_context(docs)}"

    try:
        result = grader.invoke([("system", _GRADE_SYSTEM), ("human", human)])
        parsed: ContextGrade | None = result.get("parsed")
        usage = extract_usage(result.get("raw")) if result.get("raw") else TokenUsage()
        if parsed is None:
            raise ValueError("grader returned no parsed output")
        logger.info("Context graded: sufficient=%s (%s)", parsed.sufficient, parsed.reasoning)
        return parsed.sufficient, parsed.reasoning, usage
    except Exception as exc:  # noqa: BLE001
        logger.warning("Context grading failed (%s); treating as insufficient.", exc)
        return False, f"Grading failed: {exc}", TokenUsage()


# --- 2. Query reformulation --------------------------------------------------
class ReformulatedQueries(BaseModel):
    """Improved search queries to try after a weak retrieval."""

    queries: list[str] = Field(
        ...,
        description="Alternative, more retrievable phrasings / decompositions of the question.",
    )


_REFORMULATE_SYSTEM = (
    "You are a query-reformulation assistant for a document retrieval system.\n"
    "The previous search did NOT retrieve enough relevant context.\n"
    "Rewrite the user's question into better search queries: use synonyms, expand "
    "abbreviations, add likely keywords, and split into sub-questions if helpful.\n"
    f"Return at most {settings.max_sub_queries} queries."
)


def reformulate_query(
    question: str, previous_queries: list[str], grade_reason: str
) -> tuple[list[str], TokenUsage]:
    """Produce improved search queries. Falls back to the original on failure."""

    llm = get_llm()
    reformulator = llm.with_structured_output(ReformulatedQueries, include_raw=True)
    human = (
        f"Original question:\n{question}\n\n"
        f"Queries already tried (failed):\n{previous_queries}\n\n"
        f"Why retrieval was insufficient:\n{grade_reason}"
    )

    try:
        result = reformulator.invoke([("system", _REFORMULATE_SYSTEM), ("human", human)])
        parsed: ReformulatedQueries | None = result.get("parsed")
        usage = extract_usage(result.get("raw")) if result.get("raw") else TokenUsage()
        if parsed is None:
            raise ValueError("reformulator returned no parsed output")
        queries = [q.strip() for q in parsed.queries if q and q.strip()]
        queries = queries[: settings.max_sub_queries] or [question]
        logger.info("Reformulated into %d quer(ies): %s", len(queries), queries)
        return queries, usage
    except Exception as exc:  # noqa: BLE001
        logger.warning("Reformulation failed (%s); reusing original question.", exc)
        return [question], TokenUsage()


# --- 3. Grounding scoring ----------------------------------------------------
class GroundingGrade(BaseModel):
    """How well the answer is supported by the context."""

    grounding_score: float = Field(
        ...,
        description="Fraction (0.0-1.0) of the answer's claims directly supported by the context.",
    )
    reasoning: str = Field(..., description="One sentence explaining the score.")


_GROUNDING_SYSTEM = (
    "You are a faithfulness grader. Given an ANSWER and the CONTEXT it should be "
    "based on, estimate how well the answer is supported by the context.\n"
    "Return grounding_score in [0.0, 1.0]: 1.0 means every claim is directly "
    "supported by the context; 0.0 means the answer is unsupported or contradicted.\n"
    "Judge ONLY support by the given context, not whether the answer is true in general."
)


def grade_grounding(answer: str, docs: list[Document]) -> tuple[float, TokenUsage]:
    """Return (grounding_score in [0,1], usage). Conservative (0.0) on failure."""

    if not docs or not answer.strip():
        return 0.0, TokenUsage()

    llm = get_llm()
    grader = llm.with_structured_output(GroundingGrade, include_raw=True)
    human = f"ANSWER:\n{answer}\n\nCONTEXT:\n{format_context(docs)}"

    try:
        result = grader.invoke([("system", _GROUNDING_SYSTEM), ("human", human)])
        parsed: GroundingGrade | None = result.get("parsed")
        usage = extract_usage(result.get("raw")) if result.get("raw") else TokenUsage()
        if parsed is None:
            raise ValueError("grounding grader returned no parsed output")
        # Clamp defensively in case the model strays outside [0, 1].
        score = max(0.0, min(1.0, float(parsed.grounding_score)))
        logger.info("Grounding score: %.2f (%s)", score, parsed.reasoning)
        return score, usage
    except Exception as exc:  # noqa: BLE001
        logger.warning("Grounding grading failed (%s); scoring 0.0.", exc)
        return 0.0, TokenUsage()
