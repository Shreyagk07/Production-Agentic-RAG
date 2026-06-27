"""Query planner.

Uses the LLM with *structured output* to decompose a question into the minimal
set of self-contained sub-queries. Simple questions come back as a single
sub-query (the original). If structured output fails for any reason, we fall
back safely to treating the whole question as one sub-query — the agent must
never crash just because planning hiccuped.
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from app.config import settings
from app.core.llm import get_llm
from app.services.generation import TokenUsage, extract_usage

logger = logging.getLogger("agentic_rag.planner")


class QueryPlan(BaseModel):
    """Structured planner output."""

    sub_queries: list[str] = Field(
        ...,
        description=(
            "The minimal list of self-contained sub-questions needed to fully "
            "answer the user's question. If the question is already simple, "
            "return it unchanged as a single-element list."
        ),
    )


_PLANNER_SYSTEM = (
    "You are a query-planning assistant for a document Q&A system.\n"
    "Decompose the user's question into the MINIMAL set of self-contained "
    "sub-questions required to answer it fully.\n"
    "Rules:\n"
    "- If the question is simple/single-intent, return exactly ONE sub-question "
    "(the original, possibly lightly cleaned).\n"
    "- Only split when the question genuinely has multiple distinct parts.\n"
    "- Each sub-question must stand alone (resolve pronouns/'it'/'they').\n"
    f"- Return at most {settings.max_sub_queries} sub-questions."
)


def plan_query(question: str) -> tuple[list[str], TokenUsage]:
    """Return (sub_queries, token_usage) for a question.

    Never raises: on any failure it returns ``[question]`` with empty usage.
    """

    llm = get_llm()
    # include_raw=True lets us read token usage off the raw AIMessage while
    # still getting the parsed Pydantic object.
    structured = llm.with_structured_output(QueryPlan, include_raw=True)

    try:
        result = structured.invoke(
            [("system", _PLANNER_SYSTEM), ("human", question)]
        )
        parsed: QueryPlan | None = result.get("parsed")
        usage = extract_usage(result.get("raw")) if result.get("raw") else TokenUsage()

        if parsed is None:
            raise ValueError("planner returned no parsed output")

        sub_queries = [q.strip() for q in parsed.sub_queries if q and q.strip()]
        if not sub_queries:
            sub_queries = [question]

        sub_queries = sub_queries[: settings.max_sub_queries]
        logger.info("Planned %d sub-quer(ies): %s", len(sub_queries), sub_queries)
        return sub_queries, usage

    except Exception as exc:  # noqa: BLE001 - planning must degrade gracefully
        logger.warning("Planner failed (%s); falling back to single query.", exc)
        return [question], TokenUsage()
