"""Conversation memory: rewrite a follow-up into a standalone question.

Follow-ups like "what about its benefits?" are meaningless to retrieval on their
own. Given the recent history, we rewrite them into self-contained questions
("what are the benefits of semantic caching?") before they enter the agent — so
retrieval, caching, and grounding all operate on a clear, complete query.

Degrades gracefully: any failure returns the original question unchanged.
"""

from __future__ import annotations

import logging

from app.core.llm import get_llm

logger = logging.getLogger("agentic_rag.contextualize")

# How many prior turns to consider.
_MAX_HISTORY_TURNS = 6

_SYSTEM = (
    "You rewrite a user's follow-up question into a fully self-contained, "
    "standalone question using the conversation history. Resolve pronouns and "
    "implicit references (it, that, they, etc.). If the question is already "
    "standalone, return it unchanged. Output ONLY the rewritten question."
)


def contextualize_question(question: str, history: list[dict] | None) -> str:
    """Return a standalone version of ``question`` given prior ``history``.

    Args:
        question: The latest user question.
        history: Prior turns as dicts with 'role' and 'content' (may be None).

    Returns:
        A standalone question (the original if there's no history or on error).
    """

    if not history:
        return question

    try:
        recent = history[-_MAX_HISTORY_TURNS:]
        transcript = "\n".join(f"{turn['role']}: {turn['content']}" for turn in recent)
        llm = get_llm()
        response = llm.invoke(
            [
                ("system", _SYSTEM),
                (
                    "human",
                    f"Conversation history:\n{transcript}\n\n"
                    f"Follow-up question: {question}\n\nStandalone question:",
                ),
            ]
        )
        text = response.content if isinstance(response.content, str) else str(response.content)
        standalone = text.strip()
        if standalone and standalone != question:
            logger.info("Contextualized follow-up -> %r", standalone)
        return standalone or question
    except Exception as exc:  # noqa: BLE001 - memory is best-effort
        logger.warning("Contextualization failed (%s); using original question.", exc)
        return question
