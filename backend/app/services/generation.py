"""Answer generation service.

Builds a grounded prompt from retrieved chunks and calls the LLM. The system
prompt forbids outside knowledge and instructs the model to cite chunk numbers
and to refuse when the context is insufficient — the baseline behavior we'll
harden into a real grounding/abstention check in Phase 5.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

from app.core.llm import get_llm

logger = logging.getLogger("agentic_rag.generation")

# Exact string the model is told to use when it can't answer. We key abstention
# detection off this in later phases.
INSUFFICIENT_CONTEXT_REPLY = (
    "I don't have enough information in the provided documents to answer that."
)

SYSTEM_PROMPT = (
    "You are a precise question-answering assistant for a document Q&A system.\n"
    "Answer the user's question using ONLY the provided context chunks.\n"
    "Each chunk is labeled with a number like [1]. When you use information from "
    "a chunk, cite it inline with its number, e.g. [1] or [2][3].\n"
    "Do NOT use any outside knowledge. Do NOT invent facts.\n"
    f"If the context does not contain enough information, reply EXACTLY with:\n"
    f'"{INSUFFICIENT_CONTEXT_REPLY}"\n'
    "Be concise, accurate, and grounded."
)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"),
    ]
)


@dataclass
class TokenUsage:
    """Token accounting for one LLM call (None if the provider omits it)."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass
class GenerationResult:
    """The model's answer plus token usage."""

    answer: str
    usage: TokenUsage


def format_context(docs: list[Document]) -> str:
    """Render retrieved chunks into a numbered, citable context block.

    Each chunk is prefixed with [n] and a small provenance line so the model
    can cite accurately and we can map citations back to sources.
    """

    blocks: list[str] = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        locator = f"source: {source}" + (f", page {page}" if page is not None else "")
        blocks.append(f"[{index}] ({locator})\n{doc.page_content}")
    return "\n\n".join(blocks)


def extract_usage(message: AIMessage) -> TokenUsage:
    """Pull token counts off an AIMessage in a provider-agnostic way.

    Shared by the generation step and the agent's planner so token accounting
    is consistent everywhere.
    """

    usage = getattr(message, "usage_metadata", None) or {}
    return TokenUsage(
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens"),
    )


def add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    """Sum two TokenUsage records, treating missing counts as 0."""

    def _add(x: int | None, y: int | None) -> int | None:
        if x is None and y is None:
            return None
        return (x or 0) + (y or 0)

    return TokenUsage(
        input_tokens=_add(a.input_tokens, b.input_tokens),
        output_tokens=_add(a.output_tokens, b.output_tokens),
        total_tokens=_add(a.total_tokens, b.total_tokens),
    )


def generate_answer(question: str, docs: list[Document]) -> GenerationResult:
    """Generate a grounded answer from the question and retrieved chunks.

    If there are no chunks at all, we short-circuit to the abstention reply
    without spending an LLM call.
    """

    if not docs:
        return GenerationResult(answer=INSUFFICIENT_CONTEXT_REPLY, usage=TokenUsage())

    llm = get_llm()
    chain = _PROMPT | llm
    message: AIMessage = chain.invoke(
        {"context": format_context(docs), "question": question}
    )
    answer = message.content if isinstance(message.content, str) else str(message.content)
    return GenerationResult(answer=answer.strip(), usage=extract_usage(message))
