"""Pydantic schemas shared across API endpoints.

Keeping request/response models here makes the API self-documenting (they show
up in the Swagger UI) and decouples the wire format from internal dataclasses.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, HttpUrl


# --- Ingestion ---------------------------------------------------------------
class IngestUrlRequest(BaseModel):
    """Body for ingesting a web page."""

    url: HttpUrl = Field(..., description="Public URL of the page to ingest.")


class IngestResponse(BaseModel):
    """Result of an ingestion run."""

    source: str = Field(..., description="File name or URL that was ingested.")
    documents_loaded: int = Field(..., description="Raw docs from the loader (PDF pages, etc.).")
    chunks_created: int = Field(..., description="Number of chunks produced.")
    chunks_indexed: int = Field(..., description="Number of chunks stored in the vector DB.")


# --- Source chunks (shared by /search and /query) ----------------------------
class SourceChunk(BaseModel):
    """A retrieved chunk with its citation metadata and relevance score."""

    content: str = Field(..., description="The chunk text.")
    source: str = Field(..., description="Originating document/URL.")
    page: int | None = Field(None, description="1-indexed page (PDFs only).")
    chunk_index: int | None = Field(None, description="Chunk position within the source.")
    score: float | None = Field(None, description="Relevance score in [0, 1]; higher is better.")


# --- Search (Phase-1 verification helper) ------------------------------------
class SearchResponse(BaseModel):
    """Response for a similarity search."""

    query: str
    k: int
    results: list[SourceChunk]


# --- Query (Phase 2: retrieval + generation) ---------------------------------
class ChatTurn(BaseModel):
    """One prior turn of the conversation (for follow-up context)."""

    role: str = Field(..., description="'user' or 'assistant'.")
    content: str = Field(..., description="The message text.")


class QueryRequest(BaseModel):
    """Body for asking a question."""

    question: str = Field(..., min_length=1, description="The user's question.")
    k: int | None = Field(
        None, ge=1, le=20, description="How many chunks to retrieve (default from config)."
    )
    agentic: bool = Field(
        True,
        description="Use the LangGraph planning agent (plan→retrieve→synthesize). "
        "Set false for the baseline single-pass pipeline.",
    )
    history: list[ChatTurn] | None = Field(
        None,
        description="Prior conversation turns; used to resolve follow-up questions.",
    )


class TokenUsageModel(BaseModel):
    """Token accounting for the answer's LLM call."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class QueryResponse(BaseModel):
    """A fully-answered query with citations and transparency metadata."""

    question: str
    answer: str
    sources: list[SourceChunk]
    provider: str = Field(..., description="LLM provider used ('groq' or 'gemini').")
    model: str = Field(..., description="Model name used.")
    latency_ms: float = Field(..., description="End-to-end latency in milliseconds.")
    usage: TokenUsageModel
    sub_queries: list[str] | None = Field(
        None, description="Sub-queries the agent planned (null for baseline path)."
    )
    grounding_score: float | None = Field(
        None, description="How well the answer is supported by sources (0..1)."
    )
    abstained: bool = Field(
        False, description="True if the system declined to answer (low grounding)."
    )
    attempts: int | None = Field(
        None, description="Number of retrieval attempts (corrective loop)."
    )
    cache_hit: bool = Field(
        False, description="True if this answer came from the semantic cache ($0 cost)."
    )
    cache_similarity: float | None = Field(
        None, description="Cosine similarity to the matched cached question (if a hit)."
    )
