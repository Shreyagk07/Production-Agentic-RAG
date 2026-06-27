"""Typed application configuration.

All runtime configuration is loaded from environment variables (or a local
``.env`` file during development) via ``pydantic-settings``. This keeps secrets
and tunables out of the source code and gives us a single, validated, typed
place to read settings from anywhere in the app.

Usage:
    from app.config import settings
    print(settings.app_name)
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed application settings.

    Pydantic reads each field from an environment variable of the SAME name
    (case-insensitive). Anything with a default is optional; anything without
    a default would be required.
    """

    # --- Core app metadata ---------------------------------------------------
    app_name: str = "Production Agentic RAG"
    environment: str = "development"  # "development" | "production"
    log_level: str = "INFO"

    # On a fresh/ephemeral deploy the index is empty. If true, ingest the bundled
    # sample doc at startup (only when the index is empty) so the public demo can
    # answer immediately. Safe locally because it no-ops once anything exists.
    seed_sample_on_startup: bool = False
    seed_sample_path: str = "samples/agentic_rag_overview.md"

    # --- LLM providers -------------------------------------------------------
    # Provide ONE key. Selection logic (see core/llm.py):
    #   llm_provider="auto" -> use Groq if GROQ_API_KEY set, else Gemini.
    groq_api_key: str = ""
    google_api_key: str = ""

    llm_provider: str = "auto"  # "auto" | "groq" | "gemini"

    # --- Observability: Langfuse (Phase 9; optional) -------------------------
    # Leave blank to disable tracing entirely (no overhead, app unaffected).
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_model: str = "gemini-2.0-flash"
    # 0.0 = deterministic. RAG answers should stick to the context, not be creative.
    llm_temperature: float = 0.0
    # Hard cap on answer length so a runaway model can't blow up cost/latency.
    llm_max_tokens: int = 1024

    # --- Ingestion / embeddings / vector store (Phase 1) ---------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    faiss_persist_dir: str = "faiss_index"
    collection_name: str = "documents"  # retained for compatibility (unused by FAISS)
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Default number of chunks to FINALLY return for a query (after re-ranking).
    retrieval_k: int = 4

    # --- Hybrid retrieval + re-ranking (Phase 3) -----------------------------
    enable_hybrid: bool = True   # dense + BM25 fusion (vs. dense only)
    enable_rerank: bool = True   # cross-encoder re-rank of fused candidates

    # How many candidates each retriever (dense, BM25) contributes before fusion.
    hybrid_fetch_k: int = 20
    # Max fused candidates handed to the (slower) cross-encoder.
    rerank_candidates: int = 20

    # Free, local cross-encoder re-ranker from HuggingFace.
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Agentic query planning (Phase 4) ------------------------------------
    # Use the LangGraph agent (plan -> retrieve -> synthesize) by default.
    enable_agent: bool = True
    # Max sub-queries the planner may produce for one question.
    max_sub_queries: int = 4
    # Chunks retrieved per sub-query (before merge/dedupe).
    per_subquery_k: int = 4
    # Cap on the merged context chunks fed to synthesis (controls prompt size).
    agent_max_context_chunks: int = 8

    # --- Corrective RAG + grounding/abstention (Phase 5) ---------------------
    # Total retrieval attempts allowed (1 initial + N-1 reformulated retries).
    max_corrective_attempts: int = 2
    # Minimum grounding score (0..1) for an answer to be returned rather than
    # abstained on. Higher = stricter / more likely to say "I don't know".
    grounding_threshold: float = 0.6

    # --- Streaming (Phase 6) -------------------------------------------------
    # Artificial per-token delay (seconds) for the streamed answer's typing
    # effect. 0.0 = stream as fast as possible. ~0.01 gives a smooth feel.
    stream_delay_seconds: float = 0.0

    # --- Semantic cache (Phase 7) --------------------------------------------
    enable_semantic_cache: bool = True
    # Cosine similarity (0..1) above which a new question is treated as a repeat.
    # Higher = stricter (fewer hits, safer). ~0.90 catches paraphrases well.
    semantic_cache_threshold: float = 0.9
    # Where local stores (semantic cache, etc.) live. Gitignored.
    cache_dir: str = ".cache"
    # Cap on cached entries; oldest are evicted past this (FIFO).
    semantic_cache_max_entries: int = 1000

    # --- Tell pydantic-settings where to find the .env file ------------------
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # ignore unrelated env vars rather than erroring
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance.

    Caching means the ``.env`` file is read exactly once per process, and every
    caller shares the same validated configuration object.
    """

    return Settings()


# Convenient module-level singleton for simple imports.
settings: Settings = get_settings()
