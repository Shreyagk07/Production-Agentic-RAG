"""Observability: Langfuse tracing via the LangChain callback handler.

Tracing is fully optional. If no Langfuse keys are configured, every function
here degrades to a no-op and the app behaves exactly as before.

We attach the callback handler at the TOP of the agent graph; LangChain/LangGraph
then propagate it to every nested LLM/retrieval call, so one query becomes one
trace tree (planning, each retrieval attempt, grading, synthesis, grounding) with
tokens, latency, and cost captured per step.

The handler import differs across Langfuse major versions, so we try the v3 path
first and fall back to v2 — keeping this resilient to the version you install.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any

from app.config import settings

logger = logging.getLogger("agentic_rag.observability")


@lru_cache
def _build_handler() -> Any | None:
    """Create the Langfuse callback handler once, or None if not configured."""

    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None

    # Make credentials visible to the Langfuse SDK (it reads from the env /
    # its global client). This works for both v2 and v3.
    os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
    os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
    os.environ["LANGFUSE_HOST"] = settings.langfuse_host

    # v3 SDK
    try:
        from langfuse.langchain import CallbackHandler  # type: ignore

        logger.info("Langfuse tracing enabled (v3 handler).")
        return CallbackHandler()
    except Exception:  # noqa: BLE001
        pass

    # v2 SDK
    try:
        from langfuse.callback import CallbackHandler  # type: ignore

        logger.info("Langfuse tracing enabled (v2 handler).")
        return CallbackHandler()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse keys set but handler could not be created: %s", exc)
        return None


def observability_enabled() -> bool:
    """True if tracing is active."""

    return _build_handler() is not None


def get_callbacks() -> list[Any]:
    """Return the list of LangChain callbacks (empty if tracing is off)."""

    handler = _build_handler()
    return [handler] if handler is not None else []


def trace_config(name: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a RunnableConfig that traces a run under ``name`` with ``metadata``.

    Safe to pass to ``.invoke`` / ``.astream`` even when tracing is disabled —
    it simply carries a run name and (harmless) metadata.
    """

    config: dict[str, Any] = {"run_name": name}
    callbacks = get_callbacks()
    if callbacks:
        config["callbacks"] = callbacks
    if metadata:
        config["metadata"] = metadata
    return config


def flush() -> None:
    """Flush buffered traces (call on shutdown). No-op if tracing is off."""

    handler = _build_handler()
    if handler is None:
        return
    # Best-effort across SDK versions.
    try:
        from langfuse import get_client  # type: ignore  # v3

        get_client().flush()
        return
    except Exception:  # noqa: BLE001
        pass
    try:
        # v2 handlers expose flush() directly.
        handler.flush()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        logger.debug("Langfuse flush not available; skipping.")
