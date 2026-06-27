"""LLM factory — the provider swap seam.

The rest of the app calls ``get_llm()`` and gets back a LangChain
``BaseChatModel``; it never imports Groq or Gemini directly. Provider selection:

    settings.llm_provider == "auto"  -> Groq if GROQ_API_KEY set, else Gemini
    settings.llm_provider == "groq"  -> force Groq
    settings.llm_provider == "gemini"-> force Gemini

To add another provider later, extend ``_select_provider`` and ``get_llm``.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import settings

logger = logging.getLogger("agentic_rag.llm")


class LLMNotConfiguredError(RuntimeError):
    """Raised when no usable LLM API key is configured."""


def _select_provider() -> str:
    """Decide which provider to use, validating that a key exists.

    Returns:
        "groq" or "gemini".

    Raises:
        LLMNotConfiguredError: if the required key for the choice is missing.
    """

    choice = settings.llm_provider.lower().strip()

    if choice == "groq":
        if not settings.groq_api_key:
            raise LLMNotConfiguredError("llm_provider=groq but GROQ_API_KEY is not set.")
        return "groq"
    if choice == "gemini":
        if not settings.google_api_key:
            raise LLMNotConfiguredError("llm_provider=gemini but GOOGLE_API_KEY is not set.")
        return "gemini"

    # auto
    if settings.groq_api_key:
        return "groq"
    if settings.google_api_key:
        return "gemini"
    raise LLMNotConfiguredError(
        "No LLM API key found. Set GROQ_API_KEY (https://console.groq.com/keys) "
        "or GOOGLE_API_KEY (https://aistudio.google.com/app/apikey) in your .env."
    )


def active_provider() -> str:
    """Return the provider that would be used ('groq' or 'gemini')."""

    return _select_provider()


def active_model_name() -> str:
    """Return the model name that would be used for the active provider."""

    return settings.groq_model if _select_provider() == "groq" else settings.gemini_model


@lru_cache
def get_llm() -> BaseChatModel:
    """Return a cached chat model for the configured/auto-detected provider.

    Raises:
        LLMNotConfiguredError: if no usable API key is configured.
    """

    provider = _select_provider()

    if provider == "groq":
        # Imported lazily so a missing optional provider never breaks startup.
        from langchain_groq import ChatGroq

        logger.info("Using Groq model: %s", settings.groq_model)
        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    logger.info("Using Gemini model: %s", settings.gemini_model)
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_tokens,
    )
