"""HTTP client for the Agentic RAG backend.

A thin wrapper over ``requests`` exposing exactly what the UI needs: health,
ingestion, streamed querying (SSE), and eval metrics. The streamed query yields
already-parsed event dicts so the UI never touches the wire format.
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterator

import requests


def default_backend_url() -> str:
    """Backend URL from the BACKEND_URL env var, else localhost."""

    return os.environ.get("BACKEND_URL", "http://127.0.0.1:8000")


class APIClient:
    """Client for the FastAPI backend."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    # --- Meta ----------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        resp = requests.get(f"{self.base_url}/health", timeout=5)
        resp.raise_for_status()
        return resp.json()

    # --- Ingestion -----------------------------------------------------------
    def ingest_file(self, filename: str, data: bytes, content_type: str | None) -> dict[str, Any]:
        files = {"file": (filename, data, content_type or "application/octet-stream")}
        resp = requests.post(f"{self.base_url}/ingest/file", files=files, timeout=300)
        resp.raise_for_status()
        return resp.json()

    def ingest_url(self, url: str) -> dict[str, Any]:
        resp = requests.post(f"{self.base_url}/ingest/url", json={"url": url}, timeout=300)
        resp.raise_for_status()
        return resp.json()

    # --- Query (streamed) ----------------------------------------------------
    def stream_query(
        self,
        question: str,
        k: int | None = None,
        history: list[dict] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield parsed SSE event dicts from POST /query/stream."""

        payload: dict[str, Any] = {"question": question}
        if k is not None:
            payload["k"] = k
        if history:
            payload["history"] = history

        with requests.post(
            f"{self.base_url}/query/stream", json=payload, stream=True, timeout=600
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                yield json.loads(line[len("data:") :].strip())

    # --- Evaluation ----------------------------------------------------------
    def get_metrics(self) -> dict[str, Any]:
        resp = requests.get(f"{self.base_url}/eval/metrics", timeout=10)
        resp.raise_for_status()
        return resp.json()
