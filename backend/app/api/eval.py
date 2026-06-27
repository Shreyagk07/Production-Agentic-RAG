"""Evaluation metrics endpoint.

Serves the latest RAGAS results (produced by ``python eval/run_eval.py``) so the
Streamlit dashboard can render them. Returns 404 with guidance if no run exists
yet. The path is resolved relative to the project root (where uvicorn runs).
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, status

router = APIRouter(tags=["eval"])

# Project root = three parents up from this file (app/api/eval.py -> backend/app
# /api -> ... ). We resolve from the file to be robust to the launch directory.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_METRICS_PATH = _PROJECT_ROOT / "eval" / "results" / "metrics.json"


@router.get("/eval/metrics")
def get_eval_metrics() -> dict:
    """Return the latest RAGAS metrics JSON, or 404 if none exist yet."""

    if not _METRICS_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No evaluation results yet. Run `python eval/run_eval.py` first.",
        )
    return json.loads(_METRICS_PATH.read_text(encoding="utf-8"))
