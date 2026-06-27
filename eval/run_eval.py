"""Run the RAGAS evaluation harness over a fixed eval set.

What it does:
  1. Isolates an eval-only vector index + disables the semantic cache (so runs
     are reproducible and don't touch your dev data).
  2. Ingests the eval corpus, then runs the LIVE pipeline for each question to
     get (answer, retrieved_contexts).
  3. Scores with RAGAS: faithfulness, answer_relevancy, context_precision,
     context_recall — using OUR Groq/Gemini LLM and OUR local embeddings.
  4. Writes eval/results/metrics.json and prints a summary table.

Run from the project root:
    python eval/run_eval.py
    python eval/run_eval.py --baseline   # evaluate the non-agentic pipeline

Exit code is non-zero if any metric could not be computed (harness is broken),
so CI fails loudly rather than silently producing NaNs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
EVAL_DIR = PROJECT_ROOT / "eval"
RESULTS_DIR = EVAL_DIR / "results"

# --- Isolate the eval environment BEFORE importing the app -------------------
# pydantic-settings reads env vars at import time, and env vars override .env,
# so setting these here gives the eval its own index and no caching.
os.environ.setdefault("FAISS_PERSIST_DIR", str(EVAL_DIR / ".eval_faiss"))
os.environ.setdefault("CACHE_DIR", str(EVAL_DIR / ".eval_cache"))
os.environ.setdefault("ENABLE_SEMANTIC_CACHE", "false")

# Make the backend package importable.
sys.path.insert(0, str(BACKEND_DIR))

from app.core.embeddings import get_embeddings  # noqa: E402
from app.core.llm import LLMNotConfiguredError, active_model_name, active_provider, get_llm  # noqa: E402
from app.services.ingestion import ingest_file  # noqa: E402
from app.services.rag import answer_question, answer_question_agentic  # noqa: E402

# --- RAGAS imports (0.2.x API) ----------------------------------------------
from ragas import EvaluationDataset, SingleTurnSample, evaluate  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.metrics import (  # noqa: E402
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig  # noqa: E402

METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]


def load_eval_set() -> dict:
    """Load the fixed eval set JSON."""

    return json.loads((EVAL_DIR / "eval_set.json").read_text(encoding="utf-8"))


def prepare_corpus(corpus: list[str]) -> None:
    """Ingest the eval corpus into a fresh, isolated index."""

    # Wipe any previous eval index for a clean, deterministic run.
    shutil.rmtree(EVAL_DIR / ".eval_faiss", ignore_errors=True)
    # Reset the cached vector store so it recreates the now-empty index.
    from app.core.vectorstore import reset_vectorstore

    reset_vectorstore()

    for rel_path in corpus:
        path = (PROJECT_ROOT / rel_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Eval corpus file not found: {path}")
        stats = ingest_file(path)
        print(f"  ingested {stats.source}: {stats.chunks_indexed} chunks")


def run_pipeline(question: str, baseline: bool) -> tuple[str, list[str]]:
    """Answer a question with the live pipeline; return (answer, contexts)."""

    result = (
        answer_question(question) if baseline else answer_question_agentic(question)
    )
    contexts = [chunk.document.page_content for chunk in result.sources]
    return result.answer, contexts


def build_dataset(samples: list[dict], baseline: bool) -> EvaluationDataset:
    """Run the pipeline over every question and assemble a RAGAS dataset."""

    rows: list[SingleTurnSample] = []
    for i, item in enumerate(samples, start=1):
        question = item["question"]
        print(f"[{i}/{len(samples)}] {question}")
        answer, contexts = run_pipeline(question, baseline)
        rows.append(
            SingleTurnSample(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
                reference=item["ground_truth"],
            )
        )
    return EvaluationDataset(samples=rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation.")
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Evaluate the non-agentic baseline pipeline instead of the agent.",
    )
    args = parser.parse_args()

    # Validate an LLM key is present before doing expensive work.
    try:
        provider, model = active_provider(), active_model_name()
    except LLMNotConfiguredError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    eval_set = load_eval_set()
    print(f"Provider={provider} model={model} | agentic={not args.baseline}")

    print("Preparing corpus...")
    prepare_corpus(eval_set["corpus"])

    print("Running pipeline over eval questions...")
    dataset = build_dataset(eval_set["samples"], baseline=args.baseline)

    print("Scoring with RAGAS (this makes several LLM calls per sample)...")
    ragas_llm = LangchainLLMWrapper(get_llm())
    ragas_emb = LangchainEmbeddingsWrapper(get_embeddings())
    # Low worker count keeps us under free-tier rate limits.
    run_config = RunConfig(max_workers=2, timeout=180)

    result = evaluate(
        dataset=dataset,
        metrics=METRICS,
        llm=ragas_llm,
        embeddings=ragas_emb,
        run_config=run_config,
    )

    df = result.to_pandas()

    # Aggregate metric means (NaN-safe).
    aggregate: dict[str, float | None] = {}
    for metric in METRICS:
        name = metric.name
        if name in df.columns:
            mean = float(df[name].mean())
            aggregate[name] = None if math.isnan(mean) else round(mean, 4)
        else:
            aggregate[name] = None

    # Persist results.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "model": model,
        "mode": "baseline" if args.baseline else "agentic",
        "n_samples": len(eval_set["samples"]),
        "metrics": aggregate,
        "per_sample": json.loads(df.to_json(orient="records")),
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    # Print a tidy summary.
    print("\n=== RAGAS metrics ===")
    for name, value in aggregate.items():
        print(f"  {name:<20} {value if value is not None else 'N/A'}")
    print(f"\nWrote {RESULTS_DIR / 'metrics.json'}")

    # Fail if any metric is missing/NaN — that means the harness is broken.
    if any(value is None for value in aggregate.values()):
        print("ERROR: one or more metrics could not be computed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
