# Root Dockerfile for Hugging Face Spaces (Docker SDK).
#
# HF Docker Spaces look for a `Dockerfile` at the repo root and route traffic to
# port 7860 by default. This builds and runs the FastAPI backend. (Render uses
# backend/Dockerfile via render.yaml; docker-compose uses it too — this file is
# specifically for HF Spaces.)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache \
    ENVIRONMENT=production \
    SEED_SAMPLE_ON_STARTUP=true

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch first, so sentence-transformers doesn't pull the CUDA build.
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY backend ./backend
COPY samples ./samples

# HF Spaces default port is 7860; honor $PORT if a host sets it.
EXPOSE 7860
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --app-dir backend
