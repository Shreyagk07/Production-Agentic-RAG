# Backend image for the Agentic RAG API.
# Build from the PROJECT ROOT so it can copy backend/ and samples/:
#   docker build -f backend/Dockerfile -t agentic-rag-backend .
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Cache HuggingFace models inside the image/volume.
    HF_HOME=/app/.hf_cache

WORKDIR /app

# build-essential covers the few deps (e.g. chroma-hnswlib) that may compile.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch FIRST so sentence-transformers doesn't pull the huge
# CUDA build. This keeps the image small and memory-friendly for free tiers.
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install the rest of the backend deps (torch is already satisfied).
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install -r backend/requirements.txt

# App code + sample doc (for optional startup seeding).
COPY backend ./backend
COPY samples ./samples

# Render provides $PORT; Hugging Face Spaces uses app_port (default 8000 here).
EXPOSE 8000
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --app-dir backend
