# Frontend image for the Streamlit UI.
# Build from the PROJECT ROOT:
#   docker build -f frontend/Dockerfile -t agentic-rag-frontend .
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY frontend/requirements.txt ./frontend/requirements.txt
RUN pip install --upgrade pip && pip install -r frontend/requirements.txt

COPY frontend ./frontend

# BACKEND_URL is read at runtime (point it at your deployed backend).
EXPOSE 8501
CMD streamlit run frontend/app.py \
    --server.port ${PORT:-8501} \
    --server.address 0.0.0.0
