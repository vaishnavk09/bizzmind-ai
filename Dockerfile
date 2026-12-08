# syntax=docker/dockerfile:1

# ---------- Stage 1: build the React frontend ----------
FROM node:20-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------- Stage 2: Python runtime ----------
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache \
    PORT=8000

WORKDIR /app

# Python dependencies (torch + sentence-transformers make this layer large).
COPY requirements.txt ./
RUN pip install -r requirements.txt

# Application code.
COPY pipeline/ ./pipeline/
COPY api/ ./api/
COPY utils/ ./utils/
COPY data/ ./data/

# Built frontend from stage 1.
COPY --from=frontend /app/frontend/dist ./frontend/dist

# Pre-download the ONNX embedding model so the first semantic query doesn't
# stall on the download (fastembed caches it under HF_HOME).
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2')"

EXPOSE 8000

# Honour the platform-provided $PORT (Render/Railway/Fly all set it).
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
