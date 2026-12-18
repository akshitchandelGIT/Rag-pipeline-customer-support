# =============================================================================
# Multi-stage Dockerfile for Multi-Tenant RAG API (port 8004) & Ingestion Worker
#
# Serves both:
#   - Default CMD: FastAPI retrieval (/v1/kb/retrieve) & ingestion (/v1/ingestion/*) API
#   - Worker CMD:  python -m src.rag.ingestion.worker
# =============================================================================

# Stage 1: Build isolated virtual environment with CPU PyTorch + project dependencies
FROM python:3.10-slim AS builder

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

COPY requirements.txt ./
# Install CPU-only PyTorch wheel matching requirements.txt bounds first to avoid
# pulling multi-gigabyte CUDA runtime libraries, then install remaining deps.
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0,<2.6.0" && \
    pip install -r requirements.txt

# Stage 2: Minimal non-root runtime image
FROM python:3.10-slim AS runner

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app" \
    PATH="/app/.venv/bin:$PATH" \
    HOME="/home/appuser" \
    HF_HOME="/home/appuser/.cache/huggingface" \
    RAG_INGESTION_STAGING_DIR="/app/var/rag_ingestion_staging" \
    RAG_API_HOST="0.0.0.0" \
    RAG_API_PORT="8004"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    tini \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 10001 appgroup \
    && useradd -u 10001 -g appgroup -m -d /home/appuser -s /bin/sh appuser

COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv
COPY --chown=appuser:appgroup src /app/src
COPY --chown=appuser:appgroup docker/entrypoint.sh /app/entrypoint.sh

RUN mkdir -p /app/var/rag_ingestion_staging /home/appuser/.cache/huggingface && \
    chmod +x /app/entrypoint.sh && \
    chmod 700 /app/var/rag_ingestion_staging && \
    chown -R appuser:appgroup /app/var /home/appuser

USER appuser

EXPOSE 8004

STOPSIGNAL SIGTERM

ENTRYPOINT ["/usr/bin/tini", "--", "/app/entrypoint.sh"]
CMD ["rag-api"]
