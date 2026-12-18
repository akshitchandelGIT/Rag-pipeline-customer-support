#!/bin/sh
set -eu

# Ensure staging and HuggingFace cache directories exist with safe permissions.
if [ -n "${RAG_INGESTION_STAGING_DIR:-}" ]; then
    mkdir -p "$RAG_INGESTION_STAGING_DIR"
    chmod 700 "$RAG_INGESTION_STAGING_DIR" 2>/dev/null || true
fi

if [ -n "${HF_HOME:-}" ]; then
    mkdir -p "$HF_HOME"
fi

if [ "$#" -eq 0 ] || [ "$1" = "rag-api" ]; then
    log_level="$(printf '%s' "${RAG_API_LOG_LEVEL:-INFO}" | tr '[:upper:]' '[:lower:]')"
    exec python -m uvicorn src.rag.api.app:create_app --factory \
        --host "${RAG_API_HOST:-0.0.0.0}" \
        --port "${RAG_API_PORT:-8004}" \
        --log-level "$log_level"
fi

exec "$@"
