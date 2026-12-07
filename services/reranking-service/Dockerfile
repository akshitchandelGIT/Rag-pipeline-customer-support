FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    RERANKER_HOST=0.0.0.0 \
    RERANKER_PORT=8001

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /home/appuser /app

COPY requirements.txt /app/requirements.txt

RUN pip install --upgrade pip \
    && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r /app/requirements.txt

COPY app/ /app/app/

ARG PREFETCH_MODEL=false
ARG RERANKER_MODEL_NAME=cross-encoder/ms-marco-MiniLM-L-6-v2
RUN if [ "$PREFETCH_MODEL" = "true" ]; then \
      python -c "from sentence_transformers import CrossEncoder; CrossEncoder('${RERANKER_MODEL_NAME}', device='cpu')" \
      && chown -R appuser:appuser /home/appuser/.cache/huggingface; \
    fi

USER appuser

EXPOSE 8001

HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('RERANKER_PORT', '8001'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health/live', timeout=2)"

CMD ["sh", "-c", "uvicorn app.main:create_app --factory --host ${RERANKER_HOST:-0.0.0.0} --port ${RERANKER_PORT:-8001}"]
