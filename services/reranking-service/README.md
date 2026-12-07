# RAG Reranking Service

Independently deployable FastAPI microservice for second-stage cross-encoder reranking (`SPEC-08`).

## Responsibilities & Boundaries

- Exposes `GET /health/live`, `GET /health/ready`, and `POST /v1/rerank`.
- Scores `(query, content)` pairs using `cross-encoder/ms-marco-MiniLM-L-6-v2` (default) on CPU (`torch.inference_mode()`), preserving 100% of query tokens via `truncation="only_second"` and returning raw logits.
- Completely stateless: zero PostgreSQL drivers, zero direct database connections, zero corpus access, and zero imports from `src/rag/`.

## Local Virtual Environment Setup

```bash
cd services/reranking-service
python3 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

## Running Locally

Production mode (authentication required — fails startup if `RERANKER_API_KEY` is missing):

```bash
RERANKER_ENV=production \
RERANKER_AUTH_REQUIRED=true \
RERANKER_API_KEY=your-internal-service-token \
.venv/bin/uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8001
```

Explicit local development mode (unauthenticated):

```bash
RERANKER_ENV=development \
RERANKER_AUTH_REQUIRED=false \
.venv/bin/uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8001
```

## Running with Docker Compose

```bash
cd services/reranking-service
RERANKER_API_KEY=your-internal-service-token docker compose up -d --build
docker compose ps
```

To pre-bake model weights inside the image for offline container startup:

```bash
RERANKER_PREFETCH_MODEL=true RERANKER_API_KEY=your-internal-service-token docker compose up -d --build
```

## Running Service Tests

```bash
# Tier 1 offline API, auth, schema, concurrency & privacy tests
services/reranking-service/.venv/bin/python3 -m pytest services/reranking-service/tests/test_service_api.py -v

# Tier 2 live cross-encoder model tests (requires cached weights)
services/reranking-service/.venv/bin/python3 -m pytest services/reranking-service/tests/test_service_model.py -v
```
