# Design Document M8: Independent Reranking Service & RAG Client Integration

> [!NOTE]
> **Consolidated in M10 Stage 6 (`D-005`):** The standalone `services/reranking-service/` HTTP microservice and `HttpRerankerClient` described in this historical M8 design record were retired in M10 Stage 6C after verifying exact parity (`0.000000000000` score delta). Active two-stage cross-encoder reranking now runs in-process via `CrossEncoderRerankerClient` under `src/rag/reranking/`. Historical M8 evaluation artifacts in `eval/reports/m8_reranked/` remain preserved intact.

- **Milestone:** M8 — Independent Reranking Service & RAG Client Integration
- **Specification:** [SPEC-08-reranking-service.md](../specs/SPEC-08-reranking-service.md)
- **Plan:** [08-reranking-service-plan.md](../plans/08-reranking-service-plan.md)
- **Evaluation Report:** [08-reranking-evaluation.md](../experiments/08-reranking-evaluation.md)
- **Governing Contracts & Decisions:** [CONTRACTS.md](../CONTRACTS.md) §3 & §5, [DECISIONS.md](../DECISIONS.md) (`D-001`–`D-004`)

---

## 1. Architecture Overview & Service Isolation

Milestone M8 introduces second-stage cross-encoder reranking over Stage-1 SQL-prefiltered vector search results while keeping the ML HTTP service completely decoupled from the core RAG library and database:

```text
Caller (Verified org_id, authorized_tiers)
  │
  ▼
In-Process RAG Pipeline (src/rag/)
  ├── 1. EmbeddingPipeline.embed_query(query)
  │        └─ 384-d unit-normalized vector (all-MiniLM-L6-v2, <=256 WordPiece tokens)
  ├── 2. PgVectorStore.query_similar(vec, org_id, authorized_tiers, limit=candidate_k)
  │        └─ SQL prefilter WHERE org_id = $1 AND access_level = ANY($2) (+ RLS) BEFORE ORDER BY <=> LIMIT
  │        └─ Retains authoritative List[KBArticleResult] locally (default candidate_k = 20)
  └── 3. HttpRerankerClient / RerankingRetriever (src/rag/reranking/)
           │  Sends minimal JSON ONLY: {query, top_k, candidates: [{candidate_index, content}]}
           │  HTTP POST /v1/rerank (127.0.0.1:8001, Bearer / X-Internal-Service-Token)
           ▼
Independent FastAPI Reranking Service (services/reranking-service/)
  ├── Fail-closed ServiceSettings (auth required in production)
  ├── Strict Pydantic v2 schema validation (extra="forbid", unique candidate_index)
  ├── Bounded threading.BoundedSemaphore + sync worker threadpool execution
  ├── CrossEncoderManager: cross-encoder/ms-marco-MiniLM-L-6-v2 (CPU, Identity logits, truncation="only_second", max_length=512)
  └── Returns minimal JSON: {request_id, model_name, candidate_count, returned_count, inference_ms, results: [{candidate_index, rerank_score, rerank_rank}]}
           │
           ▼
Client Verification & Authoritative Reconstruction (src/rag/reranking/)
  ├── Fail-closed validation of count, int (non-bool) index bounds [0..N-1], uniqueness, rank ordering, finite logits
  └── Reconstructs RerankedResult[] exclusively from local KBArticleResult[candidate_index]
        (preserves retrieval_score separately from rerank_score; cuts to top_k, default 5)
```

### Hard Architectural Boundaries
1. **Zero Cross-Imports:** `src/rag/reranking/` never imports `services/reranking-service/`, and `services/reranking-service/` never imports `src/rag/`.
2. **Zero Database Access in Reranker Service:** `services/reranking-service/requirements.txt` excludes `psycopg`, `psycopg-pool`, and `pgvector`. It has no DSN configuration and no filesystem access to `data/raw/`.
3. **Dependency Isolation:** Root [requirements.txt](../../requirements.txt) adds only `httpx>=0.27.0,<0.29.0` for HTTP client pooling; `fastapi`, `uvicorn`, `pydantic`, and ML inference runtimes are isolated inside `services/reranking-service/.venv` and its container image.
4. **Candidate-Pool Coverage Rule:** Reranking **only reorders the existing `candidate_k` Stage-1 candidates**. It cannot introduce new documents or recover relevant chunks missing from the initial Stage-1 pool (verified empirically by `EVAL-ORGB-011` sitting at Stage-1 rank `#21` outside `candidate_k=20`).

---

## 2. `candidate_k` vs. Final `top_k` Distinction

| Parameter | Stage | Config / Argument | Default | Responsibility |
|---|---|---|---|---|
| **`candidate_k`** | Stage 1 (`PgVectorStore`) | `RAG_RERANKER_CANDIDATE_K` / `candidate_k` | `20` | Controls **recall ceiling (coverage)** — how many tenant/tier-authorized vector hits are fetched and sent for scoring. Reranking can never promote a chunk ranked `> candidate_k` in Stage 1. |
| **Final `top_k`** | Stage 2 (`HttpRerankerClient` / `RerankingRetriever`) | `top_k` parameter (`None` in evaluation) | `5` | Controls **context precision vs. prompt size** — how many top-scored results are returned to callers after scoring all `candidate_k` candidates. |

Because the cross-encoder scores all `candidate_k` candidates regardless of `top_k` slicing, varying `top_k` (`3`, `5`, `7`, `10`) adds zero cross-encoder inference compute; conversely, increasing `candidate_k` (`20 -> 30 -> 50`) scales Stage-2 CPU latency roughly linearly.

---

## 3. HTTP API Contract (`services/reranking-service/`)

All error responses adhere strictly to [CONTRACTS.md](../CONTRACTS.md) §3 (`{"error": {"code": ..., "message": ..., "details": null}}`) and never echo raw `query`, `content`, or secrets.

### 3.1 Endpoints & Auth Matrix

| Endpoint | Auth Required | Behavior |
|---|---|---|
| `GET /health/live` | No | Process liveness probe (`200 OK`: `{"status": "alive"}`). Non-blocking even under heavy inference load. |
| `GET /health/ready` | No | Model readiness probe (`200 OK`: `{"status": "ready", "model_name": ..., "device": ..., "max_length": ...}` when `is_ready=True`; `503 SERVICE_UNAVAILABLE` otherwise). Intended for internal/orchestrator networks. |
| `POST /v1/rerank` | Yes when `RERANKER_AUTH_REQUIRED=true` | Validates bearer/`X-Internal-Service-Token` (`hmac.compare_digest`), validates schema, scores `(query, content)` pairs in worker threadpool, sorts by `(-rerank_score, candidate_index)`, slices `[:top_k]`. |

### 3.2 Request / Response Schemas (`app/schemas.py`)

- **Request (`RerankRequest`, `extra="forbid"`):**
  - `query`: non-empty, non-whitespace string (`1 <= len <= settings.max_query_chars`, default `4096`).
  - `top_k`: optional strict integer (`bool` rejected; `1 <= top_k <= settings.max_candidates` when provided, `None` returns all sorted candidates).
  - `candidates`: list (`0 <= len <= settings.max_candidates`, default `50`) of `{"candidate_index": <int >= 0, non-bool, unique>, "content": <non-empty str <= max_content_chars>}`. Unknown fields such as `org_id`, `access_level`, `document_id`, or `metadata` are rejected with `422 VALIDATION_ERROR`.
- **Response (`RerankResponse`, `200 OK`):**
  - `request_id` (echoes sanitized `X-Request-ID` header or generates UUID v4), `model_name`, `candidate_count`, `returned_count`, `inference_ms`, and `results`: `[{"candidate_index", "rerank_score", "rerank_rank"}]`.
  - Empty `candidates=[]` returns `200 OK` with `results=[]`, `inference_ms=0.0` (while `HttpRerankerClient` short-circuits `len(candidates) == 0` locally with 0 HTTP calls).

### 3.3 Error Status Codes

| HTTP Status | Contract Error Code | Condition |
|---|---|---|
| `401` | `UNAUTHORIZED` | Missing, malformed, or mismatched `Authorization: Bearer <token>` / `X-Internal-Service-Token`. |
| `422` | `VALIDATION_ERROR` | Extra fields (`extra="forbid"`), bools in integer fields, duplicate `candidate_index`, empty strings, count/char cap exceeded, or query exceeding `max_length - 3` (`509`) WordPiece tokens. |
| `503` | `SERVICE_UNAVAILABLE` | Model not loaded/ready (`/health/ready` or `/v1/rerank`), or `BoundedSemaphore` acquisition exceeds `queue_timeout_seconds`. |
| `500` | `INTERNAL_ERROR` | Non-finite (`NaN`/`Inf`) logit output or unexpected model execution failure (sanitized message). |

---

## 4. Model Inference Details (`app/model.py`)

- **Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (default, configurable via `RERANKER_MODEL_NAME`) loaded via `CrossEncoder(..., max_length=512, device="cpu", local_files_only=..., default_activation_function=torch.nn.Identity())`.
- **Query Preservation (`truncation="only_second"`):** Inspection of `sentence-transformers==3.3.1` revealed that `CrossEncoder.predict()` hardcodes `truncation="longest_first"` and defaults `num_labels=1` to `nn.Sigmoid()`. `CrossEncoderManager` explicitly checks `len(query_ids) <= max_length - 3` (`509`), rejecting oversized queries fail-closed (`422`), then invokes `cross_encoder.tokenizer(..., truncation="only_second")` and `cross_encoder.model(**encoded, return_dict=True)` under `torch.inference_mode()` to emit raw logits while truncating only long candidate texts.
- **Lifecycle:** Managed cleanly by FastAPI `lifespan` (`create_app()` in `app/main.py`): loads & warms up at startup before signaling readiness, and calls `unload()` on shutdown to release references and run `gc.collect()`.

---

## 5. Configuration, Auth & Error-Handling Policies

### 5.1 RAG-Side Client (`RAG_RERANKER_*` in `src/rag/reranking/models.py`)

| Variable | Default | Meaning |
|---|---|---|
| `RAG_RERANKER_ENABLED` | `true` | Master toggle in `RerankingRetriever`. |
| `RAG_RERANKER_BASE_URL` | `http://127.0.0.1:8001` | Independent reranking service URL. |
| `RAG_RERANKER_API_KEY` | unset (`None`) | Secret (`repr=False`); omitted from `__str__`, logs, exceptions, and `run_metadata`. |
| `RAG_RERANKER_CONNECT_TIMEOUT_SECONDS` | `2.0` | TCP/TLS connect timeout. |
| `RAG_RERANKER_READ_TIMEOUT_SECONDS` | `10.0` | HTTP read timeout. |
| `RAG_RERANKER_MAX_RETRIES` | `1` | Retries on transport error / timeout / `502` / `503` / `504` only. Never retries `401`, `422`, `500`, or corrupt payloads. |
| `RAG_RERANKER_RETRY_BACKOFF_SECONDS` | `0.1` | Exponential backoff base (`backoff * 2**attempt`). |
| `RAG_RERANKER_CANDIDATE_K` | `20` | Default Stage-1 candidate pool limit. |
| `RAG_RERANKER_FALLBACK_ON_ERROR` | `false` | **Approved Decision A:** Strict fail-closed default (`RerankerError` raised). When explicitly `true`, transient `RerankerTimeoutError`/`RerankerConnectionError` fall back to Stage-1 order (`reranked=False`, `rerank_score=None`); `401`/`422`/tampered-response errors still fail closed. |
| `RAG_RERANKER_SKIP_SINGLE_CANDIDATE` | `false` | **Approved Decision B:** `N == 1` candidates are sent to `/v1/rerank` for consistent score/latency telemetry (`N == 0` always short-circuits locally). |

### 5.2 Independent Service (`RERANKER_*` in `services/reranking-service/app/config.py`)

| Variable | Default | Meaning |
|---|---|---|
| `RERANKER_ENV` | `production` | `"production"` or `"development"`. |
| `RERANKER_AUTH_REQUIRED` | `true` | **Fail-Closed Startup Rule:** Production refuses to boot without `RERANKER_API_KEY` or when `RERANKER_AUTH_REQUIRED=false`. Unauthenticated mode requires **both** `RERANKER_ENV=development` and `RERANKER_AUTH_REQUIRED=false`. |
| `RERANKER_API_KEY` | unset (`None`) | Shared internal bearer/header secret (`repr=False`). |
| `RERANKER_HOST` / `RERANKER_PORT` | `127.0.0.1` / `8001` | Local loopback bind (`0.0.0.0` inside Docker mapped strictly to `127.0.0.1:8001:8001`). |
| `RERANKER_MODEL_NAME` / `DEVICE` / `MAX_LENGTH` | `cross-encoder/ms-marco-MiniLM-L-6-v2` / `cpu` / `512` | Model inference parameters. |
| `RERANKER_BATCH_SIZE` / `LOCAL_FILES_ONLY` | `32` / `false` | Mini-batch size and offline weight cache enforcement. |
| `RERANKER_MAX_CANDIDATES` / `MAX_QUERY_CHARS` / `MAX_CONTENT_CHARS` | `50` / `4096` / `16384` | DoS payload caps. |
| `RERANKER_MAX_CONCURRENT_REQUESTS` / `QUEUE_TIMEOUT_SECONDS` | `2` / `5.0` | Inference semaphore cap and wait timeout before `503`. |
| `RERANKER_LOG_LEVEL` | `INFO` | Logging verbosity (privacy-safe: logs `request_id`, counts, status, timings only). |

---

## 6. How the RAG Pipeline Calls the Service

### 6.1 Composable Two-Stage Retrieval (`src/rag/reranking/retriever.py`)
```python
from src.rag.embeddings import EmbeddingPipeline, SentenceTransformerEmbeddingClient
from src.rag.reranking import HttpRerankerClient, RerankerConfig, RerankingRetriever
from src.rag.storage import PgVectorStore, StorageConfig

pipeline = EmbeddingPipeline(SentenceTransformerEmbeddingClient(local_files_only=True))
store = PgVectorStore(StorageConfig.from_env())
reranker = HttpRerankerClient(RerankerConfig.from_env())
retriever = RerankingRetriever(pipeline, store, reranker, default_candidate_k=20)

result = retriever.retrieve(
    query="How long is an account locked after failed sign-in attempts?",
    org_id=verified_org_id,          # From verified auth context
    authorized_tiers=verified_tiers, # Role-resolved tiers
    top_k=5,
    candidate_k=20,
)
# result.results -> Tuple[RerankedResult, ...] preserving result.results[i].retrieval_score separately from rerank_score
# result.results[i].to_contract_dict() emits Contract v3.0 §5 retrieve_kb fields
```

### 6.2 Evaluation CLI Integration (`src/rag/evaluation/cli.py`)
`RetrievalEvaluator(..., reranker=..., candidate_k=20)` preserves `reranker=None` parity (`exact_cosine_scan`) by default, enforces strict Mode B candidate-set equality (`_verify_candidate_set_preserved`) and `HR@20`/`Recall@20` invariance when `reranker` is supplied, and exports reports to a dedicated directory (`eval/reports/m8_reranked/`) without touching `eval/reports/m7_baseline/`.

---

## 7. Docker Build, Run, Health Check & Shutdown Instructions

Full container assets live in [services/reranking-service/](../../services/reranking-service/) (`Dockerfile`, `docker-compose.yml`, `.dockerignore`, `README.md`):

```bash
# 1. Build image (standard runtime cache mount, or add --build-arg PREFETCH_MODEL=true to bake weights)
docker build -t rag-reranking-service:latest services/reranking-service/

# 2. Validate & launch via Docker Compose (binds strictly to 127.0.0.1:8001:8001)
RERANKER_API_KEY="replace-with-strong-token" \
  docker compose -f services/reranking-service/docker-compose.yml config -q

RERANKER_API_KEY="replace-with-strong-token" \
  docker compose -f services/reranking-service/docker-compose.yml up -d

# 3. Verify health & readiness probes (container runs as non-root appuser)
docker compose -f services/reranking-service/docker-compose.yml ps
curl -fsS http://127.0.0.1:8001/health/live   # {"status":"alive"}
curl -fsS http://127.0.0.1:8001/health/ready  # {"status":"ready","model_name":...,"device":"cpu","max_length":512}

# 4. Graceful shutdown (triggers FastAPI lifespan model unload + container removal)
docker compose -f services/reranking-service/docker-compose.yml down
```

- **Local Offline Cache Mount (Docker Run Alternative):** Mount host cache read-only `-v "$HOME/.cache/huggingface:/home/appuser/.cache/huggingface:ro"` with `-e RERANKER_LOCAL_FILES_ONLY=true`.
- **Docker `HEALTHCHECK`:** Polls `http://127.0.0.1:${RERANKER_PORT:-8001}/health/live` every `10s` (`start-period=30s`).

---

## 8. File Inventory (Milestone M8)

- **RAG-Side Client (`src/rag/reranking/`):** `__init__.py`, `exceptions.py`, `models.py`, `client.py`, `retriever.py`.
- **Independent Microservice (`services/reranking-service/`):** `requirements.txt`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `README.md`, `app/{__init__.py,config.py,errors.py,auth.py,schemas.py,model.py,main.py}`, `tests/{__init__.py,test_service_api.py,test_service_model.py}`.
- **Evaluation & Inspection (`src/rag/evaluation/`):** `__init__.py`, `models.py`, `runner.py`, `reporter.py`, `cli.py`, `inspection.py`.
- **Root Config & Tests:** `requirements.txt` (`+httpx`), `.env.example`, `tests/test_m8_reranking.py` (`36` tests).
