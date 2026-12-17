# M9 Design: Independent PDF Document Ingestion Pipeline & FastAPI API

**Milestone:** M9 (Stages 1–5 Complete) + Backend-to-RAG Microservice Integration
**Specification:** [SPEC-09-document-ingestion.md](../specs/SPEC-09-document-ingestion.md)
**Plan:** [09-document-ingestion-plan.md](../plans/09-document-ingestion-plan.md)
**Shared Contract:** [CONTRACTS.md](../CONTRACTS.md) v3.0

---

## 1. Purpose & Isolation Architecture

Milestone M9 delivers a standalone, asynchronous PDF document ingestion service and background worker pipeline decoupled from online query latency and isolated from the M7 evaluation database (`127.0.0.1:5434/rag_storage_db`):

- **Database isolation (`127.0.0.1:5435`):** Configured via `docker/docker-compose.ingestion-db.yml` (`rag_ingestion_pgvector_db`) and `docker/init-ingestion-db.sql`. Uses `RAG_INGESTION_*` environment variables exclusively (`load_ingestion_storage_config()`), ensuring local development and M9 integration tests never mutate M7 fixtures or shared team databases.
- **Schema parity & job persistence:** `docker/init-ingestion-db.sql` mirrors backend `organizations` and `knowledge_base_articles` with `pgvector` `vector(384)`, adds `ingestion_jobs` with strict `UUID v4` checks, `Idempotency-Key` uniqueness (`org_id, idempotency_key`), active-job uniqueness (`queued`/`processing` per `(org_id, document_id)`), and fail-closed PostgreSQL RLS policies for non-superuser `app_user`.
- **Staging isolation:** `LocalStagingStore` (`src/rag/ingestion/file_storage.py`) persists PDFs exclusively under UUID-keyed filenames (`<job_id>.pdf`), uses atomic `.part` + `os.fsync` + `os.replace` writes with `0600` file / `0700` directory permissions, enforces streaming `max_file_bytes` limits, and sweeps orphaned temp files.

---

## 2. Package Architecture

### Core Ingestion Package (`src/rag/ingestion/`)
- `exceptions.py`: Typed hierarchy rooted at `IngestionError` (`IngestionConfigError`, `IngestionValidationError`, `StagingStorageError`, `JobConflictError`, `JobNotFoundError`, `JobLeaseLostError`, `PdfExtractionError`, `CorruptPdfError`, `EncryptedPdfError`, `EmptyPdfError`, `ScannedPdfError`, `PdfLimitError`).
- `models.py`: `IngestionConfig`, `CallerContext`, `ExtractedProseBlock`, `ExtractedTable`, `NormalizedTable`, `ExtractedPdfPage`, `ExtractedPdfDocument`, `IngestionJob`, `DocumentStatusSummary`, and `load_ingestion_storage_config()`.
- `file_storage.py`: `BaseStagingStore` and `LocalStagingStore`.
- `pdf_extractor.py`: Hybrid spatial extraction using `pypdf` and `pdfplumber` (`has_pdf_magic_bytes`, table bounding-box masking so prose doesn't duplicate table cells, explicit rejection of corrupt, encrypted, 0-page, and image-only/scanned PDFs).
- `table_normalizer.py`: Multi-page table continuation stitching (`(table_title, column_count)` / header / vertical gap heuristics), merged-cell backfilling, repeated-header deduplication, and row-group `chunk_normalized_table()` adhering to M5's 256 WordPiece token budget without truncation.
- `pipeline.py`: `DocumentIngestionPipeline` integrating M3 `parse_sections()` and `ChunkingEngine.chunk_section_tree()` (`sanitize_prose_for_m3` + `ensure_chunks_within_token_budget`), M5 `EmbeddingPipeline`, and M6 `PgVectorStore.replace_document_chunks(..., conn=conn)`.
- `jobs.py`: `IngestionJobRepository` managing PostgreSQL job creation (`pg_advisory_xact_lock`, idempotency, conflict/tier-downgrade guards), `SELECT ... FOR UPDATE SKIP LOCKED` claiming, heartbeat updates, stale-lease recovery (`recover_stale_jobs`), exponential-backoff retries (`fail_or_retry_job`), single-transaction Option A atomic finalization (`finalize_job_completion`), and deletion (`delete_document_with_guard`).
- `worker.py`: `IngestionWorker` (`run_once`, `run_forever`), background heartbeat thread, `SIGINT`/`SIGTERM` graceful shutdown, staging cleanup, and CLI entrypoint (`python3 -m src.rag.ingestion.worker`).

### FastAPI Service (`src/rag/api/`)
- `config.py`: `ApiSettings` (`RAG_API_ENV`, `RAG_API_AUTH_REQUIRED`, `RAG_API_INTERNAL_SERVICE_KEY` / alias `INTERNAL_SERVICE_KEY`, `RAG_API_ALLOWED_INTERNAL_SERVICES` default `agentic-backend`, `RAG_API_HMAC_MAX_SKEW_SECONDS=60`, `RAG_API_HMAC_REPLAY_TTL_SECONDS=120`, `RAG_API_MAX_MULTIPART_OVERHEAD_BYTES=1048576`, `RAG_API_SERVICE_TOKEN`, `RAG_API_HOST`, `RAG_API_PORT=8004`, `RAG_API_LOG_LEVEL`) failing closed in `production` when auth is disabled or credentials are absent, with `__str__` masking secrets.
- `middleware.py`: `HmacIngestionMiddleware` (pure ASGI wrapper on `/v1/ingestion/*`) enforcing `Content-Length` pre-check and bounded streaming (`SpooledTemporaryFile` at 1 MiB threshold, hard cap `max_file_bytes + max_multipart_overhead_bytes`, `413 PAYLOAD_TOO_LARGE`) while hashing exact raw HTTP body bytes via SHA-256 **before** Starlette parses `multipart/form-data`, then checking single-use PostgreSQL replay protection (`hmac_replay_cache`, fail-closed `503` on DB failure).
- `auth.py`: Constant-time HMAC-SHA256 verification (`{service_id}:{timestamp}:{request_id}:{METHOD}:{path}:{sha256(raw_body)}` with `X-Service-Id`, `X-Timestamp` <= 60s skew, `X-Request-ID` lowercase UUIDv4, `X-Service-Signature` lowercase hex, single-use `(service_id, request_id)` replay TTL 120s) for `/v1/ingestion/*`, trusted header parsing for `X-Org-ID`, `X-Actor-ID` (canonical UUIDs, persisted on `ingestion_jobs`), `X-Permissions` (`*`, `kb.write`, `kb.delete`, `kb.read:*`, plus `kb.write:*` compat), and required `X-Authorized-Tiers`; preserves `verify_service_auth()` (`Bearer RAG_API_SERVICE_TOKEN` / `X-Internal-Service-Token`) unchanged for future Orchestrator `POST /v1/kb/retrieve` compatibility.
- `errors.py`: Canonical Contract §3 JSON envelope (`{"error": {"code", "message", "details"}}` with `null` when details are omitted) across `401`, `403`, `404`, `409`, `413`, `422`, `500`, and `503`.
- `schemas.py`: Strict Pydantic v2 response schemas (`extra="forbid"`), including `DocumentListResponse` and `actor_id` on job responses.
- `routes_ingestion.py` & `app.py`:
  - `GET /health/live` -> `{"status": "alive"}` (non-blocking)
  - `GET /health/ready` -> checks PostgreSQL connectivity and staging directory writability (`200` or `503 SERVICE_UNAVAILABLE`)
  - `POST /v1/ingestion/documents` -> `202 Accepted` streaming upload (`Idempotency-Key`, filename sanitization, MIME + `%PDF-` pre-check, `25 MiB` default PDF ceiling / `413` streaming abort, RBAC write checks, `actor_id` persistence, offloaded to AnyIO threadpool via `run_in_threadpool`; accepts canonical incoming `document_id` and generates UUID v4 when omitted)
  - `GET /v1/ingestion/documents` -> tenant-scoped, access-tier-filtered, paginated document listing (`access_level`, `status`, `limit` 1..100, `offset`)
  - `GET /v1/ingestion/jobs/{job_id}` -> tenant & RBAC-scoped job status
  - `GET /v1/ingestion/documents/{document_id}` -> tenant & RBAC-scoped index chunk count & latest job summary
  - `DELETE /v1/ingestion/documents/{document_id}` -> atomic deletion blocked with `409 CONFLICT` when `queued`/`processing` jobs exist and guarded by caller tier permissions

---

## 3. Option A Atomic Consistency & Worker Recovery

To eliminate split-brain states between `knowledge_base_articles` and `ingestion_jobs`, `PgVectorStore.replace_document_chunks()` accepts an optional caller-supplied `conn: Optional[psycopg.Connection] = None` (preserving standalone M6/M7/M8 transaction ownership when `conn=None`).

During worker finalization (`IngestionJobRepository.finalize_job_completion`), a single PostgreSQL transaction performs:
1. Row lock & lease fence verification (`SELECT status, locked_by FROM ingestion_jobs WHERE id = %s AND org_id = %s FOR UPDATE`, asserting `status = 'processing'` and `locked_by = worker_id` — else raising `JobLeaseLostError`).
2. Existing document chunk replacement via `vector_store.replace_document_chunks(..., conn=conn)`.
3. Job status update to `completed` with `page_count`, `chunk_count`, and cleared lease fields.

If any step raises or crashes before commit, PostgreSQL rolls back the entire transaction—neither chunks nor job completion persist partially—and staging cleanup removes `<job_id>.pdf` only after durable terminal completion or exhausted retries.

---

## 4. Token-Safe Chunking & M6 Backward Compatibility

- **Zero silent truncation (`256` WordPiece budget):** Both prose chunks (M3 fallback) and serialized table chunks enforce M5's real tokenizer `max_seq_length = 256` bound before inference using `chunk_normalized_table()` / `split_text_to_fit_budget()`. Across all `15` local sample PDFs verified in Stage 3, maximum observed WordPiece count was `221` with `0` truncation warnings.
- **M6 compatibility:** All existing M6–M8 callers calling `PgVectorStore.replace_document_chunks(...)` without `conn` retain identical autocommit/transaction-rollback semantics.

---

## 5. Security Boundaries

- **Trusted Context Only (`SEC-01`–`SEC-03`):** `org_id`, `actor_id`, `permissions`, and `authorized_tiers` originate strictly from HMAC-verified backend headers (`X-Org-ID`, `X-Actor-ID`, `X-Permissions`, `X-Authorized-Tiers`), never PDF text, filenames, or form fields. Cross-tenant queries and unknown organization uploads return `404 NOT_FOUND`.
- **File & Payload Validation (`SEC-05`, `SEC-06`):** Enforces `.pdf` suffix, `application/pdf` (or `application/octet-stream` with `.pdf`), `%PDF-` header presence prior to `.part` staging, `0`-byte rejection, streaming `max_file_bytes` abort with `.part` cleanup, and path-traversal/length filename sanitization.
- **Prompt-Injection Isolation:** PDF text runs only through regex-safe sanitization and deterministic tokenization/embedding without tool execution.

---

## 6. Local Operations & Verification

```bash
# First-time fresh clone only (populate local HuggingFace model cache once online):
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 RAG_INGESTION_LOCAL_FILES_ONLY=false RAG_RERANKER_LOCAL_FILES_ONLY=false ./scripts/start-ingestion.sh
./scripts/stop-ingestion.sh

# Quick local startup / shutdown (auto-loads .env; starts port-5435 DB, port-8004 API, & worker)
./scripts/start-ingestion.sh
./scripts/stop-ingestion.sh

# Enable Swagger UI (/docs, /redoc, /openapi.json) safely in local development while keeping auth mandatory:
RAG_API_ENV=development RAG_API_AUTH_REQUIRED=true ./scripts/start-ingestion.sh

# Or start components manually:
# 1. Start isolated PostgreSQL + pgvector container on port 5435 (not M7 port 5434)
docker compose -f docker/docker-compose.ingestion-db.yml up -d

# 2. Load .env (API & worker read os.environ directly) and set both service credentials
set -a && source .env && set +a
export RAG_API_ENV=production
export RAG_API_AUTH_REQUIRED=true
export RAG_API_INTERNAL_SERVICE_KEY="<your-hmac-shared-secret>"
export RAG_API_SERVICE_TOKEN="<your-bearer-service-token>"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 3. Start worker and FastAPI service in separate terminals
.venv/bin/python3 -m src.rag.ingestion.worker
.venv/bin/uvicorn src.rag.api.app:create_app --factory --host 127.0.0.1 --port 8004

# 4. Run Backend ingestion & Orchestrator retrieval suites (requires pytest from requirements-dev.txt)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python3 -m pytest tests/test_m9_ingestion.py tests/test_kb_retrieve.py -v
```

### Shared Database Deployment Note
- **Alembic Promotion:** Before deploying M9 against a shared backend database alongside M6/M8 tables, promote the `ingestion_jobs` DDL, `CHECK` constraints, indexes, and RLS policies (`tenant_isolation_policy`) from `docker/init-ingestion-db.sql` into a backend-approved Alembic migration (`backend/alembic/versions/`).
- **Worker RLS Permissions (`SPEC-09` §6.1):** Because `claim_next_job`, `recover_stale_jobs`, and `list_active_job_ids` poll across all tenants before binding `app.current_org_id`, a non-superuser `NOBYPASSRLS` role on a shared DB would see zero rows under `tenant_isolation_policy`. In shared-DB deployments, the worker must either connect via a dedicated role holding `BYPASSRLS` or execute Backend-approved `SECURITY DEFINER` claim/reaper wrapper functions.
