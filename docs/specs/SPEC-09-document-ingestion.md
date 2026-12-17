# Specification SPEC-09: Independent Document Ingestion Pipeline (PDF & Table Handling)

- **Milestone:** M9 — Independent Document Ingestion Pipeline
- **Author:** Akshit Chandel (RAG & Knowledge Base Track)
- **Status:** Revised Specification v2 (Technical Audit Corrections Applied — Implementation Gated Pending Review)
- **Governing Plan:** Approved Milestone M9 Plan ([09-document-ingestion-plan.md](../plans/09-document-ingestion-plan.md))
- **Governing Team Contract:** Shared Team Contract v3.0 Locked ([CONTRACTS.md](../CONTRACTS.md) §1, §3, §5)
- **Governing Architectural Decisions:** Decision D-001 (CLI-First), D-002 (Dataset-Driven), D-003 (Pre-Retrieval SQL Filtering), D-004 (UUID v4 Standardization & Transactional Document Replacement)
- **Target Application Packages:** `src/rag/ingestion/`, `src/rag/api/`
- **Target Isolated Database Assets:** `docker/docker-compose.ingestion-db.yml`, `docker/init-ingestion-db.sql`
- **Target Test Suite:** `tests/test_m9_ingestion.py`
- **Date:** 2026-12-08

> **Backend & Orchestrator Integration Update Note (`feature/backend-rag-integration`):** While this historical M9 specification originally drafted `RAG_API_PORT=8002`, active integration binds the RAG HTTP API to **`127.0.0.1:8004`** (keeping DB port `5435` / `rag_ingestion_db` separate from M7 port `5434`), protects `/v1/ingestion/*` with HMAC-SHA256 + `hmac_replay_cache`, and serves Orchestrator retrieval at `POST /v1/kb/retrieve` with Bearer `RAG_API_SERVICE_TOKEN` ([docs/design/10-orchestrator-retrieval-api.md](../design/10-orchestrator-retrieval-api.md)).

---

## 1. Objective, Scope, and Audit Resolutions

### 1.1 Purpose
This technical specification translates the approved Milestone M9 plan ([09-document-ingestion-plan.md](../plans/09-document-ingestion-plan.md)) into an exact, implementable engineering specification for asynchronous **PDF document ingestion**, including **complete PDF table extraction, normalization, table-aware chunking, WordPiece token-budget enforcement, and M6 storage integration**.

### 1.2 Audit Resolutions Locked in SPEC-09
This specification explicitly locks the four items flagged during the M9 plan completeness audit:
1. **Dependency Alignment:** Both `pypdf>=5.0.0,<6.0.0` (BSD-3-Clause) and `pdfplumber>=0.11.0,<0.12.0` (MIT) — alongside `fastapi>=0.115.0,<0.116.0`, `uvicorn[standard]>=0.32.0,<0.35.0`, `pydantic>=2.9.0,<3.0.0`, and `python-multipart>=0.0.18,<0.1.0` — belong to the M9 application dependency set (staged during implementation Stages 2 and 5 upon dependency approval).
2. **Locked RAG API Port & Environment Names:** Local RAG HTTP API defaults to **`127.0.0.1:8002`** (`RAG_API_HOST`, `RAG_API_PORT`), avoiding collisions with Backend (`8000`), M8 Reranking Service (`8001`), host PostgreSQL (`5432`), Backend PostgreSQL (`5433`), M7 Evaluation DB (`5434`), and M9 Local Ingestion DB (`5435`).
3. **Locked Trusted Caller Header Mapping:** Exact deterministic mapping for `X-Org-ID`, `X-Caller-Permissions`, and optional `X-Authorized-Tiers` is defined in §4.2.
4. **Locked Reading-Order Tie-Breaking & Borderless-Table Thresholds:** Exact deterministic `(page_number, y_top, x_left, block_seq)` interleaving and conservative borderless-table detection thresholds are locked in §7.2 and §8.4.

### 1.3 Explicit Non-Goals (Strict M9 Boundaries)
Milestone M9 **MUST NOT**:
- Create a second redundant FastAPI microservice (`services/ingestion-service/`).
- Introduce Redis, Celery, RabbitMQ, or any external message broker.
- Use any AI/LLM model for chunking.
- Implement OCR for scanned PDFs or scanned tables (OCR hooks remain extensible interfaces only).
- Modify `src/rag/chunking/`, `src/rag/embeddings/`, `src/rag/evaluation/`, or `src/rag/reranking/` (`services/reranking-service/`), or alter existing M6 `PgVectorStore` behavior for callers omitting `conn` (only an additive, backward-compatible `conn: Optional[psycopg.Connection] = None` parameter on `PgVectorStore.replace_document_chunks()` is permitted for M9 single-transaction atomic finalization).
- Modify M7 evaluation DB (`localhost:5434/rag_storage_db`), `eval/datasets/kb_eval_v1.json`, or `eval/reports/m7_baseline/*`.
- Modify shared team PostgreSQL or backend-owned tables (`users`, `tickets`, `customers`, `invoices`, `roles`, `alembic_version`, `knowledge_base_articles`, `organizations`) without Tarun Saini's migration approval.
- Implement retrieval-quality improvements (hybrid BM25, boilerplate tuning, `Top-7`) or LangGraph/MCP orchestrator wiring.

---

## 2. Functional & Non-Functional Requirements

### 2.1 Functional Requirements (`FR-01` – `FR-16`)

| ID | Requirement |
|---|---|
| **FR-01** | **Multipart PDF Upload API:** `POST /v1/ingestion/documents` inside `src/rag/api/` accepts `multipart/form-data` (`file`, `title`, `access_level`, optional `document_id`, `replace_existing`, `category`, `source`), validates inputs/file bytes synchronously, writes staged PDF, inserts `queued` row in `ingestion_jobs`, and returns `202 Accepted`. |
| **FR-02** | **Job & Document Status & Deletion APIs:** Expose `GET /v1/ingestion/jobs/{job_id}`, `GET /v1/ingestion/documents/{document_id}`, `DELETE /v1/ingestion/documents/{document_id}`, `GET /health/live`, and `GET /health/ready` in `src/rag/api/`. |
| **FR-03** | **PostgreSQL Durable Job Queue:** Separate background worker (`python -m src.rag.ingestion.worker`) claims jobs atomically via `SELECT ... FOR UPDATE SKIP LOCKED`, enforces active-document conflict uniqueness (`uq_ingestion_jobs_active_doc`), supports `Idempotency-Key` deduplication, retries transient failures up to `max_attempts=3`, recovers stale leases via `heartbeat_at`, and shuts down gracefully on `SIGTERM`/`SIGINT`. |
| **FR-04** | **Shared Staging Storage & Lifecycle:** Store staged uploads at `{INGESTION_STAGING_DIR}/{job_id}.pdf` (`0600`) via atomic `.part` rename; retain across retries and lease loss; unlink **only** when a worker's fenced DB transition commits terminal `completed`/`failed` (or reaper marks terminal `failed`); sweep expired `.part` files and non-active orphan `.pdf` files. |
| **FR-05** | **PDF Edge-Case Validation:** Detect and cleanly fail on empty (`0`-byte or `0`-page) PDFs (`EMPTY_PDF`), corrupt/unparseable PDFs (`CORRUPT_PDF`), password-protected PDFs (`ENCRYPTED_PDF`), scanned/image-only PDFs (`SCANNED_PDF_UNSUPPORTED`), and page/char/table caps (`PAGE_LIMIT_EXCEEDED`, `EXTRACTED_TEXT_LIMIT_EXCEEDED`). |
| **FR-06** | **Bounding-Box Prose/Table Separation & Spatial Blocks:** Detect table bounding boxes per page via `pdfplumber`, filter prose extraction outside all accepted table bounding boxes (with `1.0 pt` overlap tolerance), and partition non-table prose around table `y`-bands into discrete `ExtractedProseBlock`s carrying `(page_number, y_top, x_left, block_seq, section_heading)` so tables never duplicate as prose and same-page prose-table-prose order is preserved. |
| **FR-07** | **Comprehensive Table Extraction:** Extract both bordered (`lines`) and whitespace-aligned borderless (`text` with strict 2-column prose rejection & numeric validation) tables; propagate merged cells (`None` spans vs explicit `""` empty cells); flatten multi-level headers (`" > "`); stitch multi-page tables across consecutive pages (ignoring running page headers/footers) before chunking; preserve decimals, commas, currency symbols, `%`, and units. |
| **FR-08** | **Structured Table Normalization:** Normalize every table into `NormalizedTable` preserving `table_id`, `table_index`, `table_title`, `section_heading`, `page_start`, `page_end`, `headers`, `rows` (header-to-value pairs), and document metadata. |
| **FR-09** | **Deterministic Non-LLM Structure-Aware Prose Chunking:** Sanitize raw Markdown block triggers (`^#{1,6}\s`, code fences, raw pipe rows) in PDF prose so M3's 2-level (`H2 -> H3`) parser never drops `H4+` content; chunk contiguous non-table prose segments via M3 `FrontmatterMetadata` + `parse_sections` + `ChunkingEngine(ceiling_tokens=180, zone2_threshold=220)` (zero LLM chunking) while preserving originating block coordinates. |
| **FR-10** | **Table-Aware Chunking & Header-Paired Rendering:** Keep small tables (`<= 256` WordPiece tokens) atomic; split large tables strictly on row boundaries (or active-column groups / oversized single-cell splits for wide/dense rows) while capping rendered header metadata (`<= 128` tokens), reserving `(Part 999/999)` width (or two-pass stabilized `K`), and repeating `table_title`, `section_heading`, `page_range`, `Part p/K`, and flattened column headers in every continuation chunk. Render in header-paired format (`Columns: ...` + `Row i: Col = Val | ...`). |
| **FR-11** | **Deterministic Interleaving:** Merge prose and table chunks in exact document reading order `(page_number, y_top, x_left, block_seq)` and assign contiguous `chunk_index = 0..M-1` and fresh RFC 4122 UUID v4 `chunk_id`s (`D-004`). |
| **FR-12** | **M5 WordPiece Token-Budget Validation:** Verify `embedding_client.count_tokens(chunk.content) <= 256` (including `[CLS]`/`[SEP]`) for **every** prose and table chunk before M5 embedding; sub-split any outlier (sentence → word → character/token-window fallback for space-free tokens) deterministically so `token_truncation_warning` = `0`, zero content is silently lost, and `len(final_chunks) >= 1` is asserted before DB replacement. |
| **FR-13** | **M5 Embedding & Single-Transaction M6 Storage Integration:** Embed non-empty chunks (`len >= 1`) via M5 `EmbeddingPipeline.embed_chunks()` (`all-MiniLM-L6-v2`, 384-d) and persist via M6 `PgVectorStore.replace_document_chunks(..., conn=conn)` inside the worker's single finalization connection/transaction alongside lease verification and `status = 'completed'` (zero DB locks held during extraction/embedding). Existing M6/M7/M8 callers omitting `conn` keep 100% identical behavior. |
| **FR-14** | **Zero Unapproved Shared Schema Changes:** Store table provenance deterministically in `DocumentChunk.content`; keep `knowledge_base_articles` and `organizations` schemas 100% identical to `docker/init-rag-db.sql`. |
| **FR-15** | **Trusted Tenant & Permission Isolation:** Derive `org_id` and permissions exclusively from verified caller context (`X-Org-ID`, `X-Caller-Permissions`, optional `X-Authorized-Tiers` behind service token auth); enforce tier/permission authorization across **upload (including `replace_existing` tier-downgrade protection), `GET` status, and `DELETE`** endpoints; enforce SQL `WHERE org_id = ...` + `set_tenant_session_context(conn, org_id)` + RLS; return `404 NOT_FOUND` on cross-tenant lookups or unknown `org_id`. |
| **FR-16** | **Isolated Local Development DB:** Execute all M9 local development and testing against dedicated `127.0.0.1:5435/rag_ingestion_db` (`docker/docker-compose.ingestion-db.yml`), leaving M7 `5434/rag_storage_db` untouched. |

### 2.2 Non-Functional Requirements (`NFR-01` – `NFR-08`)

| ID | Requirement |
|---|---|
| **NFR-01** | **Determinism:** Given identical PDF bytes, upload metadata, and chunking config, extracted text, `NormalizedTable`s, chunk count, `chunk_index` order, and `content_hash` values MUST be 100% deterministic (only UUID v4 `job_id`/`chunk_id` vary per `D-004`). |
| **NFR-02** | **Zero Silent Data Loss:** Zero characters from valid digital PDFs (prose or table cells) may be dropped by WordPiece `256`-token truncation or `NULL` byte crashes. |
| **NFR-03** | **API Responsiveness:** `POST /v1/ingestion/documents` MUST NOT run `pdfplumber` full-document extraction or PyTorch inference inline; `/health/live` MUST remain non-blocking. |
| **NFR-04** | **Two-Tier Testability:** Tier 1 tests MUST run 100% offline with synthetic PDFs, `DeterministicMockEmbeddingClient`, and mocked stores; Tier 2 tests run live against port `5435` and locally cached `all-MiniLM-L6-v2` (`local_files_only=True`). |
| **NFR-05** | **Backward Compatibility:** All existing `314` root tests and `16` reranking-service tests MUST continue passing unmodified. |
| **NFR-06** | **Permissive Licensing:** All newly introduced libraries MUST use permissive licenses compatible with commercial B2B deployment (`BSD-3-Clause`, `MIT`, `Apache-2.0`); AGPL-3.0 libraries (`pymupdf`, `ghostscript`) are forbidden. |
| **NFR-07** | **Privacy & Secret Hygiene:** Logs, error payloads, and `repr()`/`str()` outputs MUST NEVER expose DB DSNs, passwords, service tokens, raw PDF content, or potential PII in filenames. |
| **NFR-08** | **Zero M7/M8 Contamination:** M9 code MUST NOT write to port `5434` (`rag_storage_db`), modify `eval/`, or alter `services/reranking-service/`. |

---

## 3. Architecture, Package Layout & Configuration

### 3.1 Package Layout

```text
src/rag/
├── chunking/     # (M3 - UNMODIFIED)
├── embeddings/   # (M5 - UNMODIFIED)
├── storage/      # (M6 - UNMODIFIED)
├── evaluation/   # (M7 - UNMODIFIED)
├── reranking/    # (M8 - UNMODIFIED)
├── ingestion/    # (NEW M9 - Protocol-Agnostic Ingestion Core & Worker)
│   ├── __init__.py
│   ├── exceptions.py
│   ├── models.py
│   ├── file_storage.py
│   ├── pdf_extractor.py
│   ├── table_normalizer.py
│   ├── pipeline.py
│   ├── jobs.py
│   └── worker.py
└── api/          # (NEW M9 - Thin FastAPI Application Layer)
    ├── __init__.py
    ├── config.py
    ├── auth.py
    ├── errors.py
    ├── schemas.py
    ├── routes_ingestion.py
    └── app.py

docker/
├── docker-compose.rag-db.yml        # (M6/M7 port 5434 - UNMODIFIED)
├── init-rag-db.sql                  # (M6/M7 - UNMODIFIED)
├── docker-compose.ingestion-db.yml  # (NEW M9 port 5435)
└── init-ingestion-db.sql            # (NEW M9 M6-parity + ingestion_jobs)
```

### 3.2 Locked Environment Variables & Configuration Models

#### A. `IngestionConfig` (`src/rag/ingestion/models.py`, env prefix `RAG_INGESTION_*`)

| Variable | Type & Default | Constraints / Purpose |
|---|---|---|
| `RAG_INGESTION_STAGING_DIR` | `str = "./var/rag_ingestion_staging"` | Non-empty directory path shared between API and worker |
| `RAG_INGESTION_MAX_FILE_BYTES` | `int = 20971520` (`20 MiB`) | `1 <= x <= 104857600` (`100 MiB` hard cap); `bool` rejected |
| `RAG_INGESTION_MAX_PDF_PAGES` | `int = 200` | `1 <= x <= 2000` |
| `RAG_INGESTION_MAX_EXTRACTED_CHARS` | `int = 2000000` | `1000 <= x <= 20000000` |
| `RAG_INGESTION_MAX_TABLES_PER_DOC` | `int = 200` | `1 <= x <= 1000` |
| `RAG_INGESTION_MIN_TEXT_CHARS` | `int = 20` | Minimum non-whitespace chars across prose + tables before scanned/empty failure |
| `RAG_INGESTION_PROSE_CEILING_TOKENS` | `int = 180` | Passed to M3 `ChunkingEngine(ceiling_tokens=...)` |
| `RAG_INGESTION_PROSE_ZONE2_TOKENS` | `int = 220` | Passed to M3 `ChunkingEngine(zone2_threshold=...)` |
| `RAG_INGESTION_EMBED_MAX_TOKENS` | `int = 256` | WordPiece ceiling verified via `count_tokens()` (`<= EmbeddingConfig.max_seq_length`) |
| `RAG_INGESTION_MAX_ATTEMPTS` | `int = 3` | `1 <= x <= 10` |
| `RAG_INGESTION_RETRY_BASE_SECONDS` | `float = 15.0` | Exponential backoff base `base * 2^(attempt - 1)` |
| `RAG_INGESTION_POLL_INTERVAL_SECONDS` | `float = 1.0` | Worker idle poll interval (`> 0.0`) |
| `RAG_INGESTION_HEARTBEAT_INTERVAL_SECONDS` | `float = 30.0` | Worker active-job heartbeat interval (`> 0.0`) |
| `RAG_INGESTION_LEASE_TIMEOUT_SECONDS` | `float = 300.0` | Stale `processing` job recovery threshold (`> heartbeat`) |
| `RAG_INGESTION_STAGING_TTL_SECONDS` | `int = 86400` | Orphan `.pdf` cleanup threshold (`3600`s for `.part`) |
| `RAG_INGESTION_LOCAL_FILES_ONLY` | `bool = true` | Passed to `SentenceTransformerEmbeddingClient(local_files_only=...)` |

#### B. `ApiSettings` (`src/rag/api/config.py`, env prefix `RAG_API_*`)

| Variable | Type & Default | Constraints / Purpose |
|---|---|---|
| `RAG_API_ENV` | `str = "production"` | `"production" \| "development"` |
| `RAG_API_AUTH_REQUIRED` | `bool = true` | Fail-closed startup in `production` if `false` or token unset |
| `RAG_API_SERVICE_TOKEN` | `Optional[str] = None` (`repr=False`) | Internal shared bearer / `X-Internal-Service-Token` secret |
| `RAG_API_HOST` | `str = "127.0.0.1"` | Bind host |
| `RAG_API_PORT` | `int = 8002` | Default RAG API port (avoids Backend `8000`, Reranker `8001`) |
| `RAG_API_LOG_LEVEL` | `str = "INFO"` | `DEBUG \| INFO \| WARNING \| ERROR \| CRITICAL` |

#### C. Isolated Ingestion Database Connection (`RAG_INGESTION_POSTGRES_*` / `RAG_INGESTION_DATABASE_URL`)
Local ingestion Compose defaults to `127.0.0.1:5435`, DB `rag_ingestion_db`, user `postgres`, password `postgres`. Helper `load_ingestion_storage_config()` (defined in `src/rag/ingestion/models.py` in Stage 1) builds a standard M6 `StorageConfig` from `RAG_INGESTION_DATABASE_URL` or `RAG_INGESTION_POSTGRES_*` with explicit port-`5435` / `rag_ingestion_db` defaults (never reading `RAG_POSTGRES_*` or silently falling back to `5434/rag_storage_db`).

### 3.3 Core Ingestion Data Models (`src/rag/ingestion/models.py`)
In addition to `IngestionConfig`, `CallerContext`, `IngestionJob`, and `DocumentStatusSummary`, Stage 1 defines:
- `ExtractedProseBlock(page_number: int, y_top: float, x_left: float, block_seq: int, section_heading: str, text: str)` (spatial non-table prose segment with coordinates rounded to `0.1 pt`).
- `ExtractedTable(page_number: int, y_top: float, y_bottom: float, x_left: float, block_seq: int, section_heading: str, table_title: Optional[str], has_explicit_caption: bool, raw_rows: Tuple[Tuple[Optional[str], ...], ...], header_row_count: int, detection_strategy: str)`.
- `NormalizedTable(table_id: str, table_index: int, table_title: str, section_heading: str, page_start: int, page_end: int, last_y_bottom: float, y_top: float, x_left: float, block_seq: int, headers: Tuple[str, ...], header_row_count: int, rows: Tuple[Tuple[Tuple[str, str], ...], ...], document_id: str, org_id: str, access_level: str, title: str)`.
- `ExtractedPdfPage(page_number: int, width: float, height: float, prose_blocks: Tuple[ExtractedProseBlock, ...], tables: Tuple[ExtractedTable, ...], has_images: bool)` and `ExtractedPdfDocument(page_count: int, pages: Tuple[ExtractedPdfPage, ...], extracted_char_count: int)`.

---

## 4. API Contracts (`src/rag/api/`)

All errors return Shared Team Contract v3.0 §3 JSON:
```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Human-readable sanitized message.",
    "details": null
  }
}
```

Locked HTTP-to-Contract error `code` mapping (`src/rag/api/errors.py`, extending `CONTRACTS.md` §3B and matching M8 `errors.py`):
- `401` → `"UNAUTHORIZED"`
- `403` → `"FORBIDDEN"`
- `404` → `"NOT_FOUND"`
- `409` → `"CONFLICT"`
- `413` → `"PAYLOAD_TOO_LARGE"`
- `422` → `"VALIDATION_ERROR"`
- `500` → `"INTERNAL_ERROR"`
- `503` → `"SERVICE_UNAVAILABLE"`

### 4.1 Endpoints Summary

| Method & Path | Auth | Request | Success | Error Codes |
|---|---|---|---|---|
| `GET /health/live` | None | None | `200`: `{"status": "alive"}` | — |
| `GET /health/ready` | None | None | `200`: `{"status": "ready", "db": "ok", "staging_writable": true}` | `503 SERVICE_UNAVAILABLE` |
| `POST /v1/ingestion/documents` | Service Token + Caller Ctx | `multipart/form-data` | `202 Accepted` (`UploadAcceptedResponse`) | `401`, `403`, `404`, `409`, `413`, `422`, `500`, `503` |
| `GET /v1/ingestion/jobs/{job_id}` | Service Token + Caller Ctx | Path `job_id: UUID v4` | `200 OK` (`JobStatusResponse`) | `401`, `403`, `404`, `422`, `500` |
| `GET /v1/ingestion/documents/{document_id}` | Service Token + Caller Ctx | Path `document_id: UUID v4` | `200 OK` (`DocumentStatusResponse`) | `401`, `403`, `404`, `422`, `500` |
| `DELETE /v1/ingestion/documents/{document_id}` | Service Token + Caller Ctx | Path `document_id: UUID v4` | `200 OK` (`DocumentDeleteResponse`) | `401`, `403`, `404`, `409`, `422`, `500` |

### 4.2 Locked Trusted Caller Header Mapping (`src/rag/api/auth.py`)
1. **Service-to-Service Auth (`verify_service_auth`):**
   - When `RAG_API_AUTH_REQUIRED=true` (always enforced in `production`): require `Authorization: Bearer <token>` or `X-Internal-Service-Token: <token>` matching `RAG_API_SERVICE_TOKEN` via `hmac.compare_digest`. Conflicting/malformed/missing tokens fail closed with `401 UNAUTHORIZED`.
2. **Trusted Caller Context (`resolve_caller_context` -> `CallerContext`):**
   - Separate FastAPI dependency from `verify_service_auth` so `X-Org-ID` and `X-Caller-Permissions` remain strictly mandatory even when `RAG_API_AUTH_REQUIRED=false` in `development` mode.
   - **`X-Org-ID` (Required on all `/v1/ingestion/*` endpoints):** Must be a valid RFC 4122 UUID v4 validated via `validate_storage_uuid_v4(org_id, "X-Org-ID")`. Missing/blank → `401 UNAUTHORIZED`; malformed/non-v4 → `422 VALIDATION_ERROR`.
   - **`X-Caller-Permissions` (Required on ALL `/v1/ingestion/*` endpoints — upload, read, and delete):** Comma-separated permission tokens matching Contract §4A (`*`, `kb.write`, `kb.delete`, `kb.read:public`, `kb.read:internal_staff`, `kb.read:admin_only`, plus optional `kb.write:public`, `kb.write:internal_staff`, `kb.write:admin_only`). Missing/empty header or non-empty unrecognized-only permissions fail closed with `403 FORBIDDEN`.
     - **Write permission rule (`POST /v1/ingestion/documents`):** Caller must hold `*` OR `kb.write` OR `kb.write:{requested_access_level}`. If `replace_existing=true` and an active/existing document for `(org_id, document_id)` has `existing_access_level`, caller must ALSO hold `*`, `kb.write`, or (`kb.write:{existing_access_level}` AND `kb.write:{requested_access_level}`), preventing tier-downgrade overwrites of `admin_only`/`internal_staff` documents. Otherwise → `403 FORBIDDEN`.
     - **Read permission rule (`GET /v1/ingestion/jobs/{job_id}`, `GET /v1/ingestion/documents/{document_id}`):** After scoping by `(org_id, id)` (cross-tenant/missing → `404 NOT_FOUND`), caller must hold `*`, `kb.write`, `kb.delete`, or `kb.read:{resource_access_level}` for the job/document's `access_level`. Otherwise → `403 FORBIDDEN`.
     - **Delete permission rule (`DELETE /v1/ingestion/documents/{document_id}`):** Caller must hold `*` OR `kb.write` OR `kb.delete` (and if `X-Authorized-Tiers` is provided, existing document `access_level` must be in `X-Authorized-Tiers`). Otherwise → `403 FORBIDDEN`.
   - **`X-Authorized-Tiers` (Optional defense-in-depth constraint):** If supplied as comma-separated tiers (`public,internal_staff,admin_only`), each value must be in `VALID_ACCESS_LEVELS` (`422` if invalid/empty). Any `POST` (`requested_access_level` and, on replace, `existing_access_level`), `GET` (`resource_access_level`), or `DELETE` (`existing_access_level`) outside `X-Authorized-Tiers` is rejected with `403 FORBIDDEN`.

### 4.3 Detailed Endpoint Contracts & Event-Loop Safety
- **Async / Threadpool Boundary (`NFR-03`):** Because `POST /v1/ingestion/documents` is `async def` for non-blocking `await file.read(65536)` streaming, ALL synchronous disk (`LocalStagingStore`) and `psycopg` database calls inside `upload_document` MUST run inside `starlette.concurrency.run_in_threadpool` so the asyncio event loop (and `/health/live`) is never blocked. Non-streaming endpoints (`GET`, `DELETE`, `/health/ready`) use synchronous `def` handlers executed on FastAPI's threadpool. `GET /health/ready` verifies both DB (`SELECT 1`) and staging directory writability (atomic create+unlink of a tiny probe file inside `try/finally`).
- **`POST /v1/ingestion/documents`:**
  - Form fields: `file: UploadFile` (required), `title: str` (stripped `1..255` chars), `access_level: str` (`VALID_ACCESS_LEVELS`), `document_id: Optional[str]` (UUID v4; generated if omitted), `replace_existing: bool = False`, `category: Optional[str]` (`<=128`), `source: Optional[str]` (`<=255`). Optional header `Idempotency-Key` (`1..128` printable ASCII).
  - Pre-job checks (ordered to avoid unnecessary disk I/O):
    1. Validate caller auth (`verify_service_auth`, `resolve_caller_context`), upload write permission (`*`/`kb.write`/`kb.write:{access_level}`), `X-Authorized-Tiers`, and ALL form fields (`title`, `access_level`, `document_id`, `category`, `source`, `Idempotency-Key`) **before** touching staging storage (`422`/`403`).
    2. Sanitize `file.filename`: extract basename (`os.path.basename` / Windows `\` split), strip control chars (`\x00`–`\x1f`, `\x7f`), reject empty filename or non-`.pdf` suffix (`422`), and safely truncate overly long basenames to `<= 255` chars while preserving `.pdf` suffix before storing `original_filename` (`VARCHAR(255)`). Validate `Content-Type` stripping `; parameters` (`application/pdf` or `application/octet-stream` with `.pdf`, else `422`).
    3. Read initial chunk (`>= 1024` bytes up to `64 KiB`): reject `0`-byte upload (`422 VALIDATION_ERROR`) and missing `%PDF-` signature within first `1024` bytes (`422 VALIDATION_ERROR`) **without creating staging files**; close `UploadFile` in `finally`.
    4. Stream remaining `64 KiB` chunks via `run_in_threadpool` into `{staging_dir}/.{job_id}.part` (`0600`) computing `SHA-256`; if `bytes > max_file_bytes`, abort, unlink `.part`, and return `413 PAYLOAD_TOO_LARGE`. Rename `.part` → `{staging_dir}/{job_id}.pdf`.
    5. Inside `IngestionJobRepository.create_job()` transaction (`set_tenant_session_context(conn, org_id)` + `pg_advisory_xact_lock(hashtext(f"{org_id}:{document_id}"))`):
       - **Idempotency first:** Check `(org_id, idempotency_key)` (and also catch `UniqueViolation` on `uq_ingestion_jobs_idempotency` under concurrent retries!). If an existing row is found, unlink the newly staged file: if `(document_id [when explicitly supplied], file_sha256, access_level, title, replace_existing)` matches, return **`202 Accepted`** with the existing job payload; if payload differs, return **`409 CONFLICT`**.
       - **Existing document check & replacement tier check:** Query `(org_id, document_id)` in `knowledge_base_articles` and `ingestion_jobs` (handled inside `IngestionJobRepository` with `set_tenant_session_context` since M6 `PgVectorStore` stays unmodified). If `replace_existing=False` and `> 0` chunks exist (or active `queued`/`processing` job triggers `uq_ingestion_jobs_active_doc` `UniqueViolation`), unlink staged file and return **`409 CONFLICT`**. If `replace_existing=True` and caller lacks permission/tier for the existing document's `access_level`, unlink staged file and return **`403 FORBIDDEN`**.
       - **Unknown organization FK check:** Catch `psycopg.errors.ForeignKeyViolation` (`org_id` absent from `organizations`), unlink staged file, and return **`404 NOT_FOUND`** (`"Organization was not found."`).
- **`GET /v1/ingestion/jobs/{job_id}`:** Queries `ingestion_jobs` scoped strictly by `WHERE id = %s AND org_id = %s` + RLS. Returns `404 NOT_FOUND` if missing or owned by another org; checks read permission + `X-Authorized-Tiers` against `job.access_level` (`403 FORBIDDEN` if unauthorized).
- **`GET /v1/ingestion/documents/{document_id}`:** Queries active chunk count + `title`/`access_level` in `knowledge_base_articles` (`WHERE org_id = %s AND document_id = %s` + RLS inside `IngestionJobRepository`) and latest job in `ingestion_jobs` scoped by `(org_id, document_id)`. Returns `404 NOT_FOUND` if neither exists; checks read permission + `X-Authorized-Tiers` against existing/latest `access_level` (`403 FORBIDDEN` if unauthorized).
- **`DELETE /v1/ingestion/documents/{document_id}`:** Inside `IngestionJobRepository` transaction acquiring `pg_advisory_xact_lock(hashtext(f"{org_id}:{document_id}"))`, verifies no active `queued`/`processing` job exists (`409 CONFLICT` if active), checks existing document's `access_level` against `X-Authorized-Tiers` (`403 FORBIDDEN` if outside caller's tiers), and deletes via `PgVectorStore.delete_document(document_id, org_id)` (or same-tx scoped delete). Returns `404 NOT_FOUND` if `deleted_chunks == 0`, else `200 OK` `{"document_id", "org_id", "deleted_chunks"}`.

---

## 5. Database Models & Migrations

### 5.1 Local Isolation & Shared DB Governance
- **Local M9 DB (`docker/docker-compose.ingestion-db.yml`):** Container `rag_ingestion_pgvector_db`, image `pgvector/pgvector:pg16`, port `127.0.0.1:${RAG_INGESTION_POSTGRES_PORT:-5435}:5432`, DB `rag_ingestion_db`, volume `rag_ingestion_pgvector_data`.
- **M6 Parity Tables (`organizations`, `knowledge_base_articles`):** Copied verbatim from `docker/init-rag-db.sql` (matching backend `a60f22bfa6a3` & RLS `b71e33cfa5d2`). **Zero columns added to `knowledge_base_articles`**.
- **New RAG-Owned Table (`ingestion_jobs`):** Defined in `docker/init-ingestion-db.sql` **before** the `app_user` `GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO app_user` block, with RLS policy `tenant_isolation_policy`. Creating `ingestion_jobs` in the shared team database requires a Backend Alembic migration approved by Tarun Saini.
- **Test Organization UUID v4 Seeding Note:** `docker/init-rag-db.sql` seeds Contract §1 IDs (`11111111-1111-1111-1111-111111111111`, `22222222-2222-2222-2222-222222222222`), which are UUID v1 and fail `validate_storage_uuid_v4()` per Decision `D-004`. Keeping `init-ingestion-db.sql` at exact M6 parity means live M9 tests seed UUID v4 organizations (`11111111-1111-4111-8111-111111111111`, `22222222-2222-4222-8222-222222222222`) via `PgVectorStore.seed_organizations()` matching M6/M7 tests.

### 5.2 `ingestion_jobs` Table Schema

```sql
CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id UUID PRIMARY KEY,
    org_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    document_id UUID NOT NULL,
    title VARCHAR(255) NOT NULL,
    access_level VARCHAR(32) NOT NULL
        CONSTRAINT chk_ingestion_access_level CHECK (access_level IN ('public', 'internal_staff', 'admin_only')),
    category VARCHAR(128) NULL,
    source VARCHAR(255) NULL,
    original_filename VARCHAR(255) NOT NULL,
    file_sha256 CHAR(64) NOT NULL,
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes > 0),
    staging_path TEXT NULL,
    idempotency_key VARCHAR(128) NULL,
    replace_existing BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(32) NOT NULL
        CONSTRAINT chk_ingestion_status CHECK (status IN ('queued', 'processing', 'completed', 'failed')),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts >= 1),
    page_count INTEGER NULL,
    chunk_count INTEGER NULL,
    error_code VARCHAR(64) NULL,
    error_message TEXT NULL,
    locked_by VARCHAR(128) NULL,
    heartbeat_at TIMESTAMPTZ NULL,
    next_retry_at TIMESTAMPTZ NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ NULL,
    completed_at TIMESTAMPTZ NULL
);

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_org_status
    ON ingestion_jobs (org_id, status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_org_doc
    ON ingestion_jobs (org_id, document_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_queue
    ON ingestion_jobs (status, next_retry_at, created_at) WHERE status = 'queued';
CREATE UNIQUE INDEX IF NOT EXISTS uq_ingestion_jobs_active_doc
    ON ingestion_jobs (org_id, document_id) WHERE status IN ('queued', 'processing');
CREATE UNIQUE INDEX IF NOT EXISTS uq_ingestion_jobs_idempotency
    ON ingestion_jobs (org_id, idempotency_key) WHERE idempotency_key IS NOT NULL;

ALTER TABLE ingestion_jobs ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation_policy ON ingestion_jobs;
CREATE POLICY tenant_isolation_policy ON ingestion_jobs
    FOR ALL
    USING (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid);
```

---

## 6. Background Job Lifecycle & Worker Reliability (`jobs.py`, `worker.py`)

### 6.1 Atomic Job Claiming & Shared-DB RLS Constraint
Note on RLS during Worker Claim: Because a background worker serves all tenants rather than one pre-authenticated tenant, the worker's `claim_next_job` and `recover_stale_jobs` run under the database owner/worker connection, then immediately bind `set_tenant_session_context(conn, job.org_id)` for all subsequent tenant-scoped job updates and `PgVectorStore` writes. *(Shared-DB deployment note: if deployed on the shared team DB using a non-superuser role with `NOBYPASSRLS`, `tenant_isolation_policy` evaluates `NULLIF(current_setting('app.current_org_id', true), '')::uuid` to `NULL` and hides all queued rows — requiring either a `BYPASSRLS` worker role grant or a `SECURITY DEFINER` claim/reaper wrapper approved by Backend.)*
- Worker shares one `ConnectionPool` between `IngestionJobRepository` and `PgVectorStore(pool=pool)` (`max_connections >= 3` recommended for poll loop, heartbeat thread, and finalization). Claiming commits immediately (`status = 'processing'`, `locked_by = worker_id`), so **zero DB connections or locks are held** during CPU-bound PDF extraction or PyTorch embedding inference.
- Claim SQL uses `FOR UPDATE SKIP LOCKED LIMIT 1` inside a short committed transaction:
  - Increments `attempt_count = attempt_count + 1`
  - Sets `status = 'processing'`, `locked_by = worker_id`, `started_at = COALESCE(started_at, NOW())`, `heartbeat_at = NOW()`
  - Releases row lock immediately on commit so DB locks are never held during CPU embedding inference.

### 6.2 Status Transitions & Retry Policy
- **States:** `queued` → `processing` → (`completed` | `failed` | `queued` retry).
- **Non-Retryable Error Codes (Immediate `failed`):** `VALIDATION_ERROR`, `CORRUPT_PDF`, `EMPTY_PDF`, `ENCRYPTED_PDF`, `SCANNED_PDF_UNSUPPORTED`, `PAGE_LIMIT_EXCEEDED`, `EXTRACTED_TEXT_LIMIT_EXCEEDED`, `TABLE_LIMIT_EXCEEDED`, `MISSING_STAGED_FILE`.
- **Retryable Conditions (`queued` with `next_retry_at = NOW() + retry_base * 2**(attempt_count - 1)` when `attempt_count < max_attempts`):** `StorageConnectionError`, `StorageQueryError`, `StagingStorageError` (transient), or stale lease expiration (`WORKER_LEASE_EXPIRED`). Once `attempt_count >= max_attempts`, transition to terminal `failed` (`MAX_RETRIES_EXCEEDED` / `WORKER_CRASH_OR_TIMEOUT`).

### 6.3 Lease Fencing, Heartbeats, Single-Transaction Finalization & Graceful Shutdown
- **Zero Locks During Extraction & Embedding:** Because `claim_next_job` commits immediately, no DB connection or row lock is held while `PdfPlumberExtractor`, `table_normalizer`, `ChunkingEngine`, or `EmbeddingPipeline` execute.
- **Single-Connection Atomic Finalization (`finalize_job_completion`, Strict ACID Consistency):** Once `embedded_chunks` are ready, the worker stops/joins the heartbeat thread, opens **one connection** and **one PostgreSQL transaction (`with conn.transaction():`)** solely for finalization, and executes all of the following atomically:
  1. Sets `set_tenant_session_context(conn, job.org_id)` and acquires `SELECT status, locked_by FROM ingestion_jobs WHERE id = %s AND org_id = %s FOR UPDATE`.
  2. Verifies `status == 'processing' AND locked_by == worker_id`; if lease ownership was lost to stale recovery, aborts cleanly (rolling back the transaction without calling `replace_document_chunks()` and without touching staged files).
  3. Calls `PgVectorStore.replace_document_chunks(document_id=job.document_id, org_id=job.org_id, chunks=embedded_chunks, conn=conn)` on that **same** connection inside the active transaction (`DELETE` + batch `INSERT` into `knowledge_base_articles`).
  4. Executes `UPDATE ingestion_jobs SET status = 'completed', chunk_count = %s, page_count = %s, staging_path = NULL, completed_at = NOW(), error_code = NULL, error_message = NULL WHERE id = %s AND org_id = %s AND status = 'processing' AND locked_by = %s` (`1` row updated) on that **same** transaction.
  5. Commits once upon exiting `with conn.transaction():`. If **any** step fails (chunk replacement error, DB error, constraint failure, or worker crash before `COMMIT`), PostgreSQL rolls back **both** `knowledge_base_articles` and `ingestion_jobs` together—guaranteeing strict ACID consistency with zero split-commit divergence.
- **Fenced Non-Finalization Mutations & Heartbeat Thread:** Every non-finalization mutation (`heartbeat_job`, `fail_or_retry_job`) also filters `WHERE id = %s AND org_id = %s AND status = 'processing' AND locked_by = %s` and returns `updated: bool`. The `30s` heartbeat thread acquires its **own** pooled connection via `stop_event` (`threading.Event`), binds `set_tenant_session_context`, updates `heartbeat_at = NOW()`, and commits; the worker sets `stop_event` and joins the heartbeat thread before finalization or failure recording.
- **Stale Job Reaper (`recover_stale_jobs`):** Runs on worker startup and every `60s` using `FOR UPDATE SKIP LOCKED` (`status = 'processing' AND COALESCE(heartbeat_at, started_at, created_at) < NOW() - make_interval(secs => %(lease_timeout)s)`). Because DB locks are held only during the brief `<50ms` finalization transaction (and any crash before `COMMIT` rolls back `knowledge_base_articles` and releases the socket lock immediately), stale recovery on `attempt_count < max_attempts` safely re-queues (`WORKER_LEASE_EXPIRED`) and on `attempt_count >= max_attempts` marks terminal `failed` (`WORKER_CRASH_OR_TIMEOUT`, unlinking staged file) with **zero possibility** of leaving committed new chunks behind a `failed` job.
- **Safe Staging File Cleanup & Status Finalization Resilience:** Worker unlinks `{staging_dir}/{job_id}.pdf` (`staging_store.delete(job.id)`) **ONLY IF** the single atomic finalization transaction committed (`completed == True`) or a fenced `fail_or_retry_job(...)` call committed terminal `status == 'failed'`. On retry (`queued`), lease loss (`updated == False`), transaction rollback, or transient DB error during failure recording, the staged PDF is preserved untouched.
- **DB-Checked Orphan Cleanup (`cleanup_orphans`):** `.part` files older than `3600s` may be swept unconditionally; `.pdf` files older than `RAG_INGESTION_STAGING_TTL_SECONDS` (`86400s`) are deleted **ONLY IF** their `job_id` is not `queued` or `processing` in `ingestion_jobs`, protecting long-queued jobs.
- **Graceful Shutdown:** `SIGINT`/`SIGTERM` sets `stop_event`; worker finishes the active job, exits the poll loop without claiming another job, closes the shared `ConnectionPool`, calls `embedding_client.unload_model()`, and exits `0`.

---

## 7. PDF Text and Table Extraction (`pdf_extractor.py`, `table_normalizer.py`)

### 7.1 Extraction Pipeline (`PdfPlumberExtractor`)
1. **Preflight (`pypdf`) & Library Exception Mapping:** Verify `%PDF-` header; open `PdfReader`; check `reader.is_encrypted` → raise `EncryptedPdfError`; check `len(reader.pages) == 0` → `EmptyPdfError`, `> max_pdf_pages` → `PdfLimitError`. Catch **both** `pypdf` errors (`PdfReadError`, `PdfStreamError`, `EmptyFileError`, `FileNotDecryptedError`) and `pdfplumber`/`pdfminer.six` errors (`PDFSyntaxError`, `PDFException`, `PDFEncryptionError`, `EOFError`, `ValueError`, `OSError`, `struct.error`) → map encryption to `EncryptedPdfError` and corruption/unreadable structure to `CorruptPdfError`.
2. **Exact Bounding-Box Exclusion Predicate:** Helpers `outside_bordered_bboxes` and `outside_all_accepted_table_bboxes` filter page objects (`chars`, `words`, `lines`, `rects`, `curves`) by rejecting any object whose bbox `(x0, top, x1, bottom)` overlaps any excluded table bbox expanded by `tol = 1.0 pt` (`obj_x1 > bx0 - 1.0 and obj_x0 < bx1 + 1.0 and obj_bottom > btop - 1.0 and obj_top < bbottom + 1.0`).
3. **Per-Page Table Detection (`pdfplumber`):**
   - **Pass 1 (Bordered Tables):** `page.find_tables(table_settings={"vertical_strategy": "lines", "horizontal_strategy": "lines", "snap_tolerance": 4, "join_tolerance": 4})`.
   - **Pass 2 (Borderless Tables on Non-Bordered Regions):** Run `page.filter(outside_bordered_bboxes).find_tables(table_settings={"vertical_strategy": "text", "horizontal_strategy": "text", "min_words_vertical": 2, "min_words_horizontal": 2})`, accepting a candidate borderless table **ONLY IF all locked precision thresholds pass**:
     1. `column_count >= 2` and `row_count >= 2`
     2. Uniform row width (`all(len(r) == column_count for r in rows)`)
     3. Non-empty cell ratio `>= 0.40` (at least 40% of cells contain non-whitespace text)
     4. Bounded cell lengths: **`median_cell_len <= 100` AND `max_cell_len <= 250`** characters
     5. Geometric column alignment: at least `2` columns contain non-empty values in `>= 50%` of rows whose rendered word bounding boxes share aligned left (`x0`) or right (`x1`) edges within `15.0 pt` tolerance
     6. **Two-column narrative prose rejection guard:** Reject candidates where `column_count == 2` AND `>= 75%` of non-empty rows contain multi-word sentence-like text in both cells (`len(cell) >= 30` and `len(cell.split()) >= 5`) while **zero** columns contain numeric/currency/unit/percentage tokens or short categorical values (`median words <= 3`).
   - Enforce `max_tables_per_doc` (`200`) → raise `PdfLimitError` (`TABLE_LIMIT_EXCEEDED`).
4. **Spatial Prose Segmentation & Deterministic Heading Detection:**
   - Filter the page with `outside_all_accepted_table_bboxes`. Exclude running header/footer margin bands (`y <= 0.08 * page.height` or `y >= 0.92 * page.height` when containing short page-number/running-header cues such as `Page N` / `Page N of M`).
   - Group remaining non-table lines into vertical bands separated by accepted table `y`-intervals (`[0, t1.top]`, `[t1.bottom, t2.top]`, ..., `[tk.bottom, page.height]`) and vertical paragraph gaps (`> 1.5 * median_line_height`), extracting exact `(y_top, x_left)` per block.
   - **Deterministic Section Heading Cue:** Using `pdfplumber` character styles within each line, a single-line non-table block `<= 120` chars (not ending with `.` unless numbered heading) is detected as a `section_heading` when its median font size `>= 1.15 * page_median_font_size` OR all alphabetic tokens use a bold font (`"Bold"` in `fontname`) preceded by blank/vertical spacing. Maintain active `section_heading` across blocks (fallback `f"Page {page_num}"`).
   - Assign monotonically increasing `block_seq` across prose blocks and table blocks in `(y_top, x_left)` reading order so tables never duplicate inside prose and same-page `Prose A -> Table 1 -> Prose B` order is exact.
5. **Cleaning (`clean_extracted_page_text`) & Caps:** Strip `\x00`, normalize `\r\n`/`\r` → `\n`, NFKC normalize (`ﬁ` → `fi`), remove non-printable control chars (except `\n`, `\t`), collapse `>= 3` newlines, and **preserve** `$`, `€`, `£`, `¥`, `%`, commas, decimals, negative signs, and units. Enforce `extracted_char_count <= max_extracted_chars` (`2,000,000` → `PdfLimitError` `EXTRACTED_TEXT_LIMIT_EXCEEDED`).
6. **Usable Content Gate:** Sum non-whitespace characters across all cleaned prose blocks and extracted table cells. If `< min_text_chars` (`20`), raise `ScannedPdfError` (when `page.images`/image XObjects exist or `page_count > 0`) or `EmptyPdfError`.

### 7.2 Table Normalization & Multi-Page Stitching (`table_normalizer.py`)
1. **Cell Cleaning & Merged-Cell Propagation:**
   - Distinguish `pdfplumber`'s `None` (spanned/merged grid slot) from `""` (existing empty box). Clean non-`None` strings by stripping `\x00`, NFKC-normalizing, collapsing internal `\n` to single spaces, and trimming outer spaces.
   - **Header rows:** Detect header row count `H` (`1` by default; `2` if row `0` has `None` spans or non-numeric parent group labels above sub-headers in row `1`). Propagate non-empty header labels horizontally across `None` (colspan) cells before joining stacked header levels with `" > "` (e.g., `"Pricing > Monthly"`). Empty header slots fallback to `"Column {idx + 1}"`.
   - **Body rows:** Forward-fill vertical rowspan labels **strictly when `cell is None`** in leading label column (`col == 0`) if a prior body row in the table established a non-empty label (never forward-fill explicit empty `""` cells); convert any other `None` cells in `col > 0` to `""`. Preserve exact `(header_name, cell_value)` pairs.
2. **Table Title & Section Heading Extraction:** Inspect the nearest non-empty line immediately above the table `y_top` (within `40 pt` vertical gap and matching caption/heading cues such as `Table N:` or short title line `<= 120` chars) for `table_title` (setting `has_explicit_caption = True` when a `Table N:` / distinct caption line is matched); attach active `section_heading` (fallback `f"Page {page_num}"`).
3. **Multi-Page Stitching (`stitch_multipage_tables`):**
   - Inspect `T_prev` (last content block on `T_prev.page_end = N`, with `T_prev.last_y_bottom` within bottom `25%` of Page `N`) and `T_next` (first content block on Page `N+1`, `T_next.y_top` within top `25%` of Page `N+1`) when **zero body prose blocks** exist between `T_prev` and `T_next` (running header/footer lines in margins already excluded), **`not T_next.has_explicit_caption`** (abort immediately if `T_next` has a new `Table N:` caption!), and column count matches (`len(T_prev.headers) == len(T_next.raw_rows[0])`):
   - **Repeated Header Branch:** If `T_next.raw_rows[:H]` matches `T_prev`'s `H` (`T_prev.header_row_count`) normalized header row(s), strip all `H` repeated header rows from `T_next` and append remaining body rows to `T_prev`.
   - **Body Continuation Branch:** Else append all `T_next.raw_rows` rows into `T_prev` using `T_prev.headers`.
   - Update `T_prev.page_end = N + 1` and `T_prev.last_y_bottom = T_next.y_bottom` so 3+ page tables stitch sequentially across Pages `N, N+1, N+2, ...`.

---

## 8. Structure-Aware & Table-Aware Chunking + WordPiece Budget Validation

### 8.1 Prose Chunking (Reusing M3 Safely Without `H4+` Drops)
M3 `ChunkingEngine.chunk_section_tree()` (`src/rag/chunking/engine.py`) only traverses `root -> H2 -> H3` and silently skips `H4+` `children`. Additionally, `DocumentChunk` stores no spatial bbox attributes. Therefore `pipeline.py` MUST:
1. **Group contiguous `ExtractedProseBlock`s into table-bounded prose runs:** Consecutive prose blocks not separated by an accepted table stay together in a prose segment retaining the segment's `(page_number, y_top, x_left, block_seq)` anchor; whenever a table intervenes on the same page, prose before and after the table form **distinct** prose runs so M3 never merges text across a table gap.
2. **Sanitize Raw Markdown Control Syntax (`sanitize_prose_for_m3`):** Neutralize accidental raw ATX heading lines (`^\s{0,3}#{1,6}\s+` → stripped/bold-formatted text), raw code fences (`^\s{0,3}(?:```+|~~~+)` → indented/escaped text), and pipe-table lines (`^\s*\|.*\|\s*$`) inside extracted PDF prose before building synthetic Markdown (`## Page {N}\n\n{text}` or `## Page {N}\n\n### {section_heading}\n\n{text}` strictly capped at `H2`/`H3`), guaranteeing M3 never drops `H4+` content or mis-routes ASCII lines into `_process_table_block()`.
3. **Sanitize Original Filename in Provenance:** Build `FrontmatterMetadata(document_id=job.document_id, org_id=job.org_id, access_level=job.access_level, title=job.title, category=job.category, source=job.source or f"pdf_upload:{sanitized_basename}")`.
4. Call M3 `parse_sections(segment_markdown, root_title=job.title, document_id=job.document_id)` and `ChunkingEngine(metadata=meta, ceiling_tokens=config.prose_ceiling_tokens, zone2_threshold=config.prose_zone2_tokens).chunk_section_tree(tree)` (default `180` / `220`), tagging each returned prose `DocumentChunk` with its originating `(page_number, y_top, x_left, block_seq, sub_chunk_seq)`.

### 8.2 Table-Aware Chunking & Header-Paired Rendering (`chunk_normalized_table`)
Each `NormalizedTable` is rendered into embedding-friendly header-paired text:
```text
[Document: <doc_title> > <section_heading> > Page <page_range> | Type: table | Table: <table_title> (Part <p>/<K>)]
TableID: <table_id> | Columns: <col_1> | <col_2> | ...
Row 1: <col_1> = <val_1> | <col_2> = <val_2> | ...
```
- **Bounded Header Prefix (`<= 128` WordPiece tokens) & Dynamic `(Part p/K)` Sizing:** Deterministically truncate long rendered labels (`doc_title`, `section_heading`, `table_title`) with `"..."` if the header prefix alone would exceed `128` WordPiece tokens (always preserving `TableID`, `Page`, and `(Part p/K)`). During greedy row/column packing, reserve token length using worst-case placeholder `(Part 999/999)` (or two-pass stabilized `K`), and re-verify `token_counter(rendered) <= 256` after rendering the final `Part <p>/<K>`.
- **Small Table Rule:** If the single-part rendered table satisfies `token_counter(text) <= 256`, emit **1 chunk**.
- **Row-Boundary Splitting:** Accumulate whole rows until adding the next row would exceed `256` tokens (including `[CLS]`/`[SEP]`); flush current chunk and start a new chunk repeating the full header prefix (`[Document: ...]`, `TableID`, `Columns: ...`). Never split mid-row when a row fits.
- **Extra-Wide Single Row Column-Group Fallback:** If the header prefix + `1` single row exceeds `256` tokens, partition the non-identifier columns (`col_1..col_N`) into column groups while repeating the identifier column (`col_0 = val_0`) and rendering **`Columns:` with ONLY the active sub-chunk's columns** (`col_0 | col_a | ... | col_b`) alongside `table_title`, `section_heading`, `page_range`, and `(Part p/K (Cols a-b))`.
- **Oversized Single Cell Fallback:** If `header_prefix + col_0 = val_0 + col_j = val_j` still exceeds `256` tokens (e.g., long narrative text inside a single cell, or oversized `col_0`), cap `val_0` snippet if needed (emitting `col_0` itself cleanly if oversized) and split `val_j` along sentence → word → character-window boundaries (`Part p/K (Cols j-j cont.)`) so **every** chunk satisfies `<= 256` WordPiece tokens and zero cell characters are ever dropped.

### 8.3 M5 WordPiece Token-Budget Validation (`ensure_chunks_within_token_budget`)
- Before calling `EmbeddingPipeline.embed_chunks()`, measure **every** prose and table chunk using `embedding_client.count_tokens(chunk.content)` (which uses `SentenceTransformerEmbeddingClient`'s WordPiece tokenizer including `[CLS]` and `[SEP]` when loaded, or deterministic word heuristic in offline mocks).
- Any chunk exceeding `256` WordPiece tokens is split deterministically while preserving its `[Document: ...]` breadcrumb line on each sub-chunk:
  1. First split body along sentence boundaries via M3 `split_sentences_preserving_whitespace()` (stripping/re-issuing cleanly if M3 emitted a Zone 2 `[Continuation: ...]` marker).
  2. If a single sentence exceeds remaining budget, split along word boundaries.
  3. **Space-free token fallback:** If a single whitespace-delimited token (e.g., long URL, hex hash, base64 string) exceeds remaining WordPiece budget, split it via binary-search / character-window slicing until the full chunk fits within `<= 256` tokens.
- Assert post-guard invariants: `len(final_chunks) >= 1` AND `all(embedding_client.count_tokens(c.content) <= 256 for c in final_chunks)`.

### 8.4 Locked Deterministic Reading-Order Interleaving (`pipeline.py`)
Every prose segment (`ExtractedProseBlock` group) and stitched table carries `(page_number, y_top, x_left, block_seq)` (`y_top`, `x_left` rounded to `0.1 pt`; `block_seq` strictly increasing per extraction).
- All prose sub-chunks and table sub-chunks are sorted by `(page_start, y_top, x_left, block_seq, sub_chunk_seq)` and assigned contiguous `chunk_index = 0, 1, ..., M - 1`, fresh UUID v4 `chunk_id = generate_chunk_id()`, and `content_hash = compute_content_hash(content)`.

---

## 9. M5 Embedding & M6 Storage Integration

1. **Non-Empty & Pre-Write Guard:** Assert `len(final_chunks) >= 1` before calling `PgVectorStore.replace_document_chunks()` so an empty chunk list can **never** wipe existing rows in `knowledge_base_articles`.
2. **Embedding (`EmbeddingPipeline.embed_chunks`):** Receives the ordered `List[DocumentChunk]` (`all` belonging to `job.org_id`), encodes in batches of `64` using `all-MiniLM-L6-v2` (384-d, L2-normalized), and emits `List[EmbeddedChunk]` with `0` `token_truncation_warning` logs.
3. **Backward-Compatible Single-Transaction M6 Extension (`PgVectorStore.replace_document_chunks`):**
   - Extend `PgVectorStore.replace_document_chunks` in `src/rag/storage/store.py` with one optional keyword parameter defaulting to `None`:
     ```python
     def replace_document_chunks(
         self,
         document_id: str,
         org_id: str,
         chunks: Sequence[EmbeddedChunk],
         conn: Optional[psycopg.Connection] = None,
     ) -> int:
     ```
   - **Behavior when `conn is None` (M6/M7/M8 Compatibility):** Preserves **100% identical** existing behavior—runs in-memory pre-flight validation, acquires a connection from `self.pool`, opens `with conn.transaction():`, calls `set_tenant_session_context(conn, org_id)`, executes `DELETE WHERE org_id = %s AND document_id = %s` + batch `INSERT`, commits automatically, and returns `len(chunks)`.
   - **Behavior when `conn` is supplied (`worker.py` Single-Transaction Finalization):** Validates `isinstance(conn, psycopg.Connection)` and `not conn.closed` (raising `StorageValidationError`/`StorageConnectionError` if invalid/closed), enforces identical in-memory pre-flight validation, executes `set_tenant_session_context(conn, org_id)` + scoped `DELETE` + batch `INSERT` directly on `conn` **without opening a nested pool checkout, committing, or closing `conn`**—allowing the caller's single outer `with conn.transaction():` block to atomically commit or roll back both `knowledge_base_articles` and `ingestion_jobs` together.
4. **Metadata Preservation Without Shared Schema Changes:** `DocumentChunk.heading_path` carries `[doc_title, section_heading, table_title]` in-memory; `content` preserves `Type: table`, `Table`, `TableID`, `Page`, `Section`, `Part`, and column headers inside `knowledge_base_articles.content` (and `KBArticleResult.content`). Any SQL-column extension (`content_type`, `table_title`, etc.) remains optional and gated on Tarun Saini's approval.

---

## 10. Security, Tenant Isolation & Error Handling (`SEC-01` – `SEC-08`)

| ID | Security Control |
|---|---|
| **SEC-01** | **Trusted Context Only & Tier Enforcement:** `org_id` and permissions originate solely from `X-Org-ID`, `X-Caller-Permissions`, and `X-Authorized-Tiers` verified behind service token auth (`hmac.compare_digest`). `POST` (`replace_existing`), `GET`, and `DELETE` all enforce tier/permission authorization; PDF metadata/text can never set or override `org_id` or `access_level`. |
| **SEC-02** | **Fail-Closed Auth Startup:** `ApiSettings` refuses startup if `RAG_API_ENV=production` and `RAG_API_AUTH_REQUIRED=false` or `RAG_API_SERVICE_TOKEN` is unset. |
| **SEC-03** | **Cross-Tenant Non-Disclosure:** `GET /v1/ingestion/jobs/{id}` and `GET /v1/ingestion/documents/{id}` scope by `org_id` + RLS and return `404 NOT_FOUND` for foreign-tenant IDs. |
| **SEC-04** | **Scoped Writes & Deletes:** `replace_document_chunks` and `delete_document` filter `WHERE org_id = $1 AND document_id = $2` with `app.current_org_id` set; `replace_existing=false` prevents accidental same-org overwrites (`409 CONFLICT`). |
| **SEC-05** | **Upload Hardening:** Enforce `.pdf` extension, `%PDF-` magic bytes, `20 MiB` streaming cap (`413`), `200` pages (`PAGE_LIMIT_EXCEEDED`), `2M` chars, and reject encrypted PDFs (`ENCRYPTED_PDF`). |
| **SEC-06** | **Path-Traversal & Filename Hardening:** Client filenames are sanitized (`basename`, control-char stripped, length-bounded `<= 255`) and never used in filesystem paths; staged files are written strictly to `{staging_dir}/{job_id}.pdf` (`0600`) and cleaned only on verified terminal job transitions. |
| **SEC-07** | **SQL & Prompt Hygiene:** Strip `\x00` before DB writes; treat extracted PDF prose and table text strictly as untrusted data; parameterized SQL everywhere. |
| **SEC-08** | **Secret & Log Hygiene:** `RAG_API_SERVICE_TOKEN` and DB DSNs/passwords use `repr=False` and never appear in logs or Contract §3 error envelopes. |

### Exception Hierarchy (`src/rag/ingestion/exceptions.py`)
`IngestionError` → `IngestionConfigError`, `IngestionValidationError`, `StagingStorageError`, `JobConflictError`, `JobNotFoundError`, `PdfExtractionError` (`CorruptPdfError`, `EncryptedPdfError`, `EmptyPdfError`, `ScannedPdfError`, `PdfLimitError`).

---

## 11. Stage-Wise Implementation Tasks & Verification Gates

| Stage | Scope & Files | Dependencies | Required Tests (Unit / Integration / Security) | Acceptance Criteria |
|---|---|---|---|---|
| **Stage 1** | `src/rag/ingestion/{__init__,exceptions,models}.py` (`load_ingestion_storage_config`, `ExtractedProseBlock`, `ExtractedTable`, `NormalizedTable`, etc.), `docker/docker-compose.ingestion-db.yml`, `docker/init-ingestion-db.sql`, `.env.example`, `tests/test_m9_ingestion.py` | None (stdlib + existing `psycopg`) | Config/bool/UUID validation; `load_ingestion_storage_config()` defaults (`5435`/`rag_ingestion_db`); `docker compose config -q`; live port-`5435` schema, `ingestion_jobs` before `app_user` grants, & UUID v4 test org seeding; verify port-`5434` untouched | Stage 1 offline + port-`5435` DB tests pass; `314` M1–M8 tests pass |
| **Stage 2** | `src/rag/ingestion/{file_storage,pdf_extractor,table_normalizer}.py`, `requirements.txt` (`+pypdf`, `+pdfplumber`), `tests/test_m9_ingestion.py` | `pypdf>=5.0.0,<6.0.0`, `pdfplumber>=0.11.0,<0.12.0` (synthetic PDF fixtures built with pure `pypdf.PdfWriter` + PDF content streams — zero extra writer deps) | Synthetic valid/bordered/borderless/2-column-prose rejection/3-page-table-with-footers/unrelated-subsequent-table/merged (`None` vs `""`)/multi-level/currency PDFs; empty/corrupt/`PDFSyntaxError`/encrypted/scanned/limit/NUL-byte tests; orphan `.pdf` active-job protection, path-traversal & `413` stream abort | `100%` PDF & table extraction tests pass offline; zero leftover staging files |
| **Stage 3** | `table_normalizer.py` (`chunk_normalized_table`), `src/rag/ingestion/pipeline.py`, `src/rag/storage/store.py` (additive `conn: Optional[psycopg.Connection] = None` on `replace_document_chunks`), `tests/test_m9_ingestion.py` | Existing M3/M5/M6 | Offline mock WordPiece guard (`<=256`) covering dense prose, `Part p/K` stabilization, active-column wide rows, **oversized single table cells**, **space-free unbroken tokens**, **same-page prose-table-prose reading order**, **PDF text containing raw `#`/`####`/`|...|`/```` ``` ```` triggers**, and `len(final_chunks) >= 1` empty-wipe guard; live port-`5435` + real `all-MiniLM-L6-v2` with `0` truncation warnings + **all 7 retrieval-oriented table tests** (§12); **M6 `conn=None` backward compatibility + caller-supplied `conn` transaction rollback test** + M6/M7/M8 regression check; fake-frontmatter/org-spoof security test | Prose + table PDFs store & retrieve accurately in exact reading order on port `5435` with zero silent truncation; existing `test_m6_storage.py` unchanged & passing |
| **Stage 4** | `src/rag/ingestion/{jobs,worker}.py`, `tests/test_m9_ingestion.py` | Existing `psycopg`, `psycopg-pool` | Retryable vs terminal transitions; backoff & `max_attempts=3`; DB-outage during `fail_or_retry_job` preserves staged PDF; **single-transaction atomic commit test** (`replace_document_chunks(..., conn=conn)` + `status='completed'` commit together with zero locks held during extraction/embedding); **failure rollback test** (failure updating `ingestion_jobs` after chunk write rolls back `knowledge_base_articles` completely); **crash-during-replacement & final-attempt (`3/3`) recovery tests** (verifying `failed` final job never leaves committed new chunks); **lease-loss/split-brain worker test** (`FOR UPDATE` fencing blocks stale write & staged deletion); **heartbeat-thread pool isolation** & **`SIGTERM` graceful shutdown + `unload_model()`**; live `SKIP LOCKED` concurrency, stale lease recovery, **concurrent `Idempotency-Key` race & payload mismatch**, unknown `org_id` FK handling; `app_user` RLS & cross-tenant `get_job` `None` | Worker claims/processes/recovers jobs with strict ACID commit/rollback consistency, zero split-brain overwrites, and zero orphan files |
| **Stage 5** | `src/rag/api/{__init__,config,auth,errors,schemas,routes_ingestion,app}.py`, `requirements.txt` (`+fastapi`, `+uvicorn`, `+pydantic`, `+python-multipart`), `docs/design/09-document-ingestion.md`, `docs/{README,ARCHITECTURE,STATUS,CHANGELOG}.md`, `tests/test_m9_ingestion.py` | `fastapi>=0.115.0,<0.116.0`, `uvicorn[standard]>=0.32.0,<0.35.0`, `pydantic>=2.9.0,<3.0.0`, `python-multipart>=0.0.18,<0.1.0` | `TestClient` (`202`, `200`, `409` conflict/idempotency-mismatch, `413`, `422` incl. MIME params, `>255` filename sanitization, unknown `org_id` `404`); **`GET /health/ready` `503` DB/staging failure** & non-blocking `/health/live`; live E2E API → worker → port `5435` → `PgVectorStore.query_similar` → `DELETE`; **`401`/`403`/`404` matrix including intra-tenant tier checks on `GET`, `POST replace_existing` downgrade block, and `DELETE`**; M7 `--validate-only` + M1–M8 regression | All M9 Tier 1 + Tier 2 + security tests and all M1–M8 tests pass |

---

## 12. Acceptance Criteria Checklist

- [x] **All 16 Functional & 8 Non-Functional Requirements (`FR-01`–`FR-16`, `NFR-01`–`NFR-08`)** implemented and verified.
- [x] **All 8 Security Invariants (`SEC-01`–`SEC-08`)** verified via automated negative/RLS tests.
- [x] **All 7 Retrieval-Oriented Table Test Cases** pass live against `localhost:5435/rag_ingestion_db` with real `all-MiniLM-L6-v2`:
  1. Specific table cell lookup.
  2. Single row lookup.
  3. Multi-row lookup.
  4. Cross-row value comparison.
  5. Units and currency preservation (`$`, `€`, `%`, `hours`, `MiB`).
  6. Multi-chunk split table retrieval (both early and late continuation chunks).
  7. Column header, `table_title`, `section_heading`, and `page_number` retention in `KBArticleResult.content`.
- [x] **Zero silent WordPiece truncation:** `token_truncation_warning` count = `0` across all PDF prose and table chunks (`count_tokens(c.content) <= 256`).
- [x] **M7 & M8 Untouched / M6 Backward Compatible:** `localhost:5434/rag_storage_db`, `eval/datasets/kb_eval_v1.json`, `eval/reports/m7_baseline/*`, `services/reranking-service/`, M3/M5, and M6 `conn=None` caller behavior remain unmodified, and all M1–M9 tests pass.
