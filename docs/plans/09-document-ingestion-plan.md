# Milestone M9: Independent Document Ingestion Pipeline — Revised Architecture & Implementation Plan

- **Milestone:** M9 — Independent Document Ingestion Pipeline (PDF Initial Format)
- **Author:** Akshit Chandel (RAG & Knowledge Base Track)
- **Status:** Final Audited Plan (Revision 4 — All 15 Confirmed Architectural Decisions & Audit Checks Verified; PLAN ONLY, awaiting approval)
- **Verified Git Branch & Working Tree:** `feature/m9-document-ingestion` (clean working tree at `fea51db`, branched from `main` after M8 PR #6, except for this plan document)
- **Governing Team Contract:** Shared Team Contract v3.0 Locked ([CONTRACTS.md](../CONTRACTS.md) §1, §3, §5)
- **Governing Architectural Decisions:** `D-001` (CLI-First), `D-002` (Dataset-Driven), `D-003` (Pre-Retrieval SQL Filtering), `D-004` (UUID v4 Standardization & Transactional Document Replacement)
- **Target Application Modules (Proposed):**
  - Core ingestion, PDF extraction, job repository & worker: `src/rag/ingestion/`
  - Thin HTTP API router/app inside existing RAG application: `src/rag/api/`
  - Isolated local ingestion DB compose/DDL: `docker/docker-compose.ingestion-db.yml`, `docker/init-ingestion-db.sql`
  - Automated tests: `tests/test_m9_ingestion.py`

---

## 1. Confirmed Decisions vs. Recommendations

### 1.1 Confirmed Decisions (Locked Constraints)
1. **Exclusive M9 Scope:** M9 focuses exclusively on **document ingestion** (initial format: PDF). Retrieval-quality improvements, reranking work, and orchestrator integration are outside M9.
2. **Single RAG Application API:** The existing RAG application (`src/rag/api/`) will host the PDF upload, job status, document status, and document deletion APIs (no redundant separate ingestion microservice).
3. **Separate Background Worker:** A separate background worker process (`python -m src.rag.ingestion.worker`) will handle long-running PDF extraction, chunking, embedding, and DB writes.
4. **PostgreSQL as Initial Durable Job Queue:** PostgreSQL (`ingestion_jobs`) will act as the durable ingestion job queue without introducing Redis or Celery.
5. **Local Database Isolation:** M9 development and testing use a **separate local ingestion database** (`127.0.0.1:5435`, `rag_ingestion_db`), **not** the M7 evaluation database (`localhost:5434/rag_storage_db`).
6. **Shared Database Coordination:** Production/integrated deployment targets the shared PostgreSQL + `pgvector` database directly, and any shared-schema additions (such as `ingestion_jobs`) require Backend (Tarun Saini) coordination and approval.
7. **Reuse of Existing M3, M5, and M6 Modules:** Existing M3 chunking, M5 embeddings, and M6 `PgVectorStore` storage are reused without rewriting or breaking M1–M8 behavior.
8. **Deterministic, Non-LLM Chunking:** No separate AI/LLM model will be used for chunking; chunking is strictly deterministic, structure-aware, and table-aware.
9. **Table Preservation:** PDF tables must preserve headers (including multi-level headers), rows, values, currency, units, and header-to-row relationships.
10. **Strict WordPiece Budget & Zero Silent Truncation:** Every embedding input must respect the actual M5 `all-MiniLM-L6-v2` WordPiece token limit (`<= 256` tokens) with zero silent content truncation.
11. **OCR Outside M9 Scope:** OCR for scanned/image-only PDFs (and scanned tables) is outside initial M9 scope; scanned PDFs are rejected cleanly behind an extensible `BasePdfExtractor` interface.
12. **Trusted Caller Context:** The orchestrator/caller provides already-validated `org_id` and permissions/tiers; RAG never trusts `org_id` from PDF contents/metadata or untrusted upload parameters.
13. **Undecided Orchestrator Protocol:** Because the orchestrator integration protocol is undecided, core ingestion logic lives in protocol-agnostic `src/rag/ingestion/` behind a thin adapter boundary in `src/rag/api/`.
14. **M7 & M8 Untouched:** M7 evaluation (`src/rag/evaluation/`, `eval/datasets/kb_eval_v1.json`, `eval/reports/m7_baseline/`, port `5434`) and M8 reranking (`src/rag/reranking/`, `services/reranking-service/`) remain completely untouched.

### 1.2 Architectural Recommendations (Revised for Review)
1. **Host the Upload/Status API Inside the RAG Application (`src/rag/api/`), NOT as a Separate Microservice (`services/ingestion-service/`):** After reviewing the repository, `src/rag/` currently has no HTTP server (`services/reranking-service/` is an isolated ML microservice for cross-encoder inference). Adding another standalone FastAPI microservice on port `8002` creates unnecessary duplication because the upload/job API runs **no ML inference** and shares `StorageConfig`, validation, and database tables directly with `src/rag/`. Instead, expose the API from `src/rag/api/` and isolate long-running CPU/PyTorch work in a **separate background worker process** (`python -m src.rag.ingestion.worker`).
2. **PostgreSQL `ingestion_jobs` Table as Initial Job Queue (No Redis/Celery):** Use `SELECT ... FOR UPDATE SKIP LOCKED` on a RAG-owned `ingestion_jobs` table in PostgreSQL for durable, atomic job claiming, retries, and crash recovery without introducing Redis or Celery.
3. **PDF-Tuned Chunking Budget + WordPiece Guard:** Pass a PDF-safe `ceiling_tokens=180, zone2_threshold=220` to M3 `ChunkingEngine` plus a WordPiece token-budget guard (`<= 256` tokens using M5 `count_tokens()` / M3 sentence splitting) inside `src/rag/ingestion/` so M5 `all-MiniLM-L6-v2` never silently truncates PDF text.
4. **`pypdf` (BSD-3-Clause) + `pdfplumber` (MIT) Extraction Without OCR in M9:** Use `pypdf` for fast PDF validation/encryption/metadata inspection paired with `pdfplumber` (`pdfminer.six`, MIT) for layout-aware prose and bordered/borderless table extraction behind a `BasePdfExtractor` interface, failing cleanly on corrupt, encrypted, empty, and scanned PDFs while keeping an OCR hook for M10+.
5. **Structured Table Normalization & Header-Paired Chunking:** Extract tables into normalized `ExtractedTable` models (preserving titles, multi-level headers, rows, units/currency, page numbers, and section context), stitch multi-page tables before chunking, and emit `<= 256` WordPiece-token header-paired row chunks stored via existing M6 `PgVectorStore` without modifying M3, M5, or the shared DB schema.
6. **Shared Staging File Store (`{staging_dir}/{job_id}.pdf`):** Store validated PDFs in a shared local directory/volume accessible to both the RAG API and the separate worker process (behind a `FileStorage` abstraction allowing S3/MinIO later), with deterministic `finally` cleanup.

---

## 2. Service Architecture Evaluation & Final Recommended Architecture

### 2.1 Challenging the Initial `services/ingestion-service/` Proposal

Reconnaissance confirms that `src/rag/` currently contains five Python packages (`chunking/`, `embeddings/`, `storage/`, `evaluation/`, `reranking/`) and no HTTP server; only M8's `services/reranking-service/` runs FastAPI (justified because M8 isolates `cross-encoder/ms-marco-MiniLM-L-6-v2` weights and dependencies from `src/rag/`).

For M9 ingestion, creating a **separate `services/ingestion-service/` microservice** is **not justified**:

| Option | Benefits | Disadvantages | Deployment Implications |
|---|---|---|---|
| **Option A (Initial Proposal): Separate `services/ingestion-service/` on port 8002** | Isolated `requirements.txt` / virtualenv (`fastapi`, `python-multipart`, `pypdf`). | Duplicates `StorageConfig`, UUID/tier validators, and DB pool config; cannot easily unify with future `/v1/retrieve` RAG endpoints; forces two separate RAG-owned HTTP services (`ingestion` + future `retrieval`) in addition to the reranker. | Requires maintaining another `Dockerfile`, Compose service, internal service port (`8002`), and separate deployment unit just for thin CRUD + upload handlers. |
| **Option B (Recommended): Upload API inside RAG Application (`src/rag/api/`) + Separate Worker (`src/rag/ingestion/worker.py`)** | Single cohesive RAG application owning upload, job management, document status/deletion, and existing `chunking`/`embeddings`/`storage`/`reranking` modules; zero code duplication; easy future addition of `/v1/retrieve` if orchestrator chooses HTTP; worker still isolates heavy CPU/PyTorch memory (~741 MB RSS). | Adds `fastapi`, `uvicorn[standard]`, `python-multipart`, and `pypdf` to RAG application dependencies (`requirements.txt`). | Deploys cleanly as **one container image** (or one Python environment) launched with two process commands: (1) API server (`uvicorn src.rag.api.app:create_app --factory --port 8002` or configured RAG port) and (2) Worker process (`python -m src.rag.ingestion.worker`), sharing a mounted staging volume and PostgreSQL DSN. |

**Recommendation:** Adopt **Option B**. Avoid creating `services/ingestion-service/`. Keep HTTP routing thin inside `src/rag/api/` and all reusable ingestion logic inside `src/rag/ingestion/` so that even if the orchestrator later integrates via direct Python calls or MCP instead of HTTP, `src/rag/ingestion/` works identically.

### 2.2 Architecture Diagram

```mermaid
flowchart TB
    Caller["Trusted Caller / Orchestrator<br/>(verified org_id, permissions, PDF upload)"]

    subgraph RAGApp["RAG Application Process (src/rag/api/ + src/rag/ingestion/)"]
        UploadAPI["PDF Upload & Document API<br/>POST /v1/ingestion/documents<br/>GET /v1/ingestion/jobs/{job_id}<br/>GET /v1/ingestion/documents/{document_id}<br/>DELETE /v1/ingestion/documents/{document_id}"]
        UploadVal["Upload Validator<br/>(auth ctx, %PDF- magic, <=20 MiB, UUID v4, SHA-256)"]
        JobMgr["IngestionJobRepository<br/>(create/query jobs, idempotency, conflict guard)"]
    end

    Staging[("Shared Local Staging Store<br/>{INGESTION_STAGING_DIR}/{job_id}.pdf (0600)")]

    subgraph WorkerProc["Separate Background Worker Process (python -m src.rag.ingestion.worker)"]
        ClaimLoop["Job Claim & Heartbeat Loop<br/>(FOR UPDATE SKIP LOCKED, lease recovery)"]
        PdfExt["PdfExtractor (pypdf + pdfplumber)<br/>(prose bboxes, bordered/borderless tables, \x00 clean, safety checks)"]
        TblNorm["Table Normalizer & Chunker<br/>(multi-page stitch, multi-level headers, <=256 WordPiece row chunks)"]
        BudgetGuard["Prose WordPiece Budget Guard<br/>(<=256 tokens using M5 count_tokens + M3 split)"]
        M3["Existing M3 Chunking (Prose)<br/>(FrontmatterMetadata + parse_sections + ChunkingEngine)"]
        M5["Existing M5 Embedding<br/>(SentenceTransformerEmbeddingClient + EmbeddingPipeline)"]
        M6["Existing M6 Storage<br/>(PgVectorStore.replace_document_chunks)"]
    end

    subgraph PG["PostgreSQL 16 + pgvector (Local M9 DB: 127.0.0.1:5435 / rag_ingestion_db)"]
        JobsTbl[("ingestion_jobs<br/>(RAG-owned job queue & status)")]
        KBTbl[("organizations & knowledge_base_articles<br/>(M6 / Contract §5 parity + RLS)")]
    end

    Caller -->|"HTTP multipart / JSON + X-Org-ID + Permissions"| UploadAPI
    UploadAPI --> UploadVal
    UploadVal -->|"Write validated bytes"| Staging
    UploadVal --> JobMgr
    JobMgr -->|"INSERT status='queued'"| JobsTbl
    UploadAPI -->|"202 Accepted {job_id, document_id, status}"| Caller

    ClaimLoop -->|"Atomic claim + heartbeat"| JobsTbl
    ClaimLoop -->|"Read staged PDF"| Staging
    ClaimLoop --> PdfExt
    PdfExt -->|"Non-table prose sections"| M3
    PdfExt -->|"Structured tables"| TblNorm
    M3 -->|"Prose DocumentChunk[]"| BudgetGuard
    BudgetGuard -->|"<=256-token prose chunks"| M5
    TblNorm -->|"<=256-token table chunks"| M5
    M5 -->|"EmbeddedChunk[] (384-d)"| M6
    M6 -->|"Atomic DELETE+INSERT + RLS ctx"| KBTbl
    ClaimLoop -->|"Update completed/failed + stats"| JobsTbl
    ClaimLoop -->|"finally: unlink staged PDF"| Staging

    Caller -->|"GET job / document status / DELETE"| UploadAPI
    UploadAPI -->|"Scoped by org_id"| JobsTbl
    UploadAPI -->|"Read count / delete_document"| KBTbl
```

---

## 3. File and Module Responsibilities

### 3.1 Existing Modules Reused (Unmodified)

| Module | Symbols Reused | Role in M9 |
|---|---|---|
| `src/rag/chunking/models.py` | `FrontmatterMetadata`, `DocumentChunk`, `VALID_ACCESS_LEVELS`, `generate_chunk_id`, `estimate_tokens`, `compute_content_hash` | Metadata container, chunk dataclass, UUID v4 IDs (`D-004`), SHA-256 content hashes |
| `src/rag/chunking/parser.py` | `parse_sections(body_markdown, root_title, document_id)` | Parses normalized page-level Markdown into `ParsedSection` tree without requiring YAML frontmatter |
| `src/rag/chunking/engine.py` | `ChunkingEngine(metadata, ceiling_tokens=..., zone2_threshold=...)`, `format_breadcrumb`, `split_sentences_preserving_whitespace` | Produces section/page-aware chunks with `[Document: ...]` breadcrumbs and sentence-level fallback splitting |
| `src/rag/embeddings/client.py` | `BaseEmbeddingClient`, `SentenceTransformerEmbeddingClient`, `DeterministicMockEmbeddingClient` | `all-MiniLM-L6-v2` 384-d CPU embeddings + exact WordPiece `count_tokens()` (and mock client for Tier 1 tests) |
| `src/rag/embeddings/pipeline.py` | `EmbeddingPipeline.embed_chunks(chunks)` | Tenant-isolated batching (`batch_size=64`) and 1:1 validated `EmbeddedChunk` assembly |
| `src/rag/storage/models.py` | `StorageConfig`, `DEFAULT_POSTGRES_PORT` | DB connection configuration (overridden via env to port `5435` for M9 local dev) |
| `src/rag/storage/connection.py` | `create_connection_pool`, `validate_storage_uuid_v4`, `set_tenant_session_context`, `check_connection` | Pooled `pgvector` connections, strict RFC 4122 UUID v4 checks, and transaction-local RLS context |
| `src/rag/storage/store.py` | `PgVectorStore` (`replace_document_chunks`, `delete_document`, `get_chunk_count`, `seed_organizations`) | Atomic document-level chunk replacement/deletion scoped by `(org_id, document_id)` |

### 3.2 New Proposed Modules (`src/rag/ingestion/` and `src/rag/api/`)

| Path | Responsibility | Key Interfaces / Symbols |
|---|---|---|
| `src/rag/ingestion/exceptions.py` | M9 exception hierarchy distinguishing retryable infra faults from terminal document/validation errors | `IngestionError`, `IngestionConfigError`, `IngestionValidationError`, `PdfExtractionError` (`CorruptPdfError`, `EncryptedPdfError`, `EmptyPdfError`, `ScannedPdfError`, `PdfLimitError`), `StagingStorageError`, `JobConflictError`, `JobNotFoundError` |
| `src/rag/ingestion/models.py` | Immutable configs, upload/job/extraction/table dataclasses, and controlled status/error enums | `IngestionConfig`, `CallerContext`, `ExtractedPdfPage`, `ExtractedTable`, `NormalizedTable`, `ExtractedPdfDocument`, `IngestionJob`, `DocumentStatusSummary`, `VALID_JOB_STATUSES` |
| `src/rag/ingestion/file_storage.py` | Staging storage interface + local disk implementation; cleanly swappable for S3/MinIO later | `BaseStagingStore`, `LocalStagingStore` (`save_stream`, `open_path`, `delete`, `cleanup_orphans`) |
| `src/rag/ingestion/pdf_extractor.py` | PDF validation, bounding-box prose extraction, bordered/borderless table detection, text cleaning, and future OCR extension point | `BasePdfExtractor`, `PdfPlumberExtractor`, `validate_pdf_magic_bytes`, `clean_extracted_page_text` |
| `src/rag/ingestion/table_normalizer.py` | Multi-page table stitching, merged-cell propagation, multi-level header flattening, and embedding-friendly table-to-chunk rendering (`<=256` WordPiece tokens) | `stitch_multipage_tables`, `normalize_table`, `chunk_normalized_table` |
| `src/rag/ingestion/pipeline.py` | Orchestrates extraction → prose M3 chunking + WordPiece guard & table-aware chunking (ordered `0..M-1`) → M5 embedding → M6 `replace_document_chunks` | `DocumentIngestionPipeline`, `ensure_chunks_within_token_budget()` |
| `src/rag/ingestion/jobs.py` | PostgreSQL `ingestion_jobs` repository (SQL + RLS context + `SKIP LOCKED` claiming + lease recovery) | `IngestionJobRepository` (`create_job`, `claim_next_job`, `heartbeat_job`, `complete_job`, `fail_or_retry_job`, `recover_stale_jobs`, `get_job`, `get_document_status`, `mark_document_deleted`) |
| `src/rag/ingestion/worker.py` | Separate background worker process entrypoint with signal handling (`SIGINT`/`SIGTERM`), model preload, and `finally` cleanup | `IngestionWorker`, `run_worker()`, `main()` (`python -m src.rag.ingestion.worker`) |
| `src/rag/api/config.py` | HTTP API settings (bind host/port, auth token, env mode, upload size limits) | `ApiSettings` |
| `src/rag/api/auth.py` | Service-to-service auth (`hmac.compare_digest`) + trusted caller context adapter (`X-Org-ID`, permissions) | `verify_service_auth`, `resolve_caller_context` |
| `src/rag/api/errors.py` | Contract v3.0 §3 JSON error envelope (`{"error": {"code", "message", "details"}}`) handlers | `register_exception_handlers` |
| `src/rag/api/schemas.py` | Pydantic v2 response/request models | `UploadAcceptedResponse`, `JobStatusResponse`, `DocumentStatusResponse`, `DocumentDeleteResponse`, `HealthLiveResponse`, `HealthReadyResponse` |
| `src/rag/api/routes_ingestion.py` | Thin FastAPI `APIRouter` for upload, job status, document status, and document deletion | `router` (`/v1/ingestion/...`) |
| `src/rag/api/app.py` | FastAPI application factory (`create_app`) with `lifespan` pool/staging init and health probes | `create_app()` |

---

## 4. Background Processing Architecture (Detailed Specification)

### 4.1 Can PostgreSQL Act as the Initial Job Queue Without Redis/Celery?
**Yes — and it is the right choice for M9.**
- **Why it works cleanly here:** PostgreSQL 16 supports `SELECT ... FOR UPDATE SKIP LOCKED`, partial unique indexes (`WHERE status IN ('queued', 'processing')`), and ACID transactions. Document ingestion is moderate-throughput batch I/O (not 50,000 ephemeral sub-millisecond messages/sec), and every job already updates persistent status in PostgreSQL.
- **What we avoid:** Zero Redis/RabbitMQ containers, zero Celery serialization/broker drift, zero split-brain between a Redis queue and PostgreSQL job state.
- **Migration path:** If future throughput exceeds hundreds of concurrent workers, `IngestionJobRepository` can trigger or enqueue IDs to Redis/ARQ while keeping the same `ingestion_jobs` state table.

### 4.2 End-to-End Job Mechanics

1. **Job Creation (`create_job`):**
   - API validates upload (`%PDF-` magic bytes, `<= 20 MiB`, valid `access_level`, valid `document_id` if provided), computes `file_sha256`, saves `{staging_dir}/{job_id}.pdf` (`0600`), and opens a DB transaction (`set_tenant_session_context(conn, org_id)`).
   - **Idempotency Check:** If `Idempotency-Key` is supplied and `(org_id, idempotency_key)` exists in `ingestion_jobs`, delete the newly written duplicate temp file and return the existing job (`200`/`202`).
   - **Active-Document Conflict Guard:** Partial unique index `uq_ingestion_jobs_active_doc ON ingestion_jobs (org_id, document_id) WHERE status IN ('queued', 'processing')` enforces at the DB level that two uploads for the same `(org_id, document_id)` cannot run concurrently; `UniqueViolation` maps cleanly to `409 CONFLICT` (and staged file is unlinked).
   - Inserts row with `status='queued'`, `attempt_count=0`, `max_attempts=3`.

2. **Atomic Job Claiming & Double-Processing Prevention (`claim_next_job`):**
   - Worker runs inside a single short transaction:
     ```sql
     WITH next_job AS (
         SELECT id
         FROM ingestion_jobs
         WHERE status = 'queued'
           AND (next_retry_at IS NULL OR next_retry_at <= NOW())
         ORDER BY created_at ASC
         FOR UPDATE SKIP LOCKED
         LIMIT 1
     )
     UPDATE ingestion_jobs AS j
     SET status = 'processing',
         attempt_count = j.attempt_count + 1,
         locked_by = %(worker_id)s,
         started_at = COALESCE(j.started_at, NOW()),
         heartbeat_at = NOW()
     FROM next_job
     WHERE j.id = next_job.id
     RETURNING j.*;
     ```
   - `FOR UPDATE SKIP LOCKED` guarantees that even with multiple worker processes polling simultaneously, **at most one worker** can lock and claim a given `queued` row; the transaction commits immediately so the DB row lock is not held during PyTorch inference, while `status='processing'` + `locked_by` prevents re-claiming.

3. **Job Status Transitions:**
   ```text
   [Upload API] ──▶ queued
                      │ (worker claims; attempt_count += 1)
                      ▼
                  processing ──(success)──▶ completed (chunk_count, page_count, completed_at)
                      │
                      ├──(non-retryable error OR attempt_count >= max_attempts)──▶ failed (error_code, error_message, completed_at)
                      │
                      └──(retryable error OR stale lease & attempt_count < max_attempts)──▶ queued (next_retry_at = NOW() + backoff)
   ```

4. **Retry Handling & Maximum Retry Count:**
   - Default `max_attempts = 3` (1 initial attempt + up to 2 retries).
   - **Non-retryable (`failed` immediately):** `CORRUPT_PDF`, `EMPTY_PDF`, `ENCRYPTED_PDF`, `SCANNED_PDF_UNSUPPORTED`, `PAGE_LIMIT_EXCEEDED`, `EXTRACTED_TEXT_LIMIT_EXCEEDED`, `MISSING_STAGED_FILE`, `VALIDATION_ERROR`.
   - **Retryable (`queued` with exponential backoff `15s * 2^(attempt_count - 1)`):** transient `StorageConnectionError`, `StorageQueryError` (e.g., transient deadlock/serialization failure), or unexpected I/O error before DB commit.

5. **Worker Crash & Stuck Job Recovery:**
   - While processing a job, the worker updates `heartbeat_at = NOW()` between major stages (extraction, chunking, embedding, storage) and via a lightweight periodic heartbeat thread every `30s` (`INGESTION_HEARTBEAT_INTERVAL_SECONDS=30`).
   - Every `60s` (and on worker startup), `recover_stale_jobs(lease_timeout_seconds=300)` inspects `status = 'processing' AND heartbeat_at < NOW() - INTERVAL '300 seconds'`:
     - If `attempt_count < max_attempts` and staged file still exists: resets `status = 'queued'`, `locked_by = NULL`, `next_retry_at = NOW()`, `error_code = 'WORKER_LEASE_EXPIRED'`.
     - Otherwise: marks terminal `status = 'failed'`, `error_code = 'WORKER_CRASH_OR_TIMEOUT'`, `completed_at = NOW()`, and unlinks the staged file.

6. **Failure Information & Sanitization:**
   - Stores bounded `error_code` (`VARCHAR(64)`) and sanitized `error_message` (`TEXT`, max 500 chars)—explicitly stripped of DB DSNs, filesystem paths, and raw document content.

7. **Idempotency:**
   - **API layer:** `Idempotency-Key` header per `org_id` prevents duplicate job creation on client network retries.
   - **Storage layer:** `PgVectorStore.replace_document_chunks(document_id, org_id, chunks)` deletes any existing chunks for `(org_id, document_id)` and inserts the new batch inside a single PostgreSQL transaction. Even if a job retries after a crash prior to commit, zero duplicate or partial chunks can exist.

8. **Graceful Worker Shutdown:**
   - Worker registers `SIGTERM` / `SIGINT` handlers setting a `stop_requested` event.
   - Loop finishes the current in-flight job (up to a bounded drain window), avoids claiming new jobs, closes `PgVectorStore` connection pool, unloads `SentenceTransformerEmbeddingClient` (`unload_model()`), and exits `0`. If killed forcefully (`SIGKILL`), lease recovery handles the interrupted job safely.

---

## 5. Chunking and Embedding Compatibility (Investigation & Solution)

### 5.1 Investigation of Actual M3 & M5 Code
- **M3 Token Estimator (`src/rag/chunking/models.py`):** `estimate_tokens(text)` calculates `math.ceil(len(text.split()) * 1.33)`. `ChunkingEngine` defaults to `HEURISTIC_CEILING_TOKENS = 400` and `ZONE2_CRITICAL_TOKENS = 800`.
- **M5 Tokenizer & Truncation (`src/rag/embeddings/client.py`):** `SentenceTransformerEmbeddingClient` (`all-MiniLM-L6-v2`) uses `EmbeddingConfig.max_seq_length = 256` and runs the HuggingFace WordPiece tokenizer (`add_special_tokens=True`, accounting for `[CLS]` and `[SEP]`).
  - `embed_query()` / `embed_text()` **reject** queries `> 256` WordPiece tokens with `EmbeddingValidationError`.
  - `embed_texts()` (used by `EmbeddingPipeline.embed_chunks()` during ingestion) logs `token_truncation_warning` and calls `model.encode(...)` with `model.max_seq_length = 256` — **silently truncating every token after position 256**.
- **Risk of Silent Data Loss in PDFs:** In `data/raw/` Markdown docs, chunks were small (`38–169` estimated tokens), so `0` truncations occurred. However, PDF pages often contain dense multi-sentence paragraphs, tables, numeric codes, and hyphenated terms where:
  1. `400` whitespace-estimated tokens (`~300` words) routinely expand to **380–480 WordPiece tokens** (`> 256`).
  2. A single long PDF paragraph (`400–800` estimated tokens) triggers M3 **Zone 1**, which emits the block intact without splitting (`500–1,000+` WordPiece tokens).
  3. M5 would embed only the first 256 WordPiece tokens while storing the entire chunk in `knowledge_base_articles.content`, making the tail of the chunk unsearchable by semantic retrieval.

### 5.2 Recommended Solution (Preserves 100% Content Without Altering M3 or M5 Defaults)
Do **not** change M3's `HEURISTIC_CEILING_TOKENS=400` or M5's `max_seq_length=256`. Instead, configure and guard PDF ingestion inside `src/rag/ingestion/pipeline.py`:
1. **PDF-Appropriate Chunking Budget:** Instantiate M3's existing `ChunkingEngine` with configurable PDF bounds (`ceiling_tokens=180`, `zone2_threshold=220` via `IngestionConfig`). Because `ChunkingEngine.__init__` already accepts `ceiling_tokens` and `zone2_threshold`, zero changes to `src/rag/chunking/` are needed.
2. **WordPiece Budget Guard (`ensure_chunks_within_token_budget`):** After `ChunkingEngine.chunk_section_tree(tree)` returns `List[DocumentChunk]`, run a deterministic check using `embedding_client.count_tokens(chunk.content)`:
   - If `actual_tokens <= 256`: keep the chunk untouched.
   - If `actual_tokens > 256` (e.g., dense numbers/URLs/Zone 1 block): split the body (preserving the `[Document: ...]` breadcrumb line) along sentence boundaries using M3's `split_sentences_preserving_whitespace()` (and hard word-boundary fallback only if a single sentence itself exceeds 256 tokens), emit sub-chunks each guaranteed `<= 256` WordPiece tokens, and re-number `chunk_index` contiguously `0..M-1` with fresh `generate_chunk_id()` UUID v4s and `compute_content_hash()`.
3. **Result:** Zero silent truncation in M5 (`token_truncation_warning` count = 0 for PDFs), 100% content preserved in PostgreSQL, contiguous `0..M-1` indices required by `PgVectorStore.replace_document_chunks()`, and zero impact on M1–M8.

---

## 6. PDF Extraction Design

### 6.1 Library Selection (Prose + Structured Table Extraction)

| Library | License | Maintenance & Runtime | Bordered Tables | Borderless Tables | M9 Verdict |
|---|---|---|---|---|---|
| **`pypdf` (`>=5.0.0,<6.0.0`)** | **BSD-3-Clause** | Active; pure Python | Weak (no structured cell grid) | Weak | **Recommended for pre-flight validation, encryption check, page count** |
| **`pdfplumber` (`>=0.11.0,<0.12.0`) + `pdfminer.six`** | **MIT** | Active; pure Python (zero JVM/Ghostscript/OpenCV) | **Strong** (`lines` strategy + cell bboxes) | **Strong** (`text` alignment strategy + word bboxes) | **Recommended for structured table & layout-aware prose extraction** |
| `camelot-py` | MIT (deps: **Ghostscript AGPL-3.0** + OpenCV) | Moderate; heavy C/system binaries | Strong | Moderate | **Rejected** (AGPL Ghostscript + OpenCV container bloat) |
| `tabula-py` | MIT (requires **Java JVM**) | Active; JVM runtime required | Strong | Moderate | **Rejected** (JVM runtime overhead inside Python container) |
| `pymupdf` (`fitz`) | **AGPL-3.0** | Active; C/MuPDF bindings | Strong | Moderate | **Rejected** (AGPL-3.0 copyleft licensing conflict for B2B SaaS) |
| `docling` / `unstructured` | MIT / Apache-2.0 | Heavy ML model weights + native libs | Strong | Strong | **Rejected** (unnecessary multi-hundred-MB dependency bloat) |

- **Abstraction:** Extraction sits behind `BasePdfExtractor.extract(pdf_path_or_bytes) -> ExtractedPdfDocument` so future OCR (`OcrFallbackHook`) or alternative layout engines can be plugged in without changing downstream chunking, embedding, or storage.

### 6.2 Handling All PDF Cases & Edge Conditions

| Case | Detection & Handling | Result / Error Code |
|---|---|---|
| **Normal text PDF** | Validate `%PDF-` header; check encryption via `pypdf`; extract tables + non-table prose per page via `pdfplumber` (`1..N <= max_pages`); clean text; verify usable chars `>= min_text_chars` (`20`, counting prose + table cells). | Returns `ExtractedPdfDocument` with ordered prose blocks, structured tables, and per-page metadata. |
| **Empty PDF** | `0` bytes at upload OR `page_count == 0` OR all pages blank (`0` chars and no image objects). | Upload `422 VALIDATION_ERROR` (for 0 bytes) or worker terminal `failed` (`EMPTY_PDF`). |
| **Corrupted PDF** | Catch `PdfReadError`, `PdfStreamError`, `PDFSyntaxError`, `EOFError`, `ValueError`, `OSError`. | Terminal `failed` (`CORRUPT_PDF`) with sanitized message. |
| **Password-protected PDF** | Check `reader.is_encrypted` immediately via `pypdf`; never attempt password guessing or partial reads. | Terminal `failed` (`ENCRYPTED_PDF`, `"Password-protected PDFs are not supported."`). |
| **Scanned (image-only) PDF** | `page_count > 0` and extracted non-whitespace characters across prose and tables `< 20` (including scanned table images). | Terminal `failed` (`SCANNED_PDF_UNSUPPORTED`: `"Scanned or image-only PDFs require OCR, which is not enabled."`). OCR remains outside M9. |
| **Resource bomb / oversized PDF** | Upload enforces `<= 20 MiB`; extractor enforces `page_count <= 200`, `extracted_chars <= 2,000,000`, and `max_tables_per_doc <= 200`. | Upload `413 PAYLOAD_TOO_LARGE`; worker terminal `failed` (`PAGE_LIMIT_EXCEEDED` / `EXTRACTED_TEXT_LIMIT_EXCEEDED`). |

### 6.3 Page-Level Extraction, Metadata & Text Cleaning
1. **Bounding-Box Prose/Table Separation:** For each page, `pdfplumber` first locates table bounding boxes (`table.bbox`). Prose text is extracted from the page **filtered outside all detected table bounding boxes** (`page.filter(outside_table_bboxes)`), preventing tables from leaking as scrambled disconnected text alongside structured table chunks.
2. **Text Cleaning (`clean_extracted_page_text`):**
   - Strip NUL bytes (`\x00`), which PostgreSQL `TEXT` rejects.
   - Normalize line endings (`\r\n`, `\r` → `\n`), apply Unicode NFKC normalization (`ﬁ` → `fi`), and strip non-printable control characters (preserving `\n`, `\t`).
   - Collapse `>= 3` blank lines to `\n\n` while **explicitly preserving** numeric formatting, commas (`$1,250.00`), currency symbols (`$`, `€`, `£`, `¥`), `%`, and units (`ms`, `hours`, `MiB`, `GB`).
3. **Preserving Page Metadata for Prose Chunking:**
   - Never trust PDF `/Title` or `/Author` for `org_id` or authoritative `title` (authoritative metadata comes from the validated upload/job record).
   - Non-table prose on each page is formatted under `## Page {N}` (or nearest detected page heading) and passed to M3 `parse_sections()` + `ChunkingEngine(FrontmatterMetadata(...))`, emitting `[Document: {job.title} > Page {N}]` breadcrumbs.

---

## 6A. Complete PDF Table Handling Design

### 6A.1 Table Extraction Strategy (All Table Types)
1. **Bordered Tables (Ruled Grid):** Primary `pdfplumber` pass uses `vertical_strategy="lines"` and `horizontal_strategy="lines"` (with snapping tolerance `3–5 pt`) to extract exact ruled cell grids.
2. **Borderless Tables (Whitespace-Aligned):** Secondary pass on non-bordered page regions uses `vertical_strategy="text"` and `horizontal_strategy="text"`, guarded by **strict structural validation** (at least `2` columns, `>= 2` rows, consistent column alignment across rows, and non-prose line density) so normal multi-line paragraphs or bullet lists are **not** misclassified as tables.
3. **Merged Cells:**
   - `pdfplumber` emits `None` for spanned cells inside merged regions.
   - **Header merged cells (colspan/rowspan):** Propagate the non-empty parent header text horizontally across `None` cells in header rows (e.g., `"2025 Revenue"` spanning Q1 and Q2) before header flattening.
   - **Body merged cells:** Forward-fill vertical rowspan labels when a leading category/entity column is merged across grouped sub-rows (or preserve explicit empty cell `""` for trailing optional metric cells—configurable heuristic based on column position and cell geometry).
4. **Multi-Level Headers:**
   - Detect stacked header rows (rows above the first numeric/body-pattern row or separated by horizontal rule/font-boldness metadata from `pdfplumber.chars`).
   - Flatten multi-level headers into compound column names joined by `" > "` (e.g., `["Pricing > Monthly", "Pricing > Annual", "SLA > Response Time"]`), ensuring leaf columns never lose parent group meaning.
5. **Multi-Page Tables (Cross-Page Stitching):**
   - Before chunking, `stitch_multipage_tables()` inspects consecutive pages `N` and `N+1`:
   - If Table `A` ends near the bottom of Page `N` and Table `B` starts near the top of Page `N+1` with **zero intervening prose**, **identical column count**, and either (a) Table `B`'s first row(s) match Table `A`'s headers (repeated header on new page → deduplicate repeated header) or (b) Table `B` has no distinct header and matching column types: merge `B`'s body rows into `A`, recording `page_start=N, page_end=N+1`.
6. **Numeric Values, Currency & Units:** Cleaning trims surrounding whitespace and internal soft-wraps inside a cell without altering decimals, thousand separators, negative signs, currency symbols, percentages, or measurement units.
7. **Scanned Tables:** Image-only tables inside digital or scanned PDFs yield zero selectable text in `pdfplumber`; if a PDF has images and `< 20` extracted characters overall, fail cleanly with `SCANNED_PDF_UNSUPPORTED` (OCR remains outside M9 behind `BasePdfExtractor`).

### 6A.2 Structured Table Normalization (`ExtractedTable` / `NormalizedTable`)
Tables are **never** flattened into unindexed plain text. `src/rag/ingestion/table_normalizer.py` produces an immutable `NormalizedTable` preserving:
- `table_id`: deterministic per-document identifier (`tbl-{doc_order:03d}`, e.g., `tbl-001`)
- `table_index`: `0`-based table order within document
- `table_title`: extracted from caption/heading line immediately above the table bounding box (e.g., `"Table 1: Support SLA Tiers"`), or fallback `"Table {table_index + 1} (Page {page_start})"`
- `section_heading`: nearest preceding heading text on the page (or `f"Page {page_start}"`)
- `page_start`, `page_end`: 1-based page numbers
- `headers`: `Tuple[str, ...]` of normalized, non-empty, unique column names (compound names for multi-level headers; fallback `"Column {i+1}"` if unnamed)
- `rows`: `Tuple[Tuple[Tuple[str, str], ...], ...]` (ordered `(header_name, cell_value)` pairs preserving exact header-to-value relationships)
- Inherited document metadata: `document_id`, `org_id`, `access_level`, `title` (from validated upload/job context)

### 6A.3 Table-Aware Chunking & M3 Compatibility Analysis
- **Compatibility with Existing M3 (`ChunkingEngine._process_table_block` in `src/rag/chunking/engine.py`):**
  - M3 already recognizes Markdown pipe tables, keeps small tables intact, splits large tables on row boundaries, and appends `(Table Part M)` to the breadcrumb without mutating `heading_path`.
  - **Why M3 `_process_table_block` alone cannot be used unmodified for PDF tables:**
    1. M3 assumes **1 header row + 1 `|---|` divider row**; it cannot flatten multi-level headers or handle unescaped `|` characters inside PDF cell text.
    2. M3 budgets size using `estimate_tokens()` (`ceil(words * 1.33)`), NOT actual WordPiece tokens; wide/numeric PDF tables (`$1,250.00`, `99.95%`, `| | |`) easily exceed `256` WordPiece tokens and get **silently truncated by M5** even when under M3's 400-token heuristic.
    3. M3's single-oversized-row fallback invokes `split_sentences_preserving_whitespace()`, which splits on `.` and breaks numeric/row context.
    4. M3 processes one Markdown stream at a time and cannot stitch tables split across `## Page N` and `## Page N+1`.
- **M9 Solution (Zero Changes to M3):**
  - Keep `src/rag/chunking/` **100% untouched**.
  - Implement `chunk_normalized_table()` in `src/rag/ingestion/table_normalizer.py`, called by `DocumentIngestionPipeline` alongside M3 `ChunkingEngine` (interleaved in natural document reading order and assigned contiguous `chunk_index = 0..M-1` across the entire document):
  - **Chunking Rules:**
    1. **Small tables:** If the full rendered table fits within `<= 256` WordPiece tokens (verified via `embedding_client.count_tokens()`), emit it as **1 atomic `DocumentChunk`**.
    2. **Large tables:** Split strictly along **row boundaries** (never mid-row) so every chunk stays `<= 256` WordPiece tokens.
    3. **Header & title repetition:** Every continuation chunk repeats the breadcrumb, `table_title`, `section_heading`, `page_range`, `Part {p}/{K}`, and **column headers**.
    4. **Extra-wide single row (`1` row + header `> 256` WordPiece tokens):** Partition columns into column-groups while repeating the row's identifier column (column `0`) and `table_title` in each sub-chunk so **zero table content is silently discarded**.

### 6A.4 Table Embedding Representation
Raw Markdown pipe grids (`| A | B |`) waste WordPiece tokens on pipe/dash syntax and weaken bi-encoder similarity (`all-MiniLM-L6-v2`). Each table chunk is rendered in an **embedding-friendly header-paired structured representation** that preserves column names, values, units, currency, and row bindings:

```text
[Document: Enterprise SLA > Pricing & Limits > Page 3 | Type: table | Table: Support Tier Limits (Part 1/2)]
Columns: Tier | Monthly Price | Max Open Tickets | First Response SLA
Row 1: Tier = Starter | Monthly Price = $49/month | Max Open Tickets = 500 tickets | First Response SLA = 24 hours
Row 2: Tier = Pro | Monthly Price = $199/month | Max Open Tickets = 2,500 tickets | First Response SLA = 4 hours
```

- Every row explicitly binds each **column header** (including flattened multi-level headers like `Pricing > Monthly Price`) to its **cell value, currency, and unit**.
- Every chunk is validated with `embedding_client.count_tokens(chunk.content) <= 256` **before** calling `EmbeddingPipeline.embed_chunks()`, guaranteeing zero silent truncation in M5.

### 6A.5 Database Storage (Reusing M6 Without Unapproved Schema Changes)
- **Existing M6 Storage Reuse:** Table chunks are emitted as standard immutable `DocumentChunk` objects (`src/rag/chunking/models.py`), embedded via `EmbeddingPipeline.embed_chunks()`, and stored atomically via `PgVectorStore.replace_document_chunks(document_id, org_id, embedded_chunks)` in `knowledge_base_articles`.
- **Metadata Strategy Under Locked Contract v3.0 §5:**
  - `knowledge_base_articles` currently persists: `id`, `org_id`, `document_id`, `chunk_index`, `title`, `content`, `access_level`, `embedding`, `created_at` (no `metadata JSONB` or `content_type` column).
  - **In M9 (Zero Shared Schema Changes):**
    - `DocumentChunk.heading_path` holds `[document_title, section_heading, table_title]` in-memory during pipeline execution.
    - Structured provenance (`Type: table`, `Table: <table_title>`, `TableID: <table_id>`, `Page: <page_start>-<page_end>`, `Section: <section_heading>`, `Part: p/K`) is encoded deterministically in `DocumentChunk.content` so both vector embeddings and retrieved LLM context retain full table metadata without altering `knowledge_base_articles` or `KBArticleResult`.
    - `chunk_index` preserves strict `0..M-1` document-wide ordering across interleaved prose and table chunks.
  - **Future Optional Schema Extension (Requires Tarun Saini's Approval):** If backend/MCP later wants SQL-level filtering by `content_type = 'table'` or `page_number`, propose adding `content_type VARCHAR(16)`, `table_title VARCHAR(255)`, `table_id VARCHAR(64)`, `page_number INTEGER`, and `heading_path TEXT[]` (or `metadata JSONB`) to `knowledge_base_articles` in a separate Backend-approved Alembic migration. **Do not add these columns during M9 without Tarun's sign-off.**

### 6A.6 Retrieval-Oriented Acceptance Criteria (Table Test Matrix)
M9 live integration tests (against isolated `localhost:5435/rag_ingestion_db` with real `all-MiniLM-L6-v2` embeddings and `PgVectorStore.query_similar`) must verify retrieval on multi-page/multi-table synthetic PDFs across all 7 scenarios:
1. **Specific Table Cell Query:** Query targeting one cell (e.g., *"What is the Pro tier monthly price?"*) retrieves the chunk containing `Tier = Pro | Monthly Price = $199/month`.
2. **Single Row Query:** Query asking for all attributes of one row (e.g., *"What are the limits and SLA for Starter?"*) retrieves the chunk binding all columns for that row.
3. **Multi-Row Query:** Query spanning multiple rows (e.g., *"Compare Starter and Pro ticket limits"*) retrieves chunks containing both rows with intact column headers.
4. **Cross-Row Value Comparison:** Query comparing numeric values across rows (e.g., *"Which tier offers a 4 hour first response SLA?"*) retrieves the matching row chunk at top rank.
5. **Units & Currency Preservation:** Query specifying currency/units (e.g., *"$199/month"*, *"99.95%"*, *"24 hours"*, *"20 MiB"*) retrieves exact uncorrupted units and currency symbols.
6. **Multi-Chunk Split Table Retrieval:** Large PDF table (> 256 WordPiece tokens, split across `Part 1/K .. Part K/K` or across pages) returns relevant rows from both early and late continuation chunks with zero truncated/lost tail rows.
7. **Column Header Retention on Retrieved Chunks:** Every retrieved table chunk (including `Part 2+` and multi-level header tables) retains its `table_title`, `section_heading`, `page_number`, and full flattened column headers inside `KBArticleResult.content`.

---

## 7. Database Architecture & Shared Schema Governance

### 7.1 Local Isolation vs. Shared Team Database
- **M9 Local Development & Test Database:** Dedicated Docker container `rag_ingestion_pgvector_db` via `docker/docker-compose.ingestion-db.yml` bound strictly to `127.0.0.1:5435:5432`, database `rag_ingestion_db`, isolated volume `rag_ingestion_pgvector_data`.
- **M7 Evaluation DB Untouched:** `localhost:5434/rag_storage_db` and `eval/reports/m7_baseline/` are never read, written, or reconfigured by M9.
- **Shared Team DB Untouched During Development:** M9 never connects to the shared team PostgreSQL during local development/testing.

### 7.2 `ingestion_jobs` Table Placement & Approval Boundaries
- **Should `ingestion_jobs` be a separate RAG-owned table or an extension of an existing shared table?**
  - **Recommendation: A separate RAG-owned table (`ingestion_jobs`)**, NOT columns added to `knowledge_base_articles` or backend-owned tables (`users`, `tickets`, `customers`, `invoices`, `roles`).
  - **Why:** `knowledge_base_articles` stores active searchable vector chunks (one row per chunk, `0..M-1`), whereas ingestion jobs track asynchronous upload lifecycles (one row per upload/job, including failed/queued uploads that have zero chunks yet). Keeping `knowledge_base_articles` 100% identical to backend migration `a60f22bfa6a3` guarantees zero breaking changes to M6/M7/M8 retrieval queries or backend schema parity.
- **Changes Requiring Tarun Saini's (Backend) Approval Before Shared-DB Deployment:**
  1. Adding the `ingestion_jobs` table, indexes, and RLS policy (`tenant_isolation_policy` on `app.current_org_id`) via a Backend Alembic migration.
  2. Confirming `organizations` FK (`REFERENCES organizations(id)`) and `app_user` / backend role `GRANT` permissions on `ingestion_jobs`.
  3. **No changes** are proposed to `knowledge_base_articles`, `organizations`, or any backend-owned tables (`users`, `tickets`, `customers`, `invoices`, `roles`, `alembic_version`).

### 7.3 `ingestion_jobs` DDL (Local M9 Init & Shared-DB Migration Proposal)

```sql
CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id UUID PRIMARY KEY,
    org_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    document_id UUID NOT NULL,
    title VARCHAR(255) NOT NULL,
    access_level VARCHAR(32) NOT NULL CHECK (access_level IN ('public', 'internal_staff', 'admin_only')),
    category VARCHAR(128) NULL,
    source VARCHAR(255) NULL,
    original_filename VARCHAR(255) NOT NULL,
    file_sha256 CHAR(64) NOT NULL,
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes > 0),
    staging_path TEXT NULL,
    idempotency_key VARCHAR(128) NULL,
    replace_existing BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(32) NOT NULL CHECK (status IN ('queued', 'processing', 'completed', 'failed')),
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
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
-- Local M9 init-ingestion-db.sql also seeds Contract §1 test orgs, creates M6 parity tables,
-- and grants table privileges to the non-superuser `app_user` role for RLS verification.
```

---

## 8. API Design & Contracts

All endpoints use Shared Team Contract v3.0 §3 error envelopes (`{"error": {"code", "message", "details"}}`) and require trusted caller context (`Authorization: Bearer <service_token>` or `X-Internal-Service-Token`, `X-Org-ID`, and `X-Caller-Permissions` / `X-Authorized-Tiers` from the verified orchestrator/backend). Never accept `org_id` from PDF metadata or unverified form fields.

### 8.1 `POST /v1/ingestion/documents` — Upload PDF & Enqueue Job
- **Content-Type:** `multipart/form-data`
- **Headers:** `Authorization: Bearer <token>`, `X-Org-ID: 11111111-1111-4111-8111-111111111111`, `X-Caller-Permissions: kb.write` (or `*`), optional `Idempotency-Key: <string>`
- **Form Fields:**
  - `file` (required): PDF binary (`<= 20 MiB`, `%PDF-` magic bytes)
  - `title` (required): `1..255` non-whitespace chars
  - `access_level` (required): `"public" | "internal_staff" | "admin_only"`
  - `document_id` (optional): RFC 4122 UUID v4 (generated by server if omitted; supply existing `document_id` with `replace_existing=true` to update a document)
  - `replace_existing` (optional, default `false`): must be `true` if `document_id` already has chunks in `knowledge_base_articles` for this `org_id` (prevents accidental overwrites)
  - `category` (optional), `source` (optional)
- **Example Request:**
  ```http
  POST /v1/ingestion/documents HTTP/1.1
  Authorization: Bearer <internal-service-token>
  X-Org-ID: 11111111-1111-4111-8111-111111111111
  X-Caller-Permissions: kb.write
  Idempotency-Key: upload-handbook-v1
  Content-Type: multipart/form-data; boundary=----Boundary

  file=@handbook.pdf; title="Onboarding Handbook"; access_level="public"
  ```
- **Success (`202 Accepted`):**
  ```json
  {
    "job_id": "7b2a4c1d-9f3e-4a12-8b56-0c1d2e3f4a5b",
    "document_id": "3f8a2c1e-7b4d-4e9a-9c61-2d5f0a8b7e13",
    "org_id": "11111111-1111-4111-8111-111111111111",
    "status": "queued",
    "replace_existing": false,
    "file_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "created_at": "2026-12-08T10:15:00Z"
  }
  ```
- **Error Responses:**
  - `401 UNAUTHORIZED`: Missing/invalid service token or missing `X-Org-ID`.
  - `403 FORBIDDEN`: Caller lacks `kb.write` / `*` permission or attempts to assign an `access_level` outside caller permissions.
  - `409 CONFLICT`: Active `queued`/`processing` job exists for `(org_id, document_id)` OR `document_id` already exists in DB while `replace_existing=false`.
  - `413 PAYLOAD_TOO_LARGE`: File exceeds `20 MiB`.
  - `422 VALIDATION_ERROR`: Non-PDF magic bytes, empty 0-byte file, invalid UUID v4, invalid `access_level`, empty `title`:
    ```json
    {
      "error": {
        "code": "VALIDATION_ERROR",
        "message": "Uploaded file is not a valid PDF (missing %PDF- signature).",
        "details": null
      }
    }
    ```

### 8.2 `GET /v1/ingestion/jobs/{job_id}` — Ingestion Job Status
- **Headers:** `Authorization: Bearer <token>`, `X-Org-ID: <org_uuid>`
- **Success (`200 OK`):**
  ```json
  {
    "job_id": "7b2a4c1d-9f3e-4a12-8b56-0c1d2e3f4a5b",
    "document_id": "3f8a2c1e-7b4d-4e9a-9c61-2d5f0a8b7e13",
    "org_id": "11111111-1111-4111-8111-111111111111",
    "title": "Onboarding Handbook",
    "access_level": "public",
    "status": "completed",
    "attempt_count": 1,
    "max_attempts": 3,
    "page_count": 12,
    "chunk_count": 28,
    "error_code": null,
    "error_message": null,
    "created_at": "2026-12-08T10:15:00Z",
    "started_at": "2026-12-08T10:15:01Z",
    "completed_at": "2026-12-08T10:15:03Z"
  }
  ```
- **Errors:** `401 UNAUTHORIZED`, `404 NOT_FOUND` (missing `job_id` **or** `job.org_id != caller.org_id`), `422 VALIDATION_ERROR` (malformed UUID).

### 8.3 `GET /v1/ingestion/documents/{document_id}` — Document Status
- **Headers:** `Authorization: Bearer <token>`, `X-Org-ID: <org_uuid>`
- **Purpose:** Lets callers inspect whether a `document_id` is currently indexed in `knowledge_base_articles` for `org_id`, how many chunks are active, and the latest `ingestion_jobs` status (even after replacement or deletion).
- **Success (`200 OK`):**
  ```json
  {
    "document_id": "3f8a2c1e-7b4d-4e9a-9c61-2d5f0a8b7e13",
    "org_id": "11111111-1111-4111-8111-111111111111",
    "indexed": true,
    "active_chunk_count": 28,
    "title": "Onboarding Handbook",
    "access_level": "public",
    "latest_job": {
      "job_id": "7b2a4c1d-9f3e-4a12-8b56-0c1d2e3f4a5b",
      "status": "completed",
      "error_code": null,
      "updated_at": "2026-12-08T10:15:03Z"
    }
  }
  ```
- **Errors:** `401 UNAUTHORIZED`, `404 NOT_FOUND` (neither active chunks nor any job exists for `(org_id, document_id)`), `422 VALIDATION_ERROR`.

### 8.4 `DELETE /v1/ingestion/documents/{document_id}` — Delete Document
- **Headers:** `Authorization: Bearer <token>`, `X-Org-ID: <org_uuid>`, `X-Caller-Permissions: kb.write` (or `kb.delete` / `*`)
- **Authorization:** Requires `kb.write` / `kb.delete` / `*` permission in trusted caller context. Scoped strictly to `(org_id, document_id)`.
- **Behavior:** Checks `ingestion_jobs` for an active `queued`/`processing` job for `(org_id, document_id)` (returns `409 CONFLICT` if ingestion is currently in flight). Otherwise calls `PgVectorStore.delete_document(document_id, org_id)`.
- **Success (`200 OK`):**
  ```json
  {
    "document_id": "3f8a2c1e-7b4d-4e9a-9c61-2d5f0a8b7e13",
    "org_id": "11111111-1111-4111-8111-111111111111",
    "deleted_chunks": 28
  }
  ```
- **Errors:** `401 UNAUTHORIZED`, `403 FORBIDDEN`, `404 NOT_FOUND` (when `deleted_chunks == 0` for that `org_id`), `409 CONFLICT`, `422 VALIDATION_ERROR`.

---

## 9. File Storage Design

### 9.1 Storage Option Comparison

| Option | Worker Availability After Upload | Operational Complexity | Multi-Host Scaling | M9 Verdict |
|---|---|---|---|---|
| **Temporary OS `/tmp` per process** | **Unsafe:** container/process `/tmp` is unshared across separate API & worker containers and easily cleared. | Low | None | **Rejected** |
| **Persistent/Shared Local Staging Volume (`{INGESTION_STAGING_DIR}/{job_id}.pdf`)** *(Recommended for M9)* | **Guaranteed:** API writes `{staging_dir}/{job_id}.pdf` atomically (`write temp + fsync + os.replace`); separate worker reads from the same local directory / shared Docker volume. | Minimal (no S3/MinIO needed) | Single host / shared PVC | **Best for M9** |
| **Object Storage (S3 / MinIO)** | **Guaranteed** across multiple hosts/containers. | High (new MinIO/S3 service, credentials, bucket lifecycle) | Full horizontal scaling | **Future option** behind `BaseStagingStore` |

### 9.2 File Lifecycle & Cleanup Policy
1. **Atomic Write:** Upload streams to `{staging_dir}/.{job_id}.part` (`0600`), validates size + `%PDF-` magic bytes + SHA-256, then atomically renames to `{staging_dir}/{job_id}.pdf`. If `create_job()` fails (e.g., `409 CONFLICT`), the API immediately unlinks the file.
2. **Worker Retention & Cleanup:** The PDF remains on disk across retries (`queued` → `processing` → `queued` retry) until the job reaches a **terminal** state (`completed` or final `failed`), at which point the worker deletes `{staging_dir}/{job_id}.pdf` in a `finally` block (logging any unlink failure without crashing).
3. **Orphan Sweeper:** Worker startup/periodic maintenance scans `{staging_dir}/*.pdf` (older than `INGESTION_STAGING_TTL_SECONDS`, default `86400`s, with no active `queued`/`processing` row in `ingestion_jobs`) and stale `{staging_dir}/.*.part` incomplete upload files (older than `3600`s) and removes them safely.

---

## 10. Security Requirements

1. **Trusted Tenant & Permission Context:** `org_id` and caller permissions come strictly from verified orchestrator/auth context (`X-Org-ID`, `X-Caller-Permissions` + constant-time service token). PDF metadata (`/Author`, `/Title`) and extracted body text are never trusted for tenant/role decisions.
2. **Tenant & Tier Isolation:**
   - Every `ingestion_jobs` and `knowledge_base_articles` query/write passes `org_id` in SQL `WHERE` clauses **and** sets `set_tenant_session_context(conn, org_id)` for PostgreSQL RLS.
   - Cross-tenant job/document lookups return `404 NOT_FOUND` (no existence disclosure).
   - Unauthorized `access_level` assignment (e.g., non-admin attempting `admin_only` upload if caller permissions exclude it) returns `403 FORBIDDEN`.
3. **Upload & Parser Hardening:** Enforce `.pdf` extension, `%PDF-` magic bytes, `20 MiB` streaming cap, `200` page cap, `2,000,000` char extraction cap, encryption rejection, UUID-only disk filenames (zero path traversal), `0600` file permissions, and `\x00` NUL stripping.
4. **Preventing Unauthorized Replacement / Deletion:** Requires write permission; `replace_document_chunks` and `delete_document` filter `WHERE org_id = $1 AND document_id = $2`; `replace_existing=true` is required to overwrite an existing `document_id` within the same org.
5. **Credential & Log Privacy:** Secrets (`RAG_INGESTION_SERVICE_TOKEN`, DB passwords/DSNs) use env vars and `repr=False`; logs emit `job_id`, `org_id`, `document_id`, `status`, `chunk_count`, and `error_code` only—never raw PDF text, raw filenames with potential PII, or tokens.

---

## 11. Stage-Wise Implementation Plan (Small, Independently Testable Stages)

### Stage 1: Foundation Models, Config, Exceptions & Isolated Ingestion DB
- **Objective:** Establish M9 config/models/exceptions and an isolated local ingestion database on port `5435` without touching M7 (`5434`) or shared DB.
- **Files Created / Modified:** `src/rag/ingestion/__init__.py`, `src/rag/ingestion/exceptions.py`, `src/rag/ingestion/models.py`, `docker/docker-compose.ingestion-db.yml`, `docker/init-ingestion-db.sql`, `.env.example` (add `RAG_INGESTION_*` defaults), `tests/test_m9_ingestion.py`.
- **Existing Modules Reused:** `src/rag/chunking/models.py` (`VALID_ACCESS_LEVELS`), `src/rag/storage/connection.py` (`validate_storage_uuid_v4`).
- **Dependencies:** None (pure Python stdlib + existing `psycopg`).
- **Implementation Tasks:** Define `IngestionConfig`, `CallerContext`, `IngestionJob`, `ExtractedPdfDocument`, `DocumentStatusSummary`, `IngestionError` hierarchy; create port-`5435` Compose + `init-ingestion-db.sql` (matching M6 DDL/RLS + `ingestion_jobs`).
- **Unit Tests:** Validate config bounds, `bool` rejections, `repr=False` secret masking, `CallerContext` tier/permission checks, `docker compose -f docker/docker-compose.ingestion-db.yml config -q`.
- **Integration Tests:** Boot port-`5435` DB, verify `organizations`, `knowledge_base_articles`, `ingestion_jobs`, and `app_user` role exist; verify port-`5434` M7 DB is untouched.
- **Security Tests:** Verify non-v4 UUIDs, invalid `access_level`, and malformed config inputs fail closed in memory.
- **Acceptance Criteria:** All Stage 1 offline tests pass; Compose validates cleanly; M1–M8 suite (`314` tests) passes untouched.

### Stage 2: Staging File Storage, PDF Extraction & Table Normalization
- **Objective:** Implement safe local PDF staging, `pypdf` + `pdfplumber` extraction (prose + bordered/borderless tables), and structured table normalization.
- **Files Created / Modified:** `src/rag/ingestion/file_storage.py`, `src/rag/ingestion/pdf_extractor.py`, `src/rag/ingestion/table_normalizer.py`, `requirements.txt` (add `pypdf>=5.0.0,<6.0.0` and `pdfplumber>=0.11.0,<0.12.0` upon approval), `tests/test_m9_ingestion.py`.
- **Existing Modules Reused:** `src/rag/ingestion/{models,exceptions}.py`.
- **Dependencies:** `pypdf>=5.0.0,<6.0.0` (BSD-3-Clause), `pdfplumber>=0.11.0,<0.12.0` (MIT).
- **Implementation Tasks:** Implement `LocalStagingStore` (atomic `.part` write, `0600`, UUID-only paths, cleanup, orphan sweep), `PdfPlumberExtractor` (`%PDF-` check, bbox prose/table separation, bordered/borderless table detection, `\x00`/control-char cleaning, NFKC, encrypted/corrupt/empty/scanned/limit guards), and `table_normalizer.py` (merged-cell propagation, multi-level header flattening, cross-page table stitching).
- **Unit Tests:** In-memory synthetic PDF generator covering multi-page digital PDF, bordered & borderless tables, multi-page table continuation, merged cells, multi-level headers, currency/units preservation, empty 0-byte file, non-PDF spoofed `.pdf`, corrupt bytes, encrypted PDF, scanned PDF, `\x00` stripping, and page-cap exceeded.
- **Integration Tests:** Read/write/cleanup cycle on temp staging directory with real `pypdf` + `pdfplumber` parsing.
- **Security Tests:** Path-traversal filename (`../../etc/passwd.pdf`) neutralization; verify staged filename uses `job_id` UUID only; verify oversized stream aborts and deletes partial `.part` file.
- **Acceptance Criteria:** `100%` of PDF and table extraction edge-case tests pass offline; zero temp files left behind.

### Stage 3: Prose + Table-Aware Chunking, M5 Embedding & M6 Storage Pipeline
- **Objective:** Connect prose extraction (M3 + WordPiece guard) and structured table chunking (`<= 256` WordPiece tokens) to M5 embedding and M6 atomic storage, and verify all 7 table retrieval scenarios.
- **Files Created / Modified:** `src/rag/ingestion/table_normalizer.py` (`chunk_normalized_table`), `src/rag/ingestion/pipeline.py`, `tests/test_m9_ingestion.py`.
- **Existing Modules Reused:** `FrontmatterMetadata`, `parse_sections`, `ChunkingEngine`, `split_sentences_preserving_whitespace` (`src/rag/chunking/`); `EmbeddingPipeline`, `DeterministicMockEmbeddingClient`, `SentenceTransformerEmbeddingClient` (`src/rag/embeddings/`); `PgVectorStore` (`src/rag/storage/`).
- **Dependencies:** Existing M3/M5/M6 packages.
- **Implementation Tasks:** Format non-table prose as `## Page N` Markdown into `parse_sections` + `ChunkingEngine(metadata, ceiling_tokens=180, zone2_threshold=220)` + `ensure_chunks_within_token_budget()`; implement `chunk_normalized_table()` (header-paired rendering, row-boundary splitting, repeated headers/titles, wide-row fallback, `<= 256` WordPiece check); interleave prose & table chunks (`0..M-1`); call `EmbeddingPipeline.embed_chunks()` and `PgVectorStore.replace_document_chunks()`.
- **Unit Tests:** Offline pipeline tests with `DeterministicMockEmbeddingClient` + mock store verifying dense prose & multi-chunk table splitting (`<= 256` tokens), header repetition, `[Document: ...]` breadcrumbs, and zero M3/M5 modifications.
- **Integration Tests:** Live port-`5435` DB + real `all-MiniLM-L6-v2` verifying `0` `token_truncation_warning` logs, atomic replacement on shrunk re-upload, and **all 7 retrieval-oriented table acceptance cases** (cell, single row, multi-row, cross-row comparison, currency/units, split table chunks, column header retention) via `PgVectorStore.query_similar`.
- **Security Tests:** Verify `org_id` in all prose/table `DocumentChunk`s/`EmbeddedChunk`s matches trusted `CallerContext.org_id` even if PDF text or table cells contain fake YAML frontmatter or fake `org_id`.
- **Acceptance Criteria:** E2E pipeline stores and retrieves both prose and table PDF chunks cleanly on port `5435` with zero silent WordPiece truncation.

### Stage 4: Durable `IngestionJobRepository` & Separate Background Worker
- **Objective:** Implement PostgreSQL-backed job queue (`FOR UPDATE SKIP LOCKED`), retries, lease recovery, and standalone worker CLI.
- **Files Created / Modified:** `src/rag/ingestion/jobs.py`, `src/rag/ingestion/worker.py`, `tests/test_m9_ingestion.py`.
- **Existing Modules Reused:** `src/rag/storage/connection.py` (`create_connection_pool`, `set_tenant_session_context`), `src/rag/ingestion/pipeline.py`.
- **Dependencies:** Existing `psycopg`, `psycopg-pool`.
- **Implementation Tasks:** Implement `IngestionJobRepository` (`create_job`, `claim_next_job`, `heartbeat_job`, `complete_job`, `fail_or_retry_job`, `recover_stale_jobs`, `get_job`, `get_document_status`, `delete_document_with_guard`) and `IngestionWorker` (`SIGTERM`/`SIGINT` graceful shutdown, preloaded embedding model, `finally` file cleanup).
- **Unit Tests:** Mocked repository/worker tests verifying retryable vs non-retryable transitions, backoff calculation, `max_attempts=3` cap, and `finally` staging deletion on both success and failure.
- **Integration Tests:** Live port-`5435` tests verifying two concurrent worker instances never claim the same job (`SKIP LOCKED`), stale lease recovery re-queues crashed job, and `Idempotency-Key` / active-doc conflict enforcement.
- **Security Tests:** Test non-superuser `app_user` RLS isolation on `ingestion_jobs`; verify `get_job(job_id, other_org_id)` returns `None` (`404`).
- **Acceptance Criteria:** Worker processes queued PDF jobs reliably, recovers stale locks, and leaves zero orphan staging files.

### Stage 5: Thin FastAPI Upload/Status/Delete API (`src/rag/api/`) & Full M9 Verification
- **Objective:** Expose the HTTP endpoints inside the RAG application, document M9 design/ops, and verify full regression safety.
- **Files Created / Modified:** `src/rag/api/{__init__.py,config.py,auth.py,errors.py,schemas.py,routes_ingestion.py,app.py}`, `requirements.txt` (`fastapi`, `uvicorn[standard]`, `pydantic`, `python-multipart` upon approval), `docs/design/09-document-ingestion.md`, `docs/{README,ARCHITECTURE,STATUS,CHANGELOG}.md`, `tests/test_m9_ingestion.py`.
- **Existing Modules Reused:** `src/rag/ingestion/{jobs,file_storage,pdf_extractor,models,exceptions}.py`, `src/rag/storage/{connection,store}.py`.
- **Dependencies:** `fastapi>=0.115.0,<0.116.0`, `uvicorn[standard]>=0.32.0,<0.35.0`, `pydantic>=2.9.0,<3.0.0`, `python-multipart>=0.0.18,<0.1.0`.
- **Implementation Tasks:** Implement `create_app()` + `/health/live` + `/health/ready` + `/v1/ingestion/{documents,jobs/{id},documents/{id}}`; verify end-to-end HTTP upload → worker execution → status polling → vector retrieval → deletion on port `5435`; update docs.
- **Unit Tests:** FastAPI `TestClient` tests for `202` upload, `200` job/document status, `200` delete, `409` conflict, `413` oversized, `422` invalid PDF/UUID/tier.
- **Integration Tests:** Live API + separate worker process + port-`5435` DB + real `all-MiniLM-L6-v2` end-to-end test.
- **Security Tests:** `401` missing/wrong service token, `403` missing write permission or unauthorized tier, `404` cross-tenant `GET /jobs/{id}`, `GET /documents/{id}`, and `DELETE /documents/{id}`, path-traversal filename test, and M7 `cli.py --validate-only` + full M1–M8 regression check.
- **Acceptance Criteria:** All M9 Tier 1 + Tier 2 + security tests pass alongside all M1–M8 tests (`314` root + `16` reranker tests).

---

## 12. Risks and Unresolved Decisions

1. **Undecided Orchestrator Protocol (External Dependency):** `src/rag/api/` assumes HTTP multipart/JSON with trusted caller headers (`X-Org-ID`, `X-Caller-Permissions`) + internal bearer token. If the orchestrator integrates via Python SDK, MCP, or forwarded `HS256` JWT + `/auth/me`, only `src/rag/api/auth.py` (or transport wrapper) changes; `src/rag/ingestion/` stays untouched.
2. **Backend Approval for `ingestion_jobs` Table in Shared DB:** Creating `ingestion_jobs` in the shared team PostgreSQL instance requires Tarun Saini's Alembic migration review and role permissions (`app_user`).
3. **Dependency Placement & Approvals (`requirements.txt`):** Adding `fastapi`, `uvicorn[standard]`, `python-multipart`, `pypdf` (BSD-3-Clause), and `pdfplumber` (MIT) to root `requirements.txt` makes the RAG application runnable from one `.venv`; requires plan approval before installation.
4. **Backend Approval for Future Structured Table Metadata Columns:** M9 requires **zero** schema changes to `knowledge_base_articles` (table provenance is encoded in `content`). If SQL filtering by `content_type`, `table_title`, or `page_number` is desired later, it requires Tarun Saini's Alembic migration approval.
5. **Scanned PDFs & Borderless Table Heuristics:** Scanned/image-only PDFs (including scanned tables) are rejected cleanly (`SCANNED_PDF_UNSUPPORTED`) until OCR is added later; borderless whitespace-table detection requires conservative alignment thresholds to avoid false-positive table extraction on multi-column prose.
6. **Staging Volume in Multi-Container Deployments:** In Docker Compose/Kubernetes, the API container and worker container must share a persistent volume mount for `INGESTION_STAGING_DIR` (until object storage is adopted).

---

## 13. Acceptance Criteria (Milestone M9 Complete)

- [ ] PDF Upload, Job Status, Document Status, and Document Delete APIs live inside `src/rag/api/` (no redundant second FastAPI microservice), paired with a separate `python -m src.rag.ingestion.worker` process.
- [ ] PostgreSQL `ingestion_jobs` queue enforces atomic `FOR UPDATE SKIP LOCKED` claiming, `max_attempts=3` retries, heartbeat/lease crash recovery, `Idempotency-Key`, and active-job conflict protection without Redis/Celery.
- [ ] Digital PDFs extract both prose and bordered/borderless/multi-page/merged-cell/multi-level-header tables cleanly, render table chunks in header-paired format (`<= 256` WordPiece tokens), preserve currency/units and column headers across splits, embed via M5 without silent truncation, and persist atomically via M6 `PgVectorStore.replace_document_chunks`.
- [ ] All 7 retrieval-oriented table test cases (cell, single row, multi-row, cross-row comparison, currency/units, split table chunks, column header retention) pass against isolated `localhost:5435/rag_ingestion_db`.
- [ ] Empty, corrupt, encrypted, oversized, spoofed, and scanned PDFs fail cleanly with structured errors and zero leftover staging files.
- [ ] Strict tenant/permission isolation enforced across uploads, job lookups (`404` cross-tenant), document status, and deletions.
- [ ] M7 evaluation DB (`5434`), M7 baseline (`eval/reports/m7_baseline/`), M8 reranking service (`services/reranking-service/`), M3/M5/M6 code, and shared team DB remain 100% untouched, and all M1–M9 tests pass.
