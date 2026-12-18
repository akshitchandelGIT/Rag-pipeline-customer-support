# Multi-Tenant B2B Customer Support RAG Knowledge Base

A security-first, multi-tenant Retrieval-Augmented Generation (RAG) knowledge base, asynchronous PDF ingestion service, and evaluation framework built for B2B customer support platforms.

This repository implements the **RAG Knowledge Base & Evaluation** subsystem of a larger multi-service Customer Support AI architecture. It solves two core problems in multi-tenant B2B retrieval:

1. **Strict tenant and role isolation:** Multiple customer organizations (`org_id`) share vector storage while enforcing three document visibility tiers (`public`, `internal_staff`, `admin_only`). Every retrieval path filters by verified tenant identity and authorized tiers **inside PostgreSQL before similarity ranking**, backed by PostgreSQL Row-Level Security (RLS).
2. **Reliable retrieval over real support documents:** Customer support PDFs and Markdown manuals contain multi-page tables, short subsections, and exact product/policy terms where naive chunking or pure vector search fails. This repository combines structure-aware chunking, 384-dimensional dense embeddings, opt-in PostgreSQL Full-Text Search (FTS) + Reciprocal Rank Fusion (RRF), and in-process cross-encoder reranking—backed by reproducible offline and database-level quality and security benchmarks.

> **Scope Note:** This repository delivers the core RAG Python packages (`src/rag/`), isolated FastAPI PDF ingestion API & worker, Dockerized PostgreSQL + `pgvector` environments, and evaluation/test harnesses. End-user authentication (`HS256` JWT / `/auth/me`), MCP tool servers, LangGraph agent orchestration, and frontend UIs live in separate external team services and are not implemented here.

---

## Table of Contents

1. [Key Features](#key-features)
2. [System Architecture](#system-architecture)
3. [End-to-End Workflows](#end-to-end-workflows)
4. [Technology Stack](#technology-stack)
5. [Repository Structure](#repository-structure)
6. [Prerequisites and Local Setup](#prerequisites-and-local-setup)
7. [Configuration](#configuration)
8. [Running the Project](#running-the-project)
9. [API Reference](#api-reference)
10. [Retrieval Optimization and Experiments](#retrieval-optimization-and-experiments)
11. [Security and Multi-Tenancy](#security-and-multi-tenancy)
12. [Testing and Evaluation](#testing-and-evaluation)
13. [Current Implementation Status and Future Work](#current-implementation-status-and-future-work)
14. [Troubleshooting](#troubleshooting)
15. [Contributing and Development Notes](#contributing-and-development-notes)

---

## Key Features

- **Asynchronous PDF Document Ingestion (`src/rag/api/`, `src/rag/ingestion/`):** FastAPI upload/status/delete service backed by a durable PostgreSQL job queue (`ingestion_jobs`), UUID-keyed atomic disk staging, heartbeats, stale-lease recovery, exponential-backoff retries, and single-transaction atomic commit with `knowledge_base_articles`.
- **Spatial PDF Extraction & Table Normalization:** Hybrid `pypdf` and `pdfplumber` extraction masks table bounding boxes from prose so table cells are not duplicated, stitches multi-page tables, backfills merged cells, and splits large tables only on complete row boundaries with repeated column headers.
- **Structure-Aware Chunking & Token-Budget Enforcement:** Section-aware Markdown FSM parsing (`src/rag/chunking/`) preserves headings, code fences, lists, and tables with `[Document: Title > Section]` breadcrumbs. Opt-in Experiment 5–6 modes add sibling H3 coalescing (`coalesce_small_h3`), cross-page PDF prose healing (`structure_aware_v2`), and bounded WordPiece sliding-window prose overlap while enforcing the 256-token WordPiece ceiling (`0` truncation).
- **Local CPU Sentence-Transformer Embeddings (`src/rag/embeddings/`):** In-process `sentence-transformers/all-MiniLM-L6-v2` inference (`384`-d unit-normalized vectors, `max_seq_length=256`) with strict per-tenant batch segregation (`EmbeddingPipeline`) and a deterministic offline mock client for unit tests.
- **PostgreSQL + `pgvector` Storage (`src/rag/storage/`):** Transactional document-level replacement (`PgVectorStore.replace_document_chunks`) using RFC 4122 UUID v4 identifiers ([Decision D-004](docs/DECISIONS.md)) and exact cosine similarity search (`<=>`).
- **Pre-Retrieval Tenant & Access-Tier Filtering:** Parameterized SQL `WHERE org_id = ... AND access_level = ANY(...)` filters execute before distance/FTS ranking and `LIMIT`, enforced inside transaction-local RLS (`app.current_org_id`) under the non-superuser `app_user` role.
- **Dense Retrieval & Opt-In PostgreSQL Full-Text Search:** Combines `PgVectorStore.query_similar()` (dense vector search) with opt-in `PgVectorStore.query_lexical()` (`tsvector` + `websearch_to_tsquery` over a zero-column GIN expression index `idx_kb_fts_en`).
- **Opt-In Reciprocal Rank Fusion (RRF):** Deterministic `PgVectorStore.query_hybrid()` and `reciprocal_rank_fusion()` execute both dense and lexical SQL prefilters inside a single RLS transaction and fuse candidate ranks without altering `KBArticleResult.similarity_score`.
- **In-Process Cross-Encoder Reranking (`src/rag/reranking/`):** `CrossEncoderRerankerClient` (`cross-encoder/ms-marco-MiniLM-L-6-v2` on CPU) and `RerankingRetriever` reorder Stage-1 candidates in-process with bounded concurrency, candidate-set bijection checks, single-pass pair pre-tokenization, and order-preserving length-bucketed mini-batching.
- **Evaluation & Security Validation (`src/rag/evaluation/`):** Standard-library IR metrics (`Hit Rate@K`, `Recall@K`, `Precision@K`, `MRR@K`, graded `nDCG@K`, `Passage Hit@5`), fail-closed DB isolation guards, Mode A/B multi-tenant leakage probes, CLI reporting, and HTML inspection/dashboard tools.

---

## System Architecture

### Component Overview

```mermaid
flowchart LR
    Caller["Trusted Caller (agentic-backend)"] -->|"HMAC-SHA256, X-Org-ID, X-Actor-ID, X-Permissions"| API["FastAPI Ingestion API (src/rag/api, :8004)"]
    API -->|"Atomic .part stream"| Staging["LocalStagingStore (var/rag_ingestion_staging)"]
    API -->|"Enqueue job"| DB[("PostgreSQL + pgvector :5435 / :5434 / :5436")]
    Worker["IngestionWorker (src/rag/ingestion)"] -->|"SKIP LOCKED claim + heartbeats"| DB
    Worker -->|"Read staged PDF"| Staging
    Worker -->|"Extract, Chunk, Embed"| Embed["EmbeddingPipeline (all-MiniLM-L6-v2, 384-d)"]
    Worker -->|"Option A single-TX replace + complete"| DB

    QueryCaller["Python Caller / Eval CLI / Future MCP Tool"] -->|"Verified org_id + authorized_tiers"| Embed
    Embed -->|"384-d query vector <= 256 WP"| Store["PgVectorStore (src/rag/storage)"]
    Store -->|"SQL prefilter + RLS (Dense / FTS / RRF)"| DB
    DB -->|"Stage-1 candidates"| Rerank["CrossEncoderRerankerClient + RerankingRetriever (src/rag/reranking)"]
    Rerank -->|"Reordered KBArticleResult list"| Eval["Evaluation CLI & Reporters (src/rag/evaluation)"]
    QueryCaller -->|"Future retrieve_kb contract"| Orch["External LangGraph / Frontend (Not in Repo)"]
```

### Component Responsibilities

| Component | Package / Path | Responsibility |
|---|---|---|
| **Ingestion API** | `src/rag/api/` | Authenticates internal service callers, extracts trusted tenant/RBAC headers, validates PDFs (`%PDF-`, MIME, size), streams uploads to staging, and exposes job/document/health endpoints. |
| **Ingestion Worker & PDF Pipeline** | `src/rag/ingestion/` | Claims queued jobs (`FOR UPDATE SKIP LOCKED`), extracts spatial prose and tables (`pypdf`/`pdfplumber`), normalizes multi-page tables, enforces 256-token WordPiece budgets, and commits chunks + job completion atomically. |
| **Markdown Chunking** | `src/rag/chunking/` | Parses YAML frontmatter and Markdown AST/FSM structures (`parser.py`, `engine.py`), preserves tables and code blocks, injects breadcrumbs, and supports opt-in H3 sibling coalescing. |
| **Embeddings** | `src/rag/embeddings/` | Enforces single-tenant embedding batches (`EmbeddingPipeline`), WordPiece query token limits (`<= 256`), and local CPU `all-MiniLM-L6-v2` inference (`SentenceTransformerEmbeddingClient`). |
| **Vector & FTS Storage** | `src/rag/storage/` | Manages `psycopg_pool` connections with RLS session hooks (`set_tenant_session_context`), document-level chunk replacement, dense cosine search, opt-in FTS (`query_lexical`), and opt-in RRF (`query_hybrid`). |
| **Internal Cross-Encoder Reranking** | `src/rag/reranking/` | Runs `cross-encoder/ms-marco-MiniLM-L-6-v2` in-process (`CrossEncoderRerankerClient`), validates candidate-set bijection, and reconstructs `RerankedResult` objects locally. *(The M8 standalone HTTP service `services/reranking-service/` was retired in M10 Stage 6C per [Decision D-005](docs/DECISIONS.md).)* |
| **Evaluation & Reporting** | `src/rag/evaluation/` | Validates datasets against corpus manifests, executes quality/latency/security benchmarks (`RetrievalEvaluator`), and emits JSON, CSV, Markdown, HTML inspection, and M10 executive dashboard reports. |
| **External Team Tracks *(Outside Repo)*** | Backend / MCP / LangGraph / UI | Validate end-user JWTs (`GET /auth/me`), expose the `retrieve_kb` MCP tool, execute LLM answer generation and HITL workflows, and render user-facing UIs. |

---

## End-to-End Workflows

### 1. PDF Document Ingestion Workflow (`M9`)

1. **Upload & Fail-Closed Validation:** `agentic-backend` calls `POST /v1/ingestion/documents` with HMAC-SHA256 headers (`X-Service-Id`, `X-Timestamp`, `X-Service-Signature`), `X-Org-ID` (canonical UUID), `X-Actor-ID`, `X-Permissions`, and multipart PDF form fields (`file`, `title`, `access_level`). `HmacIngestionMiddleware` verifies the raw-body HMAC signature and PostgreSQL replay cache in bounded memory (`25 MiB` max PDF + multipart overhead), and the route validates permissions (`CallerContext.can_write`), filename, MIME type, non-empty payload, and `%PDF-` magic bytes before disk staging.
2. **Atomic Staging & Job Enqueue:** `LocalStagingStore` streams the file to `{staging_dir}/{job_id}.pdf` via `.part` + `os.fsync` + `os.replace` (`0600` file mode). `IngestionJobRepository.create_job()` acquires a PostgreSQL transaction advisory lock, checks `Idempotency-Key` and active-job conflicts, and inserts a `queued` row in `ingestion_jobs`.
3. **Worker Claim & Lease Heartbeats:** `IngestionWorker` polls `ingestion_jobs` with `SELECT ... FOR UPDATE SKIP LOCKED`, marks the job `processing`, recovers expired leases (`recover_stale_jobs`), and sends periodic heartbeats while processing.
4. **Spatial Extraction & Normalization:** `pdf_extractor.py` extracts tables via `pdfplumber` and masks their bounding boxes before extracting prose so table text is never duplicated. `table_normalizer.py` stitches multi-page tables and formats row groups under 256 WordPiece tokens.
5. **Chunking & Per-Tenant Embedding:** `DocumentIngestionPipeline` chunks prose (using legacy M9 ceilings by default, or opt-in `structure_aware_v2` + Level-2 WordPiece overlap), validates every chunk is `<= 256` WordPiece tokens, and encodes vectors in a single-tenant `EmbeddingPipeline` batch.
6. **Single-Transaction Atomic Commit:** `finalize_job_completion()` verifies the worker still holds the processing lease, calls `PgVectorStore.replace_document_chunks(..., conn=conn)` (deleting prior chunks for `(org_id, document_id)` and inserting new chunks), and marks `ingestion_jobs.status = 'completed'` in the **same PostgreSQL transaction**. Staging files are deleted only after durable commit or terminal failure.

### 2. Query and Retrieval Workflow

1. **Verified Context Input:** Callers (`RetrievalEvaluator`, CLI, or future MCP `retrieve_kb` integration) supply `org_id` and `authorized_tiers` resolved from verified authentication context—never from user query text or frontend parameters.
2. **Query Vectorization:** `EmbeddingPipeline.embed_query()` checks that the query is non-empty and `<= 256` WordPiece tokens, returning a 384-d unit-normalized vector.
3. **Tenant-Scoped Stage-1 Search:** Inside a transaction with `SET LOCAL app.current_org_id = ...` (enforcing PostgreSQL RLS), `PgVectorStore` runs SQL prefiltering:
   ```sql
   WHERE org_id = %(org_id)s AND access_level = ANY(%(authorized_tiers)s)
   ```
   strictly **before** ranking (`<=>` cosine distance, `ts_rank`, or both in `query_hybrid`) and `LIMIT`.
4. **Optional Stage-2 Cross-Encoder Reranking:** `RerankingRetriever` sends only `(query, candidate_contents)` to `CrossEncoderRerankerClient` (default `candidate_k=20`, returning `top_k=5`), verifies exact 1:1 candidate-index bijection, and rebuilds `RerankedResult` objects from the authoritative local `KBArticleResult` rows (preserving Stage-1 `similarity_score` separately from raw cross-encoder logit `rerank_score`).
5. **Context Handoff for Answer Generation:** Retrieved chunks contain `document_id`, `chunk_index`, `title`, breadcrumb-prefixed `content`, `access_level`, and `similarity_score` matching [docs/CONTRACTS.md](docs/CONTRACTS.md) §5 (`retrieve_kb`). Retrieved text is treated strictly as **untrusted reference data**—downstream LangGraph agents (external track) format it as grounded context for answer generation without treating embedded text as instructions.

---

## Technology Stack

| Layer | Technology / Library | Role in Repository |
|---|---|---|
| **Language & Runtime** | Python `>=3.10` (verified on `3.10.12`) | Core library, FastAPI service, worker, and CLI tools |
| **Vector Database** | PostgreSQL 16 + `pgvector` (`pgvector/pgvector:pg16`, `pgvector>=0.2.5,<0.4.0`) | `knowledge_base_articles` (`VECTOR(384)`), `ingestion_jobs`, RLS, and GIN FTS index |
| **DB Driver & Pool** | `psycopg[binary]>=3.1.0,<3.3.0`, `psycopg-pool>=3.1.0,<3.3.0` | Parameterized SQL queries, connection pooling, vector type registration, RLS reset hooks |
| **Embeddings & Reranking** | `sentence-transformers>=3.0.0,<3.4.0`, `transformers>=4.40.0,<4.48.0`, CPU `torch>=2.2.0,<2.6.0` | `all-MiniLM-L6-v2` (384-d embeddings) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranking) |
| **PDF Parsing** | `pypdf>=5.0.0,<6.0.0`, `pdfplumber>=0.11.0,<0.12.0` | Magic-byte/encryption checks, spatial table detection, and prose extraction |
| **API Server** | `fastapi>=0.115.0,<0.116.0`, `uvicorn[standard]>=0.32.0,<0.35.0`, `pydantic>=2.9.0,<3.0.0`, `python-multipart>=0.0.18,<0.1.0` | Asynchronous PDF ingestion endpoints, Pydantic v2 validation, OpenAPI schema |
| **HTTP Client & Testing** | `httpx>=0.27.0,<0.29.0`, `pytest` (`9.2.0`), Python `unittest` | FastAPI `TestClient` / HTTP tests and offline + live integration test suites |
| **Containerization** | Docker & Docker Compose | Isolated local DB containers (`5434` eval, `5435` ingestion, `5436` experiments) |

---

## Repository Structure

```text
.
├── AGENTS.md                       # Repository engineering rules and non-negotiable security invariants
├── README.md                       # This project guide
├── requirements.txt                # Bounded Python dependencies
├── .env.example                    # Safe environment configuration template (no real secrets)
├── docker/                         # Isolated PostgreSQL 16 + pgvector Compose & SQL DDL files (5434, 5435, 5436)
├── src/rag/
│   ├── api/                        # M9 FastAPI PDF upload, job/doc status, delete, and health endpoints
│   ├── chunking/                   # M3 Markdown FSM parser, breadcrumbs, UUID v4 IDs, opt-in H3 coalescing
│   ├── embeddings/                 # M4–M5 EmbeddingPipeline, all-MiniLM-L6-v2 CPU client, deterministic mock
│   ├── ingestion/                  # M9 PDF extractor, table normalizer, staging store, job repo, worker, Exp 5–6 v2/overlap
│   ├── storage/                    # M6 PgVectorStore, RLS connection hooks, Exp 1 FTS & Exp 2 RRF hybrid search
│   ├── reranking/                  # M8/M10/Exp 4 internal CrossEncoderRerankerClient & RerankingRetriever
│   └── evaluation/                 # M7–M10 IR metrics, DB isolation guards, runner, CLI, HTML inspection & dashboard
├── scripts/                        # Ingestion stack start/stop shell scripts + M10 & Exp 1–7 evaluation runners
├── tests/                          # Root unit, security, and integration test suites (M1–M10 & Exp 1–7)
├── eval/
│   ├── datasets/                   # Tracked evaluation benchmarks (kb_eval_v1.json, m9_pdf_eval_v1.json)
│   └── reports/                    # Tracked M7 baseline & curated Exp 1–7 summaries/samples (bulk runs gitignored)
├── docs/
│   ├── README.md                   # Complete documentation index
│   ├── CONTRACTS.md                # Shared Team Contract (v3.0 Locked)
│   ├── ARCHITECTURE.md             # Implemented M1–M10, opt-in Exp 1–7, and proposed stages
│   ├── DECISIONS.md                # Architecture decision records (D-001 through D-005)
│   ├── STATUS.md & CHANGELOG.md    # Milestone tracker, follow-up register, and engineering log
│   ├── design/                     # Subsystem design & operations docs (M5, M6, historical M8, M9)
│   ├── experiments/                # M1 scanner, M7/M8/M10 & Exp 1–7 reports
│   ├── plans/ & specs/             # Approved milestone plans and technical specifications
│   └── reports/                    # Consolidated interactive HTML report (RAG_Retrieval_Optimization_Report.html)
├── data/                           # Local raw Markdown & PDF sample datasets (gitignored)
└── var/                            # Local runtime PIDs, logs, and PDF staging directory (gitignored)
```

---

## Prerequisites and Local Setup

### Prerequisites

- **Python:** `3.10` or newer (developed and verified on Python `3.10.12`).
- **Docker & Docker Compose:** Required for local PostgreSQL 16 + `pgvector` containers.
- **Model weights:** `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` are downloaded from HuggingFace on first online load, or loaded offline from the local HuggingFace cache when `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` is set.

### Step-by-Step Setup

1. **Clone the repository and create a virtual environment:**

   ```bash
   git clone <repository-url>
   cd Rag-pipeline-Customer-Support
   python3 -m venv .venv
   source .venv/bin/activate
   # Runtime dependencies (API, worker, embeddings, reranker, pgvector client):
   pip install -r requirements.txt
   # Or, to also install pytest for running the repository test suite:
   pip install -r requirements-dev.txt
   ```

2. **Create a local `.env` from the template and configure service secrets:**

   ```bash
   cp .env.example .env
   ```

   Configure the two independent service credentials in `.env` (never commit `.env` or reuse someone else's secrets):
   - **Backend HMAC ingestion (`/v1/ingestion/*`):** Set `RAG_API_INTERNAL_SERVICE_KEY=<shared-hmac-secret>` matching Backend's `INTERNAL_SERVICE_KEY` (keep `RAG_API_ALLOWED_INTERNAL_SERVICES=agentic-backend`).
   - **Orchestrator Bearer retrieval (`POST /v1/kb/retrieve`):** Set `RAG_API_SERVICE_TOKEN=<shared-bearer-token>` matching the LangGraph orchestrator's `RAG_SERVICE_TOKEN` (alongside `RAG_BASE_URL=http://127.0.0.1:8004` in the orchestrator `.env`).
   - *Note:* `./scripts/start-ingestion.sh` automatically reads `.env` (generating ephemeral `0600` runtime secrets only if those two variables are left unset). Manual `uvicorn` / `python -m src.rag.ingestion.worker` invocations read shell environment variables directly, so you must load `.env` into your shell first (`set -a && source .env && set +a`).

3. **First-time HuggingFace model setup (required on a fresh clone):**

   Both `sentence-transformers/all-MiniLM-L6-v2` (384-d embeddings) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker) are pre-warmed at FastAPI startup (`create_app()`), and the ingestion worker loads `all-MiniLM-L6-v2`. Because `.env.example` sets `RAG_INGESTION_LOCAL_FILES_ONLY=true` and `scripts/start-ingestion.sh` defaults `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, **first-time startup on a machine without pre-cached HuggingFace weights will fail unless the models are downloaded once online first:**

   ```bash
   # One-time online startup (or run this once after fresh clone to populate ~/.cache/huggingface/):
   HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 RAG_INGESTION_LOCAL_FILES_ONLY=false RAG_RERANKER_LOCAL_FILES_ONLY=false ./scripts/start-ingestion.sh
   ./scripts/stop-ingestion.sh
   ```

   After both models are cached locally in HuggingFace's cache, switch back to offline-safe mode (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `RAG_INGESTION_LOCAL_FILES_ONLY=true` in `.env`, which is already the default in `.env.example` and `scripts/start-ingestion.sh`).

4. **Start the isolated PostgreSQL + `pgvector` containers you need:**

   - **Active Ingestion & Retrieval DB (`127.0.0.1:5435`, `rag_ingestion_db`):** Used by both Backend ingestion (`/v1/ingestion/*`, worker) and Orchestrator retrieval (`POST /v1/kb/retrieve`). Managed automatically by `./scripts/start-ingestion.sh`, or manually via:

     ```bash
     docker compose -f docker/docker-compose.ingestion-db.yml up -d
     docker compose -f docker/docker-compose.ingestion-db.yml ps
     ```

   - **Older M6/M7 Evaluation DB (`127.0.0.1:5434`, `rag_storage_db`):** Isolated offline evaluation/baseline database only (never used by the port `8004` integration API):

     ```bash
     docker compose -f docker/docker-compose.rag-db.yml up -d
     docker compose -f docker/docker-compose.rag-db.yml ps
     ```

   - **Exp 1–7 Isolated Test DB (`127.0.0.1:5436`, `rag_fts_test_db`):**

     ```bash
     docker compose -f docker/docker-compose.exp1-fts-db.yml up -d
     ```

   > **Port Isolation:** Use **`5435` (`rag_ingestion_db`)** and API port **`8004`** for all Backend and Orchestrator integration work. Port **`5434` (`rag_storage_db`)** is strictly for frozen M6/M7 evaluation baselines, `5433` is reserved for the Backend service DB, and `5432` is host PostgreSQL.

---

## Configuration

All configuration is driven by environment variables (see [.env.example](.env.example)). Never store real secrets in `.env.example` or Git.

### Core & Required Settings

| Variable | Safe Default | Purpose |
|---|---|---|
| `RAG_POSTGRES_HOST` / `PORT` / `DB` / `USER` / `PASSWORD` | `localhost` / `5434` / `rag_storage_db` / `postgres` / `postgres` | M6/M7 evaluation database connection (overridable via `RAG_DATABASE_URL`). |
| `RAG_INGESTION_POSTGRES_HOST` / `PORT` / `DB` / `USER` / `PASSWORD` | `localhost` / `5435` / `rag_ingestion_db` / `postgres` / `postgres` | Isolated M9 ingestion database connection (overridable via `RAG_INGESTION_DATABASE_URL`). |
| `RAG_INGESTION_STAGING_DIR` | `./var/rag_ingestion_staging` | Local directory for UUID-keyed staged PDFs (`0700` dir / `0600` files). |
| `RAG_INGESTION_MAX_FILE_BYTES` | `26214400` (`25 MiB`) | Maximum uploaded PDF size enforced while streaming. |
| `RAG_INGESTION_LOCAL_FILES_ONLY` | `true` | Restricts HuggingFace embedding model loading inside the worker to local cache. |
| `RAG_API_ENV` | `production` | `production` disables Swagger/ReDoc and enforces auth; `development` enables `/docs`, `/redoc`, `/openapi.json`. |
| `RAG_API_AUTH_REQUIRED` | `true` | Fails closed outside `development`; requires `RAG_API_INTERNAL_SERVICE_KEY` or `RAG_API_SERVICE_TOKEN`. |
| `RAG_API_INTERNAL_SERVICE_KEY` | *unset (placeholder commented)* | Shared HMAC-SHA256 key (`INTERNAL_SERVICE_KEY` alias accepted) for `/v1/ingestion/*`. |
| `RAG_API_SERVICE_TOKEN` | *unset (placeholder commented)* | Bearer service token required for Orchestrator `POST /v1/kb/retrieve` integration. |
| `RAG_API_HOST` / `RAG_API_PORT` | `127.0.0.1` / `8004` | Bind host and port for the FastAPI ingestion service (`8000` is reserved for Backend). |
| `RAG_API_STARTUP_TIMEOUT_SECONDS` | `120` | Host `start-ingestion.sh` readiness wait budget (`5..600` seconds) for first-time model initialization. |
| `RAG_RERANKER_ENABLED` | `true` | Enables `CrossEncoderRerankerClient` (`cross-encoder/ms-marco-MiniLM-L-6-v2` on `cpu`, `max_length=512`, `batch_size=32`). |
| `RAG_RERANKER_CANDIDATE_K` | `20` | Default Stage-1 candidate pool passed to the cross-encoder reranker (`max_candidates=50`). |
| `RAG_RERANKER_FALLBACK_ON_ERROR` | `false` | Fail-closed default (Decision A); raises on reranker validation/runtime errors instead of silently degrading. |

### Optional / Experimental Settings (Experiments 4–6)

Production defaults remain backward-compatible until explicitly promoted:

| Variable | Default | Purpose |
|---|---|---|
| `RAG_RERANKER_LENGTH_BUCKET_BATCHING` | `true` | Lossless Exp 4 optimization: sorts pairs by token length before mini-batching and restores original order. |
| `RAG_RERANKER_DYNAMIC_QUANTIZATION` | `false` | Opt-in Exp 4 CPU dynamic INT8 quantization (`torch.qint8`); trades small logit drift for lower latency. |
| `RAG_INGESTION_STRUCTURE_AWARE_V2` | `false` | Opt-in Exp 5 PDF Level-1 structure-aware chunking (cross-page continuity, pre-table stub removal, hierarchical headings). |
| `RAG_INGESTION_PROSE_OVERLAP_TOKENS` | `0` | Opt-in Exp 6 Level-2 bounded WordPiece sliding-window overlap on prose sections exceeding the window (`0` on tables). |
| `RAG_INGESTION_LEVEL2_WINDOW_TOKENS` | *unset (`None`)* | Optional Exp 6 Level-2 prose token window ceiling (`<= embed_max_tokens`, e.g., `256`). |

---

## Running the Project

### Quick Start: Docker Compose Deployment (`docker-compose.yml`)

Run the containerized PostgreSQL + `pgvector` DB (`5435`), FastAPI API (`8004`), and background ingestion worker (`src.rag.ingestion.worker`) cleanly using [Dockerfile](Dockerfile) and [docker-compose.yml](docker-compose.yml) (see [docs/design/11-docker-deployment.md](docs/design/11-docker-deployment.md)):

```bash
# Stop any host-based ingestion processes/DB first if ports 5435/8004 are in use:
./scripts/stop-ingestion.sh

# Build image and start rag-postgres, rag-api (8004), and rag-worker:
docker compose up --build -d

# Stop stack cleanly while preserving rag_ingestion_pgvector_data and rag_hf_cache volumes:
docker compose down
```

- First startup defaults to `RAG_DOCKER_LOCAL_FILES_ONLY=false` so `rag-api` downloads both HuggingFace models into the persistent `rag_hf_cache` volume within `start_period: 180s`; subsequent restarts reuse cached weights (and optionally accept `RAG_DOCKER_LOCAL_FILES_ONLY=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`).

### Quick Start: Host-Based Stack (`scripts/start-ingestion.sh`)

Start the isolated integration database (`127.0.0.1:5435`, `rag_ingestion_db`), FastAPI API (`127.0.0.1:8004`), and background worker in one command:

```bash
./scripts/start-ingestion.sh
```

- **Environment loading & secrets:** `start-ingestion.sh` checks explicit shell overrides first, then loads `$RAG_INGESTION_ENV_FILE`, `.env.ingestion`, or `.env` (via its internal `_load_env_file_safe` parser). If `RAG_API_INTERNAL_SERVICE_KEY` (or `INTERNAL_SERVICE_KEY`) or `RAG_API_SERVICE_TOKEN` is unset, it generates ephemeral `0600` credentials under `var/rag_ingestion_runtime/` (`internal_service.key` and `api_service.token`) without printing them, exports them only to the API process, and explicitly unsets them (`env -u`) when launching the background worker.
- **Enable Swagger UI locally** (keeps HMAC and Bearer authentication mandatory):
  ```bash
  RAG_API_ENV=development RAG_API_AUTH_REQUIRED=true ./scripts/start-ingestion.sh
  ```
  Swagger UI is then available at `http://127.0.0.1:8004/docs` (alongside `/redoc` and `/openapi.json`). In default `production` mode, Swagger/OpenAPI routes are disabled.
- **Stop only the port `5435` / `8004` integration stack** (never touches M7 port `5434`):
  ```bash
  ./scripts/stop-ingestion.sh
  ```

### Manual Startup (API + Worker)

Because Python processes read `os.environ` directly (`python-dotenv` is not used), load your `.env` into the shell first (or export both secrets explicitly) before launching the worker and `uvicorn`:

```bash
# 1. Start the port 5435 PostgreSQL + pgvector container (initializes schema via docker/init-ingestion-db.sql)
docker compose -f docker/docker-compose.ingestion-db.yml up -d

# 2. Load .env into your shell (contains port 5435 defaults, secrets, and local-cache settings)
set -a
source .env
set +a

# Optional explicit overrides (set both keys if not defined in .env):
export RAG_API_ENV=development
export RAG_API_AUTH_REQUIRED=true
export RAG_API_INTERNAL_SERVICE_KEY="<your-hmac-shared-secret>"   # Backend /v1/ingestion/*
export RAG_API_SERVICE_TOKEN="<your-bearer-service-token>"        # Orchestrator POST /v1/kb/retrieve
# Ensure offline flags after models have been cached once online:
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 3. Terminal 1: background worker (connects to port 5435; does not need API secrets)
.venv/bin/python3 -m src.rag.ingestion.worker

# 4. Terminal 2: FastAPI service on port 8004 (serves /v1/ingestion/* and /v1/kb/retrieve)
.venv/bin/uvicorn src.rag.api.app:create_app --factory --host 127.0.0.1 --port 8004
```

### Health & Readiness Checks

```bash
curl -s http://127.0.0.1:8004/health/live
# {"status":"alive"}

curl -s http://127.0.0.1:8004/health/ready
# {"status":"ready","db":"ok","staging_writable":true}
```

`/health/ready` verifies both PostgreSQL pool connectivity (`SELECT 1` on port `5435`) and staging directory writability, returning `503 SERVICE_UNAVAILABLE` if either dependency fails.

### Service Integration Configuration Summary

- **Backend -> RAG (`/v1/ingestion/*` on `http://127.0.0.1:8004`):**
  - Configure matching HMAC shared secrets (`INTERNAL_SERVICE_KEY` in Backend = `RAG_API_INTERNAL_SERVICE_KEY` in RAG) and `RAG_API_ALLOWED_INTERNAL_SERVICES=agentic-backend`.
  - Backend sends `X-Service-Id: agentic-backend`, `X-Timestamp`, `X-Request-ID` (lowercase UUIDv4), `X-Service-Signature` (`HMAC-SHA256` over `{service_id}:{timestamp}:{request_id}:{METHOD}:{path}:{sha256(raw_body)}`), and trusted caller headers (`X-Org-ID`, `X-Actor-ID`, `X-Permissions`, `X-Authorized-Tiers`).
- **Orchestrator -> RAG (`POST /v1/kb/retrieve` on `http://127.0.0.1:8004`):**
  - Configure Orchestrator `.env` with `RAG_BASE_URL=http://127.0.0.1:8004` and `RAG_SERVICE_TOKEN` equal to RAG's `RAG_API_SERVICE_TOKEN`.
  - Orchestrator sends `Authorization: Bearer <RAG_SERVICE_TOKEN>`, `X-Org-ID`, `X-Authorized-Tiers` (`public`, `internal_staff`, `admin_only`), and JSON `{"query": "...", "limit": 5}`.

---

## API Reference

The HTTP service (`src/rag/api/`) serves two separated internal authentication tracks on port `8004`:
- **Backend Document Ingestion (`/v1/ingestion/*`):** HMAC-SHA256 service auth + trusted tenant/actor/RBAC headers.
- **Orchestrator Knowledge Retrieval (`POST /v1/kb/retrieve`):** Bearer `RAG_API_SERVICE_TOKEN` auth + `X-Org-ID` and `X-Authorized-Tiers`, backed by the shared port-`5435` ingestion database (`384`-d `all-MiniLM-L6-v2` + `CrossEncoderRerankerClient`) and aligned with [docs/CONTRACTS.md](docs/CONTRACTS.md) §5.

### Authentication & Trusted Caller Context

1. **Orchestrator Retrieval Auth (`POST /v1/kb/retrieve`):**
   - `Authorization: Bearer <RAG_API_SERVICE_TOKEN>` (or `X-Internal-Service-Token`, verified via constant-time `verify_service_auth()`).
   - `X-Org-ID`: Required canonical UUID tenant identifier.
   - `X-Authorized-Tiers`: Required comma-separated tier ceiling (`public`, `internal_staff`, `admin_only`).
2. **Backend Ingestion Auth (`/v1/ingestion/*` — HMAC-SHA256):** `X-Service-Id: agentic-backend`, `X-Timestamp` (Unix epoch seconds within 60s skew), `X-Request-ID` (lowercase UUIDv4), and `X-Service-Signature` (lowercase hex HMAC-SHA256 over `{service_id}:{timestamp}:{request_id}:{METHOD}:{path}:{sha256(raw_body)}`, single-use `(service_id, request_id)` replay key with 120s TTL backed by PostgreSQL `hmac_replay_cache`, fail-closed `503` if unavailable), plus trusted headers (`X-Org-ID`, `X-Actor-ID`, `X-Permissions`, `X-Authorized-Tiers`) *(forwarded by the authenticated backend, never accepted from end-user browsers)*.

Errors follow the canonical Contract §3 JSON envelope: `{"error": {"code": "...", "message": "...", "details": null}}`.

### Implemented Endpoints (`http://127.0.0.1:8004`)

| Method & Path | Purpose | Request Inputs | Success Response |
|---|---|---|---|
| `POST /v1/kb/retrieve` | Execute SQL-prefiltered, reranked KB retrieval for Orchestrator (`Bearer RAG_API_SERVICE_TOKEN` + `X-Org-ID` + `X-Authorized-Tiers`) | JSON: `{"query": "<1..4096 chars, <=256 WP tokens>", "limit": 5}` (`1..50`) | `200 OK` (`KBRetrieveResponse`: `{"results": [...]}` matching Contract §5) |
| `POST /v1/ingestion/documents` | Validate, stage PDF, and enqueue async ingestion job | `multipart/form-data`: `file` (`.pdf`, `%PDF-`, `<= 25 MiB`), `title`, `access_level` (`public` \| `internal_staff` \| `admin_only`), optional `document_id` (canonical UUID), `replace_existing` (`bool`), `category`, `source`; optional `Idempotency-Key` header | `202 Accepted` (`UploadAcceptedResponse`: `job_id`, `document_id`, `org_id`, `actor_id`, `title`, `access_level`, `status`, `idempotency_replayed`, `created_at`) |
| `GET /v1/ingestion/documents` | List tenant-scoped documents filtered by caller tiers | Query params: optional `access_level`, `status`, `limit` (`1..100`), `offset` (`>= 0`) | `200 OK` (`DocumentListResponse`: `items`, `total`, `limit`, `offset`) |
| `GET /v1/ingestion/jobs/{job_id}` | Inspect tenant- and tier-scoped job status | Path param: `job_id` (canonical UUID) | `200 OK` (`JobStatusResponse`: status, `actor_id`, counts, `attempt_count`, `page_count`, `chunk_count`, error fields, timestamps) |
| `GET /v1/ingestion/documents/{document_id}` | Inspect active chunk count and latest job summary | Path param: `document_id` (canonical UUID) | `200 OK` (`DocumentStatusResponse`: `exists_in_index`, `active_chunk_count`, `title`, `access_level`, `latest_job`) |
| `DELETE /v1/ingestion/documents/{document_id}` | Delete all indexed chunks for a document (blocked with `409` if `queued`/`processing` job exists) | Path param: `document_id` (canonical UUID); requires `kb.delete` or `*` | `200 OK` (`DocumentDeleteResponse`: `document_id`, `org_id`, `deleted_chunks`, `status: "deleted"`) |
| `GET /health/live` | Process liveness probe (no auth required) | None | `200 OK` (`{"status": "alive"}`) |
| `GET /health/ready` | DB pool & staging writability probe (no auth required) | None | `200 OK` or `503 SERVICE_UNAVAILABLE` |

---

## Retrieval Optimization and Experiments

### Milestone Progression (`M1–M10`)

- **M1 (Dataset Reconnaissance):** Built standard-library corpus scanner (`docs/experiments/m1_recon_scanner.py`) for metadata, duplicates, and PII safety ([DATASET_RECON.md](docs/DATASET_RECON.md)).
- **M2–M3 (Markdown Chunking):** Implemented frontmatter validation, FSM Markdown parsing, table preservation, and breadcrumbs ([SPEC-02](docs/specs/SPEC-02-chunking.md)).
- **M4–M5 (Embeddings):** Implemented `BaseEmbeddingClient`, deterministic mock client, `EmbeddingPipeline`, and local CPU `all-MiniLM-L6-v2` inference ([05-real-embedding-inference.md](docs/design/05-real-embedding-inference.md)).
- **M6 (Storage & RLS):** Added `PgVectorStore`, `docker/docker-compose.rag-db.yml` (`5434`), SQL prefiltering, and `app_user` RLS ([06-database-pgvector-storage.md](docs/design/06-database-pgvector-storage.md)).
- **M7 (Evaluation & Baseline):** Built `src/rag/evaluation/`, `kb_eval_v1.json` (28 quality + 15 security cases), and tracked baseline artifacts (`eval/reports/m7_baseline/`).
- **M8 (Cross-Encoder Reranking):** Added two-stage `ms-marco-MiniLM-L-6-v2` reranking (`Top-5` vs `Top-7` analysis, inspection UI).
- **M9 (PDF Ingestion Pipeline & API):** Built `src/rag/api/`, `src/rag/ingestion/`, `5435` DB, and Option A atomic worker.
- **M10 (Live PDF Validation & Internal Consolidation):** Authored `m9_pdf_eval_v1.json` (22 quality + 14 security cases), built the executive dashboard (`src/rag/evaluation/dashboard.py`), and consolidated cross-encoder reranking in-process under `src/rag/reranking/` (`D-005`), retiring `services/reranking-service/` with `0.000000000000` score delta.

### Retrieval & Chunking Optimization (`Experiments 1–7`, Isolated Port `5436`)

Seven structured experiments evaluated Stage-1 recall, reranking latency, and chunk quality on isolated port-`5436` copies without altering production defaults:

1. **Exp 1 ([PostgreSQL FTS](docs/experiments/11-exp1-postgresql-fts-evaluation.md)):** Added opt-in `idx_kb_fts_en` GIN expression index (zero schema column changes) and `PgVectorStore.query_lexical()`, recovering dense exact-match misses (`EVAL-ORGB-011`: Dense miss -> FTS Rank `#1`).
2. **Exp 2 ([Reciprocal Rank Fusion](docs/experiments/12-exp2-rrf-evaluation.md)):** Added `PgVectorStore.query_hybrid()` and `reciprocal_rank_fusion()`, finding `k_rrf = 20` (`1:1` dense/lexical weights) gives `100%` Stage-1 recall at `@20` on M7 and `0` weak cases at `@5` on M10.
3. **Exp 3 ([`candidate_k` Sweep](docs/experiments/13-exp3-candidate-k-evaluation.md)):** Swept `candidate_k ∈ {10, 15, 20, 30, 40, 50}`, showing RRF `candidate_k = 10` (`15` conservative buffer) cuts rerank p50 by `-45.9%` to `-58.4%` vs Dense `k = 20` without losing top-5 recall.
4. **Exp 4 ([Reranker Latency Optimization](docs/experiments/14-exp4-reranker-latency-optimization.md)):** Eliminated duplicate pair tokenization (`_build_pretokenized_pair_batch`) and added order-preserving `length_bucket_batching` (`batch_size = 8` recommended), cutting `rerank_p50` by `-35.8%` (M7 `k=15`) and `-16.2%` (M10 `k=15`) with `0` Top-1/Top-5 rank swaps.
5. **Exp 5 ([Structure-Aware Chunking](docs/experiments/15-exp5-structure-aware-chunking.md)):** Added opt-in `coalesce_small_h3=True` for Markdown and `structure_aware_v2=True` for PDFs (`overlap = 0`), removing sub-`60`-WP fragments in M7 (`113 -> 99` chunks) and healing cross-page breaks in M10 (`71 -> 52` chunks, resolving `M10-ORGA-011`).
6. **Exp 6 ([PDF Level-2 WordPiece Overlap](docs/experiments/16-exp6-pdf-overlap-optimization.md)):** Evaluated `0, 50, 80, 100` WP overlap; on M10 PDFs (`max = 255 <= 256` WP), `level2_window_tokens = 256` avoids unnecessary splits (`51` chunks, lowest duplicate rate `0.0273`), while `prose_overlap_tokens = 50` provides defensive continuity only if future PDF sections exceed `256` WP.
7. **Exp 7 ([Combined Phase C Validation](docs/experiments/17-exp7-combined-validation.md)):** Validated the combined pipeline (`Phase B chunking + RRF k_rrf=20 1:1 + candidate_k=10/15 + opt_fp32_bs8`) end-to-end against dense controls and preserved baselines. See the full interactive HTML visual report in [docs/reports/RAG_Retrieval_Optimization_Report.html](docs/reports/RAG_Retrieval_Optimization_Report.html).

#### Verified End-to-End Comparison (`127.0.0.1:5436`, Read-Only)

| Corpus | Pipeline Variant | Chunks | HR@1 | HR@5 | Rec@5 | MRR@5 | nDCG@5 | Dup5 | Total p50 | Security |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M7 Markdown** (`28` queries) | `orig_dense_s1` *(M7 Baseline)* | `113` | `0.6071` | `0.8571` | `0.7798` | `0.6976` | `0.6922` | `0.0000` | `18.77 ms` | `15/15` |
| **M7 Markdown** (`28` queries) | `orig_dense_ce_k20_base` *(M8 Anchor)* | `113` | `0.7143` | `0.9286` | `0.8512` | `0.8095` | `0.7936` | `0.0000` | `569.73 ms` | `15/15` |
| **M7 Markdown** (`28` queries) | **`combined_rrf_k10_opt`** *(Exp 7 Winner)* | **`99`** | **`0.7500`** | **`1.0000`** | **`0.9405`** | **`0.8512`** | **`0.8478`** | `0.0214` | **`214.77 ms`** | `15/15` |
| **M10 PDFs** (`22` queries) | `orig_dense_s1` *(M10 Baseline)* | `71` | `0.8182` | `1.0000` | `0.9545` | `0.9015` | `0.8261` | `0.0818` | `19.69 ms` | `14/14` |
| **M10 PDFs** (`22` queries) | `orig_dense_ce_k20_base` *(Stage 6C Anchor)* | `71` | `0.9545` | `1.0000` | `0.9773` | `0.9773` | **`0.9518`** | `0.0545` | `569.82 ms` | `14/14` |
| **M10 PDFs** (`22` queries) | **`combined_rrf_k10_opt`** *(Exp 7 Winner)* | **`51`** | **`0.9545`** | **`1.0000`** | **`1.0000`** | **`0.9773`** | `0.9394` | **`0.0273`** | **`295.01 ms`** | `14/14` |

**Honest Trade-Offs & Default Policy:**
- M10 `nDCG@5` shifted slightly (`0.9518 -> 0.9394`) because 3 Top-5 pairs swapped rank order between grade-1 prose and grade-2 tables while retaining `Rec@5 = 1.0000`.
- `7` non-adjacent multi-section queries remain weak on the M7 Markdown corpus.
- **Unchanged production defaults:** `query_similar()` (dense-only), `candidate_k=20`, `batch_size=32`, `dynamic_quantization=False`, `coalesce_small_h3=False`, `structure_aware_v2=False`, and `prose_overlap_tokens=0` remain the active defaults pending explicit promotion approval.

---

## Security and Multi-Tenancy

Security boundaries follow [AGENTS.md](AGENTS.md), [DECISIONS.md](docs/DECISIONS.md) (`D-003`), and [CONTRACTS.md](docs/CONTRACTS.md):

- **Trusted Context Only (Never Frontend-Supplied):** `org_id` and `authorized_tiers` / `X-Caller-Permissions` must originate from verified backend authentication context (`GET /auth/me` or internal gateway headers), never from query strings, filenames, document text, or LLM outputs.
- **Role-to-Access-Tier Matrix:**
  - `End_Customer` -> `["public"]`
  - `Support_Agent` -> `["public", "internal_staff"]`
  - `Org_Admin` -> `["public", "internal_staff", "admin_only"]`
- **Fail-Closed Validation:** `validate_storage_uuid_v4()` rejects malformed IDs, SQL injection payloads, booleans, and non-v4 UUIDs before touching PostgreSQL.
- **SQL Prefiltering Before Ranking:** Both `query_similar()` and `query_lexical()` / `query_hybrid()` execute `WHERE org_id = ... AND access_level = ANY(...)` inside PostgreSQL **before** `<=>` / `ts_rank` ordering and `LIMIT`. Post-retrieval filtering in Python is prohibited.
- **PostgreSQL Row-Level Security (RLS):** `knowledge_base_articles` and `ingestion_jobs` enforce `tenant_isolation_policy` bound to transaction-local `app.current_org_id`, cleared on connection pool return (`reset_connection`). Non-superuser `app_user` receives `0` rows when `app.current_org_id` is unset.
- **Untrusted Document Content:** Uploaded PDFs and Markdown files are treated strictly as untrusted data. Regex/FSM parsing, parameterized SQL, and deterministic tokenization ensure embedded SQL directives or prompt-like instructions inside documents cannot alter queries or system state.
- **Security Evaluation (Mode A & Mode B):** Automated tests verify zero cross-tenant leaks, zero unauthorized-tier leaks, query-spoofing resistance, `WHERE` prefiltering before `LIMIT`, and fail-closed `app_user` RLS isolation.

---

## Testing and Evaluation

### Running the Full Test Suite

Install test dependencies first using `pip install -r requirements-dev.txt` (includes `pytest>=9.0.0,<10.0.0` alongside runtime packages), and ensure HuggingFace weights are cached locally before running offline tests.

```bash
# Backend HMAC ingestion + Orchestrator Bearer retrieval API suites (requires port 5435 DB & cached HF weights):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python3 -m pytest tests/test_kb_retrieve.py tests/test_m9_ingestion.py -q

# Full root repository test suite (offline HuggingFace mode):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python3 -m pytest tests/ -q
```

- **Integration API suites (`tests/test_kb_retrieve.py` + `tests/test_m9_ingestion.py`):** **`94 passed, 1 warning`** in `38.78s` (`30` retrieval tests + `64` ingestion/HMAC tests; the single warning is Starlette's upstream `anyio.abc.BlockingPortal` deprecation warning).
- **Full repository suite (`tests/`):** **`494 passed, 4 skipped, 1 warning, 99 subtests passed`** in `70.26s` (`498` total tests collected; `0` failures).
  - The M10 Stage 1–3 suites use a hybrid two-layer design: **Layer A** ephemeral UUID v4 tests always exercise live port-`5435` manifest loading, `app_user` read-only RLS, dataset alignment, and `target_profile="m9_ingestion"` evaluation cleanly on fresh clones or alongside Backend E2E rows; **Layer B** exact-corpus M10 benchmark tests (`test_m10_stage1_ingestion_manifest.py`, `test_m10_stage2_reranking_telemetry.py`, `test_m10_stage3_dataset.py`) run in full when port `5435` holds the exact `5`-document / `71`-chunk v4 M10 benchmark corpus and skip cleanly (`4 skipped`) when the DB is unreachable, empty (fresh clone), or contains non-M10 E2E data.
- Live database and real-model integration tests run against the local Docker containers (`5434`, `5435`, `5436`) and cached HuggingFace models.

### Evaluation CLI & Reproducibility Scripts

```bash
# Offline validation of kb_eval_v1.json against data/raw/ (no DB/model calls)
.venv/bin/python3 -m src.rag.evaluation.cli --validate-only

# Regenerate M7 HTML/CSV/JSON reports offline from saved artifacts
.venv/bin/python3 -m src.rag.evaluation.cli \
  --from-artifacts-dir eval/reports/m7_baseline \
  --output-dir eval/reports/m7_baseline_regen

# Regenerate M10 Executive Dashboard offline from saved M10 artifacts
.venv/bin/python3 -m src.rag.evaluation.dashboard

# Run live M10 or Exp 1–7 read-only evaluations (requires corresponding DBs on 5435 / 5436)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python3 scripts/run_m10_evaluation.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python3 scripts/run_exp7_combined_validation.py
```

---

## Current Implementation Status and Future Work

### Implemented & Verified
- **Core Pipeline (`M1–M10`):** Markdown chunking, CPU `all-MiniLM-L6-v2` embeddings, `pgvector` storage + RLS, Mode A/B evaluation & reporting, internal `CrossEncoderRerankerClient` (`D-005`), asynchronous PDF ingestion FastAPI API + worker (`5435` / `8004`), and live M10 validation.
- **Backend & Orchestrator HTTP Integration (`8004` / `5435`):** Backend HMAC-SHA256 ingestion (`/v1/ingestion/*` with `hmac_replay_cache`, `25 MiB` cap, `actor_id`, canonical UUID support) and Orchestrator Bearer retrieval (`POST /v1/kb/retrieve` with `X-Org-ID` and `X-Authorized-Tiers`).
- **Opt-In Optimizations (`Experiments 1–7`):** PostgreSQL FTS (`query_lexical`), deterministic RRF (`query_hybrid`), valid cutoff filtering (`resolve_valid_eval_cutoffs`), pre-tokenized length-bucketed reranking (`RAG_RERANKER_LENGTH_BUCKET_BATCHING`), opt-in INT8 quantization, Markdown H3 coalescing, and PDF `structure_aware_v2` + Level-2 WordPiece overlap.

### Pending / Future Work *(Not Yet Implemented or Promoted)*
- **Production Default Promotion & `Top-7` Tuning:** Explicit approval to promote the verified Exp 1–7 configuration (`combined_rrf_k10_opt` / `k=15` + Phase B chunking) and `Top-7` default (`M8-FU-02`).
- **Shared Database Migrations:** Promoting `ingestion_jobs` DDL/RLS ([docker/init-ingestion-db.sql](docker/init-ingestion-db.sql)) and `idx_kb_fts_en` ([docker/init-fts-test-db.sql](docker/init-fts-test-db.sql)) into backend Alembic migrations, plus configuring a `BYPASSRLS` / `SECURITY DEFINER` worker role (`SPEC-09` §6.1).
- **Object Storage Staging Backend:** Swapping `LocalStagingStore` behind `BaseStagingStore` (`src/rag/ingestion/file_storage.py`) for S3/MinIO when deploying API and worker across multiple hosts.
- **Scale & Calibration Enhancements:** HNSW/ANN index benchmarking (`M6-FU-02`) as corpus size grows, plus unanswerable query / abstention confidence calibration (`M8-FU-03`).
- **External Team Integration & Demo UI:** Connecting with the separate Backend JWT/Auth service, MCP `retrieve_kb` tool server, LangGraph orchestrator, and optional Demo UI ([Decision D-001](docs/DECISIONS.md)).

---

## Troubleshooting

- **Database port conflict (`5432`, `5433`, `5434`, `5435`, `5436`):** Host PostgreSQL uses `5432` and the team backend DB uses `5433`. Check running containers with `docker ps` and ensure `RAG_INGESTION_POSTGRES_PORT` is `5435` (`start-ingestion.sh` blocks `5434` to protect the M7 DB).
- **API refuses to start or returns `401 UNAUTHORIZED`:** In `RAG_API_ENV=production`, `RAG_API_AUTH_REQUIRED=true` fails closed if neither `RAG_API_INTERNAL_SERVICE_KEY` nor `RAG_API_SERVICE_TOKEN` is set. Either use `./scripts/start-ingestion.sh` (auto-generates `var/rag_ingestion_runtime/internal_service.key`) or export `RAG_API_INTERNAL_SERVICE_KEY` before launching `uvicorn`.
- **HuggingFace network errors in offline mode:** If `HF_HUB_OFFLINE=1` fails because weights were never cached locally, run one online load with `HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0` (and `--no-local-files-only` / `RAG_INGESTION_LOCAL_FILES_ONLY=false`) to populate the local cache, then switch back to offline mode.
- **Ingestion API or worker won't start / stale PID files:** Inspect `var/rag_ingestion_runtime/logs/api.log`, `var/rag_ingestion_runtime/logs/worker.log`, and `docker logs --tail 50 rag_ingestion_pgvector_db`, then run `./scripts/stop-ingestion.sh` before `./scripts/start-ingestion.sh`.
- **`/docs` returns `404`:** Swagger/ReDoc are intentionally disabled when `RAG_API_ENV=production`. Restart with `RAG_API_ENV=development RAG_API_AUTH_REQUIRED=true ./scripts/start-ingestion.sh`.

---

## Contributing and Development Notes

1. **Read repository instructions first:** Review [AGENTS.md](AGENTS.md), [docs/CONTRACTS.md](docs/CONTRACTS.md), and [docs/DECISIONS.md](docs/DECISIONS.md) before proposing changes—especially the non-negotiable tenant/tier security invariants.
2. **Keep milestones bounded and documented:** Record architectural decisions in `docs/DECISIONS.md`, milestone status in [docs/STATUS.md](docs/STATUS.md), and changes in [docs/CHANGELOG.md](docs/CHANGELOG.md).
3. **Never stage raw data or local runtime state:** `data/raw/`, `data/pdf_samples/`, `.env`, `.venv/`, `var/`, and bulk per-run `eval/reports/` outputs are gitignored; stage explicit file paths rather than `git add -A`.
4. **Further Documentation:** Start at [docs/README.md](docs/README.md) for the full index of plans, technical specs (`SPEC-01`–`SPEC-09`), design docs, and experiment reports.
