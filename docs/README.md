# RAG Knowledge Base & Evaluation Documentation

This is the main documentation hub for the **RAG Knowledge Base** subsystem of the **Multi-Tenant B2B Customer Support AI** project.

It provides a current architectural overview, technology inventory, multi-tenant security model, repository map, developer setup and reproduction instructions, Milestone M7–M10 and Experiments 1–7 evaluation summaries, and a complete index of plans, specifications, designs, experiments, and test suites for Milestones **M1 through M10** and **Experiments 1 through 7**.

---

## 1. Project Overview

This repository develops an independently testable, security-first **Retrieval-Augmented Generation (RAG) knowledge-base pipeline** for a multi-tenant B2B customer support platform. In a shared multi-tenant environment, each organization's knowledge base contains documents with strict visibility rules (`public`, `internal_staff`, `admin_only`), requiring zero cross-tenant leakage and strict role-based tier enforcement before ranking.

**Implemented responsibilities in this repository:**
- **Dataset Reconnaissance (M1):** Deterministic corpus inspection, metadata/PII/quality checks, and baseline readiness criteria.
- **Section-Aware Document Processing & Chunking (M2–M3):** YAML frontmatter validation, heading-hierarchy parsing, breadcrumb injection, table preservation, and size-bounded Markdown chunking.
- **Tenant-Isolated Embedding Generation (M4–M5):** Model-independent embedding abstractions and in-process CPU inference using `sentence-transformers/all-MiniLM-L6-v2` (384-d) with strict query token limits.
- **PostgreSQL + pgvector Storage & Retrieval (M6):** Transactional document-level chunk replacement, Row-Level Security (RLS) hooks, and SQL-prefiltered exact cosine similarity search (`PgVectorStore.query_similar`).
- **Retrieval Quality & Security Evaluation (M7):** Blind-authored benchmark dataset, dual-granularity IR metrics (`Hit Rate@K`, `Recall@K`, `Precision@K`, `MRR@K`, graded `nDCG@K`), fail-closed DB isolation verification, Mode A/B security evaluation, CLI, and HTML/JSON/CSV reporting.
- **Internal Two-Stage Cross-Encoder Reranking (M8, Consolidated in M10 Stage 6C per `D-005`, optimized in Exp 4):** In-process `CrossEncoderRerankerClient` (`cross-encoder/ms-marco-MiniLM-L-6-v2` on CPU) and `RerankingRetriever` (`src/rag/reranking/`), two-stage evaluation CLI support, single-pass pre-tokenization, order-preserving `length_bucket_batching`, and interactive HTML reranking inspection UI (`eval/reports/m8_reranked/reranking_inspection.html` & `eval/reports/m10_reranked/reranking_inspection.html`). *(The historical M8 standalone `services/reranking-service/` microservice and `HttpRerankerClient` were retired in M10 Stage 6C per [Decision D-005](./DECISIONS.md).)*
- **Independent PDF Document Ingestion Pipeline & API (M9, extended in Exp 5–6):** Standalone FastAPI ingestion endpoints (`src/rag/api/`), UUID-keyed local staging, spatial `pypdf`/`pdfplumber` prose & multi-page table normalization, background `IngestionWorker`, Option A single-transaction atomic commit across `ingestion_jobs` and `PgVectorStore` (`src/rag/ingestion/`, isolated `127.0.0.1:5435/rag_ingestion_db`), plus opt-in `structure_aware_v2` and Level-2 WordPiece prose overlap (`Exp 5–6`).
- **Live M10 PDF Validation & Retrieval/Chunking Optimization (M10 & Exp 1–7):** Live M9 PDF retrieval/reranking evaluation (`scripts/run_m10_evaluation.py`, `eval/datasets/m9_pdf_eval_v1.json`, `src/rag/evaluation/dashboard.py`) and 7 isolated port-`5436` experiments (`scripts/run_exp1_fts_evaluation.py` .. `scripts/run_exp7_combined_validation.py`) covering opt-in PostgreSQL FTS (`query_lexical`), deterministic RRF (`query_hybrid`), `candidate_k` tuning, reranker latency optimization, structure-aware chunking, PDF overlap optimization, combined end-to-end validation, and the consolidated HTML visual report ([RAG_Retrieval_Optimization_Report.html](./reports/RAG_Retrieval_Optimization_Report.html)).

**Current State:** Milestones **M1 through M10** and **Experiments 1 through 7** are complete and verified (`tests/test_m*.py` and `tests/test_exp*.py`), with tracked M7 baseline artifacts in [eval/reports/m7_baseline/](../eval/reports/m7_baseline/), curated Exp 1–7 summary JSON/CSV & representative sample artifacts under `eval/reports/exp*/`, and the consolidated optimization report in [docs/reports/RAG_Retrieval_Optimization_Report.html](./reports/RAG_Retrieval_Optimization_Report.html). Production defaults remain backward-compatible (`dense query_similar()`, `candidate_k=20`, `batch_size=32`, `coalesce_small_h3=False`, `structure_aware_v2=False`, `prose_overlap_tokens=0`) pending explicit promotion approval; cross-track integration with the separate Backend/Auth, MCP, and LangGraph repositories remains external work.

---

## 2. Technology Stack

| Component / Tool              | Version / Configuration in Repo                                                                    | Status              | Notes                                                                                                                            |
| ----------------------------- | -------------------------------------------------------------------------------------------------- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| **Python**                    | `3.10.12` (`>=3.10`)                                                                               | Implemented         | Core runtime across `src/rag/` and `tests/`                                                                                      |
| **PostgreSQL + `pgvector`**   | PostgreSQL 16 (`pgvector/pgvector:pg16`), `pgvector==0.3.6`                                        | Implemented         | Isolated Docker container (`rag_pgvector_db`) on `127.0.0.1:5434`                                                                |
| **DB Drivers & Pooling**      | `psycopg[binary]>=3.1.0,<3.3.0`, `psycopg-pool>=3.1.0,<3.3.0`                                      | Implemented         | Parameterized queries, `register_vector`, connection reset hooks                                                                 |
| **Embedding Framework**       | `sentence-transformers>=3.0.0,<3.4.0`, `transformers>=4.40.0,<4.48.0`, `torch>=2.2.0,<2.6.0` (CPU) | Implemented         | Local in-process CPU inference (`local_files_only=True` supported)                                                               |
| **Embedding Model**           | `sentence-transformers/all-MiniLM-L6-v2` (384-d, `max_seq_length=256`)                             | Implemented         | Unit-normalized dense vectors; locked in [CONTRACTS.md](./CONTRACTS.md) §5                                                       |
| **Similarity Search**         | Exact cosine distance scan (`<=>`, no ANN index)                                                   | Implemented         | Pre-filtered in SQL by `org_id` and `access_level`                                                                               |
| **Testing & CLI**             | `pytest` (`9.2.0`), `unittest`, Python stdlib `argparse` / `csv` / `html`                          | Implemented         | Two-tier offline unit + live DB/model integration suites                                                                         |
| **Cross-Encoder Reranker**    | `sentence-transformers` (`cross-encoder/ms-marco-MiniLM-L-6-v2`), CPU `torch`, `CrossEncoderRerankerClient` | Implemented (M8, Consolidated M10 `D-005`, Opt. Exp 4) | In-process CPU reranker ([src/rag/reranking/](../src/rag/reranking/)); separate HTTP microservice retired per `D-005`                   |
| **PDF Ingestion API & Worker**| `fastapi>=0.115.0`, `uvicorn[standard]`, `pydantic>=2.9.0`, `pypdf`, `pdfplumber`                  | Implemented (M9, Ext. Exp 5–6)    | `src/rag/api/` & `src/rag/ingestion/`; isolated `rag_ingestion_pgvector_db` on `127.0.0.1:5435`                                 |
| **Backend Auth / Gateway**    | `GET /auth/me`, lean HS256 JWTs, RBAC                                                              | External Track      | Owned by Backend/Database repo ([CONTRACTS.md](./CONTRACTS.md)); ingestion API trusts gateway-verified context headers         |
| **MCP & LangGraph**           | Tool server & agent orchestrator                                                                   | External Track      | Separate team repos integrating via `retrieve_kb` contract                                                                       |
| **Hybrid Retrieval & HNSW**   | PostgreSQL FTS (`idx_kb_fts_en`) + deterministic RRF (`query_hybrid`); HNSW (`M6-FU-02`)           | Opt-in (Exp 1–2) / Deferred (HNSW) | Opt-in FTS + RRF verified on port `5436`; production default promotion & HNSW deferred                                           |

---

## 3. Current Architecture & Pipeline Overview

The implemented RAG pipeline executes sequentially through six focused packages under [src/rag/](../src/rag/):

```text
data/raw/*.md (10 M7 docs) & M9 PDFs (src/rag/api/ + src/rag/ingestion/)
  │
  ▼  1. Reconnaissance (M1: docs/experiments/m1_recon_scanner.py)
  │     Corpus inventory, YAML metadata check, quality/PII audit
  ▼  2. Chunking (M3 & Exp 5–6: src/rag/chunking/ -> chunk_document, src/rag/ingestion/)
  │     Frontmatter + UUID v4 validation, FSM section parsing, breadcrumbs; opt-in H3 coalescing / PDF v2 + WP overlap
  ▼  3. Embeddings (M4-M5: src/rag/embeddings/ -> EmbeddingPipeline)
  │     Per-tenant batching, WordPiece <=256 token guard, all-MiniLM-L6-v2 (384-d)
  ▼  4. Vector Storage & FTS (M6 & Exp 1: src/rag/storage/ -> PgVectorStore)
  │     Atomic replace_document_chunks(), B-Tree/pgvector VECTOR(384), opt-in GIN FTS index (idx_kb_fts_en), RLS
  ▼  5. Authorized Retrieval (M6 & Exp 1–2: PgVectorStore.query_similar / query_lexical / query_hybrid)
  │     Pre-filtered exact cosine scan (<=>) and opt-in FTS + deterministic RRF -> Stage-1 candidates
  ▼  6. Internal Cross-Encoder Reranking (M8, M10 D-005 & Exp 4: src/rag/reranking/ -> CrossEncoderRerankerClient)
  │     In-process ms-marco-MiniLM-L-6-v2 (single-pass pre-tokenization, length-bucketed batching) -> KBArticleResult[]
  ▼  7. Evaluation & Reporting (M7–M10 & Exp 3, 7: src/rag/evaluation/ -> cli, runner, reporter, inspection, dashboard)
        Quality metrics (K=1,3,5,7,10,20), latency telemetry, Mode A/B security, HTML/JSON/CSV, Inspection & Dashboard
```

- **Reconnaissance (M1):** Inspects corpus structure and metadata integrity prior to pipeline design ([DATASET_RECON.md](./DATASET_RECON.md)).
- **Chunking (M2–M3, Exp 5–6):** Deterministically splits Markdown by heading boundaries while preserving tables and attaching `[Document: Title > Section]` breadcrumbs; assigns random RFC 4122 UUID v4 `chunk_id`s per [Decision D-004](./DECISIONS.md) ([SPEC-02-chunking.md](./specs/SPEC-02-chunking.md)), with opt-in `coalesce_small_h3` (M3) and PDF `structure_aware_v2` + Level-2 WordPiece overlap (`Exp 5–6`).
- **Embeddings (M4–M5):** Encodes chunks with strict single-tenant batch segregation (`EmbeddingPipeline`) and validates query length against the 256-token WordPiece limit ([05-real-embedding-inference.md](./design/05-real-embedding-inference.md)).
- **Storage & Retrieval (M6, Exp 1–2):** Persists vectors in `knowledge_base_articles` using transactional document replacement and serves exact cosine similarity (`query_similar`), opt-in PostgreSQL FTS (`query_lexical`), and opt-in hybrid RRF (`query_hybrid`) filtered in SQL by `org_id` and authorized `access_level`s ([06-database-pgvector-storage.md](./design/06-database-pgvector-storage.md)).
- **Reranking (M8, Consolidated M10 `D-005`, Exp 4):** Runs `CrossEncoderRerankerClient` in-process via `RerankingRetriever`, preserves Stage-1 `score` and authoritative local metadata while attaching raw cross-encoder logits (`rerank_score`), and fails closed on validation/index errors ([SPEC-08](./specs/SPEC-08-reranking-service.md), [08-reranking-service.md](./design/08-reranking-service.md)).
- **Evaluation (M7–M10, Exp 1–7):** Measures retrieval quality, descriptive latency, and zero-leakage security via `RetrievalEvaluator`, generating machine-readable, HTML, M8/M10 inspection reports, and the M10 executive dashboard ([SPEC-07-retrieval-evaluation.md](./specs/SPEC-07-retrieval-evaluation.md), [08-reranking-evaluation.md](./experiments/08-reranking-evaluation.md), [10-executive-dashboard.md](./experiments/10-executive-dashboard.md)).

> **Integration Scope Note:** This repository delivers the standalone RAG core library, isolated evaluation DB setup, CLI tools, and test suite. Live HTTP/JWT authentication, multi-agent orchestration (LangGraph), and MCP server endpoints are not implemented in this repository.

---

## 4. Multi-Tenant Security Model

Security controls in `src/rag/` enforce [Decision D-003](./DECISIONS.md) and [CONTRACTS.md](./CONTRACTS.md) §5:

### Implemented Protections (RAG & Storage Layer)
- **Fail-Closed Identifier & Tier Validation:** `validate_storage_uuid_v4()` and `PgVectorStore` enforce canonical RFC 4122 UUID v4 format before touching PostgreSQL, rejecting malformed strings, SQLi payloads, empty/unknown tier lists, booleans in numeric parameters, and non-v4 UUIDs.
  - **Contract Placeholder vs. Operational UUID v4 Reconciliation:** [CONTRACTS.md](./CONTRACTS.md) §1 and [docker/init-rag-db.sql](../docker/init-rag-db.sql) retain legacy deterministic placeholder UUIDs (`11111111-1111-1111-1111-111111111111` and `22222222-2222-2222-2222-222222222222`, preserved without modifying shared contracts), whereas the working corpus (`data/raw/`), M3/M6 ingestion tests, and M7 quality/filter evaluations use valid RFC 4122 UUID v4 tenant IDs (`11111111-1111-4111-8111-111111111111` for Org A and `22222222-2222-4222-8222-222222222222` for Org B). Non-v4 Contract §1 placeholders are confined strictly to M7 `validation_rejection` security tests confirming `StorageValidationError`.
- **SQL Prefiltering Before Ranking & `LIMIT`:** `PgVectorStore.query_similar()` executes parameterized SQL constraining `WHERE org_id = %(org_id)s AND access_level = ANY(%(authorized_tiers)s)` strictly prior to cosine distance ordering (`<=>`) and `LIMIT`.
- **Role-to-Tier Authorization Matrix:**
  - `End_Customer`: `["public"]`
  - `Support_Agent`: `["public", "internal_staff"]`
  - `Org_Admin`: `["public", "internal_staff", "admin_only"]`
- **PostgreSQL Row-Level Security (RLS):** `knowledge_base_articles` enforces `tenant_isolation_policy` (`org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid`), set transaction-locally via `set_tenant_session_context()` and cleared on connection pool return (`reset_connection`). Non-superuser `app_user` returns `0` rows when `app.current_org_id` is unset.
- **Single-Tenant Embedding Batches:** `EmbeddingPipeline.embed_chunks()` groups chunks by `org_id` before model calls so tenant texts never mix inside inference batches.
- **Untrusted Data-vs-Control Separation:** Parameterized queries ensure chunk contents or query strings containing SQL/session override directives remain inert text and cannot alter `org_id`, session variables, or `authorized_tiers`.
- **Isolated Evaluation DB Guard:** `verify_isolated_eval_db()` blocks M7 ingestion or stateful probes unless targeting local loopback (`localhost`/`127.0.0.1`/`::1`), port `5434`, and `rag_storage_db` without shared backend tables.
- **Reranking Candidate-Set Integrity (M8, Consolidated M10 `D-005`):** In-process `CrossEncoderRerankerClient` receives `query` + candidate text only (no DB credentials or tenant claims), and `RerankingRetriever` reconstructs final results exclusively from local Stage-1 `KBArticleResult` objects after validating candidate-set bijection and `candidate_k` membership.

### Application-Level Responsibilities (External Backend / Orchestrator Tracks)
- Validating caller JWTs (`HS256`, `GET /auth/me`), resolving verified `(org_id, role, authorized_kb_tiers)` from auth middleware rather than user input, and defending against general LLM prompt injection during downstream answer generation remain the responsibility of the Backend, MCP, and LangGraph services.

---

## 5. Repository Structure

```text
.
├── AGENTS.md                       # Repository engineering and security guidelines
├── README.md                       # Root repository overview
├── requirements.txt                # Bounded Python dependencies (ML, DB drivers, pgvector, httpx)
├── .env.example                    # Environment variable template (no real secrets)
├── docker-compose.yml              # Standalone RAG Docker Compose stack (5435 DB, 8004 API, worker)
├── Dockerfile                      # Multi-stage CPU runtime for API & ingestion worker (non-root appuser)
├── .dockerignore                   # Excludes .env secrets, host .venv, datasets, tests, and var/ state
├── docker/
│   ├── docker-compose.rag-db.yml        # Isolated PostgreSQL 16 + pgvector evaluation DB (127.0.0.1:5434)
│   ├── init-rag-db.sql                  # Schema DDL (a60f22bfa6a3 parity), RLS (b71e33cfa5d2), app_user role
│   ├── docker-compose.ingestion-db.yml  # Isolated PostgreSQL 16 + pgvector ingestion DB (127.0.0.1:5435)
│   ├── init-ingestion-db.sql            # Ingestion schema (KB + ingestion_jobs, constraints, indexes, RLS)
│   ├── docker-compose.exp1-fts-db.yml   # Isolated PostgreSQL 16 + pgvector Exp 1–7 test DB (127.0.0.1:5436)
│   └── init-fts-test-db.sql             # Exp 1–7 schema + GIN FTS index (idx_kb_fts_en) + RLS
├── src/rag/
│   ├── api/                        # M9: FastAPI upload/status/delete/health service, auth, config, errors
│   ├── chunking/                   # M3 & Exp 5: FSM Markdown parser, breadcrumbs, UUID v4 chunking, opt-in H3 coalescing
│   ├── embeddings/                 # M4–M5: Client abstraction, mock & CPU MiniLM-L6-v2 clients, pipeline
│   ├── ingestion/                  # M9 & Exp 5–6: Staging, pypdf/pdfplumber extraction, table chunker, jobs, worker, PDF v2/overlap
│   ├── storage/                    # M6 & Exp 1–2: StorageConfig, pooling/RLS hooks, PgVectorStore, FTS & RRF hybrid
│   ├── reranking/                  # M8, M10 D-005 & Exp 4: RerankerConfig, CrossEncoderRerankerClient, RerankingRetriever
│   └── evaluation/                 # M7–M10 & Exp 3: Dataset validator, IR metrics, DB guards, runner, reporter, inspection, dashboard, CLI
├── scripts/
│   ├── start-ingestion.sh          # M9: Starts port-5435 DB, port-8004 FastAPI API, and background worker
│   ├── stop-ingestion.sh           # M9: Stops M9 API, worker, and port-5435 container cleanly (never touches 5434)
│   ├── run_m10_evaluation.py       # M10: Live M9 PDF baseline vs. internal CrossEncoderRerankerClient evaluation
│   └── run_exp*.py                 # Exp 1–7 isolated port-5436 evaluation & validation runners (8 scripts)
├── tests/                          # M1–M10 & Exp 1–7 root test suites (offline unit + live DB/model suites)
├── data/                           # Local raw/processed/sample PDF dirs (gitignored)
├── eval/
│   ├── datasets/
│   │   ├── kb_eval_v1.json         # Tracked M7/M8 evaluation dataset (28 quality + 15 security cases)
│   │   └── m9_pdf_eval_v1.json     # Tracked M10 PDF evaluation dataset (22 quality + 14 security cases)
│   └── reports/
│       ├── m7_baseline/            # Tracked verified M7 baseline artifacts (JSON, CSV, HTML)
│       └── exp*/                   # Curated Exp 1–7 summary JSON/CSV & representative chunk/query samples (bulk run dirs gitignored)
├── prompts/                        # Workflow prompt templates
└── docs/
    ├── README.md                   # This documentation hub
    ├── PROJECT_CONTEXT.md          # Track boundaries and team roles
    ├── ARCHITECTURE.md             # Implemented M1–M10, opt-in Exp 1–7 & proposed/deferred stages
    ├── CONTRACTS.md                # Shared Team Contract (v3.0 Locked)
    ├── DECISIONS.md                # Accepted architectural decisions (D-001 through D-005)
    ├── STATUS.md                   # Current milestone tracker and follow-up register
    ├── CHANGELOG.md                # Chronological engineering changelog
    ├── DATASET_RECON.md            # M1 reconnaissance methodology and findings
    ├── EVALUATION_PLAN.md          # Core retrieval and security evaluation principles
    ├── contracts/                  # Contract amendment RFCs
    ├── plans/                      # Approved milestone and implementation plans (M1–M9)
    ├── specs/                      # Technical specifications (SPEC-01, 02, 05, 06, 07, 08, 09)
    ├── design/                     # Subsystem architecture and operations docs (M5, M6, M8, M9, M10, Docker 11 & Unified Compose 12)
    ├── experiments/                # Empirical experiment reports (M1, M7, M8, M10, Exp 1–7) & M1 scanner
    └── reports/
        └── RAG_Retrieval_Optimization_Report.html  # Consolidated Exp 1–7 interactive visual report
```

---

## 6. Setup & Reproduction Instructions

### 6.1 Local Python Environment
```bash
git clone https://github.com/akshitchandelGIT/Rag-pipeline-customer-support.git
cd Rag-pipeline-customer-support

python3 -m venv .venv
source .venv/bin/activate
# Runtime dependencies:
pip install -r requirements.txt
# Or, to include pytest for running tests:
pip install -r requirements-dev.txt
```

First-time fresh-clone note: `all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` must be cached locally before running offline mode (`RAG_INGESTION_LOCAL_FILES_ONLY=true` / `HF_HUB_OFFLINE=1`). Run one online startup once before using offline defaults:
```bash
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 RAG_INGESTION_LOCAL_FILES_ONLY=false RAG_RERANKER_LOCAL_FILES_ONLY=false ./scripts/start-ingestion.sh
./scripts/stop-ingestion.sh
```

### 6.2 Isolated PostgreSQL + pgvector Containers (`5434` Evaluation & `5435` Ingestion/Retrieval)
The RAG subsystem uses two completely separate local PostgreSQL 16 + `pgvector` containers bound strictly to loopback interfaces:
- **M6/M7 Evaluation DB (`127.0.0.1:5434`, `rag_storage_db`):** Configured in [docker-compose.rag-db.yml](../docker/docker-compose.rag-db.yml) to avoid colliding with host PostgreSQL (`5432`) or the backend database (`5433`).
- **M9 Ingestion & Orchestrator Retrieval DB (`127.0.0.1:5435`, `rag_ingestion_db`):** Configured in [docker-compose.ingestion-db.yml](../docker/docker-compose.ingestion-db.yml) and managed together with the FastAPI API (`127.0.0.1:8004`) and background worker via [start-ingestion.sh](../scripts/start-ingestion.sh) and [stop-ingestion.sh](../scripts/stop-ingestion.sh). Copy [.env.example](../.env.example) to `.env` and set `RAG_API_INTERNAL_SERVICE_KEY` (Backend HMAC) and `RAG_API_SERVICE_TOKEN` (Orchestrator Bearer):

```bash
cp .env.example .env

# M6/M7 isolated evaluation DB (port 5434)
docker compose -f docker/docker-compose.rag-db.yml up -d
docker compose -f docker/docker-compose.rag-db.yml ps

# M9/Integration isolated stack (port 5435 DB + port 8004 API + background worker)
./scripts/start-ingestion.sh
# Use RAG_API_ENV=development RAG_API_AUTH_REQUIRED=true ./scripts/start-ingestion.sh for local Swagger (/docs)
./scripts/stop-ingestion.sh
```
*(If launching `uvicorn` and `src.rag.ingestion.worker` manually instead of `./scripts/start-ingestion.sh`, source `.env` first via `set -a && source .env && set +a`.)*

### 6.3 Running Tests & Dataset Validation
```bash
# Integration API tests (Backend HMAC ingestion + Orchestrator Bearer retrieval; requires pytest from requirements-dev.txt)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python3 -m pytest tests/test_kb_retrieve.py tests/test_m9_ingestion.py -q

# Run the complete root repository regression suite (live M10 port-5435 manifest tests require
# the 5-PDF/71-chunk v4 M10 corpus on port 5435 and skip when port 5435 is stopped)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python3 -m pytest tests/ -q

# Offline schema & corpus-manifest validation for kb_eval_v1.json (no DB/model calls)
.venv/bin/python3 -m src.rag.evaluation.cli --validate-only
```

### 6.4 Reproducing Milestone M7 Evaluation
All M7 CLI writes (`--ingest`) and stateful Mode B tests enforce `verify_isolated_eval_db()` and abort immediately unless connected to `localhost`/`127.0.0.1` on port `5434` (`rag_storage_db`) without backend tables.

```bash
# Read-only quality + Mode A security evaluation & artifact export (assumes corpus already ingested)
.venv/bin/python3 -m src.rag.evaluation.cli \
  --dataset eval/datasets/kb_eval_v1.json \
  --data-dir data/raw \
  --mode all \
  --output-dir eval/reports/m7_baseline \
  --experiment-id m7-baseline-v1

# Pure offline artifact regeneration (HTML/CSV/JSON) from saved reports — zero DB contact
.venv/bin/python3 -m src.rag.evaluation.cli \
  --from-artifacts-dir eval/reports/m7_baseline \
  --output-dir eval/reports/m7_baseline_regen

# Isolated stateful Mode B DB security probes (SQL prefilter, app_user RLS, content injection)
.venv/bin/python3 -m pytest tests/test_m7_evaluation.py -k mode_b -v
```

### 6.5 Running Internal Reranking, M10 Evaluation & Experiments 1–7
- **M8/M10 Internal Reranking & Dashboard:** Cross-encoder reranking executes in-process via `CrossEncoderRerankerClient` (`D-005`; see [08-reranking-service.md](./design/08-reranking-service.md) for the historical M8 design record and [10-executive-dashboard.md](./experiments/10-executive-dashboard.md) to regenerate `eval/reports/m10_executive_dashboard.html` via `.venv/bin/python3 -m src.rag.evaluation.dashboard`).
- **Experiments 1–7 (Isolated Port `5436`):** Start `docker compose -f docker/docker-compose.exp1-fts-db.yml up -d` and execute the targeted runners in `scripts/run_exp1_fts_evaluation.py` through `scripts/run_exp7_combined_validation.py` (ports `5434` and `5435` remain untouched).

---

## 7. Retrieval & Security Evaluation Summary (M7 Baseline)

Milestone M7 established a reproducible baseline using [kb_eval_v1.json](../eval/datasets/kb_eval_v1.json) (`28` blind-authored quality cases covering **10/10** documents and **45/113** chunks across both tenants and all role profiles, plus `15` security cases).

| Cutoff $K$ | Chunk HR | Chunk Recall | Chunk Precision | Chunk MRR | Chunk nDCG | Doc HR (deduped) |  Doc MRR |
| ---------: | -------: | -----------: | --------------: | --------: | ---------: | ---------------: | -------: |
|     **@1** | `0.6071` |     `0.4464` |        `0.6071` |  `0.6071` |   `0.6071` |         `1.0000` | `1.0000` |
|     **@3** | `0.8214` |     `0.6667` |        `0.3333` |  `0.6905` |   `0.6338` |         `1.0000` | `1.0000` |
|     **@5** | `0.8571` |     `0.7679` |        `0.2429` |  `0.6976` |   `0.6836` |         `1.0000` | `1.0000` |
|    **@10** | `0.9643` |     `0.9464` |        `0.1536` |  `0.7125` |   `0.7488` |         `1.0000` | `1.0000` |
|    **@20** | `0.9643` |     `0.9643` |        `0.0786` |  `0.7125` |   `0.7538` |         `1.0000` | `1.0000` |

- **Key Baseline Findings:** Document-level retrieval achieves `1.0000` Hit Rate and `1.0000` MRR at rank 1 (`mean_similarity_margin = 0.0205`, `mean_passage_hit_at_5 = 0.7917`), whereas 12 flagged cases at $K=5$ show that high-level `Purpose` / `Scope` / `Introduction` chunks frequently outrank concrete policy or troubleshooting subsections under pure dense cosine similarity.
- **Security Results:**
  - **Mode A Read-Only CLI Suite (`15/15` passed):** `0` cross-tenant leaks, `0` unauthorized-tier leaks, `0` forbidden-doc leaks, `0` unverified-doc leaks, and `0` validation bypasses across tenant isolation, tier boundaries, query spoofing, and fail-closed UUID/tier rejections.
  - **Mode B Isolated Stateful Pytest Probes (`3/3` passed):** Confirmed `WHERE` prefiltering before `LIMIT 3`, fail-closed `app_user` RLS isolation, and inert handling of embedded SQL/session directives with verified cleanup (`0` leftover test rows).
- **Known Limitations:** Results reflect a small 10-document synthetic corpus (`113` chunks), descriptive single-client CPU telemetry (`total_ms p50/p95 = 18.407/25.162 ms` in `m7-baseline-v1`), and DB/retrieval data-vs-control isolation rather than production scale or LLM prompt-injection evaluation. See [07-baseline-retrieval-evaluation.md](./experiments/07-baseline-retrieval-evaluation.md) for the complete M7 empirical report and [08-reranking-evaluation.md](./experiments/08-reranking-evaluation.md) for the M8 cross-encoder comparison (`Top-3` / `Top-5` / `Top-7` / `Top-10` within `candidate_k=20`).

---

## 8. Milestone Documentation Index (M1–M10 & Experiments 1–7)

- **Milestone M8 (Cross-Encoder Reranking & Evaluation — Consolidated in M10 `D-005`):**
  - Specification: [SPEC-08-reranking-service.md](./specs/SPEC-08-reranking-service.md) *(historical M8 spec; service consolidated in-process per `D-005`)*
  - Historical Design Note: [08-reranking-service.md](./design/08-reranking-service.md) *(retired `services/reranking-service/` documented for historical reference)*
  - Experiment & Failure Analysis: [08-reranking-evaluation.md](./experiments/08-reranking-evaluation.md)

### Core Project & Architectural Documentation
- [../README.md](../README.md) — Root repository summary.
- [CONTRACTS.md](./CONTRACTS.md) — Authoritative Shared Team Contract (v3.0 Locked, Section 5: `embedding VECTOR(384)` with `all-MiniLM-L6-v2`).
- [PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md) — Project goal, scope, shared contract summary, and team track boundaries.
- [ARCHITECTURE.md](./ARCHITECTURE.md) — Implemented M1–M10, opt-in Exp 1–7, and proposed/deferred pipeline stages.
- [DECISIONS.md](./DECISIONS.md) — Accepted architectural decisions (`D-001` CLI-first, `D-002` dataset-driven, `D-003` pre-retrieval SQL filtering, `D-004` UUID v4 standardization, `D-005` internal reranking consolidation).
- [STATUS.md](./STATUS.md) — Current milestone status, completed deliverables, and follow-up register.
- [CHANGELOG.md](./CHANGELOG.md) — Chronological engineering log and test verifications.
- [DATASET_RECON.md](./DATASET_RECON.md) — Dataset reconnaissance framework, scanner tooling, and empirical findings.
- [EVALUATION_PLAN.md](./EVALUATION_PLAN.md) — Core retrieval quality and security evaluation principles.

### Milestone M1: Dataset Reconnaissance
- **Plan:** [plans/01-dataset-recon-plan.md](./plans/01-dataset-recon-plan.md)
- **Specification:** [specs/SPEC-01-dataset-recon.md](./specs/SPEC-01-dataset-recon.md)
- **Implementation / Tooling:** [experiments/m1_recon_scanner.py](./experiments/m1_recon_scanner.py)
- **Findings:** [DATASET_RECON.md](./DATASET_RECON.md)
- **Test Suite:** [../tests/test_m1_recon_scanner.py](../tests/test_m1_recon_scanner.py) (`13` tests)

### Milestones M2 & M3: Chunking Subsystem
- **Plans:** [plans/02-chunking-plan.md](./plans/02-chunking-plan.md), [plans/03-chunking-implementation-plan.md](./plans/03-chunking-implementation-plan.md)
- **Specification:** [specs/SPEC-02-chunking.md](./specs/SPEC-02-chunking.md)
- **Implementation:** [../src/rag/chunking/](../src/rag/chunking/) (`models.py`, `parser.py`, `engine.py`)
- **Test Suite:** [../tests/test_m3_chunking.py](../tests/test_m3_chunking.py) (`23` tests across matrix `T-01`–`T-21`)

### Milestone M4: Embeddings Abstraction & Offline Pipeline
- **Plans:** [plans/04-embeddings-plan.md](./plans/04-embeddings-plan.md), [plans/04-embeddings-implementation-plan.md](./plans/04-embeddings-implementation-plan.md)
- **Contract RFC:** [contracts/RFC-01-embedding-dimension-amendment.md](./contracts/RFC-01-embedding-dimension-amendment.md) (384-d vector amendment)
- **Implementation:** [../src/rag/embeddings/](../src/rag/embeddings/) (`models.py`, `client.py`, `pipeline.py`)
- **Test Suite:** [../tests/test_m4_embeddings.py](../tests/test_m4_embeddings.py) (`34` offline unit and corpus smoke tests)

### Milestone M5: Real Embedding Inference
- **Plan:** [plans/05-real-embedding-inference-plan.md](./plans/05-real-embedding-inference-plan.md)
- **Specification:** [specs/SPEC-05-real-embedding-inference.md](./specs/SPEC-05-real-embedding-inference.md)
- **Design & Benchmark:** [design/05-real-embedding-inference.md](./design/05-real-embedding-inference.md)
- **Implementation:** [../src/rag/embeddings/client.py](../src/rag/embeddings/client.py), [../src/rag/embeddings/pipeline.py](../src/rag/embeddings/pipeline.py)
- **Test Suite:** [../tests/test_m5_real_inference.py](../tests/test_m5_real_inference.py) (`9` real-model integration tests)

### Milestone M6: Database Storage & pgvector Integration
- **Plans:** [plans/06-database-pgvector-plan.md](./plans/06-database-pgvector-plan.md), [plans/06-database-pgvector-implementation-plan.md](./plans/06-database-pgvector-implementation-plan.md)
- **Specification:** [specs/SPEC-06-database-pgvector-integration.md](./specs/SPEC-06-database-pgvector-integration.md)
- **Design & Operations:** [design/06-database-pgvector-storage.md](./design/06-database-pgvector-storage.md)
- **Implementation & Infra:** [../src/rag/storage/](../src/rag/storage/), [../docker/docker-compose.rag-db.yml](../docker/docker-compose.rag-db.yml), [../docker/init-rag-db.sql](../docker/init-rag-db.sql)
- **Test Suite:** [../tests/test_m6_storage.py](../tests/test_m6_storage.py) (`152` offline, live pgvector, security, and end-to-end tests)

### Milestone M7: Retrieval Evaluation Framework
- **Plan:** [plans/07-retrieval-evaluation-plan.md](./plans/07-retrieval-evaluation-plan.md)
- **Specification:** [specs/SPEC-07-retrieval-evaluation.md](./specs/SPEC-07-retrieval-evaluation.md)
- **Experiment Report:** [experiments/07-baseline-retrieval-evaluation.md](./experiments/07-baseline-retrieval-evaluation.md)
- **Dataset & Implementation:** [../eval/datasets/kb_eval_v1.json](../eval/datasets/kb_eval_v1.json), [../src/rag/evaluation/](../src/rag/evaluation/) (`exceptions.py`, `models.py`, `dataset.py`, `metrics.py`, `runner.py`, `reporter.py`, `cli.py`)
- **Test Suite:** [../tests/test_m7_evaluation.py](../tests/test_m7_evaluation.py) (`47` tests: 43 offline unit + 4 live Mode A/B suites)

### Milestone M9: Independent PDF Document Ingestion Pipeline & API
- **Plan:** [plans/09-document-ingestion-plan.md](./plans/09-document-ingestion-plan.md)
- **Specification:** [specs/SPEC-09-document-ingestion.md](./specs/SPEC-09-document-ingestion.md)
- **Design & Operations:** [design/09-document-ingestion.md](./design/09-document-ingestion.md)
- **Implementation & Infra:** [../src/rag/ingestion/](../src/rag/ingestion/), [../src/rag/api/](../src/rag/api/), [../docker/docker-compose.ingestion-db.yml](../docker/docker-compose.ingestion-db.yml), [../docker/init-ingestion-db.sql](../docker/init-ingestion-db.sql)
- **Orchestrator Retrieval API Design:** [design/10-orchestrator-retrieval-api.md](./design/10-orchestrator-retrieval-api.md)
- **Test Suites:** [../tests/test_m9_ingestion.py](../tests/test_m9_ingestion.py), [../tests/test_kb_retrieve.py](../tests/test_kb_retrieve.py)

### Milestone M10: Live M9 PDF Validation & Internal Reranker Consolidation
- **Evaluation Runner & Dataset:** [../scripts/run_m10_evaluation.py](../scripts/run_m10_evaluation.py), [../eval/datasets/m9_pdf_eval_v1.json](../eval/datasets/m9_pdf_eval_v1.json)
- **Executive Dashboard Guide:** [experiments/10-executive-dashboard.md](./experiments/10-executive-dashboard.md), [../src/rag/evaluation/dashboard.py](../src/rag/evaluation/dashboard.py)
- **Internal Reranking Implementation (`D-005`):** [../src/rag/reranking/client.py](../src/rag/reranking/client.py) (`CrossEncoderRerankerClient`)
- **Test Suites:** `tests/test_m10_stage1_ingestion_manifest.py`, `tests/test_m10_stage2_reranking_telemetry.py`, `tests/test_m10_stage3_dataset.py`, `tests/test_m10_stage4_inspection.py`, `tests/test_m10_stage6a_internal_reranker.py`, `tests/test_m10_stage6b_caller_wiring.py`, `tests/test_m10_executive_dashboard.py`

### Retrieval & Chunking Optimization (Experiments 1–7)
- **Consolidated Visual Report:** [reports/RAG_Retrieval_Optimization_Report.html](./reports/RAG_Retrieval_Optimization_Report.html)
- **Experiment Reports:** [experiments/11-exp1-postgresql-fts-evaluation.md](./experiments/11-exp1-postgresql-fts-evaluation.md) through [experiments/17-exp7-combined-validation.md](./experiments/17-exp7-combined-validation.md)
- **Test Suites:** `tests/test_exp1_fts.py` through `tests/test_exp7_combined_validation.py`

### Docker Packaging & Unified Compose Integration
- **Deployment & Architecture:** [design/11-docker-deployment.md](./design/11-docker-deployment.md)
- **Unified Compose Patch Proposal:** [design/12-unified-compose-integration-patch.md](./design/12-unified-compose-integration-patch.md)
- **Packaging & Runtime Assets:** [../Dockerfile](../Dockerfile), [../.dockerignore](../.dockerignore), [../docker-compose.yml](../docker-compose.yml), [../docker/entrypoint.sh](../docker/entrypoint.sh)
- **Test Suite:** [../tests/test_docker_support.py](../tests/test_docker_support.py)

### Documentation Subdirectories
- [experiments/README.md](./experiments/README.md) — Empirical experiment reports and M1 scanner (includes [11-exp1-postgresql-fts-evaluation.md](./experiments/11-exp1-postgresql-fts-evaluation.md), [12-exp2-rrf-evaluation.md](./experiments/12-exp2-rrf-evaluation.md), [13-exp3-candidate-k-evaluation.md](./experiments/13-exp3-candidate-k-evaluation.md), [14-exp4-reranker-latency-optimization.md](./experiments/14-exp4-reranker-latency-optimization.md), [15-exp5-structure-aware-chunking.md](./experiments/15-exp5-structure-aware-chunking.md), [16-exp6-pdf-overlap-optimization.md](./experiments/16-exp6-pdf-overlap-optimization.md), [17-exp7-combined-validation.md](./experiments/17-exp7-combined-validation.md), and consolidated HTML visual report [RAG_Retrieval_Optimization_Report.html](./reports/RAG_Retrieval_Optimization_Report.html)).
- [design/README.md](./design/README.md) — Detailed subsystem design and operations documentation (includes [11-docker-deployment.md](./design/11-docker-deployment.md) and [12-unified-compose-integration-patch.md](./design/12-unified-compose-integration-patch.md)).
- `contracts/` — Cross-team contract amendment proposals and RFCs.

---

## 9. Current Status & Future Roadmap

### Milestone Completion Status
- **M1–M6 Completed & Approved:** Dataset reconnaissance, chunking, embeddings, and PostgreSQL + pgvector storage/retrieval (`231/231` tests).
- **M7 Completed & Approved:** Evaluation subsystem, dataset, live baseline, Mode A/B security probes, tracked baseline reports (`eval/reports/m7_baseline/`), reporting/CLI, and closeout docs (**278/278** M1–M7 tests passing).
- **M8 Completed & Approved:** Cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`), `RerankingRetriever` ([src/rag/reranking/](../src/rag/reranking/)), M7 vs M8 comparative evaluation & HTML inspection UI ([08-reranking-evaluation.md](./experiments/08-reranking-evaluation.md)); standalone HTTP microservice subsequently consolidated in-process in M10 (`D-005`).
- **M9 Completed & Approved:** Independent FastAPI ingestion API ([src/rag/api/](../src/rag/api/)), `pypdf`/`pdfplumber` spatial prose & table normalization, M3/M5 256-token budget enforcement, background `IngestionWorker` with Option A single-transaction atomic commit ([src/rag/ingestion/](../src/rag/ingestion/), isolated port `5435` DB), and local startup/shutdown scripts ([scripts/](../scripts/start-ingestion.sh)).
- **M10 Completed & Approved (`D-005`):** Live M9 PDF retrieval/reranking evaluation (`scripts/run_m10_evaluation.py`, `eval/datasets/m9_pdf_eval_v1.json`), dynamic inspection UI, consolidated executive dashboard (`src/rag/evaluation/dashboard.py`), and internal `CrossEncoderRerankerClient` consolidation retiring `services/reranking-service/` and `HttpRerankerClient`.
- **Retrieval & Chunking Optimization (`Experiments 1–7` Complete):** Isolated port-`5436` evaluations verifying opt-in PostgreSQL FTS (`query_lexical`), deterministic RRF (`query_hybrid`, `k_rrf=20`, `1:1`), `candidate_k=10/15`, lossless FP32 reranker pre-tokenization + `length_bucket_batching` (`batch_size=8`), M3 `coalesce_small_h3`, M9 PDF `structure_aware_v2` + Level-2 `256/50` WP overlap, and combined end-to-end validation ([17-exp7-combined-validation.md](./experiments/17-exp7-combined-validation.md), [RAG_Retrieval_Optimization_Report.html](./reports/RAG_Retrieval_Optimization_Report.html)).

### Known Limitations & Tracked Follow-Ups
- **Exact Cosine Scan (`M6-FU-02`):** Exact vector scan is intentionally used on the current evaluation corpora; ANN/HNSW indexing is deferred until corpus growth justifies approximate search.
- **Shared DB Schema Promotion:** `ingestion_jobs` DDL/RLS in [docker/init-ingestion-db.sql](../docker/init-ingestion-db.sql) and `idx_kb_fts_en` in [docker/init-fts-test-db.sql](../docker/init-fts-test-db.sql) must be promoted to backend Alembic migrations before deploying against a shared production database.
- **Opt-In Production Defaults & `Top-7` Tuning:** Exp 1–7 retrieval and chunking optimizations (`query_hybrid`, `candidate_k=10/15`, `batch_size=8`, `coalesce_small_h3`, `structure_aware_v2`, `prose_overlap_tokens=50`) and `Top-7` (`M8-FU-02`) remain opt-in pending explicit promotion approval.
- **Small Evaluation Corpus Size:** Retrieval benchmark metrics (`kb_eval_v1.json` and `m9_pdf_eval_v1.json`) currently measure synthetic 10-document Markdown and 5-document PDF corpora.

### Proposed Future Work
- Explicit promotion of the verified Exp 1–7 retrieval/chunking defaults and `Top-7` tuning (`M8-FU-02`).
- No-answer abstention calibration (`M8-FU-03`) and HNSW/ANN vector index benchmarking once corpus scale grows (`M6-FU-02`).
- Shared backend DB Alembic migrations (`ingestion_jobs`, `idx_kb_fts_en`) and answer-generation evaluation.
- End-to-end integration with the separate Backend, MCP tools, and LangGraph orchestrator services, plus an optional demonstration UI ([Decision D-001](./DECISIONS.md)).
