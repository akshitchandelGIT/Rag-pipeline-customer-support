# RAG Knowledge Base & Evaluation Documentation

This is the main documentation hub for the **RAG Knowledge Base** subsystem of the **Multi-Tenant B2B Customer Support AI** project.

It provides a current architectural overview, technology inventory, multi-tenant security model, repository map, developer setup and reproduction instructions, Milestone M7/M8 evaluation summaries, and a complete index of plans, specifications, designs, experiments, and test suites for Milestones **M1 through M9**.

---

## 1. Project Overview

This repository develops an independently testable, security-first **Retrieval-Augmented Generation (RAG) knowledge-base pipeline** for a multi-tenant B2B customer support platform. In a shared multi-tenant environment, each organization's knowledge base contains documents with strict visibility rules (`public`, `internal_staff`, `admin_only`), requiring zero cross-tenant leakage and strict role-based tier enforcement before ranking.

**Implemented responsibilities in this repository:**
- **Dataset Reconnaissance (M1):** Deterministic corpus inspection, metadata/PII/quality checks, and baseline readiness criteria.
- **Section-Aware Document Processing & Chunking (M2–M3):** YAML frontmatter validation, heading-hierarchy parsing, breadcrumb injection, table preservation, and size-bounded Markdown chunking.
- **Tenant-Isolated Embedding Generation (M4–M5):** Model-independent embedding abstractions and in-process CPU inference using `sentence-transformers/all-MiniLM-L6-v2` (384-d) with strict query token limits.
- **PostgreSQL + pgvector Storage & Retrieval (M6):** Transactional document-level chunk replacement, Row-Level Security (RLS) hooks, and SQL-prefiltered exact cosine similarity search (`PgVectorStore.query_similar`).
- **Retrieval Quality & Security Evaluation (M7):** Blind-authored benchmark dataset, dual-granularity IR metrics (`Hit Rate@K`, `Recall@K`, `Precision@K`, `MRR@K`, graded `nDCG@K`), fail-closed DB isolation verification, Mode A/B security evaluation, CLI, and HTML/JSON/CSV reporting.
- **Independent Cross-Encoder Reranking Service (M8):** Standalone FastAPI + `cross-encoder/ms-marco-MiniLM-L-6-v2` microservice (`services/reranking-service/`), fail-closed `HttpRerankerClient` + `RerankingRetriever` (`src/rag/reranking/`), two-stage evaluation CLI support, and interactive HTML reranking inspection UI (`eval/reports/m8_reranked/reranking_inspection.html`).
- **Independent PDF Document Ingestion Pipeline & API (M9):** Standalone FastAPI ingestion endpoints (`src/rag/api/`), UUID-keyed local staging, spatial `pypdf`/`pdfplumber` prose & multi-page table normalization, background `IngestionWorker`, and Option A single-transaction atomic commit across `ingestion_jobs` and `PgVectorStore` (`src/rag/ingestion/`, isolated `127.0.0.1:5435/rag_ingestion_db`).

**Current State:** Milestones **M1 through M8 are complete and approved**, and **M9 Stages 1–5 are complete and ready for PR review** (**376** total root tests including **62** M9 tests + **16** isolated reranking service tests, plus isolated live M7 baseline artifacts in [eval/reports/m7_baseline/](../eval/reports/m7_baseline/), M8 comparative reports on the 10-document Markdown corpus, and a verified 5-document / 71-chunk M9 PDF dataset on port `5435`). Cross-track integration with the separate Backend/Auth, MCP, and LangGraph repositories and M10+ evaluation/retrieval enhancements remain future work.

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
| **Cross-Encoder Reranker**    | FastAPI, Uvicorn, Pydantic v2, `sentence-transformers` (`ms-marco-MiniLM-L-6-v2`), `httpx` client  | Implemented (M8)    | Isolated microservice ([services/reranking-service/](../services/reranking-service/)); Docker/Compose packaged                   |
| **PDF Ingestion API & Worker**| `fastapi>=0.115.0`, `uvicorn[standard]`, `pydantic>=2.9.0`, `pypdf`, `pdfplumber`                  | Implemented (M9)    | `src/rag/api/` & `src/rag/ingestion/`; isolated `rag_ingestion_pgvector_db` on `127.0.0.1:5435`                                 |
| **Backend Auth / Gateway**    | `GET /auth/me`, lean HS256 JWTs, RBAC                                                              | External Track      | Owned by Backend/Database repo ([CONTRACTS.md](./CONTRACTS.md)); ingestion API trusts gateway-verified context headers         |
| **MCP & LangGraph**           | Tool server & agent orchestrator                                                                   | External Track      | Separate team repos integrating via `retrieve_kb` contract                                                                       |
| **Hybrid Retrieval & HNSW**   | Sparse/BM25 fusion, query/metadata enrichment, HNSW (`M6-FU-02`)                                   | Proposed / Deferred | Planned M10+ candidates; not yet implemented                                                                                     |

---

## 3. Current Architecture & Pipeline Overview

The implemented RAG pipeline executes sequentially through five focused packages under [src/rag/](../src/rag/) plus the optional independent reranking microservice under [services/reranking-service/](../services/reranking-service/):

```text
data/raw/*.md (10 docs across Org A & Org B)
  │
  ▼  1. Reconnaissance (M1: docs/experiments/m1_recon_scanner.py)
  │     Corpus inventory, YAML metadata check, quality/PII audit
  ▼  2. Chunking (M3: src/rag/chunking/ -> chunk_document)
  │     Frontmatter + UUID v4 validation, FSM section parsing, breadcrumbs -> 113 chunks
  ▼  3. Embeddings (M4-M5: src/rag/embeddings/ -> EmbeddingPipeline)
  │     Per-tenant batching, WordPiece <=256 token guard, all-MiniLM-L6-v2 (384-d)
  ▼  4. Vector Storage (M6: src/rag/storage/ -> PgVectorStore)
  │     Atomic replace_document_chunks(), B-Tree indexes, pgvector VECTOR(384), RLS
  ▼  5. Authorized Retrieval (M6: PgVectorStore.query_similar)
  │     Pre-filtered exact cosine scan (<=>) -> Stage-1 candidates (candidate_k=20)
  ▼  6. Optional Cross-Encoder Reranking (M8: src/rag/reranking/ -> RerankingRetriever)
  │     HTTP POST /v1/rerank (Bearer / X-Internal-Service-Token) -> ms-marco-MiniLM-L-6-v2 -> local score/order rebuild -> KBArticleResult[]
  ▼  7. Evaluation & Reporting (M7–M8: src/rag/evaluation/ -> cli, runner, reporter, inspection)
        Quality metrics (K=1,3,5,7,10,20), latency telemetry, Mode A/B security, HTML/JSON/CSV + Inspection UI
```

- **Reconnaissance (M1):** Inspects corpus structure and metadata integrity prior to pipeline design ([DATASET_RECON.md](./DATASET_RECON.md)).
- **Chunking (M2–M3):** Deterministically splits Markdown by heading boundaries while preserving tables and attaching `[Document: Title > Section]` breadcrumbs; assigns random RFC 4122 UUID v4 `chunk_id`s per [Decision D-004](./DECISIONS.md) ([SPEC-02-chunking.md](./specs/SPEC-02-chunking.md)).
- **Embeddings (M4–M5):** Encodes chunks with strict single-tenant batch segregation (`EmbeddingPipeline`) and validates query length against the 256-token WordPiece limit ([05-real-embedding-inference.md](./design/05-real-embedding-inference.md)).
- **Storage & Retrieval (M6):** Persists vectors in `knowledge_base_articles` using transactional document replacement and serves exact cosine similarity queries filtered in SQL by `org_id` and authorized `access_level`s ([06-database-pgvector-storage.md](./design/06-database-pgvector-storage.md)).
- **Reranking (M8):** Calls the isolated `services/reranking-service/` FastAPI service (`HttpRerankerClient` + `RerankingRetriever`), preserves Stage-1 `score` and authoritative local metadata while attaching raw cross-encoder logits (`rerank_score`), and fails closed on transport/auth/index errors ([SPEC-08](./specs/SPEC-08-reranking-service.md), [08-reranking-service.md](./design/08-reranking-service.md)).
- **Evaluation (M7–M8):** Measures retrieval quality, descriptive latency, and zero-leakage security via `RetrievalEvaluator`, generating machine-readable, HTML, and M8 inspection reports ([SPEC-07-retrieval-evaluation.md](./specs/SPEC-07-retrieval-evaluation.md), [08-reranking-evaluation.md](./experiments/08-reranking-evaluation.md)).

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
- **Reranking Candidate-Set Integrity (M8):** The reranking service receives `query` + indexed candidate strings only (never DB credentials, tenant claims, or `KBArticleResult` metadata) over loopback HTTP authenticated with `Authorization: Bearer <token>` (or `X-Internal-Service-Token`), and `RerankingRetriever` reconstructs final results exclusively from local Stage-1 `KBArticleResult` objects after validating bijection and `candidate_k` set membership.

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
├── docker/
│   ├── docker-compose.rag-db.yml        # Isolated PostgreSQL 16 + pgvector evaluation DB (127.0.0.1:5434)
│   ├── init-rag-db.sql                  # Schema DDL (a60f22bfa6a3 parity), RLS (b71e33cfa5d2), app_user role
│   ├── docker-compose.ingestion-db.yml  # Isolated PostgreSQL 16 + pgvector ingestion DB (127.0.0.1:5435)
│   └── init-ingestion-db.sql            # Ingestion schema (KB + ingestion_jobs, constraints, indexes, RLS)
├── src/rag/
│   ├── api/                        # M9: FastAPI upload/status/delete/health service, auth, config, errors
│   ├── chunking/                   # M3: FSM Markdown parser, breadcrumbs, UUID v4 chunking
│   ├── embeddings/                 # M4–M5: Client abstraction, mock & CPU MiniLM-L6-v2 clients, pipeline
│   ├── ingestion/                  # M9: Local staging, pypdf/pdfplumber extraction, table chunker, jobs, worker
│   ├── storage/                    # M6: StorageConfig, pooling/RLS hooks, PgVectorStore, KBArticleResult
│   ├── reranking/                  # M8: RerankerConfig, HttpRerankerClient, RerankingRetriever, exceptions
│   └── evaluation/                 # M7–M8: Dataset validator, IR metrics, DB guard, runner, reporter, inspection, CLI
├── services/
│   └── reranking-service/          # M8: Isolated FastAPI cross-encoder microservice + Docker + Tier 1 tests
├── scripts/
│   ├── start-ingestion.sh          # M9: Starts port-5435 DB, port-8002 FastAPI API, and background worker
│   └── stop-ingestion.sh           # M9: Stops M9 API, worker, and port-5435 container cleanly (never touches 5434)
├── tests/                          # M1–M9 root test suites (376 tests: offline unit + live DB/model suites)
├── data/                           # Local raw/processed/sample PDF dirs (data/pdf_samples/ gitignored)
├── eval/
│   ├── datasets/kb_eval_v1.json    # Tracked M7/M8 evaluation dataset (28 quality + 15 security cases)
│   └── reports/
│       └── m7_baseline/            # Tracked verified M7 baseline artifacts (JSON, CSV, HTML; ad-hoc reports/* gitignored)
├── prompts/                        # Workflow prompt templates
└── docs/
    ├── README.md                   # This documentation hub
    ├── PROJECT_CONTEXT.md          # Track boundaries and team roles
    ├── ARCHITECTURE.md             # Implemented M1–M9 & proposed M10+ architecture
    ├── CONTRACTS.md                # Shared Team Contract (v3.0 Locked)
    ├── DECISIONS.md                # Accepted architectural decisions (D-001 through D-004)
    ├── STATUS.md                   # Current milestone tracker and follow-up register
    ├── CHANGELOG.md                # Chronological engineering changelog
    ├── DATASET_RECON.md            # M1 reconnaissance methodology and findings
    ├── EVALUATION_PLAN.md          # Core retrieval and security evaluation principles
    ├── contracts/                  # Contract amendment RFCs
    ├── plans/                      # Approved milestone and implementation plans (M1–M9)
    ├── specs/                      # Technical specifications (SPEC-01, 02, 05, 06, 07, 08, 09)
    ├── design/                     # Subsystem architecture and operations docs (M5, M6, M8, M9)
    └── experiments/                # Empirical experiment reports & M1 scanner
```

---

## 6. Setup & Reproduction Instructions

### 6.1 Local Python Environment
```bash
git clone https://github.com/akshitchandelGIT/Rag-pipeline-customer-support.git
cd Rag-pipeline-customer-support

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 6.2 Isolated PostgreSQL + pgvector Containers (`5434` Evaluation & `5435` Ingestion)
The RAG subsystem uses two completely separate local PostgreSQL 16 + `pgvector` containers bound strictly to loopback interfaces:
- **M6/M7 Evaluation DB (`127.0.0.1:5434`, `rag_storage_db`):** Configured in [docker-compose.rag-db.yml](../docker/docker-compose.rag-db.yml) to avoid colliding with host PostgreSQL (`5432`) or the backend database (`5433`).
- **M9 Ingestion DB (`127.0.0.1:5435`, `rag_ingestion_db`):** Configured in [docker-compose.ingestion-db.yml](../docker/docker-compose.ingestion-db.yml) and managed together with the FastAPI ingestion API (`127.0.0.1:8002`) and background worker via [start-ingestion.sh](../scripts/start-ingestion.sh) and [stop-ingestion.sh](../scripts/stop-ingestion.sh). Copy [.env.example](../.env.example) to `.env` if overriding defaults:

```bash
cp .env.example .env

# M6/M7 isolated evaluation DB (port 5434)
docker compose -f docker/docker-compose.rag-db.yml up -d
docker compose -f docker/docker-compose.rag-db.yml ps

# M9 isolated ingestion stack (port 5435 DB + port 8002 API + background worker)
./scripts/start-ingestion.sh
# Use RAG_API_ENV=development RAG_API_AUTH_REQUIRED=true ./scripts/start-ingestion.sh for local Swagger (/docs)
./scripts/stop-ingestion.sh
```

### 6.3 Running Tests & Dataset Validation
```bash
# Run the complete root repository regression suite (376 tests; offline tests always run,
# live DB and real-model tests skip cleanly if ports 5434/5435 or cached weights are absent)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python3 -m pytest tests/ -q

# Run the isolated reranking microservice unit tests (uses its own .venv)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 services/reranking-service/.venv/bin/python3 -m pytest services/reranking-service/tests/ -q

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

### 6.5 Running the M8 Reranking Service & Evaluation
See [08-reranking-service.md](./design/08-reranking-service.md) and [services/reranking-service/README.md](../services/reranking-service/README.md) for Docker Compose packaging, health checks, and offline reranked evaluation commands.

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

## 8. Milestone Documentation Index (M1–M8)

- **Milestone M8 (Independent Cross-Encoder Reranking Service & Evaluation):**
  - Specification: [SPEC-08-reranking-service.md](./specs/SPEC-08-reranking-service.md)
  - Subsystem Design & Operations: [08-reranking-service.md](./design/08-reranking-service.md)
  - Experiment & Failure Analysis: [08-reranking-evaluation.md](./experiments/08-reranking-evaluation.md)
  - Service Manual: [services/reranking-service/README.md](../services/reranking-service/README.md)

### Core Project & Architectural Documentation
- [../README.md](../README.md) — Root repository summary.
- [CONTRACTS.md](./CONTRACTS.md) — Authoritative Shared Team Contract (v3.0 Locked, Section 5: `embedding VECTOR(384)` with `all-MiniLM-L6-v2`).
- [PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md) — Project goal, scope, shared contract summary, and team track boundaries.
- [ARCHITECTURE.md](./ARCHITECTURE.md) — Candidate pipeline stages and component overview.
- [DECISIONS.md](./DECISIONS.md) — Accepted architectural decisions (`D-001` CLI-first, `D-002` dataset-driven, `D-003` pre-retrieval SQL filtering, `D-004` UUID v4 standardization).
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
- **Test Suite:** [../tests/test_m9_ingestion.py](../tests/test_m9_ingestion.py) (`62` offline unit, security, PDF sample, worker recovery, and live FastAPI E2E tests)

### Documentation Subdirectories
- [experiments/README.md](./experiments/README.md) — Empirical experiment reports and M1 scanner.
- [design/README.md](./design/README.md) — Detailed subsystem design and operations documentation.
- `contracts/` — Cross-team contract amendment proposals and RFCs.

---

## 9. Current Status & Future Roadmap

### Milestone Completion Status
- **M1–M6 Completed & Approved:** Dataset reconnaissance, chunking, embeddings, and PostgreSQL + pgvector storage/retrieval (`231/231` tests).
- **M7 Completed & Approved:** Evaluation subsystem, dataset, live baseline, Mode A/B security probes, tracked baseline reports (`eval/reports/m7_baseline/`), reporting/CLI, and closeout docs (**278/278** M1–M7 tests passing: `13` M1 + `23` M3 + `34` M4 + `9` M5 + `152` M6 + `47` M7).
- **M8 Completed & Approved:** Isolated FastAPI + `cross-encoder/ms-marco-MiniLM-L-6-v2` microservice ([services/reranking-service/](../services/reranking-service/)), fail-closed `HttpRerankerClient` & `RerankingRetriever` ([src/rag/reranking/](../src/rag/reranking/)), M7 vs M8 comparative evaluation & HTML inspection UI ([08-reranking-evaluation.md](./experiments/08-reranking-evaluation.md)), `314` M1–M8 root tests (`36` M8 tests) + `16` isolated service tests passing. Production retrieval defaults remain unchanged (`D-001`–`D-004` preserved).
- **M9 Complete (Stages 1–5 Complete & Verified, Ready for PR Review):** Independent FastAPI ingestion API ([src/rag/api/](../src/rag/api/)), `pypdf`/`pdfplumber` spatial prose & table normalization, M3/M5 256-token budget enforcement, background `IngestionWorker` with Option A single-transaction atomic commit ([src/rag/ingestion/](../src/rag/ingestion/), isolated port `5435` DB), local startup/shutdown scripts ([scripts/](../scripts/start-ingestion.sh)), and **376** total root tests (`62` M9 tests + `314` M1–M8 tests) + **16** isolated reranking service tests, alongside a 5-document / 71-chunk M9 PDF dataset on port `5435`.

### Known Limitations & Tracked Follow-Ups
- **Exact Cosine Scan (`M6-FU-02`):** Exact vector scan is intentionally used on the 113-chunk evaluation corpus; ANN/HNSW indexing is deferred until corpus growth justifies approximate search.
- **Shared DB Schema Promotion:** `ingestion_jobs` DDL/RLS in [docker/init-ingestion-db.sql](../docker/init-ingestion-db.sql) must be promoted to a backend Alembic migration before deploying M9 against a shared production database.
- **`candidate_k=20` Recall Ceiling & Multi-Section Misses (M8 Finding):** Cross-encoder reranking substantially improves ranking within `candidate_k=20`, and `Top-7` (`HR@7=0.9643`, `MRR@7=0.8333`, `nDCG@7=0.8374`, `43/45` relevant chunks) maximizes chunk retention vs `Top-5` (`41/45`), while queries whose missing sub-chunks fall outside Stage-1 `candidate_k=20` (e.g., `EVAL-ORGB-011` at DB rank `#21`) cannot be recovered by Stage-2 reranking alone.
- **Small Evaluation Corpus Size:** Retrieval benchmark metrics (`eval/datasets/kb_eval_v1.json`) currently measure the 10-document Markdown corpus (`113` chunks).

### Proposed Future Work (M10+, Not Yet Implemented)
- **M10+ Retrieval Recall & Hybrid Fusion:** Hybrid retrieval combining dense embeddings with lexical/sparse scoring (e.g., PostgreSQL FTS / BM25 + RRF), query/heading enrichment, or tuned `candidate_k` / default `top_k` promotion (`Top-7`).
- HNSW/ANN vector index benchmarking once corpus scale grows (`M6-FU-02`).
- Shared backend DB Alembic migration for `ingestion_jobs` and answer-generation evaluation.
- End-to-end integration with the separate Backend, MCP tools, and LangGraph orchestrator services, plus an optional demonstration UI ([Decision D-001](./DECISIONS.md)).
