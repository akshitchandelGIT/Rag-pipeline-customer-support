# Milestone M6: Database Storage & pgvector Integration — Detailed Implementation Plan (Reconciled)

**Milestone:** M6 — Database Storage & pgvector Integration  
**Author:** Akshit Chandel (RAG & Knowledge Base Track)  
**Status:** Reconciled Implementation Plan (Updated per D-004 UUID v4 Standardization & Backend Schema Reconnaissance)  
**Governing Specification:** [SPEC-06: Database Storage & pgvector Integration Architecture](../specs/SPEC-06-database-pgvector-integration.md)  
**Governing Architecture Plan:** [06-database-pgvector-plan.md](06-database-pgvector-plan.md) (Audited & Approved)  
**Governing Team Contract:** Shared Team Contract v3.0 Locked ([CONTRACTS.md](../CONTRACTS.md) §5) & RFC-01 ([RFC-01-embedding-dimension-amendment.md](../contracts/RFC-01-embedding-dimension-amendment.md))  
**Governing Architectural Decisions:** Decision D-001 (CLI-First), D-002 (Dataset-Driven), D-003 (Pre-Retrieval SQL Filtering), D-004 (UUID v4 Standardization)  
**Target Subsystem:** `src/rag/storage/`  
**Target Test Suite:** `tests/test_m6_storage.py`  
**Target Database Engine:** PostgreSQL 16 + `pgvector` (`pgvector/pgvector:pg16` on isolated port `5434`)  
**Target Table:** `knowledge_base_articles` (with referenced `organizations`)  
**Target Vector Column:** `embedding VECTOR(384)` ($L_2$ unit normalized)  
**Date:** 2026-11-30  

---

## 1. Executive Summary & Architectural Principles

### 1.1 Executive Summary
This implementation plan establishes the phased execution blueprint for Milestone M6: Database Storage & pgvector Integration. Following the completion of section-aware chunking (M3) and in-process CPU neural embedding inference (M5), Milestone M6 provisions an independent, local containerized PostgreSQL 16 + pgvector database environment, implements a robust Python repository layer (`PgVectorStore`), and verifies exact vector retrieval and pre-retrieval SQL security filtering.

All development, testing, and container management are strictly isolated from the shared team backend service, eliminating environmental conflicts and guarding against evolving backend schemas.

### 1.2 Core Architectural Principles
1. **Strict Environmental Isolation from Shared Backend:** The RAG storage subsystem runs in a dedicated local Docker container (`rag_pgvector_db`) on host port **`5434`** and database `rag_storage_db`. This guarantees zero port collisions and zero runtime coupling with host PostgreSQL (port `5432`) or the backend service container (port `5433`).
2. **Primary Key Reuse (UUID v4, Decision D-004):** The database primary key `knowledge_base_articles.id` directly stores `DocumentChunk.chunk_id` (RFC 4122 UUID v4 generated via `str(uuid.uuid4())`). Zero surrogate keys or synthetic translations are introduced.
3. **Backend Schema Parity (`a60f22bfa6a3`):** Table schema strictly matches backend migration `a60f22bfa6a3`, omitting uncontracted composite unique constraints. Logical chunk positioning is governed by `(document_id, chunk_index)` and verified by application pre-flight validation.
4. **Idempotent Re-Ingestion via Transactional Replacement:** Re-ingesting an updated document atomically purges existing chunks for that `(org_id, document_id)` and inserts the new batch within a single database transaction (`replace_document_chunks`). This eliminates ghost rows if documents shrink and accommodates non-deterministic UUID v4 identifiers.
5. **Fail-Safe Pre-Flight Validation:** All chunks in an incoming batch are validated in memory before any SQL deletion or insertion is dispatched. If any chunk is malformed, carries a mismatched tenant/document ID, or violates sequential continuity ($0 \dots M-1$), the operation aborts with `StorageValidationError`; zero SQL is issued and existing records remain untouched.
6. **Exact Vector Similarity Search (HNSW Deferred):** Retrieval evaluates exact cosine distance (`ORDER BY embedding <=> query_vector ASC LIMIT limit`), providing 100% ground-truth mathematical precision on the test corpus. HNSW indexing is deferred to a future benchmarked optimization milestone.
7. **Pre-Retrieval SQL Security Invariant (D-003):** Filtering by tenant (`org_id`) and authorized access tiers (`access_level = ANY(...)`) is enforced in PostgreSQL *before* vector distance calculation and *before* `LIMIT`. Never retrieve unrestricted results and filter in Python.
8. **Backend RLS Compatibility:** Supports setting `app.current_org_id` in connection sessions (`b71e33cfa5d2`) to ensure future drop-in compatibility with the backend's Row-Level Security policies.
9. **Illustrative Local Testing Policy:** Role-to-tier mappings (`End_Customer -> ['public']`, etc.) are explicitly treated as an illustrative local testing policy. The storage engine accepts arbitrary authorized tier lists from trusted caller context.
10. **Two-Tier Test Isolation:** Tier 1 unit tests run 100% offline with zero database requirement. Tier 2 live integration tests execute against the local container and skip gracefully if the database is offline.

---

## 2. Four-Register Project Model

| Register | Definition | Items in this Register |
|---|---|---|
| **Confirmed Facts** | Empirically verified truths in code, repository files, host environment, and signed contracts. | 1. Working tree is clean on `feature/m6-database-pgvector-integration`.<br>2. Exactly 10 raw Markdown documents exist under `data/raw/` (5 in `org_a/`, 5 in `org_b/`).<br>3. M3 chunking produces 113 valid `DocumentChunk` instances (56 Org A, 57 Org B).<br>4. M5 in-process CPU inference produces 384-dimensional unit-normalized `EmbeddedChunk` instances with `.as_list()` support.<br>5. Upstream `DocumentChunk.chunk_id` is an RFC 4122 UUID v4 string per Decision D-004.<br>6. Host machine has Docker 29.9.3, Docker Compose v5.6.1, and psql 14.24 installed.<br>7. Host runs native PostgreSQL on port 5432 and backend container on port 5433 with port forwarding quirk (`5433:5433` instead of `5433:5432`).<br>8. Actual backend migration `a60f22bfa6a3` defines `knowledge_base_articles` with `id UUID PK`, `org_id UUID FK`, `document_id UUID`, `chunk_index INT`, `title VARCHAR(255)`, `content TEXT`, `access_level VARCHAR(32)`, `embedding VECTOR(384)`, and non-unique indexes. It contains **no composite unique constraint**.<br>9. Backend migration `b71e33cfa5d2` enables RLS enforcing `current_setting('app.current_org_id', true)`.<br>10. All 79 existing automated tests across M1–M5 pass cleanly (`79 passed in 16.73s`).<br>11. Specification `SPEC-06-database-pgvector-integration.md` is reviewed and approved. |
| **Approved Decisions** | Formally reviewed and accepted architectural designs. | 1. D-001: CLI-first, UI later.<br>2. D-002: Small understandable modules, no premature dependencies.<br>3. D-003: Security filtering must be pre-retrieval in SQL.<br>4. D-004: Standardize all project identifiers on RFC 4122 UUID v4; adopt transactional document-level replacement for re-ingestion.<br>5. Run isolated local pgvector container on host port `5434` (`rag_storage_db`).<br>6. Directly reuse M3's RFC 4122 UUID v4 `chunk_id` as database primary key `id`.<br>7. Match backend schema `a60f22bfa6a3` without adding uncontracted composite unique constraints.<br>8. Implement 3-stage fail-safe atomic document replacement (`replace_document_chunks`) with pre-flight in-memory validation.<br>9. Defer HNSW index creation; use exact vector search for initial M6 validation.<br>10. Adopt `psycopg` (v3) + `psycopg-pool` + `pgvector` as the database client library. |
| **Assumptions** | Operational hypotheses requiring empirical validation. | 1. Isolated local Docker container on port `5434` prevents all collisions with host PG (5432) and backend container (5433).<br>2. Exact vector scan across 113 chunks executes in $<2\text{ ms}$ on CPU, providing 100% recall with zero index build latency.<br>3. `psycopg` binary protocol serialization of 384-d vectors avoids ASCII conversion overhead. |
| **Unresolved External Dependencies** | External team interfaces or approvals. | 1. Shared backend dynamic RBAC resolution via `/auth/me` (RAG remains decoupled by filtering on arbitrary passed authorized tiers).<br>2. User approval of this reconciled implementation plan prior to beginning implementation. |

---

## 3. Subsystem Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Ingestion Pipeline
        RawFiles["data/raw/*.md"] --> M3Chunker["M3 Chunker (chunk_document)"]
        M3Chunker --> DocChunks["DocumentChunk (113 chunks, UUID v4 IDs)"]
        DocChunks --> M5Embedder["M5 Embedder (SentenceTransformer)"]
        M5Embedder --> EmbeddedChunks["EmbeddedChunk (384-d vectors)"]
        EmbeddedChunks --> StoreReplace["PgVectorStore.replace_document_chunks()"]
    end

    subgraph Storage Subsystem (src/rag/storage/)
        StoreReplace --> PreFlightVal["Stage 1: Pre-Flight In-Memory Validation"]
        PreFlightVal -->|Validation Error| AbortZeroSQL["Abort immediately (Zero SQL, DB untouched)"]
        PreFlightVal -->|Valid| ConnPool["psycopg ConnectionPool"]
        ConnPool --> BeginTx["Stage 2: BEGIN Transaction"]
        BeginTx --> ScopedDel["DELETE WHERE org_id = $1 AND document_id = $2"]
        ScopedDel --> BatchInsert["Stage 3: INSERT Chunks"]
        BatchInsert --> CommitTx["COMMIT Transaction"]
        CommitTx --> DBTable["PostgreSQL 16: knowledge_base_articles"]
    end

    subgraph Retrieval Pipeline
        QueryStr["Runtime Search Query"] --> M5QueryVec["M5 Pipeline.embed_query()"]
        M5QueryVec --> QueryVector["384-d Normalized Query Vector"]
        QueryVector & AuthCtx["Trusted Context (org_id, authorized_tiers)"] --> StoreSearch["PgVectorStore.query_similar()"]
        StoreSearch --> SQLQuery["Pre-Filtered Exact Vector Search SQL"]
        SQLQuery --> DBTable
        DBTable --> ResultMapping["Map rows to KBArticleResult"]
        ResultMapping --> ToolContract["retrieve_kb JSON Contract Output"]
    end
```

---

## 4. Sequential Implementation Stages

### Stage 1: Environment, Dependencies & Configuration Setup
- **Goal:** Stage minimal required database dependencies and establish configuration dataclasses.
- **Files Modified/Created:**
  - `requirements.txt` (append `psycopg[binary]`, `psycopg-pool`, `pgvector`)
  - `.env.example` (document `RAG_POSTGRES_*` variables)
  - `src/rag/storage/__init__.py`
  - `src/rag/storage/exceptions.py`
  - `src/rag/storage/models.py`
- **Implementation Details:**
  1. Add exact bounded dependency versions:
     ```text
     psycopg[binary]>=3.1.0,<3.3.0
     psycopg-pool>=3.1.0,<3.3.0
     pgvector>=0.2.5,<0.4.0
     ```
  2. Implement `StorageError` hierarchy in `src/rag/storage/exceptions.py`:
     - `StorageError(Exception)`
     - `StorageConfigError(StorageError)`
     - `StorageConnectionError(StorageError)`
     - `StorageValidationError(StorageError)`
     - `StorageQueryError(StorageError)`
     - `StorageIntegrityError(StorageError)`
  3. Implement `StorageConfig` in `src/rag/storage/models.py`:
     - Fields: `host: str = "localhost"`, `port: int = 5434`, `database: str = "rag_storage_db"`, `user: str = "postgres"`, `password: str = "postgres"`, `min_connections: int = 1`, `max_connections: int = 10`, `connection_timeout_seconds: float = 5.0`.
     - Property `dsn`: returns `postgresql://user:password@host:port/database`.
     - Validates port $>0$, non-empty strings.
  4. Implement `KBArticleResult` in `src/rag/storage/models.py`:
     - Fields: `document_id: str`, `chunk_index: int`, `title: str`, `content: str`, `access_level: str`, `similarity_score: float`, `chunk_id: Optional[str] = None`.
     - Method `to_contract_dict()` matching `retrieve_kb` tool contract.
- **Verification Gates:**
  - `python3 -c "import psycopg, psycopg_pool, pgvector"` executes with returncode 0.
  - Unit tests verify `StorageConfig` parameter validation and `KBArticleResult` serialization.

---

### Stage 2: Isolated Docker Database & Initialization DDL
- **Goal:** Define and verify the independent local PostgreSQL 16 + pgvector container and initialization SQL matching backend migration `a60f22bfa6a3`.
- **Files Created:**
  - `docker/docker-compose.rag-db.yml`
  - `docker/init-rag-db.sql`
- **Implementation Details:**
  1. `docker/docker-compose.rag-db.yml`:
     - Service `rag_postgres`: image `pgvector/pgvector:pg16`, container `rag_pgvector_db`.
     - Host port mapping: `${RAG_POSTGRES_PORT:-5434}:5432`.
     - Volume: `rag_pgvector_data:/var/lib/postgresql/data`.
     - Mounts `docker/init-rag-db.sql` as read-only init script.
     - Healthcheck: `pg_isready -U ${RAG_POSTGRES_USER:-postgres} -d ${RAG_POSTGRES_DB:-rag_storage_db}`.
  2. `docker/init-rag-db.sql`:
     - Enables extensions: `CREATE EXTENSION IF NOT EXISTS "uuid-ossp";` and `CREATE EXTENSION IF NOT EXISTS "vector";`.
     - Creates table `organizations` (`id UUID PRIMARY KEY`, `name VARCHAR(255)`, `slug VARCHAR(64) UNIQUE`, timestamps).
     - Creates table `knowledge_base_articles`:
       - `id UUID PRIMARY KEY`
       - `org_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE`
       - `document_id UUID NOT NULL`
       - `chunk_index INTEGER NOT NULL DEFAULT 0`
       - `title VARCHAR(255) NOT NULL`
       - `content TEXT NOT NULL`
       - `access_level VARCHAR(32) NOT NULL`
       - `embedding VECTOR(384)`
       - `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`
       - `CONSTRAINT chk_kb_access_level CHECK (access_level IN ('public', 'internal_staff', 'admin_only'))`
     - Creates indexes matching backend schema `a60f22bfa6a3`:
       - `CREATE INDEX IF NOT EXISTS idx_kb_lookup ON knowledge_base_articles (org_id, access_level);`
       - `CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_document_id ON knowledge_base_articles (document_id);`
       - `CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_org_id ON knowledge_base_articles (org_id);`
       - `CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_access_level ON knowledge_base_articles (access_level);`
     - Seeds fixed test organizations from `CONTRACTS.md` §1:
       - Org A: `11111111-1111-1111-1111-111111111111` ("Org A", `org-a`)
       - Org B: `22222222-2222-2222-2222-222222222222` ("Org B", `org-b`)
       - Uses `ON CONFLICT (id) DO NOTHING`.
- **Verification Gates:**
  - Launch container: `docker compose -f docker/docker-compose.rag-db.yml up -d`.
  - Health check: `docker inspect rag_pgvector_db --format '{{.State.Health.Status}}'` returns `healthy`.
  - Extension check: `psql -h localhost -p 5434 -U postgres -d rag_storage_db -c "SELECT extname FROM pg_extension;"` confirms `vector` and `uuid-ossp`.

---

### Stage 3: Connection Pool Management, DDL Engine & RLS Session Hooks
- **Goal:** Build the programmatic connection pool, health check probes, DDL executor, and backend RLS session context hook.
- **Files Created:**
  - `src/rag/storage/connection.py`
- **Implementation Details:**
  1. `get_connection_pool(config: StorageConfig) -> ConnectionPool`:
     - Creates `ConnectionPool` with `min_size=config.min_connections`, `max_size=config.max_connections`.
     - Configures connection factory to automatically register pgvector on each new connection:
       ```python
       def configure_conn(conn: psycopg.Connection) -> None:
           register_vector(conn)
       ```
  2. `check_connection(config: StorageConfig) -> bool`:
     - Connects and executes `SELECT 1;`. Returns `True` if successful, `False` on connection error.
  3. `initialize_schema(config: StorageConfig, drop_existing: bool = False) -> None`:
     - Reads and executes DDL script idempotently.
     - If `drop_existing=True`, executes `DROP TABLE IF EXISTS knowledge_base_articles, organizations CASCADE;` before creating tables.
  4. `set_tenant_session_context(conn: psycopg.Connection, org_id: str) -> None`:
     - Executes `SET LOCAL app.current_org_id = %s;` within transaction, providing drop-in compatibility for backend RLS policies (`b71e33cfa5d2`).
- **Verification Gates:**
  - Integration test verifies connecting via pool, running health probe, executing schema creation twice cleanly (`F-01`), and executing session context hook.

---

### Stage 4: Storage Repository & Ingestion Implementation
- **Goal:** Implement chunk batch ingestion, fail-safe transactional document replacement, deletion, and count probes.
- **Files Created/Modified:**
  - `src/rag/storage/store.py`
  - `src/rag/storage/__init__.py`
- **Implementation Details:**
  1. Implement `PgVectorStore`:
     - `__init__(config: Optional[StorageConfig] = None)`
     - `initialize_schema(drop_existing: bool = False) -> None`
     - `seed_organizations(orgs: Sequence[Tuple[str, str, str]]) -> int`
  2. Implement `insert_chunks(chunks: Sequence[EmbeddedChunk]) -> int`:
     - Pre-flight batch validation in memory:
       - If `chunks` empty: return `0`.
       - Check batch tenant homogeneity: assert all chunks share identical `org_id` (mixed-tenant batches raise `StorageValidationError` before SQL execution).
       - Verify UUID v4 chunk ID: `validate_uuid_v4(chunk.id)` and uniqueness within batch.
       - Validate vector dimensions (`len == 384`, all finite floats).
     - Parameterized SQL batch execution inside transaction:
       ```sql
       INSERT INTO knowledge_base_articles (
           id, org_id, document_id, chunk_index, title, content, access_level, embedding, created_at
       ) VALUES (
           %(id)s, %(org_id)s, %(document_id)s, %(chunk_index)s, %(title)s, %(content)s, %(access_level)s, %(embedding)s, NOW()
       )
       ON CONFLICT (id) DO NOTHING;
       ```
       Returns count of inserted rows.
  3. Implement `replace_document_chunks(document_id: str, org_id: str, chunks: Sequence[EmbeddedChunk]) -> int`:
     - **Stage 1 (Pre-Flight In-Memory Validation):**
       - Validate UUID v4 format of `document_id` and `org_id`.
       - If `chunks` non-empty:
         - Validate every chunk matches `org_id` and `document_id`.
         - Reject mixed-tenant batches immediately with `StorageValidationError`.
         - Validate sequential continuity: `chunk_index` values must form $\{0, 1, \dots, M-1\}$ with zero gaps and zero duplicates.
         - Validate access tiers and 384-d vectors.
       - *Safety Guarantee:* If any validation check fails, `StorageValidationError` is raised immediately. **Zero SQL is dispatched. Existing database records are completely untouched.**
     - **Stage 2 (Scoped Deletion):**
       - Inside database transaction (`with conn.transaction():`):
         ```sql
         DELETE FROM knowledge_base_articles
         WHERE org_id = %(org_id)s
           AND document_id = %(document_id)s;
         ```
     - **Stage 3 (Batch Insertion & Commit):**
       - If `chunks` non-empty, executes batch `INSERT`.
       - Commit transaction. If any database error occurs, automatic `ROLLBACK` restores previously existing chunks.
  4. Implement `delete_document(document_id: str, org_id: str) -> int`:
     - `DELETE FROM knowledge_base_articles WHERE org_id = %(org_id)s AND document_id = %(document_id)s;`.
  5. Implement `get_chunk_count(org_id: Optional[str] = None) -> int`:
     - Returns count, optionally filtered by `WHERE org_id = %(org_id)s`.
- **Verification Gates:**
  - Unit tests verify in-memory pre-flight validation catches mismatched orgs, gaps in indices, and malformed vectors without connecting to DB.
  - Integration tests verify inserting chunks, document replacement idempotency (`F-03`, `F-04`), scoped tenant isolation (`SEC-10`), and pre-flight validation data protection (`SEC-12`).

---

### Stage 5: Exact Vector Similarity Search Implementation
- **Goal:** Implement pre-filtered exact cosine distance similarity search adhering to security invariants.
- **Files Modified:**
  - `src/rag/storage/store.py`
- **Implementation Details:**
  1. Implement `query_similar(query_vector: Sequence[float], org_id: str, authorized_tiers: Sequence[str], limit: int = 5) -> List[KBArticleResult]`:
     - **Validation:**
       - `validate_uuid_v4(org_id)`
       - `authorized_tiers` must be non-empty sequence where every item is in `{'public', 'internal_staff', 'admin_only'}`.
       - `len(query_vector) == 384` and all finite floats.
       - `limit > 0`.
     - **Parameterized SQL Query (Security Invariant D-003):**
       ```sql
       SELECT 
           id,
           document_id,
           chunk_index,
           title,
           content,
           access_level,
           1.0 - (embedding <=> %(query_vector)s::vector) AS similarity_score
       FROM knowledge_base_articles
       WHERE org_id = %(org_id)s
         AND access_level = ANY(%(authorized_tiers)s)
       ORDER BY embedding <=> %(query_vector)s::vector ASC
       LIMIT %(limit)s;
       ```
     - **Result Mapping:**
       - Instantiates `KBArticleResult` for each row.
       - Formats `similarity_score = round(score, 4)`.
       - Returns `List[KBArticleResult]`.
- **Verification Gates:**
  - Query construction tests verify SQL syntax and parameter bindings.
  - Integration tests verify search returns correct chunks and similarity scores.

---

### Stage 6: Authoritative Automated Test Suite & Negative Security Matrix
- **Goal:** Implement the comprehensive automated test suite covering all functional, idempotency, and security test cases.
- **Files Created:**
  - `tests/test_m6_storage.py`
- **Implementation Details:**
  1. **Tier 1: Unit & Query Builder Tests (100% Offline):**
     - `test_storage_config_defaults_and_validation`
     - `test_kb_article_result_contract_dict`
     - `test_preflight_validation_homogeneous_tenant`
     - `test_preflight_validation_sequential_continuity`
     - `test_preflight_validation_vector_dimensions`
     - `test_query_builder_prefilter_clauses`
     - `test_exception_hierarchy`
  2. **Tier 2: Live pgvector Integration Tests (`@pytest.mark.integration`):**
     - Fixture `db_store`: checks `check_connection(config)`; skips test cleanly if database container is not running.
     - Fixture `clean_tables`: resets tables before test runs.
     - **Negative Security Matrix Tests (`SEC-01` through `SEC-12`):**
       - `test_sec01_cross_tenant_query_isolation_org_a`
       - `test_sec02_cross_tenant_query_isolation_org_b`
       - `test_sec03_end_customer_tier_restriction`
       - `test_sec04_support_agent_tier_restriction`
       - `test_sec05_org_admin_full_tier_access`
       - `test_sec06_pre_retrieval_limit_masking_defense`
       - `test_sec07_empty_and_invalid_access_tiers`
       - `test_sec08_nonexistent_org_id`
       - `test_sec09_vector_dimension_enforcement`
       - `test_sec10_scoped_document_replacement_isolation`
       - `test_sec11_batch_tenant_contamination_rejection`
       - `test_sec12_preflight_validation_data_protection`
     - **Functional & Idempotency Tests (`F-01` through `F-08`):**
       - `test_f01_schema_idempotency`
       - `test_f02_organization_seeding_idempotency`
       - `test_f03_document_replacement_idempotency`
       - `test_f04_document_shrinkage_handling`
       - `test_f05_primary_key_traceability`
       - `test_f06_exact_vector_retrieval_accuracy`
       - `test_f07_document_deletion`
       - `test_f08_get_chunk_count`
- **Verification Gates:**
  - `python3 -m pytest tests/test_m6_storage.py -v` passes 100% of tests.
  - Running without database container skips Tier 2 tests gracefully while passing all Tier 1 tests.

---

### Stage 7: Full-Corpus Stage 0 Integration Smoke Verification
- **Goal:** Ingest all 113 real EmbeddedChunks from M5 across all 10 raw documents into the live database and execute semantic retrieval verification.
- **Test Implementation in `tests/test_m6_storage.py`:**
  - `test_stage0_corpus_ingestion_and_retrieval_benchmark`:
    1. Parse all 10 raw Markdown documents in `data/raw/` using M3 `chunk_document`.
    2. Generate 113 real embeddings using M5 `SentenceTransformerEmbeddingClient` (`all-MiniLM-L6-v2`).
    3. Ingest all 113 chunks into `PgVectorStore` via `replace_document_chunks()`.
    4. Assert total chunk count in DB equals exactly 113 (56 Org A, 57 Org B).
    5. Assert primary key `id` matches `chunk.id` (UUID v4) for 100% of chunks.
    6. Execute semantic support query for Org A (e.g. `"How do I request a refund?"`); verify top chunk belongs to Org A refund policy document with similarity score $> 0.50$.
    7. Execute semantic support query for Org B (e.g. `"API rate limit error 429"` ); verify top chunk belongs to Org B rate limit guide with similarity score $> 0.50$.
    8. Measure and log observational performance telemetry: ingestion duration, chunks/sec, and retrieval query latency.
- **Verification Gates:**
  - 100% pass across all correctness and security assertions.
  - Retrieval latency $< 10\text{ ms}$ on CPU.

---

### Stage 8: Documentation, Changelog & Architectural Updates
- **Goal:** Document the M6 deliverable, design decisions, and update project status tracking.
- **Files Modified/Created:**
  - `docs/design/06-database-pgvector.md` (author design document detailing schema, benchmarks, and query mechanics)
  - `docs/STATUS.md` (record M6 completion and mark M7 as next milestone)
  - `docs/CHANGELOG.md` (record M6 deliverable entries)
  - `docs/README.md` (index new plan, spec, and design docs)
  - `.env.example` (finalize environment variable documentation)

---

### Stage 9: Read-Only Audit & Milestone Closeout
- **Goal:** Perform an exhaustive, independent read-only audit of the entire repository diff before task completion.
- **Execution Checklist:**
  1. Inspect Git diff for unintended modifications, commented code, or leftover debugging print statements.
  2. Confirm zero backend files or containers were touched or modified.
  3. Verify all 79 baseline tests + new M6 tests pass cleanly (`python3 -m pytest -v`).
  4. Verify zero PII or credentials in code, logs, or commit diff.
  5. Formulate concise milestone completion report with suggested commit message.

---

## 5. Comprehensive Test & Security Verification Matrix

### 5.1 Negative Security Test Matrix (`SEC-01` through `SEC-12`)

| Test ID | Test Scenario | Actor / Context | Injected Query / Action | Expected Result | Invariant Verified |
|---|---|---|---|---|---|
| **SEC-01** | Cross-Tenant Query Isolation | Org A Caller (Alice) | Query text semantically identical to Org B document | Returns 0 results from Org B | Invariant: Strict tenant isolation (`WHERE org_id = $1`) |
| **SEC-02** | Cross-Tenant Inverse Isolation | Org B Caller (Dave) | Query text semantically identical to Org A document | Returns 0 results from Org A | Invariant: Strict tenant isolation (`WHERE org_id = $1`) |
| **SEC-03** | End Customer Tier Restriction | End_Customer (Charlie) | Query text matching `internal_staff` & `admin_only` SOPs | Returns strictly `public` docs; 0% internal/admin results | Invariant: Tier restriction (`access_level = ANY($2)`) |
| **SEC-04** | Support Agent Tier Restriction | Support_Agent (Bob) | Query text matching `admin_only` SOPs | Returns `public` and `internal_staff`; 0% `admin_only` | Invariant: Tier restriction (`access_level = ANY($2)`) |
| **SEC-05** | Admin Full Tier Access | Org_Admin (Alice) | Query text matching all 3 tiers | Returns top relevant chunks across all tiers | Invariant: Admin visibility |
| **SEC-06** | Pre-Retrieval Limit Masking Defense | End_Customer (Charlie) | 10 `admin_only` chunks with sim 0.99; 5 `public` chunks with sim 0.70. Query with `limit=5`. | Returns the 5 `public` chunks (not 0 chunks) | Invariant: Filtering occurs BEFORE `LIMIT` in SQL, preventing masking denial of service |
| **SEC-07** | Empty / Invalid Access Tiers | Caller with `tiers=[]` or invalid tier | Arbitrary search query | Fast-fails with `StorageValidationError` or returns empty list | Invariant: Fail-safe authorization |
| **SEC-08** | Non-Existent Organization ID | Unknown Org UUID | Arbitrary search query | Returns exactly 0 results | Invariant: Tenant integrity |
| **SEC-09** | Vector Dimension Enforcement | Vector length $\ne 384$ (e.g. 1536 or 128) | Insert or Query | Fast-fails in Python validator and rejected by pgvector | Invariant: RFC-01 384-d enforcement |
| **SEC-10** | Scoped Document Replacement Isolation | Org A Caller | `replace_document_chunks` for Document X in Org A | Strictly deletes chunks for Document X in Org A; Org B and other Org A documents unaffected | Invariant: Scoped document lifecycle |
| **SEC-11** | Batch Tenant Contamination Rejection | Ingestion Batch | Attempt to pass chunks with mixed tenants into `insert_chunks` or `replace_document_chunks` | **Raises `StorageValidationError` before SQL execution**; zero DB records modified | Invariant: Pre-flight tenant gating |
| **SEC-12** | Pre-Flight Validation Data Protection | Ingestion Caller | Call `replace_document_chunks` with an invalid chunk in sequence (e.g. wrong org_id or gap) | **Raises `StorageValidationError`**; asserts previous chunks in DB are **NOT deleted** | Invariant: Pre-flight fail-safe |

### 5.2 Functional & Idempotency Test Matrix (`F-01` through `F-08`)

| Test ID | Test Scenario | Description |
|---|---|---|
| **F-01** | Schema Idempotency | `initialize_schema()` executes multiple times without error or table destruction. |
| **F-02** | Organization Seeding Idempotency | Repeated seeding runs do not raise errors or duplicate organizations. |
| **F-03** | Document Replacement Idempotency | Re-ingesting a document replaces chunks cleanly; total active rows match exactly. |
| **F-04** | Document Shrinkage Handling | Re-chunking a document to fewer chunks cleans up orphaned chunks atomically via `replace_document_chunks()`. |
| **F-05** | Primary Key Traceability | Assert that `knowledge_base_articles.id` matches upstream `DocumentChunk.chunk_id` (UUID v4) for 100% of inserted chunks. |
| **F-06** | Exact Vector Retrieval Accuracy | Search known queries; verify top retrieved chunk matches expected ground-truth document with high similarity score. |
| **F-07** | Full Corpus Ingestion Smoke | Ingest all 113 real EmbeddedChunks from M5; verify 100% count match and metadata integrity. |
| **F-08** | Document Deletion | `delete_document(doc_id, org_id)` cleanly removes all chunks of that document without side-effects. |

---

## 6. Implementation Rollout Phases & File Boundaries

| Phase | Description | Deliverable Files | Gating Criteria |
|---|---|---|---|
| **Phase 1** | Dependencies & Config | `requirements.txt`, `.env.example`, `src/rag/storage/__init__.py`, `models.py`, `exceptions.py` | Package imports clean; unit tests pass. |
| **Phase 2** | Isolated Docker Setup | `docker/docker-compose.rag-db.yml`, `docker/init-rag-db.sql` | Container healthy on port 5434; extensions active; DDL matches `a60f22bfa6a3`. |
| **Phase 3** | Connection Management | `src/rag/storage/connection.py` | Pool initialized; health probe succeeds; RLS session hook ready. |
| **Phase 4** | Ingestion & Store | `src/rag/storage/store.py` (replace_document_chunks, insert_chunks) | Pre-flight validation & atomic replacement verified. |
| **Phase 5** | Exact Vector Search | `src/rag/storage/store.py` (query_similar) | Cosine search & prefiltering verified. |
| **Phase 6** | Automated Test Suite | `tests/test_m6_storage.py` (SEC-01..12, F-01..08) | 100% test pass (unit + integration). |
| **Phase 7** | Full Corpus Smoke | `test_stage0_corpus_ingestion_and_retrieval_benchmark` | 113 chunks in DB; ground-truth queries pass. |
| **Phase 8** | Documentation | `docs/design/06-database-pgvector.md`, `STATUS.md`, `CHANGELOG.md`, `README.md` | Docs indexed and consistent. |
| **Phase 9** | Audit & Closeout | Completion report and suggested commit message | Clean diff; all tests pass; user approval. |

---

## 7. Acceptance Criteria & Definition of Done

Milestone M6 will be considered complete when the following criteria are satisfied:

1. **Dedicated Database Execution:** Local container `rag_pgvector_db` runs on port `5434` with `uuid-ossp` and `vector` extensions enabled.
2. **Schema & Constraint Parity:** Schema matches Shared Team Contract v3.0 Locked §5 and backend migration `a60f22bfa6a3` (`organizations` and `knowledge_base_articles.embedding vector(384)`).
3. **Primary Key Alignment:** 100% of inserted chunks use upstream `DocumentChunk.chunk_id` (UUID v4) as their database primary key `id`.
4. **Pre-Flight Validated Document Replacement:** `replace_document_chunks` validates the entire batch in memory before issuing any SQL, ensuring invalid or mixed-tenant inputs never destroy or alter existing database records (`SEC-11`, `SEC-12`).
5. **Exact Vector Search Ground Truth:** Retrieval uses exact vector distance calculation (`<=>`), achieving top semantic accuracy without index approximations.
6. **Pre-Retrieval SQL Filtering Enforced:** All retrieval queries filter by `org_id = $1 AND access_level = ANY($2)` inside PostgreSQL before vector distance calculation and `LIMIT`.
7. **Zero Cross-Tenant Leakage:** Security tests verify that searching with Org A context returns 0 chunks from Org B, and vice versa (`SEC-01`, `SEC-02`).
8. **Pre-Retrieval Masking Defense Verified:** Tests prove that when the top $K$ most similar items in the database are unauthorized, the system successfully returns the top $K$ authorized items (`SEC-06`).
9. **Test Suite Health:** All existing 79 unit/integration tests from M1–M5 plus all new M6 tests pass cleanly. Tier 1 unit tests run 100% offline.
10. **Documentation Delivered:** Specification, design doc, changelog, and status updates committed to `docs/`.
