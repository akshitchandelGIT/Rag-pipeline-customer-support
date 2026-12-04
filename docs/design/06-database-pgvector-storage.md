# Milestone M6: Database Storage & pgvector Integration

## 1. Architecture & Pipeline Overview
The M6 storage and retrieval subsystem (`src/rag/storage/`) persists 384-dimensional chunk embeddings produced by M3 (`chunk_document`) and M5 (`EmbeddingPipeline` + `SentenceTransformerEmbeddingClient`) into PostgreSQL 16 + `pgvector`, and serves pre-filtered exact cosine similarity retrieval adhering to **Shared Team Contract v3.0 Locked (§1 & §5)** and **Decisions D-003 / D-004**.

End-to-end data flow:
1. **Chunking (M3):** Raw Markdown with YAML frontmatter is parsed and chunked into `DocumentChunk` instances with RFC 4122 UUID v4 `chunk_id`s and sequential `0..M-1` `chunk_index` values.
2. **Embedding (M4/M5):** `EmbeddingPipeline` batches chunks per tenant (`org_id`) and encodes them with `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized) into immutable `EmbeddedChunk` objects.
3. **Storage & Transactional Replacement (M6):** `PgVectorStore` validates batches in memory, sets the transaction-local RLS tenant context (`app.current_org_id`), and executes parameterized writes (`insert_chunks`, `replace_document_chunks`, `delete_document`).
4. **Vector Retrieval (M6):** `PgVectorStore.query_similar` validates inputs in memory, sets `app.current_org_id`, filters by `org_id` and `access_level = ANY(...)` in SQL **before** cosine distance ranking (`<=>`) and `LIMIT`, and returns `KBArticleResult` objects.

## 2. Database Setup & Isolated Docker Environment
- **Compose file:** `docker/docker-compose.rag-db.yml`
  - **Service / Container:** `rag_postgres` / `rag_pgvector_db` (`pgvector/pgvector:pg16`)
  - **Port Mapping:** Host `127.0.0.1:5434` -> Container `5432` (localhost-only, isolated from host PostgreSQL on `5432` and backend container on `5433`)
  - **Volume:** `rag_pgvector_data`
  - **Initialization:** `./init-rag-db.sql:/docker-entrypoint-initdb.d/init-rag-db.sql:ro`
- **Startup & Health Check:**
  ```bash
  docker compose -f docker/docker-compose.rag-db.yml up -d
  docker compose -f docker/docker-compose.rag-db.yml ps
  ```

## 3. Connection Configuration & Environment Variables
`StorageConfig` (`src/rag/storage/models.py`) loads defaults or environment overrides via `StorageConfig.from_env()`:
- `RAG_POSTGRES_HOST` (default: `localhost`)
- `RAG_POSTGRES_PORT` (default: `5434`)
- `RAG_POSTGRES_DB` (default: `rag_storage_db`)
- `RAG_POSTGRES_USER` (default: `postgres`)
- `RAG_POSTGRES_PASSWORD` (default: `postgres`)
- `RAG_POSTGRES_MIN_CONNECTIONS` (default: `1`)
- `RAG_POSTGRES_MAX_CONNECTIONS` (default: `10`)
- `RAG_POSTGRES_TIMEOUT_SECONDS` (default: `5.0`)
- `DATABASE_URL` (optional full DSN override)

See `.env.example` for template values (no real secrets stored in Git).

## 4. Schema & Table Structure
Defined in `docker/init-rag-db.sql` and `src/rag/storage/connection.py` (`initialize_schema`), matching backend migration `a60f22bfa6a3`:
- **Extensions:** `uuid-ossp`, `vector`
- **`organizations`:** `id UUID PRIMARY KEY`, `name VARCHAR(255) NOT NULL`, `slug VARCHAR(100) NOT NULL UNIQUE`, `created_at TIMESTAMPTZ`
- **`knowledge_base_articles`:**
  - `id UUID PRIMARY KEY` (M3 UUID v4 `chunk_id`)
  - `org_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE`
  - `document_id UUID NOT NULL`
  - `chunk_index INTEGER NOT NULL DEFAULT 0`
  - `title VARCHAR(255) NOT NULL`
  - `content TEXT NOT NULL`
  - `access_level VARCHAR(32) NOT NULL` (`CHECK (access_level IN ('public', 'internal_staff', 'admin_only'))`)
  - `embedding VECTOR(384)`
  - `created_at TIMESTAMPTZ DEFAULT NOW()`
- **Indexes:** B-Tree indexes `idx_kb_lookup (org_id, access_level)`, `ix_knowledge_base_articles_org_id`, `ix_knowledge_base_articles_document_id`, `ix_knowledge_base_articles_access_level`. Exact vector search is used (no HNSW index).

## 5. Tenant Isolation & Row-Level Security (RLS)
- **Table Policy (`b71e33cfa5d2` parity):** `knowledge_base_articles` enables RLS with `tenant_isolation_policy` (`USING (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid)`).
- **Fail-Closed Non-Superuser Role:** `app_user` (`PASSWORD 'app_password'`) is non-superuser and non-table-owner; queries without `app.current_org_id` set return 0 rows.
- **Session Context Hooks (`src/rag/storage/connection.py`):**
  - `set_tenant_session_context(conn, org_id)` executes `SELECT set_config('app.current_org_id', %s, true);` (transaction-local).
  - `create_connection_pool` configures `register_vector` on connect and `reset_connection` (`conn.rollback()` + `RESET app.current_org_id;`) on pool return to prevent cross-request tenant leakage.

## 6. Storage Operations (`PgVectorStore`)
Implemented in `src/rag/storage/store.py`:
- `seed_organizations(orgs)`: Validates `(org_id, name, slug)` 3-tuples (UUID v4 `org_id`) and executes `INSERT ... ON CONFLICT (id) DO NOTHING`.
- `insert_chunks(chunks)`: Pre-flight validates `EmbeddedChunk` types, homogeneous `org_id` across the batch, UUID v4 IDs, `VALID_ACCESS_LEVELS`, 384 finite floats, `chunk_index >= 0`, and non-empty `content` before parameterized `INSERT ... ON CONFLICT (id) DO NOTHING`.
- `replace_document_chunks(document_id, org_id, chunks)`: Implements Decision D-004 fail-safe 3-stage replacement:
  1. Pre-flight in-memory validation (UUIDs, `document_id` match, contiguous `0..M-1` `chunk_index`, unique chunk IDs).
  2. Scoped `DELETE FROM knowledge_base_articles WHERE org_id = %(org_id)s AND document_id = %(document_id)s;` inside `conn.transaction()`.
  3. Batch `INSERT` of replacement chunks (or empty list to purge). Any error rolls back the entire transaction, preserving original rows.
- `delete_document(document_id, org_id)`: Scoped deletion by `org_id` and `document_id` inside a transaction with `set_tenant_session_context`.
- `get_chunk_count(org_id=None)`: Returns total or tenant-scoped chunk count.

## 7. Vector Retrieval API & Filtering Behavior
`PgVectorStore.query_similar(query_vector, org_id, authorized_tiers, limit=5) -> List[KBArticleResult]`:
- **Pre-Flight Validation (0 DB calls on invalid input):** Validates `org_id` (UUID v4), `authorized_tiers` (non-empty sequence of `VALID_ACCESS_LEVELS`), `query_vector` (384 finite floats, excluding `bool`), and `limit` (`int > 0`, excluding `bool`).
- **Parameterized SQL Prefiltering:**
  ```sql
  SELECT id, document_id, chunk_index, title, content, access_level,
         1.0 - (embedding <=> %(query_vector)s::vector) AS similarity_score
  FROM knowledge_base_articles
  WHERE org_id = %(org_id)s
    AND access_level = ANY(%(authorized_tiers)s)
  ORDER BY embedding <=> %(query_vector)s::vector ASC
  LIMIT %(limit)s;
  ```
- **Contract Output:** Returns `KBArticleResult` instances (`similarity_score = round(float(score), 4)`) with `to_contract_dict()` matching Shared Team Contract v3.0 §5.

## 8. Embedding Model, Dimensions & Compatibility
- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, cosine distance `<=>`).
- **Query Budget:** `EmbeddingPipeline.embed_query` enforces the 256-token sequence ceiling via WordPiece `count_tokens()`.

## 9. Ingestion-to-Retrieval Flow & Representative Results
Validated end-to-end in `TestM6Stage7RealCorpusEndToEnd` (`tests/test_m6_storage.py`) across all 10 raw documents in `data/raw/` (56 Org A chunks + 57 Org B chunks = 113 chunks) using real `all-MiniLM-L6-v2` weights:
- **Q1 (Org A, `["public"]`):** *"How do I reset a forgotten password or recover my locked account?"* -> Top hit: `Password Reset and Account Recovery` (`chunk=8`, `score=0.5894`, `public`).
- **Q2 (Org A, `["public", "internal_staff"]`):** *"What is the procedure for escalating a P1 critical ticket?"* -> Top hit: `Ticket Prioritization and Escalation SOP` (`chunk=7`, `score=0.7019`, `internal_staff`).
- **Q3 (Org A, `["public", "internal_staff", "admin_only"]`):** *"When is a customer eligible for a refund and who approves it?"* -> Top hit: `Refund Eligibility and Approval Policy` (`chunk=4`, `score=0.6943`, `admin_only`). Same query with `["public"]` excluded all `admin_only` chunks.
- **Q4 (Org B, `["public"]`):** *"How do I set up my VertexFlow workspace during the first week?"* -> Top hit: `Getting Started with the Support Platform` (`chunk=0`, `score=0.7837`, `public`, VertexFlow content only).

## 10. Running Tests
- **Full suite (offline + live DB on port 5434 + real model if cached):**
  ```bash
  .venv/bin/python3 -m pytest
  ```
- **M6 Storage suite only:**
  ```bash
  .venv/bin/python3 -m pytest tests/test_m6_storage.py -v
  ```
- Live DB tests skip automatically if PostgreSQL on port `5434` is unreachable (`@skip_if_no_db`); real-model Stage 7 test skips automatically if `all-MiniLM-L6-v2` is not cached locally (`@skip_if_no_real_model`).

## 11. Integration Considerations for Backend / LangGraph Team
- **Trusted Auth Context Only:** `org_id` and `authorized_tiers` (`End_Customer -> ["public"]`, `Support_Agent -> ["public", "internal_staff"]`, `Org_Admin -> ["public", "internal_staff", "admin_only"]`) must come from verified JWT/auth middleware, never from user prompts or LLM output.
- **Schema Parity:** `knowledge_base_articles` matches backend migration `a60f22bfa6a3` and RLS policy `b71e33cfa5d2`.
- **Re-ingestion:** Always use `replace_document_chunks(document_id, org_id, chunks)` when updating documents because chunk IDs are non-deterministic UUID v4 (Decision D-004).
- **Contract §1 Legacy Placeholders vs. Operational UUID v4 IDs:** `docs/CONTRACTS.md` §1 and `docker/init-rag-db.sql` retain deterministic non-v4 placeholder org UUIDs (`11111111-1111-1111-1111-111111111111`, `22222222-2222-2222-2222-222222222222`). Because `validate_storage_uuid_v4()` strictly enforces RFC 4122 UUID v4, the real corpus (`data/raw/`), M3/M6 ingestion suites, and M7 quality/filter evaluations use valid UUID v4 tenant IDs (`11111111-1111-4111-8111-111111111111` for Org A and `22222222-2222-4222-8222-222222222222` for Org B), while the non-v4 Contract §1 placeholders are confined to negative validation tests.

## 12. Known Limitations, Deferred Items & Follow-Up Register
| ID | Item | Status | Notes |
|---|---|---|---|
| **M6-FU-01** | **Localhost-only Docker port-binding hardening** (`127.0.0.1:5434:5432` instead of `0.0.0.0:5434:5432` in `docker/docker-compose.rag-db.yml`) | **Resolved in Compose Config** | Updated `docker/docker-compose.rag-db.yml` to `127.0.0.1:${RAG_POSTGRES_PORT:-5434}:5432` and validated via `docker compose config`. |
| **M6-FU-02** | **HNSW / ANN vector index** | **Deferred by Design** | Exact cosine scan (`<=>`) is used for M6–M7 (~113 chunks); HNSW deferred until corpus scale warrants approximate search. |
| **M6-FU-03** | **`bool` guard on `chunk_index` and integer/float config fields** | **Resolved** | Added explicit `not isinstance(..., bool)` rejection in `PgVectorStore._validate_chunk_common`, `StorageConfig.__post_init__`, and `KBArticleResult.__post_init__`, verified by 6 new unit tests in `TestM6FinalizationBoolRejection`. |
| **M6-FU-04** | **Milestone M7 evaluation harness** | **Resolved in M7** | Implemented and verified in `src/rag/evaluation/` (`SPEC-07`), `eval/datasets/kb_eval_v1.json` (`28` quality + `15` security cases), `eval/reports/m7_baseline/`, `tests/test_m7_evaluation.py` (`47/47` passing), and `docs/experiments/07-baseline-retrieval-evaluation.md`. |
