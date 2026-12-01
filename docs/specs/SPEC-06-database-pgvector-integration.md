# Specification SPEC-06: Database Storage & pgvector Integration

**Milestone:** M6 — Database Storage & pgvector Integration  
**Author:** Akshit Chandel (RAG & Knowledge Base Track)  
**Status:** Staged Specification — Reconciled with UUID v4 & Backend Schema Reconnaissance (Implementation Gated)  
**Governing Plan:** Approved Milestone M6 Implementation Plan ([06-database-pgvector-plan.md](../plans/06-database-pgvector-plan.md))  
**Governing Team Contract:** Shared Team Contract v3.0 Locked ([CONTRACTS.md](../CONTRACTS.md) §5) & RFC-01 ([RFC-01-embedding-dimension-amendment.md](../contracts/RFC-01-embedding-dimension-amendment.md))  
**Governing Architectural Decisions:** Decision D-001 (CLI-First), D-002 (Dataset-Driven), D-003 (Pre-Retrieval SQL Filtering), D-004 (UUID v4 Standardization)  
**Target Database Engine:** PostgreSQL 16 with `pgvector` extension (`pgvector/pgvector:pg16` on isolated port `5434`)  
**Target Table:** `knowledge_base_articles` (with referenced `organizations`)  
**Target Vector Column:** `embedding VECTOR(384)` ($L_2$ unit normalized)  
**Target Module:** `src/rag/storage/`  
**Target Test Suite:** `tests/test_m6_storage.py`  
**Date:** 2026-11-30  

---

## 1. Purpose, Scope, and System Context

### 1.1 Purpose
This technical specification formalizes the architecture, schema definitions, constraints, primary key alignment, idempotent ingestion mechanics, pre-retrieval SQL query structures, security invariants, and testing protocols for the **Database Storage & pgvector Integration** subsystem of the Multi-Tenant B2B Customer Support RAG Knowledge Base.

Milestones M1 through M5 established section-aware Markdown chunking (producing RFC 4122 UUID v4 `DocumentChunk` payloads per Decision D-004) and in-process CPU neural embedding inference (producing 384-dimensional unit-normalized `EmbeddedChunk` payloads). Milestone M6 provisions an independent, local containerized PostgreSQL 16 + pgvector storage engine, enabling durable persistence and secure, tenant-isolated vector similarity retrieval without depending on the shared backend service.

### 1.2 In-Scope
1. **Isolated Local Database Provisioning:** Specification of a standalone Docker Compose service (`rag_pgvector_db`) running `pgvector/pgvector:pg16` on dedicated host port `5434` and database `rag_storage_db`, completely isolated from host PostgreSQL (port `5432`) and backend containers (port `5433`).
2. **Backend Schema Parity (`a60f22bfa6a3`):** DDL definitions for `organizations` and `knowledge_base_articles` strictly adhering to the backend's confirmed migration without adding uncontracted composite unique constraints.
3. **Primary Key Alignment (UUID v4, Decision D-004):** Direct mapping of upstream `DocumentChunk.chunk_id` (RFC 4122 UUID v4) to `knowledge_base_articles.id`.
4. **Fail-Safe Transactional Document Replacement (`replace_document_chunks`):**
   - 3-stage protocol: Pre-flight in-memory batch validation, scoped deletion within a transaction, and batch insertion with commit/rollback atomicity.
   - Pre-flight rejection of mixed-tenant batches and malformed chunks before any SQL is dispatched, guaranteeing existing database records are never destroyed on invalid input.
5. **Exact Vector Similarity Search:** Specification of exact cosine distance retrieval (`<=>`) on prefiltered candidate sets, guaranteeing 100% ground-truth mathematical precision against our test dataset (HNSW index explicitly deferred).
6. **Pre-Retrieval SQL Security Invariant (D-003):** Filtering by tenant (`org_id`) and authorized access tiers (`access_level = ANY(...)`) executed in PostgreSQL *before* vector distance calculation and *before* `LIMIT`.
7. **Backend RLS Compatibility:** Session-context hook supporting `SET LOCAL app.current_org_id = %(org_id)s;` matching backend migration `b71e33cfa5d2`.
8. **Illustrative Local Testing Policy:** Specification of role-to-tier mappings used during local testing, decoupled from dynamic backend RBAC.
9. **Negative Security Testing Matrix:** Formal test definitions verifying zero cross-tenant leakage, access-tier boundaries, limit-masking defenses, fail-safe empty tier handling, tenant-scoped document replacement, and mixed-tenant batch rejection.
10. **Two-Tier Test Isolation:** Tier 1 offline unit tests (zero database requirement) and Tier 2 live integration tests (containerized pgvector).

### 1.3 Out-of-Scope (Strict Execution Boundaries)
- **HNSW Index Implementation (DEFERRED):** HNSW approximate index creation (`CREATE INDEX ... USING hnsw`) is explicitly deferred. M6 uses exact vector scanning (`ORDER BY embedding <=> query_vector`). HNSW will be evaluated in a subsequent benchmarked optimization milestone.
- **No Direct Backend Dependency:** No mounting of backend code, execution of backend Alembic migrations, or reliance on running backend containers.
- **No Implementation Code / Git Operations:** Authoring this specification does not install packages, execute DDL, launch containers, stage files, commit, or push.

---

## 2. Database Setup & Environmental Isolation

### 2.1 Environmental Port Topology & Collision Prevention
The host workstation contains multiple PostgreSQL instances. To ensure total isolation and prevent environment collisions, the RAG storage subsystem binds strictly to port **`5434`**:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        Developer Workstation Host                      │
├────────────────────────────────┬───────────────────────────────────────┤
│ Port 5432 (Host Native)        │ Ubuntu PostgreSQL 14 (Peer Auth)      │
│ Port 5433 (Backend Container)  │ support_ai_postgres (Docker Compose)  │
│ Port 5434 (RAG Container)      │ rag_pgvector_db (pgvector/pg16)       │
└────────────────────────────────┴───────────────────────────────────────┘
```

### 2.2 Dedicated Docker Compose Specification (`docker/docker-compose.rag-db.yml`)
```yaml
services:
  rag_postgres:
    image: pgvector/pgvector:pg16
    container_name: rag_pgvector_db
    restart: unless-stopped
    environment:
      POSTGRES_USER: ${RAG_POSTGRES_USER:-postgres}
      POSTGRES_PASSWORD: ${RAG_POSTGRES_PASSWORD:-postgres}
      POSTGRES_DB: ${RAG_POSTGRES_DB:-rag_storage_db}
    ports:
      - "${RAG_POSTGRES_PORT:-5434}:5432"
    volumes:
      - rag_pgvector_data:/var/lib/postgresql/data
      - ./init-rag-db.sql:/docker-entrypoint-initdb.d/init-rag-db.sql:ro
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U ${RAG_POSTGRES_USER:-postgres} -d ${RAG_POSTGRES_DB:-rag_storage_db}"]
      interval: 3s
      timeout: 3s
      retries: 5

volumes:
  rag_pgvector_data:
```

### 2.3 Container Port Mapping Mechanics
- **Host Port:** `5434` (configurable via `RAG_POSTGRES_PORT`).
- **Container Port:** `5432` (standard internal PostgreSQL listening port).
- **Network Scope:** Binds to `0.0.0.0:5434` on host; clients connect via `localhost:5434`.

---

## 3. Database Schema, Constraints & Primary Key Alignment

### 3.1 DDL Schema Definition (`docker/init-rag-db.sql`)
Strictly matches backend migration `a60f22bfa6a3`:

```sql
-- 1. Enable Required Extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";

-- 2. Organizations Table (Referential Integrity Root)
CREATE TABLE IF NOT EXISTS organizations (
    id UUID PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    slug VARCHAR(64) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_organizations_slug ON organizations (slug);

-- 3. Knowledge Base Articles Table
CREATE TABLE IF NOT EXISTS knowledge_base_articles (
    id UUID PRIMARY KEY,
    org_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    document_id UUID NOT NULL,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    access_level VARCHAR(32) NOT NULL,
    embedding VECTOR(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_kb_access_level CHECK (access_level IN ('public', 'internal_staff', 'admin_only'))
);

-- 4. Prefiltering & Operational B-Tree Indexes (Matching Backend a60f22bfa6a3)
CREATE INDEX IF NOT EXISTS idx_kb_lookup ON knowledge_base_articles (org_id, access_level);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_document_id ON knowledge_base_articles (document_id);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_org_id ON knowledge_base_articles (org_id);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_access_level ON knowledge_base_articles (access_level);
```

### 3.2 Schema Constraints & Invariants
1. **`id UUID PRIMARY KEY`:** Unique identifier for each chunk. Directly reuses M3's RFC 4122 UUID v4 `chunk_id` (Decision D-004).
2. **`org_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE`:** Referential integrity constraint guaranteeing chunks cannot exist without a valid organization. Cascades deletion on tenant removal.
3. **`document_id UUID NOT NULL`:** UUID v4 grouping all chunks of a source document.
4. **`chunk_index INTEGER NOT NULL DEFAULT 0`:** 0-based sequential ordering ($0 \dots N-1$).
5. **`chk_kb_access_level`:** Database-level `CHECK` constraint enforcing that `access_level` strictly belongs to `{'public', 'internal_staff', 'admin_only'}`.
6. **Absence of Synthetic Composite Unique Constraints:** Conforming strictly to backend migration `a60f22bfa6a3`, the table defines only `PrimaryKeyConstraint('id')`. Logical chunk ordering is governed by `(document_id, chunk_index)` and verified by application pre-flight validation.
7. **`embedding VECTOR(384)`:** Hard pgvector type constraint requiring exactly 384 dimensions. Rejects any vector whose dimension $\ne 384$.

### 3.3 Primary Key Alignment with Milestone M3 (Decision D-004)
- **UUID v4 Specification:** In Milestone M3, `DocumentChunk.chunk_id` is an RFC 4122 UUID v4 generated via `str(uuid.uuid4())`.
- **Primary Key Mapping:** The column `knowledge_base_articles.id` directly stores `chunk_id`.
- **Architectural Benefits:**
  1. **Zero ID Translation:** Identical UUID v4 identifies the chunk in chunking logs, embedding containers (`EmbeddedChunk.id`), database storage, and retrieval results (`KBArticleResult.chunk_id`).
  2. **No Surrogate Keys:** Eliminates auto-increment sequences or secondary synthetic IDs.
  3. **Decoupled from Re-Chunking:** Chunk IDs are independent random identifiers. Re-chunking replaces the document's chunks transactionally without relying on ID derivation stability.

---

## 4. Ingestion Lifecycle & Fail-Safe Document Replacement

### 4.1 Ingestion Model Shift (Decision D-004)
Under Decision D-004, chunk IDs are freshly generated UUID v4s on each chunking pass. Consequently:
- Primary-key upsert (`ON CONFLICT (id) DO UPDATE`) cannot be used for document re-ingestion, because newly generated chunks possess different UUID v4s that will never collide with previously stored chunks.
- Idempotent re-ingestion is therefore modeled strictly as **transactional document-level replacement (`replace_document_chunks`)**.

### 4.2 Fail-Safe 3-Stage Atomic Document Replacement (`replace_document_chunks`)

```
                       [ replace_document_chunks Invocation ]
                                         │
                                         ▼
            ┌────────────────────────────────────────────────────────┐
            │ Stage 1: Pre-Flight In-Memory Validation (0 DB Calls)  │
            │ - Validate document_id and org_id UUID v4 format       │
            │ - Assert ALL chunks: org_id, doc_id, valid UUID v4 ID  │
            │ - Reject mixed-tenant batches immediately              │
            │ - Validate sequential continuity (indices 0..M-1)      │
            │ - Validate 384-d finite vectors and valid access tiers │
            │ * IF INVALID: RAISE IMMEDIATELY. ZERO SQL EXECUTED.    │
            └────────────────────────────┬───────────────────────────┘
                                         │ (Only when 100% valid)
                                         ▼
            ┌────────────────────────────────────────────────────────┐
            │ Stage 2: Scoped Deletion inside Transaction            │
            │ BEGIN TRANSACTION;                                     │
            │ DELETE WHERE org_id = $1 AND document_id = $2;         │
            └────────────────────────────┬───────────────────────────┘
                                         │
                                         ▼
            ┌────────────────────────────────────────────────────────┐
            │ Stage 3: Batch Insertion & Atomic Commit               │
            │ INSERT chunks INTO knowledge_base_articles...          │
            │ COMMIT TRANSACTION;                                    │
            │ * ON ANY SQL FAILURE: ROLLBACK RESTORES PREVIOUS STATE │
            └────────────────────────────────────────────────────────┘
```

#### Stage 1: Pre-Flight In-Memory Validation (Zero Database Contact)
Before opening a database cursor, beginning a transaction, or issuing any SQL command:
1. Validate `document_id` and `org_id` are canonical RFC 4122 UUID v4 strings.
2. If `chunks` is non-empty:
   - Verify every element is an instance of `EmbeddedChunk`.
   - Verify that for every chunk $c \in \text{chunks}$:
     - $c.\text{org\_id} == \text{org\_id}$ (mismatch raises `StorageValidationError`).
     - $c.\text{document\_id} == \text{document\_id}$ (mismatch raises `StorageValidationError`).
     - `validate_uuid_v4(c.id)` (mismatch raises `StorageValidationError`).
     - $c.\text{access\_level} \in \{\text{'public'}, \text{'internal\_staff'}, \text{'admin\_only'}\}$ (mismatch raises `StorageValidationError`).
     - $\text{len}(c.\text{embedding}) == 384$ and all values are finite floats.
   - **Reject Mixed-Tenant Batches:** If chunks from differing tenants are co-mingled, raise `StorageValidationError` immediately.
   - **Sequential Continuity Verification:** The set of `chunk_index` values across `chunks` must form the exact contiguous sequence $\{0, 1, \dots, M-1\}$ where $M = \text{len}(\text{chunks})$. Any duplicate index or gap raises `StorageValidationError`.
3. **Safety Guarantee:** If any chunk fails validation, `StorageValidationError` is raised immediately. **Zero SQL is sent to PostgreSQL. Existing database records are completely untouched.**

#### Stage 2: Scoped Deletion inside Transaction
Only after Stage 1 passes completely, a database transaction is opened:
```sql
BEGIN;
DELETE FROM knowledge_base_articles
WHERE org_id = %(org_id)s
  AND document_id = %(document_id)s;
```
- **Strictly Scoped:** Deletion is bound by **both `org_id` and `document_id`**. It cannot delete chunks belonging to other tenants or other documents within the same tenant.

#### Stage 3: Batch Insertion & Atomic Verification
1. If `chunks` is non-empty, executes batch `INSERT`:
   ```sql
   INSERT INTO knowledge_base_articles (
       id, org_id, document_id, chunk_index, title, content, access_level, embedding, created_at
   ) VALUES (
       %(id)s, %(org_id)s, %(document_id)s, %(chunk_index)s, %(title)s, %(content)s, %(access_level)s, %(embedding)s, NOW()
   );
   ```
2. **Commit or Rollback:**
   - On success: `COMMIT`. If `chunks` was empty, this cleanly purges the document.
   - If any exception occurs during deletion or insertion: `ROLLBACK`. The database restores all previously existing chunks, guaranteeing zero data loss.

### 4.3 Bulk Initial Ingestion (`insert_chunks`)
For initial corpus loading:
- Pre-flight validates batch tenant homogeneity (mixed-tenant batches rejected before SQL execution).
- Validates vector dimensions and UUID v4 IDs.
- Executes batch `INSERT` with `ON CONFLICT (id) DO NOTHING` to protect against identical in-memory chunk re-submissions.

### 4.4 Organization Seeding Idempotency
```sql
INSERT INTO organizations (id, name, slug)
VALUES 
    ('11111111-1111-1111-1111-111111111111', 'Org A', 'org-a'),
    ('22222222-2222-2222-2222-222222222222', 'Org B', 'org-b')
ON CONFLICT (id) DO NOTHING;
```

---

## 5. Embedding Storage & Binary Protocol Serialization

### 5.1 In-Process Vector Serialization
- **Driver:** `psycopg` (v3) with `pgvector.psycopg`.
- **Initialization:** Upon opening a connection pool, the extension adapter is registered:
  ```python
  from pgvector.psycopg import register_vector
  register_vector(conn)
  ```
- **Serialization Flow:**
  - `EmbeddedChunk.embedding` is stored as `Tuple[float, ...]`.
  - Calling `chunk.as_list()` produces a standard Python `List[float]`.
  - `pgvector.psycopg` serializes the Python list directly into PostgreSQL's internal binary representation for `vector(384)`, avoiding ASCII string formatting and precision loss.

### 5.2 Pre-Storage Numerical Validation
Before passing embeddings to the database driver, the repository validates:
1. $\text{len}(v) == 384$.
2. $\forall x \in v: \text{isinstance}(x, \text{float}) \land \text{math.isfinite}(x)$.
3. $\|v\|_2 = 1.0 \pm 10^{-3}$ (unit-normalized hypersphere verification).

---

## 6. Exact Vector Similarity Search Mechanics

### 6.1 Distance Metric & Scoring Formula
- **Distance Operator:** Cosine distance `<=>` in pgvector.
- **Scoring Definition:** For $L_2$ unit-normalized vectors:
  $$\text{similarity\_score} = 1.0 - (\text{embedding} \Leftrightarrow \text{query\_vector})$$
- **Score Range:** $[0.0, 1.0]$ for non-negative semantic correlations.

### 6.2 Pre-Retrieval Filtered SQL Query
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

### 6.3 Query Execution Mechanics & Optimizer Flow
1. **Index Scan on Filter Columns:** PostgreSQL uses the composite B-Tree index `idx_kb_lookup ON (org_id, access_level)` to identify matching rows.
2. **Candidate Reduction:** All rows with differing `org_id` or non-authorized `access_level` are eliminated before computing vector distance.
3. **Exact Distance Calculation:** For the candidate set, PostgreSQL computes exact cosine distance against `%(query_vector)s`.
4. **Top-$K$ Sort & Truncation:** Evaluated candidates are sorted by distance ascending, and the top `limit` results are returned.
5. **Exact Search Rationale (HNSW Deferred):**
   - In a test corpus of 113 chunks, exact scan takes $<0.5\text{ ms}$.
   - Provides 100% recall with zero hyperparameter dependencies ($M, efConstruction, efSearch$).
   - Guarantees that retrieval test assertions validate ground-truth ranking and security boundaries.

---

## 7. Tenant Isolation, Local Testing Policy & Backend RLS Compatibility

### 7.1 Illustrative Local Testing Policy
> [!IMPORTANT]
> **ILLUSTRATIVE LOCAL TESTING POLICY (DECOUPLED FROM BACKEND RBAC)**  
> The role-to-tier mappings below represent an **illustrative local testing policy** designed specifically to exercise and validate the multi-tier retrieval engine and security negative test matrix during Milestone M6.  
> This mapping is **NOT** the finalized or immutable backend authorization contract. In the integrated system, dynamic RBAC and user permission sets are resolved by the backend service and passed into the caller context via `/auth/me`. The RAG storage subsystem remains decoupled from role naming and strictly filters on whatever list of `authorized_tiers` is provided in the trusted context.

| Caller Role (Illustrative) | Illustrative `authorized_kb_tiers` | Accessible Content in Local Tests |
|---|---|---|
| **End_Customer** (Charlie) | `['public']` | Public customer-facing guides only. |
| **Support_Agent** (Bob) | `['public', 'internal_staff']` | Public guides and internal staff troubleshooting SOPs. |
| **Org_Admin** (Alice, Dave) | `['public', 'internal_staff', 'admin_only']` | All knowledge base tiers including confidential admin SOPs. |

### 7.2 Security Invariants (Mandatory & Non-Negotiable)
1. **Database-Side Enforcement:** Prefiltering must occur in SQL. Application-side post-filtering (fetching top-K from DB and filtering in Python) is strictly prohibited.
2. **Trusted Authentication Context:** `org_id` and `authorized_tiers` must come from verified caller credentials. They must never be extracted from query strings, user inputs, or model completions.
3. **Fail-Safe Authorization Gate:**
   - If `authorized_tiers` is empty (`[]` or `()`), the repository must fast-fail or return an empty result list without executing a database scan.
   - If `authorized_tiers` contains any tier outside `{'public', 'internal_staff', 'admin_only'}`, raise `StorageValidationError`.
4. **Zero Cross-Tenant Leakage:** Cross-tenant leakage target is exactly $0.0\%$.

### 7.3 Backend RLS Session-Context Compatibility Hook
Backend migration `b71e33cfa5d2` enforces Row-Level Security on `knowledge_base_articles`:
```sql
CREATE POLICY tenant_isolation_policy ON knowledge_base_articles
FOR ALL
USING (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid);
```
To guarantee future drop-in compatibility when running queries under non-superuser roles (`app_user`), the connection/session layer provides a session context hook:
```python
def set_tenant_session_context(conn: psycopg.Connection, org_id: str) -> None:
    """Set app.current_org_id session context for RLS defense-in-depth."""
    with conn.cursor() as cur:
        cur.execute("SET LOCAL app.current_org_id = %s;", (org_id,))
```

---

## 8. Python Storage Subsystem Architecture

### 8.1 Package Organization (`src/rag/storage/`)
```
src/rag/storage/
├── __init__.py              # Public exports (PgVectorStore, StorageConfig, KBArticleResult)
├── exceptions.py            # Storage error hierarchy
├── models.py                # Dataclasses (StorageConfig, KBArticleResult)
├── connection.py            # ConnectionPool management, health checks, schema DDL, RLS hooks
└── store.py                 # Core PgVectorStore implementation
```

### 8.2 Exception Hierarchy (`src/rag/storage/exceptions.py`)
```python
class StorageError(Exception):
    """Base exception for all storage subsystem errors."""

class StorageConfigError(StorageError):
    """Raised when configuration parameters or DSNs are invalid."""

class StorageConnectionError(StorageError):
    """Raised when database connection cannot be established or health check fails."""

class StorageValidationError(StorageError):
    """Raised when input parameters, UUIDs, or tiers fail schema validation."""

class StorageQueryError(StorageError):
    """Raised when SQL execution fails or yields unexpected database exceptions."""

class StorageIntegrityError(StorageError):
    """Raised when database constraints (FK, PK, check) are violated."""
```

### 8.3 Data Models (`src/rag/storage/models.py`)

#### `StorageConfig`
```python
@dataclass(frozen=True)
class StorageConfig:
    host: str = "localhost"
    port: int = 5434
    database: str = "rag_storage_db"
    user: str = "postgres"
    password: str = "postgres"
    min_connections: int = 1
    max_connections: int = 10
    connection_timeout_seconds: float = 5.0
    
    @property
    def dsn(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"
```

#### `KBArticleResult`
Directly implements Shared Team Contract v3.0 §5 `retrieve_kb` tool response item:
```python
@dataclass(frozen=True)
class KBArticleResult:
    document_id: str
    chunk_index: int
    title: str
    content: str
    access_level: str
    similarity_score: float
    chunk_id: Optional[str] = None

    def to_contract_dict(self) -> dict:
        """Serialize to Shared Team Contract v3.0 §5 format."""
        return {
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "title": self.title,
            "content": self.content,
            "access_level": self.access_level,
            "similarity_score": round(self.similarity_score, 4),
        }
```

### 8.4 Core Store Interface (`src/rag/storage/store.py`)

```python
class PgVectorStore:
    """Manages knowledge base article storage, indexing, and pre-filtered vector search."""

    def __init__(self, config: Optional[StorageConfig] = None) -> None: ...

    def initialize_schema(self, drop_existing: bool = False) -> None:
        """Idempotently execute DDL extensions, tables, and indexes."""
        ...

    def seed_organizations(self, orgs: Sequence[Tuple[str, str, str]]) -> int:
        """Seed test organizations idempotently with ON CONFLICT DO NOTHING."""
        ...

    def insert_chunks(self, chunks: Sequence[EmbeddedChunk]) -> int:
        """Batch insert embedded chunks with pre-flight tenant homogeneity validation."""
        ...

    def replace_document_chunks(
        self,
        document_id: str,
        org_id: str,
        chunks: Sequence[EmbeddedChunk],
    ) -> int:
        """Atomically replace all chunks for a document scoped by org_id and document_id.
        
        Pre-flight validates all chunks before issuing any SQL deletion.
        """
        ...

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[KBArticleResult]:
        """Execute pre-filtered exact vector similarity search."""
        ...

    def delete_document(self, document_id: str, org_id: str) -> int:
        """Delete all chunks belonging to a document within an organization."""
        ...

    def get_chunk_count(self, org_id: Optional[str] = None) -> int:
        """Return total chunks stored, optionally scoped to an organization."""
        ...
```

---

## 9. Comprehensive Testing Strategy & Negative Security Matrix

### 9.1 Two-Tier Test Isolation Architecture
- **Tier 1: Unit & Query Builder Tests (100% Offline)**
  - Runs in zero-network / zero-database environments.
  - Validates `StorageConfig` parameter resolution and DSN generation.
  - Validates input validation functions (`validate_uuid_v4`, tier checking, vector dimension checking).
  - Validates SQL parameter dictionary generation and query string invariants.
  - Validates pre-flight validation logic of `replace_document_chunks` with in-memory fixtures.
  - Validates `KBArticleResult.to_contract_dict()`.
- **Tier 2: Live pgvector Integration Tests (Local Container)**
  - Runs against local `rag_pgvector_db` container on port `5434`.
  - Uses pytest fixture `db_store` with health check probe; skips gracefully if database is offline.
  - Executes schema creation, organization seeding, chunk ingestion, document replacement, and vector retrieval.

### 9.2 Negative Security Test Matrix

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

### 9.3 Functional & Idempotency Test Matrix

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

## 10. Required Dependencies & Configuration

### 10.1 Dependency Specification (`requirements.txt`)
During the upcoming implementation phase, `requirements.txt` will be updated to include:
```text
psycopg[binary]>=3.1.0,<3.3.0
psycopg-pool>=3.1.0,<3.3.0
pgvector>=0.2.5,<0.4.0
```

### 10.2 Environment Variable Configuration
The storage subsystem will read configuration via `StorageConfig` with standard defaults:
- `RAG_POSTGRES_HOST` (default: `localhost`)
- `RAG_POSTGRES_PORT` (default: `5434`)
- `RAG_POSTGRES_DB` (default: `rag_storage_db`)
- `RAG_POSTGRES_USER` (default: `postgres`)
- `RAG_POSTGRES_PASSWORD` (default: `postgres`)
- `RAG_DATABASE_URL` (optional full DSN override)

---

## 11. Acceptance Criteria & Definition of Done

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
