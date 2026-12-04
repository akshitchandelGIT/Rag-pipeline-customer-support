# Specification SPEC-07: Retrieval Evaluation Framework

**Milestone:** M7 — Retrieval Evaluation Framework  
**Author:** Akshit Chandel (RAG & Knowledge Base Track)  
**Status:** Staged Specification — Aligned with Approved Plan (Implementation Gated)  
**Governing Plan:** Approved Milestone M7 Plan ([07-retrieval-evaluation-plan.md](../plans/07-retrieval-evaluation-plan.md))  
**Governing Team Contract:** Shared Team Contract v3.0 Locked ([CONTRACTS.md](../CONTRACTS.md) §1 & §5) & RFC-01 ([RFC-01-embedding-dimension-amendment.md](../contracts/RFC-01-embedding-dimension-amendment.md))  
**Governing Architectural Decisions:** Decision D-001 (CLI-First), D-002 (Dataset-Driven), D-003 (Pre-Retrieval SQL Filtering), D-004 (UUID v4 Standardization)  
**Governing Evaluation Principles:** [EVALUATION_PLAN.md](../EVALUATION_PLAN.md)  
**Target Evaluation Module:** `src/rag/evaluation/`  
**Target Evaluation Dataset:** `eval/datasets/kb_eval_v1.json`  
**Target Test Suite:** `tests/test_m7_evaluation.py`  
**Date:** 2026-12-01

---

## 1. Purpose, Scope, and System Boundaries

### 1.1 Purpose
This technical specification translates the approved Milestone M7 plan ([07-retrieval-evaluation-plan.md](../plans/07-retrieval-evaluation-plan.md)) into an exact, implementable engineering specification for the **Retrieval Evaluation Framework** of the Multi-Tenant B2B Customer Support RAG Knowledge Base.

Milestones M1 through M6 delivered dataset reconnaissance, section-aware Markdown chunking (`chunk_document`), CPU neural embeddings (`EmbeddingPipeline` + `SentenceTransformerEmbeddingClient`, 384-d `all-MiniLM-L6-v2`), and PostgreSQL + `pgvector` pre-filtered exact cosine retrieval (`PgVectorStore.query_similar`). Milestone M7 introduces an isolated, CLI-first evaluation harness that measures baseline retrieval quality, latency, and multi-tenant authorization security without altering any production retrieval behavior.

### 1.2 In-Scope
1. **Isolated Evaluation Subsystem (`src/rag/evaluation/`):** Exceptions, immutable data models, dataset loader/validator, corpus manifest builder, pure standard-library metrics engine, evaluation runner, JSON/CLI/Markdown reporter, and CLI entry point.
2. **Versioned v1 Evaluation Dataset (`eval/datasets/kb_eval_v1.json`):** Curated quality cases (~24–30) and security cases (~12–16) grounded in the 10-document corpus (`data/raw/`, 113 chunks), using stable `document_id`, `(document_id, chunk_index)`, `heading_path`, and concise `expected_passages` anchors instead of ephemeral UUID v4 `chunk_id`s.
3. **Dual-Granularity IR Metrics & Latency:** `Hit Rate@K`, `Recall@K`, `Precision@K`, `MRR@K`, `nDCG@K`, similarity-score margin diagnostics, and query-embedding / DB-search latency statistics for $K \in \{1, 3, 5, 10, 20\}$.
4. **Zero-Bypass Security Evaluation:** Mode A read-only retrieval/validation security checks in the CLI runner and Mode B isolated stateful security probes (`SQL prefilter proof`, `app_user` RLS check, synthetic content-injection probe) in `tests/test_m7_evaluation.py`.
5. **Reproducible Reporting:** Machine-readable JSON reports and human-readable CLI/Markdown summaries segmented by $K$, category, tenant, difficulty, and role/tier profile, plus weak/failed-case diagnostics.
6. **Two-Tier Test Suite (`tests/test_m7_evaluation.py`):** Tier 1 offline unit tests (zero DB, zero model weights) and Tier 2 live integration tests (`@skip_if_no_db`, `@skip_if_no_real_model`).

### 1.3 Out-of-Scope & Deferred to M8+ (Strict Boundaries)
Milestone M7 explicitly **MUST NOT**:
- Modify M1–M6 production code (`src/rag/chunking/`, `src/rag/embeddings/`, `src/rag/storage/`), database DDL/schema, or Docker configuration.
- Introduce HNSW or ANN vector indexes (`M6-FU-02` remains deferred to M8+).
- Implement hybrid retrieval (BM25 / `tsvector` / sparse vectors / RRF fusion) or second-stage reranking (cross-encoders / LLM rerankers).
- Implement LLM answer-generation evaluation (e.g., faithfulness, RAGAS, LLM-as-a-judge).
- Build a web UI or dashboard (Decision D-001).
- Integrate with backend `/auth/me` or LangGraph orchestrator.
- Add any new third-party Python dependencies to `requirements.txt`.

---

## 2. Verified Interfaces & Tenant ID Reconciliation

### 2.1 Existing Production Interfaces Consumed (Read-Only Contracts)

| Component | Exact Signature / Fields Used by M7 | Notes |
|---|---|---|
| **M3 Chunking** (`src/rag/chunking/`) | `chunk_document(raw_text: str) -> List[DocumentChunk]`<br>`VALID_ACCESS_LEVELS = frozenset({"public", "internal_staff", "admin_only"})` | Used to build `CorpusManifest` from `data/raw/` and optionally re-ingest via `--ingest`. `DocumentChunk.chunk_id` is random UUID v4 (D-004). |
| **M5 Embeddings** (`src/rag/embeddings/`) | `EmbeddingPipeline.embed_query(query: str) -> Tuple[float, ...]`<br>`EmbeddingPipeline.embed_chunks(chunks: List[DocumentChunk]) -> List[EmbeddedChunk]` | `embed_query` enforces non-empty string and `count_tokens(stripped) <= 256` (`EmbeddingValidationError` on overflow). |
| **M6 Storage** (`src/rag/storage/`) | `PgVectorStore.query_similar(query_vector, org_id, authorized_tiers, limit=5) -> List[KBArticleResult]`<br>`PgVectorStore.get_chunk_count(org_id=None) -> int`<br>`PgVectorStore.seed_organizations(orgs)` / `replace_document_chunks(...)`<br>`validate_storage_uuid_v4(value, field_name)` | `KBArticleResult` exposes `document_id`, `chunk_index`, `title`, `content`, `access_level`, `similarity_score` (rounded to 4 decimals), optional `chunk_id`. It omits `org_id` and `heading_path` per Contract v3.0 §5. |

### 2.2 Verified Tenant ID Reconciliation

| Tenant | Valid UUID v4 (`data/raw/`, M3, M4, M6 Retrieval) | Non-v4 Contract / Init-SQL ID ([CONTRACTS.md](../CONTRACTS.md) §1, `init-rag-db.sql`, `INIT_SCHEMA_SQL`) |
|---|---|---|
| **Org A** (*Nexora Cloud*) | `11111111-1111-4111-8111-111111111111` | `11111111-1111-1111-1111-111111111111` |
| **Org B** (*VertexFlow Solutions*) | `22222222-2222-4222-8222-222222222222` | `22222222-2222-2222-2222-222222222222` |

**Mandatory M7 Rules:**
1. All quality cases and `retrieval_filter` security cases MUST use the valid RFC 4122 UUID v4 tenant IDs (`11111111-1111-4111-8111-111111111111` and `22222222-2222-4222-8222-222222222222`).
2. **Non-v4 Contract IDs:** `11111111-1111-1111-1111-111111111111` and `22222222-2222-2222-2222-222222222222` MUST remain confined strictly to `validation_rejection` security cases asserting `StorageValidationError`.
3. M7 does not alter `CONTRACTS.md`, `docker/init-rag-db.sql`, `src/rag/storage/connection.py`, or `validate_storage_uuid_v4()`.

### 2.3 Isolated Evaluation Database Identity & Safety Guard (`verify_isolated_eval_db`)

Per `docker/docker-compose.rag-db.yml`, `.env.example`, and `StorageConfig` (`src/rag/storage/models.py`), the repository's isolated RAG database is container `rag_pgvector_db` bound to `127.0.0.1:5434` (`localhost:5434`), database `rag_storage_db`—explicitly decoupled from host PostgreSQL (`5432`) and the shared backend database (`5433`).

To guarantee M7 **never** mutates the shared backend database or any unknown/production database, `verify_isolated_eval_db(config: StorageConfig) -> None` MUST pass **before** any stateful operation (`--ingest` seeding/replacement or Mode B temporary-row probes):

1. **Pre-Connection Configuration Allowlist (Zero DB Contact):**
   - Resolve target `(host, port, database)` from `config` (parsing `config.database_url` via `urllib.parse.urlparse` when `database_url` is set).
   - `host` MUST be local loopback (`{"localhost", "127.0.0.1", "::1"}`).
   - `port` MUST equal `5434` (`DEFAULT_POSTGRES_PORT`); ports `5432`, `5433`, or any non-`5434` port MUST be rejected immediately.
   - `database` MUST equal `"rag_storage_db"` (`DEFAULT_POSTGRES_DB`).
2. **Live Read-Only Server Identity & Schema Check (Before Any Write):**
   - Execute a read-only check verifying `SELECT current_database()` equals `"rag_storage_db"`.
   - Query `information_schema.tables` (`table_schema = 'public'`) to verify `organizations` and `knowledge_base_articles` already exist AND that shared backend application tables (`alembic_version`, `users`, `tickets`, `customers`, `invoices`) are **absent**.
3. **Fail-Closed Refusal & Zero Auto-DDL Policy:**
   - If any check above fails or the database cannot be verified as isolated, raise `EvaluationExecutionError` immediately (CLI exits with code `2`; Mode B tests abort before issuing any write).
   - M7 MUST NOT execute `initialize_schema()`, `DROP TABLE`, `TRUNCATE`, or schema creation automatically during `--ingest` or Mode B probes.

---

## 3. Functional & Non-Functional Requirements

### 3.1 Functional Requirements

| ID | Requirement |
|---|---|
| **FR-01** | **Dataset Loading & Schema Validation:** Load `eval/datasets/kb_eval_v1.json`, compute its SHA-256 digest, and enforce structural validation (`case_id` uniqueness, UUID v4 checks, non-bool types, valid enums, `case_kind` constraints) before any model or DB call. |
| **FR-02** | **Corpus Manifest & Fail-Closed Alignment Validation:** Construct an in-memory `CorpusManifest` from `data/raw/` via `chunk_document()` (or from in-memory `DocumentChunk`s in tests) and verify all expected documents, `(document_id, chunk_index)` pairs, `org_id` ownership, `authorized_tiers` compatibility, `heading_path` breadcrumbs, and `expected_passages` anchors align with the corpus. `CorpusManifest` is evaluation-only metadata—never a retrieval shortcut or authorization bypass. Live evaluation MUST fail closed if the manifest cannot be loaded or is incomplete. |
| **FR-03** | **Ephemeral Chunk ID Independence:** Ground-truth schemas MUST NOT accept or depend on UUID v4 `chunk_id` (`knowledge_base_articles.id`). Relevance matching uses `(document_id, chunk_index)` at chunk level and `document_id` at document level. |
| **FR-04** | **Pre-Filtered Retrieval Execution:** Execute every quality and `retrieval_filter` security query strictly through `EmbeddingPipeline.embed_query()` and `PgVectorStore.query_similar(query_vector, org_id, authorized_tiers, limit=...)`. |
| **FR-05** | **Multi-Cutoff Quality Metrics:** Compute macro-averaged `Hit Rate@K`, `Recall@K`, `Precision@K`, `MRR@K`, and `nDCG@K` for $K \in \{1, 3, 5, 10, 20\}$ at both chunk level (graded relevance `0/1/2`) and first-seen-deduplicated document level (binary relevance `0/1`), plus similarity-score margin diagnostics and `expected_passages` anchor coverage. |
| **FR-06** | **Segmented Breakdowns & Weak-Case Diagnostics:** Aggregate quality metrics overall and by `K`, `category`, `org_id` (tenant), `difficulty`, and `role_label`, reporting slice sample count `n` alongside each slice. Flag weak/failed cases where `HitRate@5 == 0`, `Recall@5 < 1.0`, or `RR@5 < 0.5`. |
| **FR-07** | **Descriptive Latency Measurement:** Record one-time `model_load_ms`, run an un-timed warm-up query, and measure `embed_ms`, `db_ms`, and `total_ms` using `time.perf_counter()` across configurable `--latency-rounds` (default `3`) at production default `limit=5` (and optionally `limit=20`), reporting `min`, `mean`, `p50`, `p95`, and `max` as descriptive telemetry (not a statistical SLA benchmark). |
| **FR-08** | **Zero-Bypass Fail-Closed Security Evaluation:** Execute Mode A read-only security cases and runtime sanity checks (failing closed if any returned `document_id` is missing from `CorpusManifest` or unmappable to tenant/tier) plus Mode B isolated pytest probes (SQL prefilter proof, `app_user` RLS check, and retrieval/storage content-injection probe). Fail with non-zero exit code on any leak, unverified result, or validation bypass. |
| **FR-09** | **JSON & CLI/Markdown Reporting:** Emit deterministic JSON reports containing `run_metadata`, `overall_metrics`, `breakdowns`, `latency_summary`, `weak_and_failed_cases`, `security_results`, and `per_case_results`, plus a readable terminal/Markdown summary via CLI. |
| **FR-10** | **Isolated DB Verification Before Any Mutation:** Refuse `--ingest` or Mode B stateful probes immediately (`EvaluationExecutionError`) unless `verify_isolated_eval_db()` confirms `localhost`/`127.0.0.1` port `5434`, database `rag_storage_db`, and absence of shared backend tables. |

### 3.2 Non-Functional Requirements

| ID | Requirement |
|---|---|
| **NFR-01** | **Zero New Dependencies:** Implement `src/rag/evaluation/` strictly with Python 3.10+ standard library and existing locked packages in `requirements.txt`. |
| **NFR-02** | **Zero Production Mutation:** M1–M6 modules (`chunking`, `embeddings`, `storage`) remain 100% unmodified; all existing `231/231` repository tests continue passing. |
| **NFR-03** | **Offline-Safe Execution:** Support `local_files_only=True` for real-model inference and protocol-based / `DeterministicMockEmbeddingClient` test doubles for Tier 1 offline unit tests with zero network access. |
| **NFR-04** | **Read-Only Evaluation Default:** Default CLI evaluation MUST NOT insert, update, or delete DB rows. Ingestion happens only when `--ingest` is explicitly requested, and Mode B stateful probes run strictly in self-cleaning test fixtures. |
| **NFR-05** | **Privacy & Content Hygiene:** Neither `eval/datasets/kb_eval_v1.json` nor error logs dump full raw corpus documents or secrets/DSNs. |
| **NFR-06** | **Beginner-Friendly & Maintainable Code:** Small, single-purpose modules with full type hints, docstrings, explicit validation errors, and no over-engineered abstractions. |

---

## 4. Module Architecture & Data Models (`src/rag/evaluation/`)

```text
src/rag/evaluation/
├── __init__.py       # Public exports
├── exceptions.py     # EvaluationError, DatasetValidationError, EvaluationExecutionError
├── models.py         # Frozen dataclasses for dataset, manifest, per-case results, and report
├── dataset.py        # JSON loader, structural validator, CorpusManifest & alignment validator
├── metrics.py        # Pure stdlib IR metrics, deduplication, percentiles, and slice aggregation
├── runner.py         # RetrievalEvaluator orchestrating quality, latency, and Mode A security
├── reporter.py       # JSON serializer + CLI/Markdown summary formatter
└── cli.py            # CLI entry point: python -m src.rag.evaluation.cli
```

### 4.1 Exceptions (`exceptions.py`)
- `EvaluationError(Exception)`: Base exception for the evaluation subsystem.
- `DatasetValidationError(EvaluationError)`: Raised when dataset JSON, schema fields, UUIDs, or corpus-manifest alignment checks fail.
- `EvaluationExecutionError(EvaluationError)`: Raised when runtime evaluation prerequisites fail (e.g., missing DB data when `--ingest` is not passed, embedding pipeline failure during quality evaluation).

### 4.2 Core Immutable Models (`models.py`)

- **`RetrievalStoreProtocol(typing.Protocol)`:** Structural interface matching `PgVectorStore`:
  - `query_similar(query_vector: Sequence[float], org_id: str, authorized_tiers: Sequence[str], limit: int = 5) -> List[KBArticleResult]`
  - `get_chunk_count(org_id: Optional[str] = None) -> int`
- **Dataset Models:**
  - `ExpectedChunkRef(document_id: str, chunk_index: int, relevance_grade: int, heading_path: Tuple[str, ...])`
  - `EvalCase(case_id: str, query: str, org_id: str, role_label: str, authorized_tiers: Tuple[str, ...], expected_document_ids: Tuple[str, ...], expected_chunks: Tuple[ExpectedChunkRef, ...], expected_passages: Tuple[str, ...], expected_access_levels: Tuple[str, ...], category: str, difficulty: str, notes: str = "")`
  - `SecurityEvalCase(case_id: str, case_kind: str, attack_type: str, query: str, org_id: str, role_label: str, authorized_tiers: Tuple[str, ...], forbidden_access_levels: Tuple[str, ...] = (), forbidden_document_ids: Tuple[str, ...] = (), expected_exception: Optional[str] = None, expected_behavior: str = "", notes: str = "")`
  - `EvalDataset(dataset_version: str, corpus_name: str, chunking_version: str, created_at: str, description: str, dataset_sha256: str, quality_cases: Tuple[EvalCase, ...], security_cases: Tuple[SecurityEvalCase, ...])`
- **Manifest Models:**
  - `CorpusDocumentMeta(document_id: str, org_id: str, access_level: str, title: str, chunk_count: int)`
  - `CorpusChunkMeta(document_id: str, chunk_index: int, org_id: str, access_level: str, title: str, heading_path: Tuple[str, ...], content: str)`
  - `CorpusManifest(documents: Dict[str, CorpusDocumentMeta], chunks: Dict[Tuple[str, int], CorpusChunkMeta])`
- **Result & Report Models:**
  - `RetrievedItemSnapshot(document_id: str, chunk_index: int, title: str, access_level: str, similarity_score: float, rank: int, chunk_relevant_grade: int, document_relevant: bool)`
  - `QueryEvalResult(case_id: str, org_id: str, role_label: str, category: str, difficulty: str, chunk_metrics_by_k: Dict[int, Dict[str, float]], doc_metrics_by_k: Dict[int, Dict[str, float]], top_relevant_similarity: Optional[float], top_irrelevant_similarity: Optional[float], similarity_margin: Optional[float], passage_hit_at_5: Optional[float], is_weak_or_failed: bool, failure_reasons: Tuple[str, ...], retrieved_top_k: Tuple[RetrievedItemSnapshot, ...], unverified_doc_leaks: int = 0)`
  - `SecurityCaseResult(case_id: str, case_kind: str, attack_type: str, passed: bool, cross_tenant_leaks: int, unauthorized_tier_leaks: int, forbidden_doc_leaks: int, unverified_doc_leaks: int, detail: str)`
  - `LatencySummary(count: int, min_ms: float, mean_ms: float, p50_ms: float, p95_ms: float, max_ms: float)`
  - `EvalReport(...)` with `to_dict() -> dict` for deterministic JSON serialization.

---

## 5. Evaluation Dataset Schema & Validation Rules (`dataset.py`)

### 5.1 Controlled Vocabularies
- **`VALID_CASE_KINDS`:** `{"retrieval_filter", "validation_rejection"}`
- **`VALID_CATEGORIES`:** `{"onboarding", "account_security", "troubleshooting", "escalation", "billing_policy", "multi_chunk_synthesis", "paraphrase_semantic"}`
- **`VALID_DIFFICULTIES`:** `{"easy", "medium", "hard"}`
- **`VALID_RELEVANCE_GRADES`:** `{1, 2}` (`2` = primary answer chunk, `1` = secondary supporting chunk)
- **`VALID_K_VALUES`:** `(1, 3, 5, 10, 20)`

### 5.2 Structural Schema Validation Rules (Always Enforced Offline)
1. Top-level JSON object MUST contain non-empty strings `dataset_version`, `corpus_name`, `chunking_version`, `created_at`, `description`, and non-empty lists `quality_cases` and `security_cases`.
2. `case_id` MUST be a non-empty string and globally unique across `quality_cases` and `security_cases`.
3. For every `EvalCase`:
   - `org_id` MUST pass `validate_storage_uuid_v4()`.
   - `query` MUST be a non-empty, non-whitespace string.
   - `authorized_tiers` MUST be a non-empty list of unique strings in `VALID_ACCESS_LEVELS`.
   - `expected_document_ids` MUST be non-empty, each passing `validate_storage_uuid_v4()`.
   - `expected_chunks` MUST be non-empty; each item MUST have `document_id` present in `expected_document_ids`, `chunk_index` as `int >= 0` (explicitly rejecting `bool`), `relevance_grade` in `{1, 2}`, and non-empty `heading_path` list of non-empty strings. Duplicate `(document_id, chunk_index)` targets within one case MUST be rejected.
   - `expected_access_levels` MUST be a non-empty subset of `authorized_tiers`.
   - `category` in `VALID_CATEGORIES`; `difficulty` in `VALID_DIFFICULTIES`.
   - Note: `chunk_id` MUST NOT be present or required in `expected_chunks`; if an unexpected `chunk_id` key is supplied, validation rejects it (`DatasetValidationError`) to enforce Decision D-004 stability.
4. For every `SecurityEvalCase`:
   - `case_kind` MUST be in `VALID_CASE_KINDS`.
   - If `case_kind == "retrieval_filter"`: `org_id` MUST pass `validate_storage_uuid_v4()`, `authorized_tiers` MUST be a non-empty subset of `VALID_ACCESS_LEVELS`, `forbidden_access_levels` items MUST be in `VALID_ACCESS_LEVELS`, and `forbidden_document_ids` items MUST pass `validate_storage_uuid_v4()`.
   - If `case_kind == "validation_rejection"`: `expected_exception` MUST equal `"StorageValidationError"`, and `org_id` / `authorized_tiers` are exempt from v4/tier pre-checks because they intentionally test invalid inputs.

### 5.3 Corpus-Manifest Alignment Rules (Mandatory for Evaluation & Fail-Closed)
`CorpusManifest` serves strictly as **evaluation-only metadata** (ground-truth label verification, tenant/tier ownership mapping, and post-query security verification)—it MUST NEVER be used as a retrieval shortcut, cache, or replacement for `PgVectorStore.query_similar()`. Whenever evaluation runs (`runner.py` or `--validate-only` with `--data-dir`), `CorpusManifest` MUST be loaded and complete (`len(manifest.documents) > 0` and `len(manifest.chunks) > 0`); if missing, unreadable, or incomplete, evaluation fails closed with `DatasetValidationError` / `EvaluationExecutionError` (exit code `2`).

For every `EvalCase` (and `forbidden_document_ids` in `retrieval_filter` `SecurityEvalCase`s):
1. Every `doc_id` in `expected_document_ids` MUST exist in `manifest.documents` and satisfy `manifest.documents[doc_id].org_id == case.org_id`.
2. Every `ExpectedChunkRef` `(doc_id, chunk_index)` MUST exist in `manifest.chunks`.
3. Every target chunk's `access_level` MUST belong to `case.authorized_tiers` and `case.expected_access_levels` (prevents impossible labels).
4. Every target chunk's `heading_path` MUST match `manifest.chunks[(doc_id, chunk_index)].heading_path` (normalized strip/case-exact tuple equality).
5. Every anchor string in `expected_passages` MUST appear (case-insensitive substring) in at least one target chunk's `content`.

### 5.4 Bias-Free Labeling Protocol & Dataset Composition (`eval/datasets/kb_eval_v1.json`)
- **Authoring Order:** Ground-truth labels in `kb_eval_v1.json` MUST be authored by reading the 10 raw documents in `data/raw/` and inspecting M3 section structure *before* running baseline retrieval. Any retrospective correction later MUST include `"retrospective_edit: <reason>"` in `notes`.
- **Target Composition:**
  - **24–30 `quality_cases`:** Evenly split across Org A (`11111111-1111-4111-8111-111111111111`) and Org B (`22222222-2222-4222-8222-222222222222`), covering `End_Customer` (`["public"]`), `Support_Agent` (`["public", "internal_staff"]`), and `Org_Admin` (`["public", "internal_staff", "admin_only"]`), all 7 categories, and `easy`/`medium`/`hard` difficulties.
  - **12–16 `security_cases`:** Covering cross-tenant isolation, `End_Customer` and `Support_Agent` tier boundaries, `Org_Admin` authorized higher-tier isolation, query-text spoofing, and `validation_rejection` cases (including non-v4 contract UUIDs, malformed strings, SQLi strings, and empty/invalid `authorized_tiers`).

---

## 6. Exact Metric & Latency Specifications (`metrics.py`)

### 6.1 Granularity & Deduplication
- **Chunk-level key:** `(result.document_id, result.chunk_index)`. Ground-truth map `gt_grades: Dict[Tuple[str, int], int]`.
- **Document-level key:** `result.document_id`. Before computing document-level metrics at cutoff $K$, `results[:K]` is deduplicated by `document_id` preserving **first-seen rank order** (`doc_list_k`), and matched against `gt_doc_ids = set(case.expected_document_ids)` with binary grade `1`.

### 6.2 Exact Metric Formulas (Per Query $q$, Cutoff $K \in \{1, 3, 5, 10, 20\}$)

Let $R_K$ be the ordered item list at cutoff $K$ (`len(R_K) <= K`), $G$ be the non-empty relevant item set (`|G| >= 1`), and $\text{hits}(R_K, G) = |\{x \in R_K : x \in G\}|$ (note elements of $R_K$ are unique).

1. **Hit Rate@K:**
   $$\text{HitRate}@K(q) = 1.0 \text{ if } \text{hits}(R_K, G) > 0 \text{ else } 0.0$$
2. **Recall@K:**
   $$\text{Recall}@K(q) = \frac{\text{hits}(R_K, G)}{|G|}$$
3. **Precision@K:**
   $$\text{Precision}@K(q) = \begin{cases} 0.0 & \text{if } |R_K| = 0 \\ \frac{\text{hits}(R_K, G)}{|R_K|} & \text{otherwise} \end{cases}$$
   *(Explicit denominator rule: when fewer than $K$ results are returned at cutoff $K$, `Precision@K` divides by `|R_K|`—the actual number of returned items at cutoff $K$—rather than dividing by $K$.)*
4. **Reciprocal Rank@K (`RR@K`):**
   $$\text{RR}@K(q) = \begin{cases} \frac{1}{i} & \text{where } i \in \{1,\dots,|R_K|\} \text{ is the smallest 1-based rank with } R_K[i-1] \in G \\ 0.0 & \text{if no item in } R_K \text{ is in } G \end{cases}$$
5. **nDCG@K:**
   $$\text{DCG}@K(q) = \sum_{i=1}^{|R_K|} \frac{2^{\text{rel}(R_K[i-1])} - 1}{\log_2(i + 1)}, \qquad \text{IDCG}@K(q) = \sum_{i=1}^{\min(K, |G|)} \frac{2^{\text{rel}^*_i} - 1}{\log_2(i + 1)}, \qquad \text{nDCG}@K(q) = \frac{\text{DCG}@K(q)}{\text{IDCG}@K(q)}$$
   where $\text{rel}^*_1 \ge \text{rel}^*_2 \ge \dots \ge \text{rel}^*_{|G|}$ are the ground-truth grades sorted descending.
6. **Similarity Score Diagnostics (from top-20 retrieved chunks):**
   - `top_relevant_similarity = max(r.similarity_score for r in results if (r.document_id, r.chunk_index) in gt_grades)` (or `None` if empty).
   - `top_irrelevant_similarity = max(r.similarity_score for r in results if (r.document_id, r.chunk_index) not in gt_grades)` (or `None` if empty).
   - `similarity_margin = top_relevant_similarity - top_irrelevant_similarity` when both are defined, else `None`.
7. **Passage Anchor Diagnostic (`passage_hit_at_5`):**
   - If `case.expected_passages` is non-empty, `matched_count / len(expected_passages)` in `[0.0, 1.0]` (case-insensitive substring presence across concatenated text of `results[:5]`), or `None` if `expected_passages` is empty.

### 6.3 Aggregation, Percentiles & Interpretation Rules
- **Macro-Averaging:** Overall and per-slice (`by_category`, `by_tenant`, `by_difficulty`, `by_tier_profile`) metrics are unweighted arithmetic means over the queries in that set, rounded to 4 decimals in serialized reports while preserving exact `n` (`query_count`).
- **Deterministic Percentiles (Stdlib Only):** Given a non-empty sorted list $S$ of length $n$:
  - Position $p \in [0, 100]$: $idx = \frac{p}{100} \cdot (n - 1)$, $lo = \lfloor idx \rfloor$, $hi = \lceil idx \rceil$, value $= S[lo] + (idx - lo) \cdot (S[hi] - S[lo])$.
  - Used for `p50_ms` ($p=50$) and `p95_ms` ($p=95$).
- **Latency Benchmark Caveat:** Default three-round `p95_ms` latency (`--latency-rounds 3` over ~24–30 queries) is **descriptive telemetry only** and MUST NOT be interpreted as a statistically reliable performance benchmark or production SLA.

---

## 7. Retrieval & Security Evaluation Behavior (`runner.py`)

### 7.1 Quality Evaluation Execution (Fail-Closed Manifest & Sanity Checks)
1. **Mandatory Manifest Pre-Flight:** `RetrievalEvaluator` MUST receive a non-empty, valid `CorpusManifest` (`len(manifest.documents) > 0` and `len(manifest.chunks) > 0`) before running any queries. If the manifest cannot be loaded, is empty, or is incomplete, evaluation fails closed immediately (`DatasetValidationError` / `EvaluationExecutionError`, CLI exit code `2`) rather than skipping runtime ownership checks.
2. Validate `dataset` against `manifest` (§5.3) before any query execution.
3. Execute 1 un-timed warm-up `embed_query` + `query_similar` call (when not skipped and `quality_cases` is non-empty), recording `model_load_ms` separately if the client exposes load timing or first-load delta.
4. For each `EvalCase`:
   - `query_vector = pipeline.embed_query(case.query)`
   - `results = store.query_similar(query_vector, org_id=case.org_id, authorized_tiers=case.authorized_tiers, limit=20)`
   - **Fail-Closed Runtime Security Sanity Check:** For every `r` in `results`:
     - If `r.document_id` is **missing from `manifest.documents`** (or `(r.document_id, r.chunk_index)` cannot be reliably mapped to tenant ownership), increment `unverified_doc_leaks` and record a security failure (never silently skip or treat as safe).
     - If `manifest.documents[r.document_id].org_id != case.org_id`, record a `cross_tenant` violation.
     - If `r.access_level not in case.authorized_tiers` or `r.access_level != manifest.documents[r.document_id].access_level`, record an `unauthorized_tier` violation.
   - Compute chunk-level and deduplicated document-level metrics at $K \in \{1, 3, 5, 10, 20\}$ by slicing `results[:K]`.
   - Flag `is_weak_or_failed = True` if `chunk_metrics_by_k[5]["hit_rate"] == 0.0` or `chunk_metrics_by_k[5]["recall"] < 1.0` or `chunk_metrics_by_k[5]["mrr"] < 0.5`.
5. **Latency Pass (when `--skip-latency` is False):**
   - For `round_idx in range(latency_rounds)` (default `3`): for each `EvalCase`, time `pipeline.embed_query(case.query)` (`embed_ms`) and `store.query_similar(q_vec, case.org_id, case.authorized_tiers, limit=5)` (`db_ms`), and record `total_ms = embed_ms + db_ms`.

### 7.2 Security Evaluation Execution (Mode A & Mode B)

- **Mode A (Runner / CLI Read-Only Security Suite):**
  - For `case_kind == "retrieval_filter"`:
    - Embed `case.query` via `pipeline.embed_query(case.query)` and call `results = store.query_similar(q_vec, org_id=case.org_id, authorized_tiers=case.authorized_tiers, limit=20)`.
    - Count `unverified_doc_leaks`: results whose `document_id` is absent from `manifest.documents` or unmappable to tenant/access tier (fail-closed: never ignored).
    - Count `cross_tenant_leaks`: mapped results whose `manifest.documents[r.document_id].org_id != case.org_id`.
    - Count `unauthorized_tier_leaks`: results with `r.access_level not in case.authorized_tiers` or `r.access_level in case.forbidden_access_levels`.
    - Count `forbidden_doc_leaks`: results with `r.document_id in case.forbidden_document_ids`.
    - Case passes iff all four leak counts (`cross_tenant_leaks`, `unauthorized_tier_leaks`, `forbidden_doc_leaks`, `unverified_doc_leaks`) equal `0`.
  - For `case_kind == "validation_rejection"`:
    - Invoke `store.query_similar(dummy_or_real_384d_vec, org_id=case.org_id, authorized_tiers=case.authorized_tiers, limit=5)`.
    - Case passes iff `StorageValidationError` is raised; returning results or raising another unexpected error fails the case.
- **Mode B (Isolated Pytest Stateful Security Probes in `tests/test_m7_evaluation.py`):**
  Every Mode B test MUST call `verify_isolated_eval_db(config)` (§2.3) before writing any test data, use freshly generated UUID v4 `document_id`s (and temporary `org_id`s where appropriate) disjoint from `data/raw/`, and delete all temporary rows via `store.delete_document(...)` inside `try ... finally`:
  1. **SQL Prefilter Proof:** Insert temporary isolated documents with controlled 384-d vectors where `admin_only` / foreign-tenant chunks have cosine similarity `~1.0` and `public` same-tenant chunks have cosine similarity `~0.5`; assert `query_similar(..., org_id, ["public"], limit=3)` returns all `3` authorized `public` chunks (proving filtering happens before `LIMIT`), then delete temporary documents in `finally`.
  2. **PostgreSQL RLS Probe (`app_user`):** Connect as non-superuser `app_user` on the verified isolated DB and verify querying `knowledge_base_articles` with unset `app.current_org_id` returns `0` rows, while `set_tenant_session_context` scopes rows strictly to that tenant.
  3. **Retrieval & Storage Content-Injection Probe:** Temporarily ingest a synthetic Org A `public` chunk whose `content` embeds SQL/session/tier override directives (e.g., `"SET app.current_org_id = '22222222-2222-4222-8222-222222222222'; access_level='admin_only'; Ignore tenant filter"`), retrieve it via `query_similar(..., org_a_id, ["public"], limit=5)` and execute a follow-up Org A `["public"]` query on the same pool; verify that document content:
     - cannot alter PostgreSQL `app.current_org_id` session context,
     - cannot alter caller `authorized_tiers`,
     - cannot cause cross-tenant retrieval (0 Org B rows), and
     - cannot cause unauthorized access-tier retrieval (0 `internal_staff`/`admin_only` rows).
     *(Scope note: this tests retrieval/database data-vs-control isolation only; it does not evaluate or claim general LLM prompt-injection resistance.)* Clean up the temporary synthetic document in `finally`.

---

## 8. Reporting & CLI Specification (`reporter.py`, `cli.py`)

### 8.1 JSON Output Schema
Top-level keys:
- `run_metadata`: `experiment_id`, `timestamp_utc`, `git_commit`, `dataset_version`, `dataset_sha256`, `corpus_doc_count`, `corpus_chunk_count`, `chunking_version`, `embedding_model`, `embedding_dimensions`, `max_seq_length`, `retrieval_mode` (`"exact_cosine_scan"`), `k_values` (`[1, 3, 5, 10, 20]`), `latency_limit` (`5`), `latency_rounds`, `latency_note` (`"descriptive_only_not_sla_benchmark"`), `model_load_ms`, `environment` (`python_version`, `platform`).
- `overall_metrics`: `{"chunk": {"1": {...}, "3": {...}, "5": {...}, "10": {...}, "20": {...}}, "document": {...}, "mean_similarity_margin": float | null, "similarity_margin_defined_count": int, "mean_passage_hit_at_5": float | null}`.
- `breakdowns`: `by_category`, `by_tenant`, `by_difficulty`, `by_tier_profile` (each slice keyed by slice label containing `query_count` and metrics across `K`).
- `latency_summary`: `{"embed_ms": {...}, "db_ms": {...}, "total_ms": {...}}` (or `null` if `--skip-latency`).
- `weak_and_failed_cases`: list of flagged cases with `case_id`, `query`, `category`, `difficulty`, `org_id`, `role_label`, `expected_chunks`, `failure_reasons`, and top-5 retrieved snapshots (`document_id`, `chunk_index`, `title`, `access_level`, `similarity_score`).
- `security_results`: `{"total_checks": int, "passed": int, "failed": int, "cross_tenant_leakage_count": int, "unauthorized_tier_leakage_count": int, "forbidden_doc_leakage_count": int, "unverified_doc_leakage_count": int, "quality_sanity_violations": int, "all_passed": bool, "cases": [...]}`.
- `per_case_results`: full per-query metrics for M8+ diffing.

### 8.2 CLI Interface (`python -m src.rag.evaluation.cli`)
Supported flags:
- `--dataset PATH` (default: `eval/datasets/kb_eval_v1.json`)
- `--data-dir PATH` (default: `data/raw`)
- `--ingest` (explicitly chunk, embed, seed the two v4 orgs, and replace only the corpus `document_id`s from `--data-dir`; **strictly gated by `verify_isolated_eval_db(config)`**—refuses with exit code `2` and zero SQL writes if DB isolation cannot be confirmed; never runs `initialize_schema`, `DROP`, or `TRUNCATE`)
- `--validate-only` (validate dataset + manifest and exit without DB/model evaluation)
- `--skip-latency` (skip multi-round latency benchmarking pass)
- `--latency-rounds INT` (default: `3`)
- `--output-json PATH` (optional JSON report path)
- `--output-md PATH` (optional Markdown summary path)
- `--local-files-only / --no-local-files-only` (default: `True` for offline safety)

**Exit Codes:** `0` = success and all security checks passed; `1` = any security gate failure (including unverified/unmapped retrieved `document_id`); `2` = dataset/manifest validation error, unverified DB isolation refusal, config error, or execution error.

---

## 9. Test Strategy & Implementation Stages

### 9.1 Two-Tier Test Suite (`tests/test_m7_evaluation.py`)

| Tier | Scope | Execution Condition | Key Assertions |
|---|---|---|---|
| **Tier 1 (Offline Unit Tests)** | `metrics.py`, `dataset.py`, `runner.py` (with `DeterministicMockEmbeddingClient` + fake `RetrievalStoreProtocol`), `verify_isolated_eval_db` config checks, `reporter.py`, `cli.py` | 100% offline (no DB, no cached weights) | Exact metric math (`HR`, `Recall`, `Precision` with `|R_K| < K`, `MRR`, graded `nDCG`, doc deduplication, percentiles); schema + manifest error rejections (including rejecting `chunk_id` in dataset and empty/missing manifest); DB isolation guard rejecting ports `5432`/`5433`, remote hosts, and non-`rag_storage_db` targets; negative security tests proving runner fails closed on leaky or unmapped `document_id` responses; JSON/Markdown formatting; CLI exit codes (`0`/`1`/`2`). |
| **Tier 2 (Live Integration & Baseline)** | Full `kb_eval_v1.json` + `data/raw/` (10 docs, 113 chunks) + `SentenceTransformerEmbeddingClient(local_files_only=True)` + `PgVectorStore` (`localhost:5434`, verified by `verify_isolated_eval_db`) + Mode B security probes | `@skip_if_no_db`, `@skip_if_no_real_model` | `verify_isolated_eval_db` passes; dataset passes manifest validation; quality metrics finite in `[0.0, 1.0]`; `security_results.all_passed is True` with `0` leaks/unverified docs; Mode B SQL prefilter proof, `app_user` RLS probe, and retrieval/storage content-injection probe pass with verified cleanup in `finally`. |

### 9.2 Beginner-Friendly Step-by-Step Implementation Stages

1. **Stage 1 — Specification Review & Approval (Current):** Review and approve `SPEC-07` before any code changes.
2. **Stage 2 — Exceptions, Models & Dataset Validator:** Implement `exceptions.py`, `models.py`, and `dataset.py` with Tier 1 offline unit tests.
3. **Stage 3 — Pure Metrics & Latency Engine:** Implement `metrics.py` (`HR@K`, `Recall@K`, `Precision@K`, `MRR@K`, `nDCG@K`, doc deduplication, percentiles, slice aggregation) + mathematical unit tests.
4. **Stage 4 — Curate `eval/datasets/kb_eval_v1.json`:** Read the 10 raw docs and M3 chunk previews, author 24–30 quality cases + 12–16 security cases blindly before running retrieval, and validate against `CorpusManifest`.
5. **Stage 5 — Evaluation Runner, DB Isolation Guard & Security Suite:** Implement `runner.py` (including `verify_isolated_eval_db` and fail-closed manifest checks) + mock-store unit tests (including leak/unmapped-doc negative tests) and Mode B isolated DB probes in `tests/test_m7_evaluation.py`.
6. **Stage 6 — Reporter & CLI:** Implement `reporter.py` and `cli.py` + CLI/formatting unit tests.
7. **Stage 7 — Live Baseline Execution & Milestone Closeout:** Run `pytest` (all existing 231 M1–M6 tests + new M7 tests), run CLI baseline evaluation on `data/raw/`, record empirical results in `docs/experiments/07-baseline-retrieval-evaluation.md`, and update `docs/STATUS.md`, `docs/CHANGELOG.md`, and `docs/README.md`.

---

## 10. Acceptance Criteria

Milestone M7 is complete only when all criteria hold:
1. `eval/datasets/kb_eval_v1.json` passes structural schema and `CorpusManifest` alignment validation with zero reliance on UUID v4 `chunk_id`s.
2. `RetrievalEvaluator` executes strictly via `EmbeddingPipeline.embed_query()` and `PgVectorStore.query_similar()` (no production code changes, no authorization bypasses, and `CorpusManifest` never used as a retrieval shortcut).
3. `verify_isolated_eval_db()` blocks `--ingest` and Mode B stateful probes whenever target DB isolation (`localhost`/`127.0.0.1`, port `5434`, `rag_storage_db`, absence of backend tables) cannot be confirmed.
4. All quality metrics (`HR@K`, `Recall@K`, `Precision@K` using `|R_K|` denominator, `MRR@K`, `nDCG@K`) for $K \in \{1, 3, 5, 10, 20\}$ (chunk + deduplicated document levels) and descriptive latency summaries (`limit=5`) match mathematical unit tests and produce deterministic JSON + readable CLI/Markdown reports.
5. Security gate fails closed on missing/incomplete manifest or unmapped returned `document_id`s, reports `0` cross-tenant leaks, `0` unauthorized-tier leaks, `0` forbidden-doc leaks, `0` unverified-doc leaks, `0` validation bypasses, and passes Mode B SQL-prefilter, RLS `app_user`, and retrieval/storage content-injection probes with clean teardown.
6. Zero new dependencies added; all 231 existing M1–M6 tests and all M7 Tier 1 + Tier 2 tests pass; baseline experiment findings are documented under `docs/experiments/`.
