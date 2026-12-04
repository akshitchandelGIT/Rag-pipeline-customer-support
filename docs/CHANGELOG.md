# Changelog

Meaningful, reviewable changes only. Add date, milestone, summary, tests, and commit reference (if available).

## Milestone M7: Retrieval Evaluation Framework (Stages 1–7)
- Date: 2026-12-04
- Milestone: M7 — Retrieval Evaluation Framework (`SPEC-07`, Completed & Approved)
- Summary: Implemented the isolated CLI-first retrieval quality, latency, and multi-tenant security evaluation framework (`src/rag/evaluation/`), curated the v1 blind-labeled dataset (`eval/datasets/kb_eval_v1.json`), executed baseline evaluation against isolated `rag_storage_db` (`localhost:5434`), and generated reproducible reporting artifacts without modifying any M1–M6 production behavior:
  1. **Stages 1–2 (Dataset Schema, Models, Validator & Metrics Engine):** Added `exceptions.py`, `models.py`, `dataset.py` (JSON/SHA-256 loading, strict schema & RFC 4122 UUID v4 checks via `validate_storage_uuid_v4()`, Decision D-004 `chunk_id` rejection, recursive `CorpusManifest` via M3 `chunk_document()`, fail-closed alignment), and pure stdlib `metrics.py` (`Hit Rate@K`, `Recall@K`, `Precision@K` using `|R_K|` denominator, `MRR@K`, graded `{1,2}` `nDCG@K` for $K \in \{1,3,5,10,20\}$, first-seen document deduplication, similarity margin, `passage_hit_at_5`, slice breakdowns, and linear-interpolated latency percentiles).
  2. **Stages 3–4 (Runner, DB Isolation Guard & v1 Dataset):** Implemented `verify_isolated_eval_db_config()`, `verify_isolated_eval_db()` (loopback host, port `5434`, `rag_storage_db`, absence of shared backend tables), and `RetrievalEvaluator.evaluate_quality()` in `runner.py`. Authored `eval/datasets/kb_eval_v1.json` blind from the 10 raw docs (`28` quality cases across 10/10 docs and 45/113 chunks + `15` security cases).
  3. **Stages 5–6 (Baseline Quality Run & Security Evaluation):** Measured real baseline quality on the 113-chunk corpus (`all-MiniLM-L6-v2` + exact cosine scan): Chunk `HR@1=0.6071`, `HR@5=0.8571`, `Recall@5=0.7679`, `Recall@10=0.9464`, `MRR@5=0.6976`, `nDCG@5=0.6836`; Doc `HR@1=1.0000`, `MRR@5=1.0000` (`0` runtime sanity violations). Added `RetrievalEvaluator.evaluate_security()` (`15/15` Mode A checks passing, `0` leaks, `0` validation bypasses) and 3 Mode B live isolated stateful DB probes in `tests/test_m7_evaluation.py` (SQL prefilter proof before `LIMIT`, non-superuser `app_user` RLS isolation, and retrieval/DB content-injection isolation with verified cleanup).
  4. **Stage 7 (Reporting, CLI & Closeout):** Implemented `reporter.py` (`evaluation_summary.json`, `per_query_results.csv`, `retrieval_details.json` retaining all 20 retrieved chunks per query, `security_report.json`, escaped `evaluation_report.html`, Markdown summary, and offline regeneration) and `cli.py` (`python -m src.rag.evaluation.cli`). Updated `.gitignore` to ignore ad-hoc `eval/reports/*` while keeping verified `eval/reports/m7_baseline/` artifacts tracked, documented baseline findings in `docs/experiments/07-baseline-retrieval-evaluation.md`, and updated `docs/STATUS.md`, `docs/CHANGELOG.md`, and `docs/README.md`.
- Tests: 47/47 M7 evaluation tests passing (43 offline unit tests + 4 live DB/model integration tests, 45 subtests); 278/278 total repository regression tests passing in 21.65s (`.venv/bin/python3 -m pytest -q`).

## Milestone M6: Stage 9 Audit & Closure Finalization
- Date: 2026-12-01
- Milestone: M6 Finalization — Database Storage & pgvector Integration
- Summary: Completed Stage 9 final read-only audit and focused remediation before milestone closure:
  1. Remediated `M6-FU-01`: Restricted Docker port binding in `docker/docker-compose.rag-db.yml` to `127.0.0.1:${RAG_POSTGRES_PORT:-5434}:5432` and validated via `docker compose config`.
  2. Remediated `M6-FU-03`: Added explicit `not isinstance(..., bool)` guards to `chunk_index` in `PgVectorStore._validate_chunk_common` (`src/rag/storage/store.py`) and integer/float validation in `StorageConfig` and `KBArticleResult` (`src/rag/storage/models.py`).
  3. Added 6 unit tests in `tests/test_m6_storage.py` (`TestM6FinalizationBoolRejection`).
  4. Updated `docs/design/06-database-pgvector-storage.md`, `docs/STATUS.md`, and `docs/CHANGELOG.md` with reconciled follow-up statuses (`M6-FU-01` and `M6-FU-03` resolved; `M6-FU-02` HNSW deferred by design; `M6-FU-04` M7 harness next milestone).
- Tests: 152/152 M6 storage tests passing; 231/231 total repository regression tests passing in 20.85s (`.venv/bin/python3 -m pytest`).

## Milestone M6: Stage 8 — Documentation Completion
- Date: 2026-12-01
- Milestone: M6 Stage 8 — Database Storage & pgvector Integration
- Summary: Completed subsystem documentation and reconciled project status for M6 Stages 1–7:
  1. Created `docs/design/06-database-pgvector-storage.md` documenting the M6 architecture, isolated Docker setup (port `5434`), `StorageConfig` environment variables, schema (`a60f22bfa6a3`) and RLS (`b71e33cfa5d2`, `app_user`), `PgVectorStore` ingestion/replacement/retrieval APIs, real-corpus representative retrieval results, test execution commands, backend/LangGraph integration notes, and the durable follow-up register (`M6-FU-01` through `M6-FU-04`).
  2. Updated `docs/README.md` with links to all Milestone M6 plans, specs, design docs, and `tests/test_m6_storage.py`.
  3. Updated `docs/STATUS.md` to reflect M6 Stages 1–8 completion, Stage 9 closeout next step, and the durable follow-up register (preserving `M6-FU-01` localhost-only Docker port-binding hardening).
- Tests: Documentation-only stage; 225/225 repository regression tests remain verified passing from Stage 7.

## Milestone M6: Stage 7 — Real Corpus Ingestion-to-Retrieval Validation
- Date: 2026-12-01
- Milestone: M6 Stage 7 — Database Storage & pgvector Integration
- Summary: Validated the complete end-to-end knowledge pipeline (`data/raw/` -> M3 chunker -> M5 `SentenceTransformerEmbeddingClient` (`all-MiniLM-L6-v2`, 384-d) -> M6 `PgVectorStore.replace_document_chunks` -> M6 `PgVectorStore.query_similar`) in `tests/test_m6_storage.py` (`TestM6Stage7RealCorpusEndToEnd`). Key deliverables:
  1. Processed all 10 raw Markdown documents (5 Org A = 56 chunks, 5 Org B = 57 chunks, 113 total chunks) and generated real 384-dimensional normalized embeddings using locally cached `sentence-transformers/all-MiniLM-L6-v2`.
  2. Ingested chunks idempotently per document via `replace_document_chunks` into isolated `rag_storage_db` (port 5434) with canonical tenant UUIDs (`11111111-1111-4111-8111-111111111111` for Org A, `22222222-2222-4222-8222-222222222222` for Org B).
  3. Evaluated representative natural-language queries across `public`, `internal_staff`, and `admin_only` tiers, confirming high semantic relevance (top cosine similarity scores `0.5894`–`0.7837`), strict cross-tenant isolation, and pre-filtered access-tier enforcement.
- Tests: 1/1 Stage 7 end-to-end test passing in 9.33s; 146/146 M6 storage tests passing; 225/225 total repository regression tests passing in 21.71s (`.venv/bin/python3 -m pytest`).

## Milestone M6: Stage 6 — Security & Storage Test Hardening
- Date: 2026-12-01
- Milestone: M6 Stage 6 — Database Storage & pgvector Integration
- Summary: Audited M6 Stages 1–5 tests for uncovered security and reliability gaps and added targeted hardening tests in `tests/test_m6_storage.py` (`TestM6Stage6SecurityHardening`):
  1. `test_live_delete_document_cross_tenant_isolation`: Verified `delete_document(shared_doc_id, org_a)` never deletes `org_b`'s chunks sharing the same `document_id`.
  2. `test_live_rls_enforced_with_app_user_role`: Verified `PgVectorStore` operations (`insert_chunks`, `query_similar`, `delete_document`) and fail-closed RLS (0 rows visible when `app.current_org_id` is unset or belongs to another tenant) using the non-superuser `app_user` role.
  3. `test_live_sql_injection_resistance`: Verified SQLi payloads in `org_id` and `authorized_tiers` are rejected in pre-flight validation (`StorageValidationError`), while SQLi payloads in `title` and `content` are safely stored and retrieved verbatim via parameterized SQL.
- Tests: 3/3 Stage 6 hardening tests passing; 145/145 M6 storage tests passing; 224/224 total repository regression tests passing in 15.97s (`.venv/bin/python3 -m pytest`).

## Milestone M6: Stage 5 — Exact Vector Similarity Retrieval
- Date: 2026-12-01
- Milestone: M6 Stage 5 — Database Storage & pgvector Integration
- Summary: Implemented pre-filtered exact cosine similarity search in `PgVectorStore.query_similar` (`src/rag/storage/store.py`). Key deliverables:
  1. Implemented `query_similar(query_vector, org_id, authorized_tiers, limit=5) -> List[KBArticleResult]` with pre-flight in-memory validation of `org_id` (RFC 4122 UUID v4), `authorized_tiers` (non-empty sequence of `VALID_ACCESS_LEVELS`), `query_vector` (384 finite floats), and `limit` (`int > 0`, excluding `bool`).
  2. Implemented parameterized exact cosine distance SQL (`embedding <=> %(query_vector)s::vector`) with `WHERE org_id = %(org_id)s AND access_level = ANY(%(authorized_tiers)s)` applied strictly before `ORDER BY ... ASC` and `LIMIT %(limit)s`, without HNSW.
  3. Scoped query execution inside `conn.transaction()` with `set_tenant_session_context(conn, org_id)` for RLS defense-in-depth.
  4. Mapped results to `KBArticleResult` with `similarity_score = round(float(score), 4)` matching Shared Team Contract v3.0 §5.
  5. Authored 22 new tests in `tests/test_m6_storage.py` (16 offline validation tests and 6 live PostgreSQL integration tests covering cosine ranking, tenant isolation, access-tier prefiltering before `LIMIT`, empty results, limit enforcement, and DB error handling).
- Tests: 22/22 Stage 5 tests passing; 142/142 M6 storage tests passing; 221/221 total repository regression tests passing in 15.99s (`.venv/bin/python3 -m pytest`).

## Milestone M6: Stage 4 — Storage Repository & Ingestion Implementation
- Date: 2026-12-01
- Milestone: M6 Stage 4 — Database Storage & pgvector Integration
- Summary: Implemented the core storage repository `PgVectorStore` in `src/rag/storage/store.py` providing idempotent organization seeding, batch embedded chunk ingestion, fail-safe transactional document replacement, scoped document deletion, and chunk counting. Key deliverables:
  1. Implemented `PgVectorStore` class supporting optional external or lazily-created connection pools, context manager lifecycle management, and clean resource release (`close()`).
  2. Implemented `seed_organizations` with strict 3-tuple validation (`org_id`, `name`, `slug`), canonical UUID v4 validation, and parameterized SQL with `ON CONFLICT (id) DO NOTHING`.
  3. Implemented `insert_chunks` with comprehensive pre-flight in-memory validation (enforcing type integrity, RFC 4122 UUID v4 formatting for chunk/doc/org IDs, valid access tiers, 384-dimensional finite float embeddings, contiguous chunk indices, non-empty text, and strict tenant homogeneity across batches) before issuing parameterized `INSERT ... ON CONFLICT (id) DO NOTHING` with transaction-scoped tenant context hook.
  4. Implemented `replace_document_chunks` implementing Decision D-004 fail-safe 3-stage protocol: (a) In-memory pre-flight validation of document ID, tenant ID, chunk list, sequential contiguous chunk index ordering (`0..M-1`), and batch chunk ID uniqueness; (b) Scoped deletion (`DELETE WHERE org_id = %s AND document_id = %s`); (c) Batch insertion of new chunks inside an atomic transaction, ensuring automatic rollback on any failure with zero ghost rows or lost chunks. Supports empty chunk sequence for purge.
  5. Implemented `delete_document` scoped by validated `document_id` and `org_id` inside transaction with tenant session context.
  6. Implemented `get_chunk_count` supporting both global and tenant-scoped article counts.
  7. Exported `PgVectorStore` in `src/rag/storage/__init__.py`.
  8. Authored 40 new unit and integration tests in `tests/test_m6_storage.py` (totaling 120 tests in file): 5 initialization/pool tests, 25 pre-flight in-memory validation tests (zero DB calls), and 10 live integration tests verifying live seeding, batch insertion, idempotency, document replacement, empty purge, cross-tenant isolation, atomic rollback on failure, scoped deletion, chunk counts, and an end-to-end full corpus ingestion smoke test processing all 10 raw documents (56 Org A chunks, 57 Org B chunks, 113 total chunks) with direct database vector verification.
- Tests: 120/120 storage tests passing; 199/199 total repository regression tests passing cleanly in 15.90s (`.venv/bin/python3 -m pytest`), covering M1 (13), M3 (23), M4 (34), M5 (9), and M6 Stages 1–4 (120).

## Milestone M6: Stage 3 — Connection Pool Management, DDL Engine & RLS Session Hooks
- Date: 2026-12-01
- Milestone: M6 Stage 3 — Database Storage & pgvector Integration
- Summary: Implemented the database connection layer in `src/rag/storage/connection.py`, establishing connection pooling, health checks, programmatic DDL schema execution, and leak-proof tenant session context hooks. Key deliverables:
  1. Implemented `create_connection_pool` using `psycopg_pool.ConnectionPool` with automatic `pgvector` registration on connection creation (`configure_connection`) and strict session reset callback (`reset_connection`) that rolls back active transactions and clears `app.current_org_id` before returning connections to the pool.
  2. Implemented `check_connection` health probe with timeout handling.
  3. Implemented `validate_storage_uuid_v4` strictly enforcing RFC 4122 UUID v4 formatting (canonical lowercase, version 4) on all tenant/document IDs before SQL dispatch, raising `StorageValidationError` and fast-failing untrusted inputs.
  4. Implemented transaction-scoped tenant context hooks: `set_tenant_session_context` using parameterized PostgreSQL `SELECT set_config('app.current_org_id', %s, true);`, `reset_tenant_session_context`, and context manager `tenant_session_context` that guarantees automatic cleanup in a `finally` block even on unhandled application exceptions.
  5. Implemented `initialize_schema` supporting programmatic, idempotent DDL execution (`drop_existing=True/False`) independent of Docker volume initialization, creating extensions, tables, B-Tree indexes, RLS policies, and fixed Contract v3.0 §1 test organizations (`11111111-1111-1111-1111-111111111111` for Org A, `22222222-2222-2222-2222-222222222222` for Org B).
  6. Exported public interface functions in `src/rag/storage/__init__.py`.
  7. Authored 27 new unit and integration tests in `tests/test_m6_storage.py` (80 tests total in file) covering UUID validation, pool creation and timeouts, health probes, transaction-scoped context management, pool anti-leakage across reused connections, and idempotent schema initialization.
- Tests: 80/80 storage tests passing; 159/159 total repository regression tests passing cleanly in 17.10s (`.venv/bin/python3 -m pytest -v`), covering M1 (13), M3 (23), M4 (34), M5 (9), and M6 Stages 1–3 (80).

## Milestone M6: Stage 2 — Isolated Docker Database & Initialization DDL
- Date: 2026-11-30
- Milestone: M6 Stage 2 — Database Storage & pgvector Integration
- Summary: Authored and validated the dedicated Docker Compose specification and initialization DDL for an isolated local PostgreSQL 16 + pgvector environment. Key deliverables:
  1. Created `docker/docker-compose.rag-db.yml` defining service `rag_postgres`, container `rag_pgvector_db`, host port `5434:5432` (preventing collisions with host PG `5432` and backend container `5433`), isolated volume `rag_pgvector_data`, read-only initialization mount `./init-rag-db.sql:/docker-entrypoint-initdb.d/init-rag-db.sql:ro`, and health check.
  2. Created `docker/init-rag-db.sql` establishing database schema strictly matching backend migration `a60f22bfa6a3`: extensions `uuid-ossp` and `vector`; table `organizations`; table `knowledge_base_articles` with `id UUID PRIMARY KEY`, `org_id UUID FK`, `document_id UUID`, `chunk_index INT`, `access_level VARCHAR(32)` (`chk_kb_access_level`), `embedding VECTOR(384)`, and timestamps; B-tree indexes (`idx_kb_lookup`, `ix_knowledge_base_articles_document_id`, `ix_knowledge_base_articles_org_id`, `ix_knowledge_base_articles_access_level`); Row-Level Security policy matching backend migration `b71e33cfa5d2` (`tenant_isolation_policy` on `app.current_org_id`); non-superuser application role `app_user` for RLS testing; and idempotent seeding of fixed Contract v3.0 §1 test organizations (`11111111-1111-1111-1111-111111111111` for Org A, `22222222-2222-2222-2222-222222222222` for Org B).
  3. Validated Docker Compose syntax and configuration offline via PyYAML and `docker compose config` with zero container launch.
  4. Verified strict environmental isolation: zero containers started or running, zero modifications to shared backend repository or containers.
- Tests: Offline YAML and SQL schema structural validation verified; 132/132 repository regression tests remain passing.

## Milestone M6: Stage 1 — Environment, Dependencies & Storage Models
- Date: 2026-11-30
- Milestone: M6 Stage 1 — Database Storage & pgvector Integration
- Summary: Implemented Stage 1 of Milestone M6, establishing the database storage dependencies, environment configuration, custom exception hierarchy, and foundational data models for PostgreSQL + pgvector integration. Key deliverables:
  1. Updated `requirements.txt` with bounded database driver dependencies: `psycopg[binary]>=3.1.0,<3.3.0`, `psycopg-pool>=3.1.0,<3.3.0`, `pgvector>=0.2.5,<0.4.0`. Installed cleanly in `.venv` (`psycopg==3.2.13`, `psycopg-pool==3.2.8`, `pgvector==0.3.6`) preserving pre-existing packages without version regressions.
  2. Created `.env.example` documenting all `RAG_POSTGRES_*` environment variables, default host (`localhost`), isolated port (`5434`), default db (`rag_storage_db`), credentials, and connection pool sizing.
  3. Implemented full custom exception hierarchy in `src/rag/storage/exceptions.py` rooted at `StorageError(Exception)`: `StorageConfigError`, `StorageConnectionError`, `StorageValidationError`, `StorageQueryError`, and `StorageIntegrityError`.
  4. Implemented `StorageConfig` dataclass in `src/rag/storage/models.py` with immutable defaults, validation for host, port, db, user, password, connection pool bounds, timeout, DSN property generation, and environment loading via `from_env()`.
  5. Implemented `KBArticleResult` dataclass in `src/rag/storage/models.py` strictly adhering to Shared Team Contract v3.0 Locked §5 (`retrieve_kb` tool contract), with parameter validation (document_id, chunk_index, title, content, access_level, similarity_score, optional chunk_id) and contract dictionary serialization via `to_contract_dict()`.
  6. Exported models, configuration defaults, and exceptions in `src/rag/storage/__init__.py`.
  7. Authored 53 offline unit tests in `tests/test_m6_storage.py` verifying exception inheritance, config validation and DSN construction, environment variable parsing, KBArticleResult serialization, and driver package imports. All tests are 100% offline with zero database dependencies.
- Tests: 53/53 Stage 1 offline unit tests passing; 132/132 total repository tests passing cleanly in 14.30s (`.venv/bin/python3 -m pytest -v`), covering M1 (13), M3 (23), M4 (34), M5 (9), and M6 Stage 1 (53).

## Milestone M3/M6 Alignment: Project-Wide UUID v4 Standardization
- Date: 2026-11-30
- Milestone: Architectural Alignment & M6 Preparation (UUID v4 Standardization)
- Summary: Implemented project-wide UUID v4 standardization across chunking models, chunking engine, tests, specifications, and architecture decisions per senior engineering guidance and Decision D-004. Key changes:
  1. Replaced deterministic UUID v5 chunk ID derivation with independent RFC 4122 UUID v4 generation (`generate_chunk_id() -> str`) in `src/rag/chunking/models.py`.
  2. Updated `ChunkingEngine._emit_chunk` in `src/rag/chunking/engine.py` to assign fresh UUID v4 chunk IDs while strictly preserving logical chunk indexing and positioning via `(document_id, chunk_index)`.
  3. Updated property docstrings for `EmbeddedChunk.id` and `EmbeddedChunk.chunk_id` in `src/rag/embeddings/models.py` from UUID v5 to UUID v4.
  4. Refactored test matrix case T-19 in `tests/test_m3_chunking.py` into `test_chunk_id_uuid4_generation`, verifying valid RFC 4122 UUID v4 formatting (`validate_uuid_v4`), uniqueness within batch, and independence across repeated runs while logical positions (`document_id`, `chunk_index`, content, `heading_path`) remain 100% identical.
  5. Updated corpus regression smoke test in `tests/test_m3_chunking.py` to assert valid UUID v4 format and batch uniqueness across all 113 chunks in `data/raw/`.
  6. Updated synthetic fixtures in `tests/test_m4_embeddings.py` to call parameterless `generate_chunk_id()`.
  7. Formally recorded Decision D-004 in `docs/DECISIONS.md`.
  8. Updated chunking specifications (`SPEC-02`), M3 plan (`03-plan`), M4 plan (`04-plan`), and M6 planning/specification documents (`SPEC-06`, `06-plan`, `06-implementation-plan`) to replace UUID v5 assumptions with UUID v4 and transactional document-level replacement idempotency.
  9. Verified that external contracts (`docs/CONTRACTS.md` §7 for Kaggle tickets) and M4/M5 embedding inference behavior remain 100% unchanged.
- Tests: 79/79 repository tests passing cleanly in 8.07s (`python3 -m unittest discover tests -v`), including 13 M1, 23 M3, 34 M4, and 9 M5 tests.

## Milestone M5: Real Embedding Inference — Full Implementation & Verification
- Date: 2026-11-27
- Milestone: M5 — Real Embedding Inference Implementation
- Summary: Implemented local, in-process real embedding inference using `sentence-transformers/all-MiniLM-L6-v2` producing 384-dimensional unit-normalized float vectors. Key deliverables: (1) bounded dependencies defined in `requirements.txt` with lightweight CPU-only PyTorch; (2) `SentenceTransformerEmbeddingClient` implemented in `src/rag/embeddings/client.py` with lazy loading, CPU execution under `torch.inference_mode()`, `unload_model()` memory reclamation, and offline execution support; (3) exact WordPiece tokenizer counting (`count_tokens()`) accounting for `[CLS]` and `[SEP]` special tokens, leaving M3 chunking's `estimate_tokens()` heuristic untouched; (4) permitted bulk ingestion truncation emitting structured content-free `token_truncation_warning` logs; (5) strict search query sequence ceiling enforcement (>256 tokens) raising `EmbeddingValidationError` in `client.embed_text()` and `pipeline.embed_query()`; (6) integration test harness in `tests/test_m5_real_inference.py` implementing tests T5-01 through T5-09; (7) semantic relative-ranking verified ($\text{sim}_{\text{rel}}=0.5575 > \text{sim}_{\text{unrel}}=0.0392$, margin $= +0.5183$); (8) empirical full-corpus benchmark across all 113 chunks from `data/raw/` executing in 2.90s (25.70 ms/chunk, 38.92 chunks/s, 741 MB RSS) passing 100% of hard correctness invariant gates; (9) offline test isolation verified under `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` with zero network access; (10) updated subsystem design and benchmark report in `docs/design/05-real-embedding-inference.md`.
- Tests: 9/9 M5 integration tests passing; 79/79 total repository tests passing in 7.75s (`python3 -m unittest discover tests -v`).

## Milestone M4: Embeddings Subsystem — Phase 7: Documentation Finalization & Closeout
- Date: 2026-11-26
- Milestone: M4 — Embeddings Subsystem Closeout (Phase 7)
- Summary: Completed final documentation review, index curation, and formal closeout for Milestone M4 (Embeddings Subsystem). Key actions: (1) verified authoritative Shared Team Contract in `docs/CONTRACTS.md` (Section 5 officially locks `embedding VECTOR(384)` with `all-MiniLM-L6-v2`); (2) updated `docs/STATUS.md` recording formal completion of M4 with deterministic offline mock verification for `all-MiniLM-L6-v2` (384-d), explicitly distinguishing mock verification from deferred real-model execution and identifying Milestone M5 database integration as next milestone; (3) updated `docs/README.md` to comprehensively index all milestone plans (M1–M4), specifications (SPEC-01, SPEC-02), RFCs (RFC-01), `CONTRACTS.md`, and test suites; (4) verified all document cross-references and links are unbroken; (5) verified that zero contradictory active assumptions of 1536 dimensions remain in M4/M5 planning while preserving historical records and pending contract-owner updates. Milestone M4 is officially complete and closed. Zero source code modifications, zero package installations, zero model weight downloads, zero database operations.
- Tests: Documentation closeout verification; 70/70 repository unit and regression tests passing.

## Milestone M4: Embeddings Subsystem — Architectural Reconciliation (all-MiniLM-L6-v2, 384-d)
- Date: 2026-11-26
- Milestone: M4 — Embeddings Subsystem Reconciliation
- Summary: Reconciled RAG track planning documents, architecture plans, and status tracking with the communicated cross-functional team decision adopting `all-MiniLM-L6-v2` with 384 dimensions (`embedding VECTOR(384)`). Key reconciliation actions: (1) conducted repository-wide audit verifying that `docs/CONTRACTS.md` does not exist and shared contract in `docs/PROJECT_CONTEXT.md` remains pending contract-owner commit; (2) added Architectural Reconciliation Note to `docs/plans/04-embeddings-plan.md` cross-referencing `04-embeddings-implementation-plan.md` and `RFC-01`; (3) updated `docs/contracts/RFC-01-embedding-dimension-amendment.md` recording team decision status as `AGREED IN TEAM DECISION — PENDING FORMAL CONTRACT COMMIT`; (4) updated `docs/STATUS.md` recording completed M4 phases and aligning Milestone M5 targets to 384 dimensions; (5) verified that existing code (`src/rag/embeddings/`) is already 100% compliant with 384-d `all-MiniLM-L6-v2` and zero code changes were needed; (6) verified all security invariants (pre-retrieval SQL filter, single-tenant batching, and access tiers) remain sovereign. Zero package installations, zero model weight downloads, zero database modifications.
- Tests: Read-only documentation reconciliation; 70/70 repository unit and regression tests passing.

## Milestone M4: Embeddings Subsystem — Phase 6: Contract Amendment RFC Draft
- Date: 2026-11-26
- Milestone: M4 — Embeddings Subsystem Documentation (Phase 6)
- Summary: Drafted formal Shared Team Contract Amendment RFC (`RFC-01-embedding-dimension-amendment.md`) under `docs/contracts/` proposing advancement from Contract v3.0 Locked (1536-d `text-embedding-3-small`) to Contract v3.1 Draft (384-d `sentence-transformers/all-MiniLM-L6-v2`). The RFC: (1) establishes status as `PROPOSED — NOT APPROVED` without modifying locked contract files; (2) documents technical drivers (cost elimination, zero data egress, 75% pgvector memory/storage reduction); (3) clearly distinguishes non-semantic mock vectors from real embedding models; (4) highlights strict document vs query embedding model/dimension compatibility invariants for orchestrator integration; (5) details database migration implications and vector space invalidation on future model switches; (6) affirms sovereign SQL prefilter security invariants; (7) provides cross-track approval placeholders and concrete decision questions for Tarun Saini (Backend), Shashank Pathania (LangGraph), Pulkit Singla (MCP), and Akshit Chandel (RAG).
- Tests: Read-only documentation drafting; 70/70 repository unit and regression tests passing.

## Milestone M4: Embeddings Subsystem — Phase 5: Stage 0 Full-Corpus Smoke Verification
- Date: 2026-11-26
- Milestone: M4 — Embeddings Subsystem Verification (Phase 5)
- Summary: Executed empirical Stage 0 Full-Corpus Smoke Verification of the completed embedding pipeline (`EmbeddingPipeline`) with the offline deterministic mock client (`DeterministicMockEmbeddingClient`) across all 10 raw documents under `data/raw/` (yielding 113 valid `DocumentChunk` objects from M3 chunking). Verified that: (1) 10/10 documents processed successfully (5 Org A, 5 Org B); (2) exactly 113 `EmbeddedChunk` objects produced (56 Org A, 57 Org B) with 100% 1:1 count correspondence; (3) strict 1:1 positional input ordering preserved across both natural order and heavily interleaved multi-tenant sequences (`[A0, B0, A1, B1...]`); (4) 100% tenant batch isolation confirmed across single and multi-batch boundaries (zero cross-tenant batch mixing in spy client call history); (5) all 113 generated vectors strictly comply with 384-dimensional length, finite float constraints, and $L_2$ unit normalization ($1.0 \pm 10^{-15}$ max deviation); (6) 100% metadata fidelity to source chunk attributes (`id`, `chunk_id`, `document_id`, `org_id`, `access_level`, `chunk_index`, `title`, `content`); (7) 100% bitwise determinism confirmed across repeated runs; (8) total pipeline execution latency measured at 0.080s (<0.50s ceiling). Added authoritative smoke test suite `TestM4Phase5CorpusSmoke` to `tests/test_m4_embeddings.py`. Zero third-party dependencies installed, zero model weights downloaded, zero network or database operations.
- Tests: 34/34 unit and smoke tests passing in `tests/test_m4_embeddings.py`; 23/23 M3 unit tests passing; 13/13 M1 regression unit tests passing (70 total passing tests across repository).

## Milestone M4: Embeddings Subsystem — Phase 3: Pipeline Orchestrator (Tenant Batching & Reassembly)
- Date: 2026-11-26
- Milestone: M4 — Embeddings Subsystem Implementation (Phase 3)
- Summary: Implemented the embedding pipeline orchestrator (`EmbeddingPipeline`) in `src/rag/embeddings/pipeline.py` using 100% Python standard library (`collections`, `math`, `typing`). Key architectural guarantees: (1) strict 1:1 positional order preservation via 5-step indexed reassembly (`list(enumerate(chunks))` -> group by tenant -> batch slice -> embed -> `sort(key=lambda x: x[0])`), ensuring interleaved multi-tenant inputs return in bitwise original order; (2) organizational tenant batch isolation guaranteeing zero co-mingling of distinct `org_id` values in any embedding batch; (3) configurable batch slicing respecting `config.batch_size` (default 64) with partial remainder handling and immediate short-circuiting on empty input with zero client calls; (4) single-query vectorization interface (`embed_query`) with maximum sequence length ceiling validation (`max_seq_length=256`); (5) strict input and output validation checking chunk instance types, non-empty/whitespace content, vector dimension consistency against `client.dimensions`, and finite float validity (rejecting `NaN` and `Inf`); (6) clean atomic exception propagation preventing partial success output on client failure; (7) package exports updated in `src/rag/embeddings/__init__.py`. Extended test suite in `tests/test_m4_embeddings.py` with 16 comprehensive Phase 3 unit tests (`TestM4Phase3Pipeline`, test cases T4-10 through T4-17 plus boundary conditions). Zero third-party dependencies installed, zero model weights downloaded, zero network requests.
- Tests: 32/32 unit tests passing in `tests/test_m4_embeddings.py`; 23/23 M3 unit tests passing; 13/13 M1 regression unit tests passing (68 total passing tests across repository).

## Milestone M4: Embeddings Subsystem — Phase 2: Client Interface & Offline Deterministic Mock Client
- Date: 2026-11-26
- Milestone: M4 — Embeddings Subsystem Implementation (Phase 2)
- Summary: Implemented the model-independent embedding client abstraction (`BaseEmbeddingClient`) and offline deterministic mock client (`DeterministicMockEmbeddingClient`) in `src/rag/embeddings/client.py` using 100% Python standard library (`hashlib`, `random`, `math`, `abc`). Key capabilities: (1) abstract contract defining `embed_texts`, `embed_text`, `dimensions`, and `model_name`; (2) single-text retrieval embedding interface with input validation; (3) SHA-256 digest seeded PRNG generating 384-dimensional Gaussian float tuples normalized to unit length ($L_2 = 1.0 \pm 10^{-5}$); (4) bitwise identical output determinism across separate instances and repeated calls with $<0.02$s execution; (5) explicit coercion guaranteeing all vector elements are strictly Python `float` instances; (6) input validation guarding against non-list, non-string, empty, or whitespace-only inputs; (7) clean package exports updated in `src/rag/embeddings/__init__.py`. Expanded test harness in `tests/test_m4_embeddings.py` with 9 comprehensive Phase 2 unit tests (T4-05 through T4-09, float consistency, input boundary validations, and EmbeddedChunk integration). Zero dependencies installed, zero model weights downloaded, zero network requests.
- Tests: 16/16 unit tests passing in `tests/test_m4_embeddings.py`; 23/23 M3 unit tests passing; 13/13 M1 regression unit tests passing (52 total passing tests across repository).

## Milestone M4: Embeddings Subsystem — Phase 1: Foundation Models & Configuration
- Date: 2026-11-26
- Milestone: M4 — Embeddings Subsystem Implementation (Phase 1)
- Summary: Implemented foundational data structures, custom exception hierarchy (`EmbeddingError`, `EmbeddingConfigError`, `EmbeddingValidationError`, `EmbeddingInferenceError`, `EmbeddingRateLimitError`), immutable configuration dataclass (`EmbeddingConfig` defaulted to `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, batch size 64, max sequence length 256), and deeply immutable vector container (`EmbeddedChunk`) in `src/rag/embeddings/models.py`. Key features include: (1) deep tuple immutability for numerical vectors with automatic list-to-tuple conversion; (2) target PostgreSQL `knowledge_base_articles` property aliases (`id`, `chunk_id`, `document_id`, `org_id`, `access_level`, `chunk_index`, `title`, `content`, `dimensions`); (3) database serialization helper (`as_list()`); (4) strict finite float and non-empty vector validation; (5) clean package exports initialized in `src/rag/embeddings/__init__.py`. Implemented initial Phase 1 test suite in `tests/test_m4_embeddings.py`. Zero dependencies added, zero model weights downloaded, 100% Python standard library.
- Tests: 7 unit tests passing in `tests/test_m4_embeddings.py` (`python3 -m unittest tests/test_m4_embeddings.py -v`); 23/23 M3 unit tests passing; 13/13 M1 regression unit tests passing (43 total passing tests across repository).

## Docs: M2 Contract v3.0 Locked Reconciliation Notes
- Date: 2026-11-25
- Milestone: M2 — Chunking and Ingestion Design (Documentation Maintenance)
- Summary: Added minimal informational reconciliation notes to Section 13.2 of `docs/plans/02-chunking-plan.md` and Section 19.3 of `docs/specs/SPEC-02-chunking.md` explicitly referencing Shared Team Contract v3.0 Locked. Clarified that database PK `id` (UUID), absence of `metadata JSONB`, and 1536-d embedding dimensions are locked in Contract v3.0, while preserving the approved M2 architecture and leaving corpus expansion as the sole active external timeline dependency.
- Tests: Read-only diff verification; 23/23 M3 unit tests passing; 13/13 M1 regression unit tests passing (36 total tests passing).

## Git Hygiene: Revert Unintended M1 Scanner Comment
- Date: 2026-11-25
- Milestone: M1 — Dataset Reconnaissance (Maintenance)
- Summary: Reverted unintended single-line comment edit in `docs/experiments/m1_recon_scanner.py` to restore exact committed content against HEAD.
- Tests: `git diff docs/experiments/m1_recon_scanner.py` confirmed clean (0 diff); 13/13 M1 regression unit tests passing.

## Git Hygiene: Exclude Generated Chunk Previews from Git
- Date: 2026-11-25
- Milestone: M3 — Chunking Subsystem Implementation (Maintenance)
- Summary: Added `docs/experiments/m3_chunk_preview/` to `.gitignore` to prevent raw-derived chunk preview artifacts from being tracked or staged, preserving raw dataset protection while maintaining local inspection files.
- Tests: `git check-ignore -v docs/experiments/m3_chunk_preview/` verified; `git check-ignore -v data/raw/` verified.

## Fix: Structural FSM Parser Docstring Syntax Error
- Date: 2026-11-25
- Milestone: M3 — Chunking Subsystem Implementation (Maintenance)
- Summary: Resolved `SyntaxError` in `src/rag/chunking/parser.py` by consolidating redundant string literals into a single module docstring preceding `from __future__ import annotations`.
- Tests: `python3 -m py_compile src/rag/chunking/parser.py`; 23/23 unit tests passing in `tests/test_m3_chunking.py`; 13/13 M1 regression unit tests passing (36 total passing tests).

## Milestone M3: Chunking Subsystem — Phase 5: Stage 0 Smoke Verification
- Date: 2026-11-24
- Milestone: M3 — Chunking Subsystem Implementation (Phase 5)
- Summary: Executed empirical Stage 0 Smoke Verification of the completed chunking pipeline against all 10 Markdown documents in `data/raw/` (5 Org A, 5 Org B). Verified that: (1) 10/10 documents parsed with 0 errors; (2) 113 total valid chunks generated (56 Org A, 57 Org B); (3) token size distribution measured at min 38, max 169, mean 90.2, median 83.0 tokens (100% of chunks within the 400-token ceiling); (4) table preservation verified intact for SLA commitment tables; (5) sequential chunk indexing $0 \dots N-1$ verified across all documents; (6) 100% metadata fidelity and frontmatter inheritance confirmed; (7) 100% tenant isolation confirmed with zero cross-tenant contamination; (8) 100% determinism confirmed across repeated runs (matching UUID v5 IDs and SHA-256 hashes); (9) 0 unexpected warnings or errors logged. Milestone M3 is complete.
- Tests: 10/10 corpus documents smoke-verified; 23/23 unit tests passing in `tests/test_m3_chunking.py`; 13/13 M1 regression unit tests passing; 39/39 scratch verification tests passing (75 total passing tests).

## Milestone M3: Chunking Subsystem — Phase 4: Authoritative Test Suite
- Date: 2026-11-24
- Milestone: M3 — Chunking Subsystem Implementation (Phase 4)
- Summary: Implemented the authoritative 21-test matrix (T-01 through T-21) plus logging privacy and corpus regression smoke testing in `tests/test_m3_chunking.py` using Python standard library `unittest` exclusively. All tests utilize synthetic in-memory fixtures to guarantee total determinism, repeatability, and zero external I/O. Verifications cover: (1) frontmatter and metadata error handling (`MissingFrontmatterError`, `MalformedFrontmatterError`, empty/missing fields, invalid syntax); (2) strict raw UUID v4 validation and raw whitespace rejection without silent stripping; (3) invalid access level rejection; (4) empty document error handling; (5) ATX heading parsing, level hierarchy, and canonical `heading_path`; (6) dual code fence suppression (both backticks ``` and tildes ~~~) with fence length matching; (7) pipe table detection; (8) procedural list preservation; (9) single-section document chunking; (10) breadcrumb injection; (11) small H2 intro forward-merging (<60 tokens); (12) standalone H2 isolation (<60 tokens, 0 H3 children) with zero sibling merging; (13) table row partitioning, column header/divider re-injection, and canonical `heading_path` decoupling from presentation markers (Invariant F-01); (14) Zone 1 controlled oversize (500 tokens) emitted intact with `is_oversized=True, is_split_item=False`; (15) Zone 2 emergency sentence splitting (900 tokens) with continuation markers; (16) Zone 2 exact character-for-character reconstruction with whitespace retention across diverse delimiters, decimals, abbreviations, repeated punctuation, and Unicode text (Invariant F-03); (17) 100% metadata inheritance; (18) sequential 0-based chunk indexing; (19) deterministic UUID v5 chunk identification; (20) Org A tenant isolation; (21) interleaved multi-tenant batch isolation (alternating Org A and Org B in a single loop); (22) structured logging privacy with zero raw content / sensitive token leakage; (23) conditional corpus regression smoke testing against `data/raw/`.
- Tests: 23 unit tests passing in `tests/test_m3_chunking.py` (`python3 -m unittest tests/test_m3_chunking.py -v`); 13/13 M1 regression unit tests passing; 39/39 scratch verification tests passing (75 total passing tests across the project).

## Milestone M3: Chunking Subsystem — Phase 3: Chunking Engine & Public API
- Date: 2026-11-24
- Milestone: M3 — Chunking Subsystem Implementation (Phase 3)
- Summary: Implemented section-aware chunking engine, breadcrumb injection, and fallback protocols in `src/rag/chunking/engine.py` using Python standard library exclusively. Features include: (1) breadcrumb formatting (`format_breadcrumb`) adhering to hierarchy templates while strictly preserving canonical `DocumentChunk.heading_path` decoupling from presentation markers (Invariant F-01); (2) full constructed chunk token estimation (`estimate_tokens`); (3) H2 section topic isolation and standalone H2 isolation (<60 tokens kept independent without merging into sibling H2s); (4) small H2 intro forward-merging (<60 tokens merged into first H3 child chunk) and substantial H2 intro independence (>=60 tokens emitted independently); (5) Markdown table handling with atomic preservation, budget flush, row splitting on `\n|...|\n` boundaries, and repeated column headers/dividers on continuation chunks; (6) Two-Zone fallback protocol: Zone 1 (400-800 tokens) emitted intact (`is_oversized=True`, `is_split_item=False`); Zone 2 (>800 tokens) split on sentence boundaries (`is_oversized=True`, `is_split_item=True`) with explicit continuation markers; (7) Zone 2 whitespace retention and exact character-level reassembly (`"".join(sub_chunks) == original_source_text`, Invariant F-03); (8) deterministic UUID v5 chunk IDs, sequential 0-based chunk indices, SHA-256 content hashes, and 100% metadata inheritance; (9) non-fatal structured logging with zero raw content/PII leakage; (10) top-level orchestrator `chunk_document` and package exports in `src/rag/chunking/__init__.py`.
- Tests: 13 verification unit tests passing in Phase 3 scratch test suite, including end-to-end processing across all 10 raw corpus documents under `data/raw/` generating 113 valid chunks; 16/16 Phase 2 parser unit tests passing; 10/10 Phase 1 model unit tests passing; 13/13 M1 regression unit tests passing (52 total unit tests passing).

## Milestone M3: Chunking Subsystem — Phase 2: Structural FSM Parser
- Date: 2026-11-24
- Milestone: M3 — Chunking Subsystem Implementation (Phase 2)
- Summary: Implemented bounded structural Markdown FSM parser in `src/rag/chunking/parser.py` using Python standard library exclusively. Features include: (1) frontmatter extraction and validation (`extract_frontmatter`) enforcing non-emptiness (`EmptyDocumentError`), opening fence on line 1 (`MissingFrontmatterError`), unclosed fence detection before EOF (`MalformedFrontmatterError`), strict raw UUID v4 validation (`InvalidMetadataError`), and fixed access levels (`InvalidAccessLevelError`); (2) structural ATX heading parser building hierarchical `ParsedSection` tree with canonical `heading_path`; (3) dual code fence suppression (both backticks ``` and tildes ~~~) completely bypassing heading evaluation inside code blocks with matching fence character and length; (4) atomic table grouping on contiguous pipe rows; (5) list item and block preservation; (6) graceful EOF recovery on unclosed code blocks emitting structured log warnings without content leakage. Public exports added to `src/rag/chunking/__init__.py`.
- Tests: 16 verification unit tests passing in Phase 2 scratch test suite, including successful parsing and validation across all 10 raw corpus documents under `data/raw/`; 10/10 Phase 1 model unit tests passing; 13/13 M1 regression unit tests passing.

## Milestone M3: Chunking Subsystem — Phase 1: Models & Foundational Types
- Date: 2026-11-24
- Milestone: M3 — Chunking Subsystem Implementation (Phase 1)
- Summary: Implemented foundational data structures, custom exception hierarchy (`ChunkingError`, `EmptyDocumentError`, `MissingFrontmatterError`, `MalformedFrontmatterError`, `InvalidMetadataError`, `InvalidAccessLevelError`), strict raw RFC 4122 UUID v4 validation (without whitespace stripping or normalization), deterministic UUID v5 chunk ID generation (`generate_chunk_id`), token estimation (`estimate_tokens`), and SHA-256 content hashing (`compute_content_hash`) in `src/rag/chunking/models.py`. Implemented frozen `DocumentChunk` conforming to Shared Team Contract v3.0 (UUID PK, fixed access levels, zero role identifiers, and canonical `heading_path` decoupling from presentation markers). Package exports initialized in `src/rag/__init__.py` and `src/rag/chunking/__init__.py`.
- Tests: 10 verification unit tests passing for Phase 1 models and utilities; 13/13 M1 regression unit tests passing.

## Milestone M1: Dataset Reconnaissance Tooling & Specification
- Date: 2026-11-23
- Milestone: M1 — Dataset Reconnaissance
- Summary: Implemented standalone, standard-library-only reconnaissance scanner (`docs/experiments/m1_recon_scanner.py`) and comprehensive unit test suite (`tests/test_m1_recon_scanner.py`). Formalized inspection protocol across 13 dimensions, PDF detection boundaries, lightweight frontmatter parsing, exact and near-duplicate detection, and PII safety with zero sensitive leakage across stdout, JSON, and Markdown. Approved M1 Plan and SPEC-01 specification. Resolved finding F-01 by normalizing `scanned_directory` to prevent exposing machine-specific absolute filesystem paths.
- Tests: 13 unit tests passing in `tests/test_m1_recon_scanner.py` (`python3 -m unittest tests/test_m1_recon_scanner.py -v`).

## Initial setup
- Initialized individual RAG repository and GitHub remote.
- Added agent instructions and project documentation scaffolding.
