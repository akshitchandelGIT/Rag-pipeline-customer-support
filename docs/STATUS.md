# Project Status

## Current milestone
Backend & LangGraph Orchestrator Microservice Integration (`feature/backend-rag-integration` merged at `d5ddc27`, with Docker packaging & Compose readiness updates on `fix/integration`) — **Ingestion HMAC + Orchestrator `POST /v1/kb/retrieve` Bearer API + Container Packaging Implemented & Verified:** Implemented port `8004` FastAPI ingestion configuration, HMAC-SHA256 + `hmac_replay_cache` verification on `/v1/ingestion/*`, and Orchestrator retrieval `POST /v1/kb/retrieve` (`src/rag/api/routes_kb.py`, `resolve_retrieval_scope()` using `verify_service_auth()` + `RAG_API_SERVICE_TOKEN` + `X-Org-ID` + `X-Authorized-Tiers`), sharing the port-`5435` `rag_ingestion_db` pool with `PgVectorStore(..., allow_non_v4_identifiers=True)` and startup-warmed `SentenceTransformerEmbeddingClient` (`all-MiniLM-L6-v2`, 384-d) + `CrossEncoderRerankerClient` (`RerankingRetriever`), plus multi-stage Docker packaging (`Dockerfile`, `docker-compose.yml`).

## Completed
- Local repository initialized and remote configured.
- Project guidelines and security invariants established in `AGENTS.md`.
- Milestone M1 Plan (`docs/plans/01-dataset-recon-plan.md`) reviewed and approved.
- Milestone M1 Specification (`docs/specs/SPEC-01-dataset-recon.md`) reviewed and approved.
- Diagnostic reconnaissance scanner (`docs/experiments/m1_recon_scanner.py`) implemented using Python 3 standard library only.
- Comprehensive unit test harness (`tests/test_m1_recon_scanner.py`) implemented with 13/13 passing tests using temporary test fixtures.
- PDF detection limitation, multi-channel PII safety, and lightweight frontmatter handling verified.
- Dataset reconnaissance documentation updated in `docs/DATASET_RECON.md`.
- Milestone M2 Plan (`docs/plans/02-chunking-plan.md`) and Specification (`docs/specs/SPEC-02-chunking.md`) audited and approved.
- Milestone M3 Implementation Plan (`docs/plans/03-chunking-implementation-plan.md`) audited, approved, and reconciled with Shared Team Contract v3.0.
- Milestone M3 Phase 1 delivered:
  - Package structure initialized: `src/rag/__init__.py` and `src/rag/chunking/__init__.py`.
  - Foundational data structures, exception hierarchy, raw UUID v4 validator, deterministic UUID v5 chunk generator, and token estimation implemented in `src/rag/chunking/models.py`.
  - Phase 1 models verified with 10 passing unit tests.
- Milestone M3 Phase 2 delivered:
  - Bounded structural Markdown FSM parser implemented in `src/rag/chunking/parser.py`.
  - Frontmatter extraction and strict metadata validation (`EmptyDocumentError`, `MissingFrontmatterError`, `MalformedFrontmatterError`, `InvalidMetadataError`, `InvalidAccessLevelError`).
  - ATX heading parsing, section hierarchy builder, and canonical `heading_path` construction.
  - Dual code fence suppression (both backticks ``` and tildes ~~~) completely bypassing heading extraction inside code blocks.
  - Markdown table row grouping and list item preservation.
  - Graceful EOF recovery on unclosed code blocks emitting structured log warnings without content leakage.
  - Phase 2 parser verified with 16 unit tests, including 100% parsing and validation across all 10 raw corpus documents under `data/raw/`.
- Milestone M3 Phase 3 delivered:
  - Section-aware chunking engine, breadcrumb injection, and fallback protocol implemented in `src/rag/chunking/engine.py`.
  - Breadcrumb formatting with canonical `heading_path` decoupling (presentation markers like `(Table Part 2)` never mutate canonical metadata, Invariant F-01).
  - H2 section topic isolation and standalone H2 isolation (<60 tokens kept independent without merging into sibling H2s).
  - Small H2 intro forward-merging (<60 tokens merged into first H3 child chunk) and substantial H2 intro independence (>=60 tokens emitted independently).
  - Markdown table handling with atomic preservation, budget flush, row splitting on `\n|...|\n` boundaries, and repeated column headers/dividers on continuation chunks.
  - Two-Zone fallback protocol: Zone 1 (400-800 tokens) emitted intact (`is_oversized=True`, `is_split_item=False`); Zone 2 (>800 tokens) split on sentence boundaries (`is_oversized=True`, `is_split_item=True`) with explicit continuation markers.
  - Zone 2 whitespace retention and exact character-level reassembly (`"".join(sub_chunks) == original_source_text`, Invariant F-03).
  - Deterministic UUID v5 chunk IDs, sequential 0-based chunk indices, SHA-256 content hashes, and 100% metadata inheritance.
  - Non-fatal structured logging with zero raw content/PII leakage.
  - Top-level orchestrator `chunk_document` and package exports in `src/rag/chunking/__init__.py`.
  - Phase 3 engine verified with 13 unit tests, including end-to-end processing across all 10 raw documents under `data/raw/` (yielding 113 total valid chunks).
- Milestone M3 Phase 4 delivered:
  - Authoritative automated test suite implemented in `tests/test_m3_chunking.py` using Python standard library `unittest` with pure in-memory synthetic fixtures.
  - Full test matrix T-01 through T-21 implemented and mapped to SPEC-02 and M3 implementation plan (T-01 through T-21 + logging privacy + corpus smoke test).
  - All 23 unit tests passing cleanly in 0.022s (`python3 -m unittest tests/test_m3_chunking.py -v`).
  - Independent read-only audit of Phase 4 completed with APPROVE verdict.
- Milestone M3 Phase 5 delivered:
  - Empirical Stage 0 Smoke Verification executed across all 10 raw documents in `data/raw/` (5 Org A, 5 Org B).
  - 10/10 documents successfully parsed and chunked with 0 unhandled exceptions.
  - 113 total chunks generated (56 Org A, 57 Org B).
  - Token size statistics: Min 38 tokens, Max 169 tokens, Mean 90.2 tokens, Median 83.0 tokens.
  - All 113 natural chunks fit well within the 400-token ceiling (100% $\le 169$ tokens; 0 oversized chunks in the raw dataset).
  - 100% sequential index continuity ($0 \dots N-1$).
  - 100% metadata fidelity (`org_id`, `document_id`, `access_level`, `title`, `category`, `source`).
  - 100% tenant isolation: Org A chunks strictly carry Org A UUID, Org B chunks strictly carry Org B UUID, 0 cross-tenant contamination.
  - 100% determinism: Re-running chunk generation produces identical chunk IDs, SHA-256 hashes, and token estimates.
  - Logging privacy: 0 unhandled warnings or errors logged during standard corpus ingestion.
- Milestone M4 Phase 1 delivered:
  - Foundational data structures, exception hierarchy, immutable configuration dataclass (`EmbeddingConfig` defaulted to `all-MiniLM-L6-v2`, 384 dimensions), and deeply immutable vector container (`EmbeddedChunk`) in `src/rag/embeddings/models.py`.
- Milestone M4 Phase 2 delivered:
  - Model-independent client abstraction (`BaseEmbeddingClient`) and offline deterministic mock client (`DeterministicMockEmbeddingClient`) in `src/rag/embeddings/client.py`.
- Milestone M4 Phase 3 delivered:
  - Pipeline orchestrator (`EmbeddingPipeline`) in `src/rag/embeddings/pipeline.py` enforcing tenant-segregated batching, 5-step indexed 1:1 positional reassembly, and runtime query vectorization (`embed_query`).
- Milestone M4 Phase 5 delivered:
  - Full-corpus Stage 0 smoke verification executed across all 10 raw documents (113 chunks) using the offline deterministic mock client, verifying 100% count match, 100% positional ordering, 100% tenant batch isolation, 384-dimensional finite unit vectors, and 100% metadata fidelity in 0.080s.
  - Authoritative test harness in `tests/test_m4_embeddings.py` expanded to 34 unit and smoke tests (70 total tests across repository).
  - Note: Mock vectors are non-semantic synthetic projections for structural verification; real model weights have not been downloaded.
- Milestone M4 Phase 6 delivered:
  - Staged Shared Team Contract Amendment RFC (`docs/contracts/RFC-01-embedding-dimension-amendment.md`) proposing Contract update to `embedding vector(384)` with `sentence-transformers/all-MiniLM-L6-v2`.
- Milestone M4 Architectural Reconciliation:
  - Reconciled planning documents and specifications with authoritative Shared Team Contract in `docs/CONTRACTS.md` (Section 5 officially locks `embedding VECTOR(384), -- all-MiniLM-L6-v2`).
- Milestone M4 Phase 7 delivered:
  - Finalized M4 documentation, documentation index (`docs/README.md`), and milestone status closeout.
  - Formally closed Milestone M4.
- Milestone M5 delivered:
  - Milestone M5 Plan (`docs/plans/05-real-embedding-inference-plan.md`) reviewed and approved.
  - Milestone M5 Specification (`docs/specs/SPEC-05-real-embedding-inference.md`) reviewed and approved.
  - Bounded runtime dependencies staged in `requirements.txt` with lightweight CPU-only PyTorch (`torch==2.5.1+cpu`, `sentence-transformers==3.3.1`, `transformers==4.47.1`).
  - Real embedding client (`SentenceTransformerEmbeddingClient`) implemented in `src/rag/embeddings/client.py`:
    - In-process CPU execution under `torch.inference_mode()`.
    - Lazy model loading lifecycle (`load_model()`, `unload_model()`, `is_loaded`).
    - Offline model safety with `local_files_only=True` support.
    - Model sequence ceiling (256 tokens) with exact WordPiece token counting (`count_tokens()`).
    - Bulk ingestion truncation with structured, privacy-safe `token_truncation_warning` logs.
    - Strict query length validation rejecting oversized queries in `client.embed_text()` and `pipeline.embed_query()`.
  - Pipeline orchestrator (`EmbeddingPipeline`) updated in `src/rag/embeddings/pipeline.py` to use `count_tokens()` for query validation while keeping M3 chunking's `estimate_tokens()` heuristic untouched.
  - Real-model integration test suite (`tests/test_m5_real_inference.py`) implemented with 9 comprehensive tests (`T5-01` through `T5-09`):
    - Model lifecycle lazy loading, vector dimensionality (strictly 384-d), and mathematical $L_2$ unit normalization ($1.0 \pm 10^{-4}$).
    - Semantic relative-ranking verification: $\text{sim}_{\text{rel}} > \text{sim}_{\text{unrel}}$ ($0.5575 > 0.0392$, margin $= +0.5183$).
    - Query-document vector consistency and batching consistency.
    - Bulk truncation structured warnings with zero content/token leakage.
    - Comprehensive validation and missing-weights error handling.
    - Full-corpus benchmark across all 113 raw chunks: 2.90s total, 25.70 ms/chunk, 38.92 chunks/s, 741 MB RSS, 100% pass across all 7 hard correctness gates.
  - Zero-download offline test isolation verified with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.
  - Complete repository test suite: 79/79 passing tests (13 M1 + 23 M3 + 34 M4 + 9 M5).
  - Documentation delivered: `docs/design/05-real-embedding-inference.md`, `docs/STATUS.md`, `docs/CHANGELOG.md`, `docs/README.md`.
- Architectural Alignment & Project-Wide UUID v4 Standardization:
  - Formally accepted Decision D-004 (`docs/DECISIONS.md`) standardizing all project-generated identifiers on RFC 4122 UUID v4.
  - Replaced deterministic UUID v5 chunk generation with independent UUID v4 generation (`generate_chunk_id() -> str`) in `src/rag/chunking/models.py`.
  - Updated chunking engine (`src/rag/chunking/engine.py`) to assign fresh UUID v4s per chunk while preserving logical ordering via `(document_id, chunk_index)`.
  - Updated `EmbeddedChunk.id` and `EmbeddedChunk.chunk_id` docstrings in `src/rag/embeddings/models.py`.
  - Refactored test T-19 in `tests/test_m3_chunking.py` (`test_chunk_id_uuid4_generation`) verifying valid RFC 4122 UUID v4 generation, uniqueness within batch, and distinctness across repeated runs while logical positions remain identical.
  - Verified corpus regression smoke test ensuring all 113 chunks in `data/raw/` carry valid, unique UUID v4s.
  - Updated test fixtures in `tests/test_m4_embeddings.py`.
  - Verified 100% test suite pass rate: 79/79 passing tests (13 M1 + 23 M3 + 34 M4 + 9 M5).
  - Aligned specifications and planning documents (`SPEC-02`, `SPEC-06`, `03-plan`, `04-plan`, `06-plan`, `06-implementation-plan`) with UUID v4 and transactional document-level replacement idempotency.
- Milestone M6 Stages 1–8 delivered (`src/rag/storage/`, `docker/`, `tests/test_m6_storage.py`, `docs/design/06-database-pgvector-storage.md`):
  - **Stage 1:** Added `psycopg`, `psycopg-pool`, `pgvector` in `requirements.txt`; `.env.example`; `StorageError` hierarchy; immutable `StorageConfig` and `KBArticleResult` (53 offline tests).
  - **Stage 2:** Created isolated Docker Compose (`rag_pgvector_db` on port `5434`) and `docker/init-rag-db.sql` matching backend migrations `a60f22bfa6a3` & `b71e33cfa5d2` with `app_user` RLS role and Org A/Org B seeds.
  - **Stage 3:** Implemented `create_connection_pool` (with `pgvector` registration and `reset_connection` anti-leakage), `check_connection`, `initialize_schema`, `validate_storage_uuid_v4`, and transaction-local `set_tenant_session_context` / `tenant_session_context` (27 tests).
  - **Stage 4:** Implemented `PgVectorStore` (`seed_organizations`, `insert_chunks`, `replace_document_chunks`, `delete_document`, `get_chunk_count`) with pre-flight validation and atomic rollback (40 tests).
  - **Stage 5:** Implemented `PgVectorStore.query_similar` exact cosine similarity search with SQL-level `org_id` and `access_level` prefiltering before `ORDER BY` and `LIMIT` (22 tests).
  - **Stage 6:** Added security hardening tests for cross-tenant `delete_document`, non-superuser `app_user` fail-closed RLS, and SQL injection resistance (3 tests).
  - **Stage 7:** Validated full end-to-end raw corpus (`10` docs, `113` chunks) with real `all-MiniLM-L6-v2` embeddings, transactional replacement, semantic retrieval relevance (`0.5894`–`0.7837`), and tenant/tier isolation (1 test; `225/225` total repo tests passing).
  - **Stage 8:** Documented M6 storage/retrieval architecture, usage, and durable follow-up register in `docs/design/06-database-pgvector-storage.md`, `docs/README.md`, `docs/STATUS.md`, and `docs/CHANGELOG.md`.
  - **Stage 9 & Finalization:** Completed read-only Milestone Audit, remediated `M6-FU-01` (Compose localhost-only `127.0.0.1:5434:5432` binding) and `M6-FU-03` (explicit `bool` rejection on `chunk_index` and `StorageConfig`/`KBArticleResult` numeric fields), added 6 regression tests (`TestM6FinalizationBoolRejection`), and verified `231/231` passing repository tests.
- Milestone M7 Stages 1–7 delivered (`src/rag/evaluation/`, `eval/datasets/kb_eval_v1.json`, `tests/test_m7_evaluation.py`, `docs/experiments/07-baseline-retrieval-evaluation.md`):
  - **Stage 1 (Dataset Models & Validation):** Implemented `exceptions.py`, `models.py`, and `dataset.py` delegating RFC 4122 UUID v4 checks to `validate_storage_uuid_v4()`, enforcing Decision D-004 (`chunk_id` prohibition), building `CorpusManifest` via M3 `chunk_document()`, and failing closed on missing/misaligned manifests (`17` unit tests, `26` subtests).
  - **Stage 2 (Pure Metrics & Aggregation):** Implemented stdlib `metrics.py` (`Hit Rate@K`, `Recall@K`, `Precision@K` using `|R_K|` denominator, `MRR@K`, graded `{1,2}` `nDCG@K` for $K \in \{1,3,5,10,20\}$, first-seen document deduplication, similarity margin, `passage_hit_at_5`, slice breakdowns, and linear-interpolated latency percentiles) (`8` hand-calculated unit tests, `7` subtests).
  - **Stage 3 (Quality Runner & DB Guard):** Implemented `verify_isolated_eval_db_config`, `verify_isolated_eval_db` (`localhost`/`127.0.0.1`, port `5434`, `rag_storage_db`, absence of shared backend tables), and `RetrievalEvaluator` (`9` offline runner & DB-guard unit tests, `12` subtests).
  - **Stage 4 (Blind Evaluation Dataset):** Authored `eval/datasets/kb_eval_v1.json` (`28` quality cases across 10/10 docs and 45/113 chunks + `15` security cases) blind to retrieval outputs and validated against `data/raw/` (`3` dataset tests).
  - **Stage 5 (First Real Baseline Run):** Executed all `28` quality cases against `localhost:5434/rag_storage_db` with real CPU `all-MiniLM-L6-v2` embeddings: Chunk `HR@1=0.6071`, `HR@5=0.8571`, `Recall@5=0.7679`, `Recall@10=0.9464`, `MRR@5=0.6976`, `nDCG@5=0.6836`; Doc `HR@1=1.0000`, `MRR@5=1.0000`; `0` runtime sanity violations.
  - **Stage 6 (Security Evaluation):** Implemented read-only Mode A `evaluate_security()` (`15/15` live cases passed, `0` leaks, `0` validation bypasses) and isolated Mode B pytest probes (`SQL prefilter before LIMIT`, non-superuser `app_user` fail-closed RLS, content-injection data-vs-control isolation with verified `finally` cleanup) (`3` offline + `4` live tests).
  - **Stage 7 (Reporting, CLI & Closeout):** Implemented `reporter.py` (JSON summary, retrieval details retaining all top-20 chunks, CSV, security JSON, escaped HTML5, Markdown) and `cli.py`, kept ad-hoc `eval/reports/*` gitignored while tracking verified `eval/reports/m7_baseline/` artifacts, verified `278/278` total repository tests passing (`47` M7 tests), and recorded baseline findings in `docs/experiments/07-baseline-retrieval-evaluation.md`.
- **Milestone M8 (Cross-Encoder Reranking Service & Evaluation, Stages 1–6 Complete on `feature/m8-reranking-service`):**
  - **Stage 1 (Spec & Pre-Work Hardening):** Authored `docs/specs/SPEC-08-reranking-service.md` and approved M8 implementation plan; isolated ML service dependencies from root `requirements.txt`.
  - **Stage 2 (FastAPI Service Core & Tier 1 Tests):** Implemented independent FastAPI microservice under `services/reranking-service/` (`app/main.py`, `app/config.py`, `app/auth.py`, `app/schemas.py`, `app/errors.py`, `app/model.py`) with constant-time Bearer / `X-Internal-Service-Token` auth and mocked Tier 1 tests.
  - **Stage 3 (RAG HTTP Client & `RerankingRetriever`):** Implemented `src/rag/reranking/` (`RerankerConfig`, `HttpRerankerClient`, `RerankingRetriever`, `exceptions.py`) with `httpx` pooling, separate connect/read timeouts, bounded transient retries, fail-closed index/bijection checks, and local `KBArticleResult` reconstruction (`KBArticleResult.similarity_score` preserved as `RerankedResult.retrieval_score`, separate from raw logit `rerank_score`).
  - **Stage 4 (Real Cross-Encoder Integration & Docker Packaging):** Integrated `cross-encoder/ms-marco-MiniLM-L-6-v2` on CPU with 512-token query-preserving truncation, bounded inference concurrency (`BoundedSemaphore(2)` default via `RERANKER_MAX_CONCURRENT_REQUESTS=2`), finite-score validation, `Dockerfile`, and `docker-compose.yml` (`services/reranking-service/` tests: `16 passed`).
  - **Stage 5 (Comparative Evaluation, Inspection UI & Investigation):** Ran live M7 vs M8 evaluation (`candidate_k=20`) across `Top-3`, `Top-5`, `Top-7`, and `Top-10`, built `src/rag/evaluation/inspection.py` + `eval/reports/m8_reranked/reranking_inspection.html` (`9 Improved`, `12 Unchanged`, `2 Regressed`, `5 Needs Manual Review`), and investigated all 7 attention queries (`EVAL-ORGA-005`, `EVAL-ORGA-014`, `EVAL-ORGB-004`, `EVAL-ORGB-010`, `EVAL-ORGB-011`, `EVAL-ORGB-012`, `EVAL-ORGB-013`).
  - **Stage 6 (Documentation, Final Verification & Closeout):** Authored `docs/design/08-reranking-service.md`, updated `docs/experiments/08-reranking-evaluation.md`, updated `README.md`, `docs/ARCHITECTURE.md`, `docs/README.md`, `docs/design/README.md`, `docs/experiments/README.md`, `docs/STATUS.md`, and `docs/CHANGELOG.md`, and ran full test, Docker Compose, CLI `--validate-only`, and Markdown link checks.

- **Milestone M9 (Independent PDF Document Ingestion Pipeline & API, Stages 1–5 Complete on `feature/m9-document-ingestion`):**
  - **Stage 1 (Foundation & Isolated Ingestion DB):** Implemented `src/rag/ingestion/{__init__,exceptions,models}.py`, `docker/docker-compose.ingestion-db.yml`, and `docker/init-ingestion-db.sql` running isolated `rag_ingestion_pgvector_db` on `127.0.0.1:5435` with `ingestion_jobs` constraints, indexes, triggers, and fail-closed `app_user` RLS policies.
  - **Stage 2 (Staging, Spatial Extraction & Table Normalization):** Added bounded `pypdf` and `pdfplumber` dependencies; implemented `LocalStagingStore` (`file_storage.py`), spatial prose/table extraction (`pdf_extractor.py`), multi-page stitching & merged-cell normalization (`table_normalizer.py`), and verified both synthetic fixtures and 15 real company PDF samples (gitignored under `data/pdf_samples/`).
  - **Stage 3 (Chunking, Embeddings & Option A M6 Parity):** Implemented `chunk_normalized_table`, M3 prose sanitization + fallback splitting (`pipeline.py`) enforcing M5's 256 WordPiece budget (`0` truncation warnings across all 15 sample PDFs), and added optional caller-supplied `conn: Optional[psycopg.Connection] = None` to `PgVectorStore.replace_document_chunks()` while keeping M6/M7/M8 callers unchanged.
  - **Stage 4 (Durable Job Queue, Worker & Recovery):** Implemented `IngestionJobRepository` (`jobs.py`) with `pg_advisory_xact_lock`, `Idempotency-Key`, `FOR UPDATE SKIP LOCKED`, heartbeats, stale-lease recovery, exponential-backoff retries, deletion guard, and Option A single-transaction atomic commit alongside `IngestionWorker` (`worker.py`).
  - **Stage 5 (FastAPI Service, Audit Remediations, Local Ops & Documentation):** Added approved `fastapi`, `uvicorn[standard]`, `pydantic`, `python-multipart` dependencies; implemented `src/rag/api/` (`POST /v1/ingestion/documents`, `GET /v1/ingestion/jobs/{job_id}`, `GET /v1/ingestion/documents/{document_id}`, `DELETE /v1/ingestion/documents/{document_id}`, `/health/live`, `/health/ready`, plus development-only Swagger `/docs` with mandatory token/RBAC checks); added offline RBAC/validation and live port-`5435` E2E tests (`tests/test_m9_ingestion.py`, `62` total tests with isolated cross-tenant org checks); added `scripts/start-ingestion.sh` / `scripts/stop-ingestion.sh`; verified multi-tenant M9 corpus expansion (`5` completed PDFs, `71` active 384-d chunks across Org A, Org B, and all three tiers on port `5435`); authored `docs/design/09-document-ingestion.md` and synchronized tracking docs.

- **Milestone M10 (Live M9 PDF Retrieval & Reranking Validation + Internal Reranker Consolidation, Stages 1–6C Complete):**
  - **Stage 1 (Isolated Ingestion DB Guard & Corpus Manifest):** Added `REQUIRED_INGESTION_TABLES`, `verify_isolated_ingestion_db_config`, `verify_isolated_ingestion_db` (port `5435`, `READ ONLY`), and `load_ingestion_corpus_manifest()` (`src/rag/evaluation/{runner,dataset}.py`, `tests/test_m10_stage1_ingestion_manifest.py`).
  - **Stage 2 (Paired Evaluation & Telemetry):** Extended `RetrievedItemSnapshot` (`chunk_id`, `retrieval_score`, `rerank_score`, `original_rank`, `rerank_rank`), `QueryEvalResult`, and `PairedEvaluationResult`; added `evaluate_baseline_and_reranked(..., target_profile="m9_ingestion")` (`tests/test_m10_stage2_reranking_telemetry.py`).
  - **Stage 3 (M9 PDF Evaluation Dataset):** Authored `eval/datasets/m9_pdf_eval_v1.json` (`22` quality queries + `14` security checks covering all `5` PDFs, `2` orgs, and `3` access tiers) validated against live M9 manifest (`tests/test_m10_stage3_dataset.py`).
  - **Stage 4 (Dynamic HTML Inspection Report):** Modernized `src/rag/evaluation/inspection.py` with dynamic metric deltas, dynamic tenant labels, Stage-1 miss detection, precision metrics, missing-vs-zero rerank display, and optional Security Gate & Latency Telemetry cards (`tests/test_m10_stage4_inspection.py`).
  - **Stage 5 (Live M9 Baseline vs. Reranked Evaluation):** Executed read-only on `127.0.0.1:5435/rag_ingestion_db` (`5` docs / `71` chunks unchanged): Baseline $\rightarrow$ Reranked `HR@1` `0.8182 -> 0.9545`, `Recall@5` `0.9545 -> 0.9773`, `MRR@5` `0.9015 -> 0.9773`, `nDCG@5` `0.8261 -> 0.9518`, `Mean Passage Hit@5` `0.9545 -> 0.9848`, `14/14` Mode A security pass, and interactive inspection report (`eval/reports/m10_reranked/reranking_inspection.html`).
  - **Stages 6A–6C (Reranking Architecture Consolidation, `D-005`):** Implemented internal `CrossEncoderRerankerClient` in `src/rag/reranking/client.py`, wired `src/rag/evaluation/cli.py` and `scripts/run_m10_evaluation.py` with verified `0.000000000000` logit/metric parity against Stage 5, and retired `HttpRerankerClient`, `--reranker-url`, port `8001` references, and `services/reranking-service/` (`tests/test_m10_stage6a_internal_reranker.py`, `tests/test_m10_stage6b_caller_wiring.py`).

- **Experiment 1 (PostgreSQL Full-Text Search — `feature/retrieval-chunking-optimization`):**
  - Added `CREATE_FTS_INDEX_SQL` (`idx_kb_fts_en` zero-column GIN expression index) and opt-in `ensure_fts_index()` (`src/rag/storage/connection.py`), plus `PgVectorStore.query_lexical()` with shared `_validate_retrieval_scope()`, `_prepare_lexical_queries()`, SQL `org_id`/`access_level` prefiltering under RLS, and `websearch_to_tsquery` (`src/rag/storage/store.py`).
  - Created isolated port-`5436` Compose/DDL (`docker/docker-compose.exp1-fts-db.yml`, `docker/init-fts-test-db.sql`), evaluation script (`scripts/run_exp1_fts_evaluation.py`), and `23` offline + live `5436` tests (`tests/test_exp1_fts.py`).
  - Evaluated Dense-only vs. FTS-only on isolated `5436` copies of M7 (`113` chunks, `28` queries) and M10 (`71` chunks, `22` queries) with `15/15` + `14/14` Mode A security pass, recovering `EVAL-ORGB-011` (`Dense MISS -> FTS #1`, `45/45` union coverage at `@20`); recorded findings and production Alembic DDL note in `docs/experiments/11-exp1-postgresql-fts-evaluation.md`.

- **Experiment 2 (Reciprocal Rank Fusion — `feature/retrieval-chunking-optimization`):**
  - Added `HybridFusedCandidate`, `HybridSearchResult`, `DEFAULT_RRF_K`, `DEFAULT_RRF_DENSE_WEIGHT`, and `DEFAULT_RRF_LEXICAL_WEIGHT` (`src/rag/storage/models.py`), pure deterministic `reciprocal_rank_fusion()` and `PgVectorStore.query_hybrid_detailed()` / `query_hybrid()` (`src/rag/storage/store.py`, exported in `src/rag/storage/__init__.py`) preserving `KBArticleResult` fields, standalone `query_similar()`/`query_lexical()`, and exact cosine `similarity_score` separately from `rrf_score`.
  - Added `7` unit and live port-`5436` tests (`tests/test_exp2_rrf.py`) and parameter-sweep runner (`scripts/run_exp2_rrf_evaluation.py`) covering `k_rrf ∈ {20, 60}` and weights `1:1` vs `1:0.5` on M7 & M10 (`k_rrf=20, 1:1` recommended: M10 `Rec@5=1.0000`, `0` weak cases; M7 `Rec@20=0.9821`, `HR@20=1.0000`, `15/15` + `14/14` Mode A security pass). Documented in `docs/experiments/12-exp2-rrf-evaluation.md`.
- **Experiment 3 (`candidate_k` Optimization — `feature/retrieval-chunking-optimization`):**
  - Added `resolve_valid_eval_cutoffs()` (`src/rag/evaluation/runner.py`, exported in `src/rag/evaluation/__init__.py`) to prevent invalid `@20` comparisons when `candidate_k < 20` (`k_values=(1, 3, 5, 10)` for `candidate_k ∈ {10, 15}`), `5` tests (`tests/test_exp3_candidate_k.py`), and `READ ONLY` sweep runner (`scripts/run_exp3_candidate_k_evaluation.py`) over `candidate_k ∈ {10, 15, 20, 30, 40, 50}` for Dense-only and RRF (`k_rrf=20, 1:1`) with `CrossEncoderRerankerClient` on M7 & M10 (`eval/reports/exp3_candidate_k/`).
  - Recommended separately: **RRF `candidate_k = 10`** (`-58.4%` M7 / `-45.9%` M10 `rerank_p50` vs Dense `k=20`, while M10 matches plateau `Rec@5=0.9773` and M7 peaks `Rec@5=0.9048`, `Pass@5=0.9524`; or `15` as conservative buffer) vs **Dense-only `candidate_k = 30`** if full M7 Stage-1 recall (`45/45` pool, `Rec@5=0.8869`, `+40.7%–+58.4%` `rerank_p50`) is prioritized without RRF (`15/15` + `14/14` Mode A security pass). Documented in `docs/experiments/13-exp3-candidate-k-evaluation.md`.
- **Experiment 4 (`CrossEncoderRerankerClient` Latency Optimization — `feature/retrieval-chunking-optimization`):**
  - Added single-pass pre-tokenized pair tensor assembly (`_can_build_pretokenized_batch()`, `_build_pretokenized_pair_batch()`), order-preserving `length_bucket_batching: bool = True` (`RAG_RERANKER_LENGTH_BUCKET_BATCHING`), and opt-in `dynamic_quantization: bool = False` (`RAG_RERANKER_DYNAMIC_QUANTIZATION`, CPU-only fail-closed guard) in `src/rag/reranking/{models,client,__init__}.py` and `src/rag/evaluation/cli.py`, preserving `DEFAULT_RERANKER_BATCH_SIZE = 32` and process-wide CPU thread settings.
  - Verified with `5` tests (`tests/test_exp4_reranker_optimization.py`) and full M7/M10 RRF (`k=15, 20`) sweep (`scripts/run_exp4_reranker_optimization.py`): lossless `opt_fp32_bs8` cut `rerank_p50` by **-35.8%** (M7 `k=15`, `506.60 -> 325.08 ms`, `-39.2%` p95) and **-16.2%** (M10 `k=15`, `439.18 -> 368.10 ms`, `-14.5%` p95) with **0 Top-1/Top-5 rank changes** (`max_abs_logit_diff <= 3e-6`) and `15/15` + `14/14` Mode A security passes; optional INT8 (`opt_int8_bs8`) reduced latency further (`254.73 / 308.46 ms` p50) at the cost of `5` Top-1 / `58` Top-5 swaps (`max_abs_logit_diff = 1.851`). Documented in `docs/experiments/14-exp4-reranker-latency-optimization.md`.
- **Experiment 5 (Structure-Aware Chunking, `overlap = 0` — `feature/retrieval-chunking-optimization`):**
  - Extended M3 Markdown chunking (`src/rag/chunking/engine.py`) with opt-in `token_counter`, `coalesce_small_h3: bool = False`, `small_h3_min_tokens: int = 80`, atomic contiguous list-block extraction, and page-marker helpers; added opt-in M9 PDF `structure_aware_v2: bool = False` (`RAG_INGESTION_STRUCTURE_AWARE_V2`) in `src/rag/ingestion/{models,pipeline,__init__}.py` to heal cross-page prose breaks, remove pre-table heading stubs, fold small opening document-header stubs, and reconstruct hierarchical headings while keeping `<= 256` WordPiece tokens (`0` violations).
  - Verified with `6` tests (`tests/test_exp5_structure_chunking.py`) and isolated port-`5436` evaluation (`scripts/run_exp5_structure_chunking_evaluation.py`): M7 `113 -> 99` chunks (`0` `<60`-WP fragments, `RRF k=15 + Rerank bs=8` `Rec@5 0.8869 -> 0.9405`, `HR@5 = 1.0000`, `15/15` security) and M10 `71 -> 52` chunks (`Rec@5 = 1.0000`, `Pass@5 = 1.0000`, `0` weak cases, `14/14` security). Documented in `docs/experiments/15-exp5-structure-aware-chunking.md` and `eval/reports/exp5_structure_chunking/exp5_representative_samples.json`.
- **Experiment 6 (PDF Level-2 WordPiece Overlap Optimization — `feature/retrieval-chunking-optimization`):**
  - Added opt-in Level-2 WordPiece sliding-window overlap (`prose_overlap_tokens: int = 0` / `RAG_INGESTION_PROSE_OVERLAP_TOKENS`, `level2_window_tokens: Optional[int] = None` / `RAG_INGESTION_LEVEL2_WINDOW_TOKENS`) in `src/rag/ingestion/{models,table_normalizer,pipeline,__init__}.py`, preserving `overlap = 0` on tables (`| Type: table`) and avoiding unnecessary splits when `<= active_window`.
  - Verified with `6` tests (`tests/test_exp6_pdf_overlap.py`), overlap sweep (`scripts/run_exp6_pdf_overlap_evaluation.py`), and direct `256/0` vs. `256/50` vs. `180/50` validation (`scripts/run_exp6_final_validation.py`): on M10 (`max = 255 <= 256` WP), `256/50` is empirically identical to `256/0` (`51` chunks, `Rec@5 = 1.0000`, `Dup5 = 0.0273`, `nDCG@5 = 0.9394`, `14/14` security) while providing bounded `50`-WP continuity if future PDF sections exceed `256` WP. Documented in `docs/experiments/16-exp6-pdf-overlap-optimization.md`.
- **Experiment 7 (Phase C Combined End-to-End Validation — `feature/retrieval-chunking-optimization`):**
  - Executed `14` `READ ONLY` runs on port `5436` (`scripts/run_exp7_combined_validation.py`, `tests/test_exp7_combined_validation.py`) comparing combined Phase A + Phase B winners against dense-only controls and M7/M8/M10 anchors: `combined_rrf_k10_opt` (`k=15` conservative) achieved M7 `HR@5 = 1.0000`, `Rec@5 = 0.9405`, `MRR@5 = 0.8512`, `nDCG@5 = 0.8478`, `total_p50 = 214.77 ms` (`-62.3%` vs. M8) and M10 `Rec@5 = 1.0000`, `Pass@5 = 1.0000`, `Dup5 = 0.0273`, `total_p50 = 295.01 ms` (`-48.2%` vs. Stage 6C), with `15/15` + `14/14` Mode A security passes. Documented in `docs/experiments/17-exp7-combined-validation.md` and `docs/reports/RAG_Retrieval_Optimization_Report.html`.

## Not yet done
- Shared backend DB Alembic migration promoting `ingestion_jobs` DDL/RLS from `docker/init-ingestion-db.sql` and `idx_kb_fts_en` from `docker/init-fts-test-db.sql` (`SPEC-09` §6.1, `docs/experiments/11-exp1-postgresql-fts-evaluation.md`), plus configuring a `BYPASSRLS` / `SECURITY DEFINER` worker role.
- Future retrieval & integration milestones: explicit approval to promote opt-in Exp 1–7 defaults into production, `Top-7` default decision (`M8-FU-02`), `M8-FU-03` unanswerable calibration, HNSW/ANN indexing (`M6-FU-02`), and backend/MCP/LangGraph integration.

## Deferred Items & Follow-Up Register
Tracked in `docs/design/06-database-pgvector-storage.md` §12, `docs/experiments/07-baseline-retrieval-evaluation.md`, `docs/design/08-reranking-service.md`, and `docs/experiments/08-reranking-evaluation.md`:
- **M6-FU-01 (Resolved in Compose Config):** Hardened `docker/docker-compose.rag-db.yml` to `127.0.0.1:5434:5432`.
- **M6-FU-02 (Deferred by Design):** HNSW / ANN vector index (exact cosine scan used for M6–M8).
- **M6-FU-03 (Resolved):** Explicit `bool` exclusion implemented and tested across `PgVectorStore._validate_chunk_common`, `StorageConfig`, and `KBArticleResult`.
- **M6-FU-04 (Resolved in M7):** Milestone M7 retrieval & security evaluation harness (`SPEC-07`, `src/rag/evaluation/`, `eval/reports/m7_baseline/`, `tests/test_m7_evaluation.py` `47/47`, `docs/experiments/07-baseline-retrieval-evaluation.md`).
- **M8-FU-01 (Opt-In Solution Verified in Exp 1–7):** Stage-1 `candidate_k=20` dense recall boundary — chunks ranked outside Stage-1 top 20 (e.g., `EVAL-ORGB-011` at dense rank `#21`) are recovered by opt-in PostgreSQL FTS + RRF (`PgVectorStore.query_hybrid()`, M7 `HR@5=1.0000` in `combined_rrf_k10_opt` and `combined_rrf_k15_opt`); production defaults remain dense-only until promoted.
- **M8-FU-02 (Open for Promotion Review):** Evidence-based `Top-7` default decision — M8 empirical evaluation recommends `Top-7` (`43/45` relevant chunks, `HR@7=0.9643`) over `Top-5` (`41/45`), while keeping production defaults unchanged until integration/approval.
- **M8-FU-03 (Open for M9+):** Unanswerable query evaluation and confidence calibration — raw MS MARCO logits are uncalibrated across query lengths, and adversarial unanswerable cases / abstention confidence thresholds remain unimplemented and deferred to M9+.
- **ARCH-FU-01 (Resolved in M10 Stages 6A–6C, `D-005`):** Consolidated cross-encoder reranking directly inside `src/rag/reranking/` (`CrossEncoderRerankerClient`), verified exact parity against M10 Stage 5 baseline, and retired `HttpRerankerClient` and `services/reranking-service/`.

- **Backend–RAG Microservice Integration (`feature/backend-rag-integration`):**
  - Updated ingestion/API defaults (`DEFAULT_API_PORT=8004`, `DEFAULT_MAX_FILE_BYTES=26214400` / 25 MiB, `RAG_API_INTERNAL_SERVICE_KEY` / `INTERNAL_SERVICE_KEY`, `allowed_internal_services=("agentic-backend",)`, `hmac_max_skew_seconds=60`, `hmac_replay_ttl_seconds=120`, `max_multipart_overhead_bytes=1048576`) in `.env.example`, `src/rag/api/config.py`, `src/rag/ingestion/models.py`, and `scripts/{start,stop}-ingestion.sh`.
  - Added canonical UUID validation (`validate_canonical_uuid` and `allow_non_v4=True` opt-in across `src/rag/storage/{connection,store}.py` and ingestion/API modules) accepting canonical non-v4 UUIDs for `org_id`, `actor_id`, `document_id`, and lookup IDs while preserving UUID v4 generation for new `job_id`, omitted `document_id`, and `chunk_id` (and preserving strict M6/M7/M10 v4 validation defaults).
  - Added `actor_id` column/index and `hmac_replay_cache` (`PRIMARY KEY (service_id, request_id)`) table/index (`docker/init-ingestion-db.sql`, `IngestionJobRepository.ensure_integration_schema()`, `claim_hmac_request()`, and `list_documents()` in `src/rag/ingestion/jobs.py`).
  - Implemented pure ASGI bounded-memory `HmacIngestionMiddleware` (`src/rag/api/middleware.py` using `SpooledTemporaryFile` at 1 MiB threshold + `Content-Length` pre-check before `multipart/form-data` parsing), `X-Request-ID` lowercase UUIDv4 HMAC + `(service_id, request_id)` replay protection and required trusted context resolution (`X-Org-ID`, `X-Actor-ID`, `X-Permissions`, `X-Authorized-Tiers` in `src/rag/api/auth.py`), and `GET /v1/ingestion/documents` (`src/rag/api/{routes_ingestion,schemas}.py`), while preserving `verify_service_auth()` Bearer compatibility for future Orchestrator `/v1/kb/retrieve`.
  - Verified with offline and live port-`5435`/`8004` test suites (`tests/test_kb_retrieve.py`, `tests/test_m9_ingestion.py`), keeping M7 `rag_pgvector_db` on port `5434` untouched.
- **Orchestrator Retrieval HTTP Integration (`feature/backend-rag-integration`):**
  - Added strict `KBRetrieveRequest` / `KBRetrieveItem` / `KBRetrieveResponse` (`src/rag/api/schemas.py`), `RetrievalScope` & `resolve_retrieval_scope()` (`src/rag/api/auth.py` delegating Bearer verification to `verify_service_auth()` and rejecting missing/invalid `X-Org-ID` or `X-Authorized-Tiers`), `POST /v1/kb/retrieve` (`src/rag/api/routes_kb.py`), startup model warmup & shutdown cleanup in `create_app()` (`src/rag/api/app.py` with `app.state.retrieval_lock`), and `docs/design/10-orchestrator-retrieval-api.md`.
  - Confirmed `rag_ingestion_db` on port `5435` uses `vector(384)` (`all-MiniLM-L6-v2`) across all tenant/tier partitions, startup warmup completes in `~0.35s`, and warm retrieval latency (`~0.76s–0.78s`) stays well under Orchestrator's `10.0s` timeout.
- **Push-Readiness Documentation & Onboarding Hardening (`feature/backend-rag-integration`):**
  - Added `requirements-dev.txt` (`-r requirements.txt` + `pytest>=9.0.0,<10.0.0`) without changing runtime `requirements.txt`.
  - Updated `README.md`, `.env.example`, `docs/README.md`, `docs/design/09-document-ingestion.md`, `docs/design/10-orchestrator-retrieval-api.md`, and `docs/specs/SPEC-09-document-ingestion.md` note to align active ports (`8004` / `5435` vs M7 `5434`), document first-run online HuggingFace cache warmup prior to offline mode, fix manual startup `.env` loading and dual-auth credentials (`RAG_API_INTERNAL_SERVICE_KEY` + `RAG_API_SERVICE_TOKEN`), and record verified test results (`94/94` API integration tests; `494 passed, 4 skipped, 1 warning, 99 subtests passed` across `tests/`).
- **Hybrid Two-Layer M10 Port-`5435` Testing Strategy (`feature/backend-rag-integration`):**
  - Updated `tests/test_m10_stage1_ingestion_manifest.py`, `tests/test_m10_stage2_reranking_telemetry.py`, and `tests/test_m10_stage3_dataset.py` with **Layer A** ephemeral UUID v4 live DB tests (`try ... finally` cleanup) for fresh-clone/CI/shared-DB execution and **Layer B** read-only exact `5`-doc / `71`-chunk v4 corpus gating (`skipTest` when absent or mixed with non-M10 E2E data) without altering `src/` validation or DB records.
- **Docker Packaging & Unified Compose Compatibility (`fix/integration`, continuing from `audit/shashank-rag-integration` at `d5ddc27`):**
  - Added multi-stage non-root CPU `Dockerfile` (`python:3.10-slim`, `tini`, `curl`, `appuser` UID/GID `10001`), `.dockerignore`, `docker/entrypoint.sh`, standalone `docker-compose.yml` (`rag-postgres`, `rag-api`, `rag-worker` sharing `rag_hf_cache` and `rag_ingestion_staging`, stripping API secrets from `rag-worker`, `start_period: 180s`), configurable `RAG_API_STARTUP_TIMEOUT_SECONDS` (`120` default) in `scripts/start-ingestion.sh`, sanitized startup error logging in `src/rag/ingestion/worker.py`, `tests/test_docker_support.py`, `docs/design/11-docker-deployment.md`, and `docs/design/12-unified-compose-integration-patch.md`.
  - Verified isolated Compose cold download (`173.5s`), cached offline restart (`14s`), E2E HMAC ingestion -> worker -> Bearer `/v1/kb/retrieve`, tenant/tier isolation, graceful `SIGTERM` shutdown, and `tests/test_docker_support.py tests/test_kb_retrieve.py tests/test_m9_ingestion.py` (`99 passed, 1 warning` in `43.64s`).

## Next milestone action
Review changes with Akshit and Shashank, configure `RAG_BASE_URL=http://127.0.0.1:8004` and matching `RAG_SERVICE_TOKEN` in orchestrator `.env`, and execute live cross-service Orchestrator -> RAG retrieval verification.

## Active external dependency
- Shared Contract Synchronization: Informational note in `docs/PROJECT_CONTEXT.md` §Shared contract can be aligned with `docs/CONTRACTS.md` §5 by contract owner.

## Update this file
At the end of each meaningful work session, update completed items, current milestone, next action, blockers, and relevant commit hash (when available).
