# Architecture

## Status
Reflects the implemented **M1–M10** RAG Knowledge Base, Document Ingestion Pipeline, Internal Cross-Encoder Reranking, and Evaluation architecture (`src/rag/`, `docker/`, `eval/`), governed by [CONTRACTS.md](./CONTRACTS.md) v3.0 Locked and [DECISIONS.md](./DECISIONS.md) (`D-001` through `D-005`). Backend authentication, MCP endpoints, LangGraph orchestration, and hybrid retrieval enhancements remain external or proposed future stages.

## Implemented Pipeline Stages (M1–M8)

1. **Dataset Reconnaissance (`docs/experiments/m1_recon_scanner.py` — M1):**
   - Standalone Python 3 standard-library corpus inventory, YAML frontmatter inspection, PII/quality diagnostics, and readiness checks ([DATASET_RECON.md](./DATASET_RECON.md)).
2. **Document Parsing & Section-Aware Chunking (`src/rag/chunking/` — M2–M3):**
   - YAML frontmatter extraction and strict RFC 4122 UUID v4 validation (`validate_uuid_v4`) for `org_id` and `document_id`.
   - Markdown FSM parsing (`parser.py`) preserving code fences, headings, lists, and Markdown tables.
   - Section-aware chunking (`engine.py`: `chunk_document`) emitting breadcrumb-prefixed `DocumentChunk`s with random UUID v4 `chunk_id`s (`D-004`) and logical `(document_id, chunk_index)` positions.
3. **Tenant-Segregated Embedding Inference (`src/rag/embeddings/` — M4–M5):**
   - Model-independent client interface (`BaseEmbeddingClient`), deterministic offline mock (`DeterministicMockEmbeddingClient`), and in-process CPU inference (`SentenceTransformerEmbeddingClient`, `sentence-transformers/all-MiniLM-L6-v2`, 384-d unit-normalized, `max_seq_length=256`).
   - `EmbeddingPipeline` partitions chunks strictly by `org_id` during bulk ingestion and enforces WordPiece token ceilings (`<= 256`) on runtime search queries (`embed_query`).
4. **PostgreSQL + pgvector Storage & Authorized Retrieval (`src/rag/storage/` — M6):**
   - Isolated local PostgreSQL 16 + `pgvector` environment (`docker/docker-compose.rag-db.yml` on `127.0.0.1:5434`, `rag_storage_db`) matching backend migrations `a60f22bfa6a3` and RLS `b71e33cfa5d2`.
   - Transactional document-level replacement (`PgVectorStore.replace_document_chunks`, `D-004`) and fail-closed input validation (`validate_storage_uuid_v4`).
   - SQL-prefiltered exact cosine similarity search (`PgVectorStore.query_similar`, `D-003`) scoping `WHERE org_id = ... AND access_level = ANY(...)` before `<=>` ranking and `LIMIT`, scoped within transaction-local RLS hooks (`set_tenant_session_context`) and returning Contract §5 `KBArticleResult` objects.
5. **Quality, Latency & Security Evaluation (`src/rag/evaluation/` — M7, extended in M8):**
   - Schema + `CorpusManifest` alignment validator (`dataset.py`), stdlib IR metrics engine (`metrics.py`), `RetrievalEvaluator` + isolated DB guard (`verify_isolated_eval_db()` in `runner.py`), deterministic JSON/CSV/HTML/Markdown reporting (`reporter.py`), interactive inspection report (`inspection.py`), and CLI entry point (`cli.py`, `D-001`).
   - Supports baseline (`reranker=None`) vs. Mode B reranked comparison (`--rerank`, `--candidate-k`, `--compare-baseline`), enforcing per-query candidate-set identity and `HR@20`/`Recall@20` invariance.
6. **Internal Two-Stage Cross-Encoder Reranking (`src/rag/reranking/` — M8, Consolidated in M10 `D-005`):**
   - In-process `CrossEncoderRerankerClient` (`src/rag/reranking/client.py`) running `cross-encoder/ms-marco-MiniLM-L-6-v2` on CPU (`max_length=512`, `batch_size=32`, `truncation="only_second"`, raw logits via `torch.nn.Identity()`), with idempotent thread-safe `load_model()`/`unload_model()`, bounded inference concurrency (`BoundedSemaphore(2)`), offline test double (`MockRerankerClient`), and composable `RerankingRetriever`.
   - Enforces candidate-set bijection, authoritative `KBArticleResult` reconstruction (`retrieval_score`, `rerank_score`, `original_rank`, `rerank_rank`, `chunk_id`), and Decision A/B fallback policies directly in `src/rag/reranking/` without a separate HTTP service. Reranking strictly reorders the Stage-1 `candidate_k` pool (`20`) and returns `top_k` (`5`).
7. **Independent PDF Document Ingestion Pipeline & API (`src/rag/ingestion/`, `src/rag/api/` — M9):**
   - FastAPI ingestion API (`POST /v1/ingestion/documents`, `GET /v1/ingestion/jobs/{job_id}`, `GET /v1/ingestion/documents/{document_id}`, `DELETE /v1/ingestion/documents/{document_id}`, `/health/live`, `/health/ready`) with fail-closed `ApiSettings`, constant-time service auth, and trusted caller RBAC headers (`X-Org-ID`, `X-Caller-Permissions`, `X-Authorized-Tiers`).
   - UUID-keyed local staging (`LocalStagingStore`), spatial `pypdf`/`pdfplumber` prose & multi-page table normalization (`chunk_normalized_table` enforcing M5's 256-token WordPiece budget), background `IngestionWorker` (`FOR UPDATE SKIP LOCKED`, heartbeats, stale-lease recovery, exponential-backoff retries), and Option A single-transaction atomic commit across `ingestion_jobs` and `PgVectorStore.replace_document_chunks(..., conn=conn)` against isolated `127.0.0.1:5435/rag_ingestion_db`.

## Proposed / Deferred Stages (M10+ & External Tracks)

These stages are planned or belong to external team services and are **not yet implemented** in this repository:
- **Trusted Caller Auth & Role Resolution (External Backend/MCP/LangGraph):** Lean `HS256` JWT validation and `GET /auth/me` resolution ([CONTRACTS.md](./CONTRACTS.md) §2).
- **Hybrid Sparse + Dense Retrieval & Fusion (Proposed M10+):** PostgreSQL Full-Text Search (`tsvector` + GIN) fused with pgvector cosine via RRF to recover exact lexical misses (such as `EVAL-ORGB-011` ranked `#21` in Stage-1 dense search) and `Top-7` default tuning (`M8-FU-01`, `M8-FU-02`).
- **Boilerplate Mitigation & Parent-Child Chunking (Proposed M10+):** Mitigating `Purpose`/`Scope` summary dominance and short entity-less H3 leaf chunks identified during M8 evaluation.
- **No-Answer Abstention Calibration (Proposed M10+):** Unanswerable evaluation split and score calibration for zero-evidence abstention (`M8-FU-03`).
- **Production DB Alignment & ANN Indexing (`M6-FU-02`, Deferred):** Promoting `ingestion_jobs` DDL into backend Alembic migrations and HNSW vector index tuning when corpus scale outgrows exact cosine scan.
- **Answer-Generation Evaluation & Demo UI (`D-001`, Deferred):** End-to-end RAG answer faithfulness checks and demonstration UI.

## Architecture Decisions
Record accepted decisions in [DECISIONS.md](./DECISIONS.md), including rationale, alternatives, trade-offs, and date. Revise this document when implemented architecture materially changes.
