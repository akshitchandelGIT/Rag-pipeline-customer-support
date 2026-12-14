# Architecture

## Status
Reflects the implemented **M1–M10** RAG Knowledge Base, Document Ingestion Pipeline, Internal Cross-Encoder Reranking, Evaluation architecture, and opt-in **Retrieval & Chunking Optimization (`Experiments 1–7`)** (`src/rag/`, `docker/`, `eval/`), governed by [CONTRACTS.md](./CONTRACTS.md) v3.0 Locked and [DECISIONS.md](./DECISIONS.md) (`D-001` through `D-005`). Production defaults remain backward-compatible (`coalesce_small_h3=False`, `structure_aware_v2=False`, `prose_overlap_tokens=0`, dense `query_similar()`, `candidate_k=20`, `batch_size=32`, `dynamic_quantization=False`) until explicit promotion approval. Backend authentication, MCP endpoints, and LangGraph orchestration remain external tracks.

## Implemented Pipeline Stages (M1–M10 & Opt-In Exp 1–7)

1. **Dataset Reconnaissance (`docs/experiments/m1_recon_scanner.py` — M1):**
   - Standalone Python 3 standard-library corpus inventory, YAML frontmatter inspection, PII/quality diagnostics, and readiness checks ([DATASET_RECON.md](./DATASET_RECON.md)).
2. **Document Parsing & Section-Aware Chunking (`src/rag/chunking/` — M2–M3, extended in Exp 5):**
   - YAML frontmatter extraction and strict RFC 4122 UUID v4 validation (`validate_uuid_v4`) for `org_id` and `document_id`.
   - Markdown FSM parsing (`parser.py`) preserving code fences, headings, lists, and Markdown tables.
   - Section-aware chunking (`engine.py`: `chunk_document`) emitting breadcrumb-prefixed `DocumentChunk`s with random UUID v4 `chunk_id`s (`D-004`) and logical `(document_id, chunk_index)` positions. Experiment 5 adds opt-in `token_counter` (WordPiece verification), contiguous list-block atomicity, `coalesce_small_h3: bool = False`, and `small_h3_min_tokens: int = 80`.
3. **Tenant-Segregated Embedding Inference (`src/rag/embeddings/` — M4–M5):**
   - Model-independent client interface (`BaseEmbeddingClient`), deterministic offline mock (`DeterministicMockEmbeddingClient`), and in-process CPU inference (`SentenceTransformerEmbeddingClient`, `sentence-transformers/all-MiniLM-L6-v2`, 384-d unit-normalized, `max_seq_length=256`).
   - `EmbeddingPipeline` partitions chunks strictly by `org_id` during bulk ingestion and enforces WordPiece token ceilings (`<= 256`) on runtime search queries (`embed_query`).
4. **PostgreSQL + pgvector Storage & Authorized Retrieval (`src/rag/storage/` — M6, extended in Exp 1–2):**
   - Isolated local PostgreSQL 16 + `pgvector` environments: evaluation DB (`docker/docker-compose.rag-db.yml`, `127.0.0.1:5434`, `rag_storage_db`) matching backend migrations `a60f22bfa6a3` and RLS `b71e33cfa5d2`, plus isolated Exp 1–7 test DB (`docker/docker-compose.exp1-fts-db.yml`, `127.0.0.1:5436`).
   - Transactional document-level replacement (`PgVectorStore.replace_document_chunks`, `D-004`) and fail-closed input validation (`validate_storage_uuid_v4`).
   - SQL-prefiltered exact cosine similarity search (`PgVectorStore.query_similar`, `D-003`) scoping `WHERE org_id = ... AND access_level = ANY(...)` before `<=>` ranking and `LIMIT`, scoped within transaction-local RLS hooks (`set_tenant_session_context`) and returning Contract §5 `KBArticleResult` objects.
   - **Opt-In Hybrid FTS + RRF (Exp 1–2):** Zero-column GIN expression index (`CREATE_FTS_INDEX_SQL` / `ensure_fts_index()`), tenant/tier-prefiltered PostgreSQL FTS (`PgVectorStore.query_lexical()`), and deterministic Reciprocal Rank Fusion (`reciprocal_rank_fusion()`, `PgVectorStore.query_hybrid_detailed()`, `PgVectorStore.query_hybrid()`) executing dense and lexical SQL prefilters inside a single RLS transaction before fusion.
5. **Quality, Latency & Security Evaluation (`src/rag/evaluation/` — M7, extended in M8, M10, Exp 3):**
   - Schema + `CorpusManifest` alignment validator (`dataset.py`), stdlib IR metrics engine (`metrics.py`), `RetrievalEvaluator` + isolated DB guards (`verify_isolated_eval_db()` on `5434`, `verify_isolated_ingestion_db()` on `5435`, and `resolve_valid_eval_cutoffs()` in `runner.py`), deterministic JSON/CSV/HTML/Markdown reporting (`reporter.py`), interactive inspection report (`inspection.py`), consolidated M10 dashboard (`dashboard.py`), and CLI entry point (`cli.py`, `D-001`).
   - Supports baseline (`reranker=None`) vs. Mode B reranked comparison (`--rerank`, `--candidate-k`, `--compare-baseline`), enforcing per-query candidate-set identity and `HR@20`/`Recall@20` invariance when `candidate_k >= 20`.
6. **Internal Two-Stage Cross-Encoder Reranking (`src/rag/reranking/` — M8, Consolidated in M10 `D-005`, optimized in Exp 4):**
   - In-process `CrossEncoderRerankerClient` (`src/rag/reranking/client.py`) running `cross-encoder/ms-marco-MiniLM-L-6-v2` on CPU (`max_length=512`, `batch_size=32`, `truncation="only_second"`, raw logits via `torch.nn.Identity()`), with idempotent thread-safe `load_model()`/`unload_model()`, bounded inference concurrency (`BoundedSemaphore(2)`), single-pass pre-tokenized pair tensor assembly (`_build_pretokenized_pair_batch`), order-preserving `length_bucket_batching: bool = True` (`RAG_RERANKER_LENGTH_BUCKET_BATCHING`), opt-in CPU `dynamic_quantization: bool = False` (`RAG_RERANKER_DYNAMIC_QUANTIZATION`), offline test double (`MockRerankerClient`), and composable `RerankingRetriever`.
   - Enforces candidate-set bijection, authoritative `KBArticleResult` reconstruction (`retrieval_score`, `rerank_score`, `original_rank`, `rerank_rank`, `chunk_id`), and Decision A/B fallback policies directly in `src/rag/reranking/` without a separate HTTP service. Reranking strictly reorders the Stage-1 `candidate_k` pool (`20` default; `10`/`15` evaluated in Exp 3/7) and returns `top_k` (`5`).
7. **Independent PDF Document Ingestion Pipeline & API (`src/rag/ingestion/`, `src/rag/api/` — M9, extended in Exp 5–6):**
   - FastAPI ingestion API (`POST /v1/ingestion/documents`, `GET /v1/ingestion/jobs/{job_id}`, `GET /v1/ingestion/documents/{document_id}`, `DELETE /v1/ingestion/documents/{document_id}`, `/health/live`, `/health/ready`) with fail-closed `ApiSettings`, constant-time service auth, and trusted caller RBAC headers (`X-Org-ID`, `X-Caller-Permissions`, `X-Authorized-Tiers`).
   - UUID-keyed local staging (`LocalStagingStore`), spatial `pypdf`/`pdfplumber` prose & multi-page table normalization (`chunk_normalized_table` enforcing M5's 256-token WordPiece budget), background `IngestionWorker` (`FOR UPDATE SKIP LOCKED`, heartbeats, stale-lease recovery, exponential-backoff retries), and Option A single-transaction atomic commit across `ingestion_jobs` and `PgVectorStore.replace_document_chunks(..., conn=conn)` against isolated `127.0.0.1:5435/rag_ingestion_db`.
   - **Opt-In Level-1 & Level-2 PDF Chunking (Exp 5–6):** `structure_aware_v2: bool = False` (`RAG_INGESTION_STRUCTURE_AWARE_V2`), `level2_window_tokens: Optional[int] = None` (`RAG_INGESTION_LEVEL2_WINDOW_TOKENS`), and `prose_overlap_tokens: int = 0` (`RAG_INGESTION_PROSE_OVERLAP_TOKENS`), healing cross-page prose breaks and adding bounded WordPiece overlap only on prose sections exceeding the Level-2 window while keeping tables non-overlapping.

## Proposed / Deferred Stages & External Tracks

These stages are pending promotion approval, deferred, or belong to external team services:
- **Trusted Caller Auth & Role Resolution (External Backend/MCP/LangGraph):** Lean `HS256` JWT validation and `GET /auth/me` resolution ([CONTRACTS.md](./CONTRACTS.md) §2).
- **Production Default Promotion & `Top-7` Tuning (Pending Approval):** Promoting the verified Exp 1–7 configuration (`combined_rrf_k10_opt` / `k=15` + Phase B structure-aware/overlap chunking + `idx_kb_fts_en` Alembic DDL) and evaluating `Top-7` default (`M8-FU-02`).
- **No-Answer Abstention Calibration (Deferred `M8-FU-03`):** Unanswerable evaluation split and score calibration for zero-evidence abstention.
- **Production DB Alignment & ANN Indexing (`M6-FU-02`, Deferred):** Promoting `ingestion_jobs` DDL and `idx_kb_fts_en` into backend Alembic migrations, and HNSW vector index tuning when corpus scale outgrows exact cosine scan.
- **Answer-Generation Evaluation & Demo UI (`D-001`, Deferred):** End-to-end RAG answer faithfulness checks and demonstration UI.

## Architecture Decisions
Record accepted decisions in [DECISIONS.md](./DECISIONS.md), including rationale, alternatives, trade-offs, and date. Revise this document when implemented architecture materially changes.
