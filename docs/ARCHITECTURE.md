# Architecture

## Status
Reflects the implemented **M1–M7** RAG Knowledge Base and Evaluation architecture (`src/rag/`, `docker/`, `eval/`), governed by [CONTRACTS.md](./CONTRACTS.md) v3.0 Locked and [DECISIONS.md](./DECISIONS.md) (`D-001` through `D-004`). Backend authentication, MCP endpoints, LangGraph orchestration, and M8+ retrieval enhancements remain external or proposed future stages.

## Implemented Pipeline Stages (M1–M7)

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
5. **Quality, Latency & Security Evaluation (`src/rag/evaluation/` — M7):**
   - Schema + `CorpusManifest` alignment validator (`dataset.py`), stdlib IR metrics engine (`metrics.py`), `RetrievalEvaluator` + isolated DB guard (`verify_isolated_eval_db()` in `runner.py`), deterministic JSON/CSV/HTML/Markdown reporting (`reporter.py`), and CLI entry point (`cli.py`, `D-001`).

## Proposed / Deferred Stages (M8+ & External Tracks)

These stages are planned or belong to external team services and are **not yet implemented** in this repository:
- **Trusted Caller Auth & Role Resolution (External Backend/MCP/LangGraph):** Lean `HS256` JWT validation and `GET /auth/me` resolution ([CONTRACTS.md](./CONTRACTS.md) §2).
- **Hybrid Sparse + Dense Retrieval & Fusion (Proposed M8+):** Lexical/BM25 scoring and rank fusion (e.g., RRF) if supported by experiments.
- **Second-Stage Reranking (Proposed M8+):** Cross-encoder or scoring refinement to mitigate boilerplate intro dominance observed in the M7 baseline.
- **ANN / HNSW Vector Indexing (`M6-FU-02`, Deferred):** Vector index tuning when corpus scale outgrows exact cosine scan.
- **Answer-Generation Evaluation & Demo UI (`D-001`, Deferred):** End-to-end RAG answer faithfulness checks and demonstration UI.

## Architecture Decisions
Record accepted decisions in [DECISIONS.md](./DECISIONS.md), including rationale, alternatives, trade-offs, and date. Revise this document when implemented architecture materially changes.
