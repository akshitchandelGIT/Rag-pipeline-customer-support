# Decision Log

Record decisions with date, status (proposed/accepted/rejected/superseded), context, decision, alternatives, and consequences.

## D-001 — CLI-first, UI later
- Status: Accepted
- Context: Need inspect and evaluate retrieval behavior quickly and transparently.
- Decision: Prioritize a CLI and reproducible tests before adding a demo UI.
- Consequences: Faster feedback; UI will be added only after core retrieval is dependable.

## D-002 — Dataset-driven architecture
- Status: Accepted
- Context: Dataset format, size, content, and metadata are not yet inspected.
- Decision: Do not lock loaders, chunking, embedding model, storage schema, or dependencies before dataset reconnaissance and contract review.
- Consequences: Avoid premature design and unnecessary installations.

## D-003 — Security filtering must be pre-retrieval
- Status: Accepted
- Context: Shared team contract mandates tenant and access-tier filtering in SQL before retrieval/scoring.
- Decision: Implement retrieval queries that constrain org and authorized tiers before ranking.
- Consequences: Security tests must directly validate query/filter behavior and zero unauthorized results.

## D-004 — UUID v4 standardization for project-generated identifiers
- Status: Accepted
- Date: 2026-11-30
- Context: Senior engineering review confirmed standardization on RFC 4122 UUID v4 throughout the project for tenant identity (`org_id`), document identity (`document_id`), and chunk identity (`chunk_id` / `knowledge_base_articles.id`). Previously, chunk IDs were deterministically derived via UUID v5 (`document_id#chunk_index`), which tightly coupled chunk IDs to document re-chunking and created fragile assumptions around database upsert logic.
- Decision: Generate all chunk IDs as random RFC 4122 UUID v4 strings via `str(uuid.uuid4())`. Preserve logical chunk ordering and positioning via `(document_id, chunk_index)`. Achieve database re-ingestion and idempotency through transactional document-level replacement (`DELETE` existing document chunks under tenant, then `INSERT` new batch) rather than primary-key upserts.
- Alternatives:
  1. Retain deterministic UUID v5 chunk IDs: Rejected due to team standardization on UUID v4, lack of composite unique constraints in shared database schema, and ghost row risks when edited documents shrink.
  2. Sequential integer primary keys: Rejected because shared contract specifies `id UUID PRIMARY KEY`.
- Consequences:
  1. Chunk IDs are non-deterministic across repeated chunking runs.
  2. Database ingestion cannot rely on `ON CONFLICT (id) DO UPDATE` for re-ingestion; must use atomic transactional document-level replacement.
  3. Tests assert valid UUID v4 generation and uniqueness within batches rather than deterministic hash-matching.
  4. M4/M5 embedding models and pipelines remain unaffected.

## D-005 — Internalize Reranking Under `src/rag/reranking/`
- Status: Accepted (Implemented in M10 Stages 6A–6C)
- Date: 2026-12-11
- Context: Following senior developer review, reranking belongs inside `src/rag/reranking/` alongside `src/rag/chunking/`, `src/rag/embeddings/`, and `src/rag/storage/`. Stage 5 established the baseline against the separate `services/reranking-service/` microservice, and Stage 6B verified `0.000000000000` score delta and identical Quality/Security metrics with in-process execution.
- Decision: Move cross-encoder inference directly into `CrossEncoderRerankerClient` inside `src/rag/reranking/client.py`, wire active evaluation callers (`src/rag/evaluation/cli.py`, `scripts/run_m10_evaluation.py`) to `CrossEncoderRerankerClient`, and retire `HttpRerankerClient` and `services/reranking-service/`.
- Consequences: Zero HTTP hop, no separate FastAPI reranking service or port `8001` process, unified `RAG_RERANKER_*` configuration, preserved M8/M10 historical evaluation artifacts, and direct symmetry with `SentenceTransformerEmbeddingClient` (`M5`). Tracked as resolved in `ARCH-FU-01` (`docs/STATUS.md`).
