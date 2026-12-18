# Design Documents

Place detailed design docs here when a subsystem is introduced. Link each document from `docs/README.md` and update `ARCHITECTURE.md` and `DECISIONS.md` when relevant.

## Subsystem Design Index
- [05-real-embedding-inference.md](05-real-embedding-inference.md) — Milestone M5 CPU `all-MiniLM-L6-v2` inference lifecycle, token guard, and corpus benchmark.
- [06-database-pgvector-storage.md](06-database-pgvector-storage.md) — Milestone M6 PostgreSQL 16 + `pgvector` storage, pooling, RLS isolation, and retrieval API.
- [08-reranking-service.md](08-reranking-service.md) — Milestone M8 independent FastAPI cross-encoder microservice, HTTP client, Docker packaging, and fail-closed security contracts.
- [09-document-ingestion.md](09-document-ingestion.md) — Milestone M9 independent PDF ingestion pipeline, table-aware chunking, Option A ACID worker lifecycle, and FastAPI upload/status/delete API.
- [10-orchestrator-retrieval-api.md](10-orchestrator-retrieval-api.md) — Orchestrator `POST /v1/kb/retrieve` Bearer HTTP API, dual-auth separation, 384-d embedding/reranker lifecycle, and tenant/tier isolation.
- [11-docker-deployment.md](11-docker-deployment.md) — Multi-stage RAG `Dockerfile`, `.dockerignore`, standalone `docker-compose.yml` (`rag-postgres`, `rag-api`, `rag-worker`), shared HF cache, readiness timeout fixes, and unified Compose integration notes.
- [12-unified-compose-integration-patch.md](12-unified-compose-integration-patch.md) — Exact diff proposal for `support_ai-backend/docker-compose.unified.yml`, external `rag_ingestion_pgvector_data` preservation plan, and cross-service readiness report.
