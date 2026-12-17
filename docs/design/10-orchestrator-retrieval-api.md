# Orchestrator Retrieval HTTP API (`POST /v1/kb/retrieve`)

## Overview
Exposes the RAG two-stage retrieval pipeline (`SentenceTransformerEmbeddingClient` 384-d -> SQL-prefiltered `PgVectorStore` -> `CrossEncoderRerankerClient`) over HTTP at `POST /v1/kb/retrieve` (`http://127.0.0.1:8004`) to integrate directly with the LangGraph orchestrator's `HttpKnowledgeRetriever`.

## Authentication Separation (Fail-Closed)
The FastAPI service enforces two strictly separated internal authentication boundaries:
1. **Orchestrator Retrieval (`/v1/kb/retrieve`):**
   - Dependency: `resolve_retrieval_scope()` in `src/rag/api/auth.py` calling `verify_service_auth()`.
   - Validates `Authorization: Bearer <token>` (or `X-Internal-Service-Token`, cross-checked with constant-time `hmac.compare_digest` if both are present) against `RAG_API_SERVICE_TOKEN`.
   - Requires canonical lowercase UUID `X-Org-ID` (`401 UNAUTHORIZED` if missing, `422 VALIDATION_ERROR` if malformed; accepts both RFC 4122 UUID v4 and Contract §1 canonical UUIDs) and non-empty `X-Authorized-Tiers` (`403 FORBIDDEN` if missing, `422 VALIDATION_ERROR` if invalid).
   - Never trusts `org_id` or `access_level` in the JSON request body (`KBRetrieveRequest` uses `extra="forbid"`).
2. **Backend Ingestion (`/v1/ingestion/*`):**
   - Continues requiring `HmacIngestionMiddleware` (`X-Service-Id`, `X-Timestamp`, lowercase UUIDv4 `X-Request-ID`, `X-Service-Signature`, PostgreSQL `hmac_replay_cache`) and `resolve_caller_context()` (`X-Org-ID`, `X-Actor-ID`, `X-Permissions`, `X-Authorized-Tiers`) using `RAG_API_INTERNAL_SERVICE_KEY`.
   - `HmacIngestionMiddleware` applies strictly to `/v1/ingestion` and `/v1/ingestion/*` so Bearer-authenticated retrieval requests are not rejected by HMAC middleware, while Bearer-only requests to `/v1/ingestion/*` are rejected `401`.

## Request & Response Contract
- **Endpoint:** `POST /v1/kb/retrieve` (`src/rag/api/routes_kb.py`)
- **Headers:** `Authorization: Bearer <RAG_API_SERVICE_TOKEN>`, `X-Org-ID`, `X-Authorized-Tiers`
- **Request (`KBRetrieveRequest`, `extra="forbid"`):**
  ```json
  {
    "query": "<trimmed non-empty string, <= 4096 chars and <= 256 WordPiece tokens>",
    "limit": 5
  }
  ```
  `limit` is an integer in `[1, 50]` (booleans rejected).
- **Response (`200 OK`, `KBRetrieveResponse`, Contract §5):**
  ```json
  {
    "results": [
      {
        "document_id": "<uuid>",
        "chunk_index": 0,
        "title": "<string <= 255>",
        "content": "<string>",
        "access_level": "public | internal_staff | admin_only",
        "similarity_score": 0.8924
      }
    ]
  }
  ```
- **Errors (Contract §3 JSON envelope):**
  - `401 UNAUTHORIZED`: Missing/invalid Bearer token or missing `X-Org-ID`.
  - `403 FORBIDDEN`: Missing/blank `X-Authorized-Tiers`.
  - `422 VALIDATION_ERROR`: Malformed `X-Org-ID`, invalid tier name, invalid `query`/`limit`, `query > 256` WordPiece tokens, or forbidden extra body fields.
  - `503 SERVICE_UNAVAILABLE`: Retriever uninitialized or DB/embedding/reranker dependency error.

## Database, Embedding Parity & Lifecycle
- **Database:** Reuses `app.state.pool` initialized from `load_ingestion_storage_config()` (`RAG_INGESTION_POSTGRES_*`, default `127.0.0.1:5435/rag_ingestion_db`) with `PgVectorStore(..., allow_non_v4_identifiers=True)` so retrieval queries the exact database populated by `/v1/ingestion/documents` (never the separate M7 `5434/rag_storage_db` evaluation database).
- **Embeddings:** Uses `SentenceTransformerEmbeddingClient` (`sentence-transformers/all-MiniLM-L6-v2`, 384-d unit-normalized vectors matching `knowledge_base_articles.embedding VECTOR(384)`).
- **Tenant & Tier Isolation:** `PgVectorStore.query_similar()` executes `WHERE org_id = %(org_id)s AND access_level = ANY(%(authorized_tiers)s)` inside PostgreSQL under transaction-local `set_tenant_session_context` RLS before similarity ordering and `LIMIT`.
- **Startup Warmup & Latency:** FastAPI `lifespan` (`src/rag/api/app.py`) pre-loads `SentenceTransformerEmbeddingClient` and (when `RAG_RERANKER_ENABLED=true`) `CrossEncoderRerankerClient` once at startup and guards shared inference with `app.state.retrieval_lock` instead of loading models per request. Measured locally offline against port `5435`: `~0.35s` startup warmup and `~0.76s–0.78s` per warm retrieval request, well within the orchestrator's `10.0s` (`RAG_TIMEOUT_SECONDS`) HTTP timeout.
- **Fresh-Clone Model Cache & Orchestrator Environment:** On a fresh machine without cached HuggingFace weights, start once with `HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 RAG_INGESTION_LOCAL_FILES_ONLY=false RAG_RERANKER_LOCAL_FILES_ONLY=false` before switching back to offline mode. In the LangGraph orchestrator `.env`, configure `RAG_BASE_URL=http://127.0.0.1:8004` and set `RAG_SERVICE_TOKEN` to match RAG's `RAG_API_SERVICE_TOKEN`.
