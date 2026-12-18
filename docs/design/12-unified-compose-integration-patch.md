# 12 — Unified Docker Compose Integration Patch Proposal

**Status:** Proposed Patch for Maintainer Review (Backend Repo Read-Only)  
**Target File:** `../support_ai-backend/docker-compose.unified.yml` (sibling backend repository)  
**RAG Baseline:** `Rag-pipeline-Customer-Support` (this repository: `Dockerfile`, `.dockerignore`, `docker/entrypoint.sh`, `docker-compose.yml`)

> **Important:** No secrets or `.env` values are included below. Do not apply or run `docker compose up` until existing port-`5435`/port-`8004`/port-`5433`/port-`6379` conflicts are cleanly stopped and `RAG_SERVICE_TOKEN` is added to `support_ai-backend/.env`.

---

## 1. Compatibility & Ownership Findings

Inspecting the sibling workspace repositories alongside `../support_ai-backend/docker-compose.unified.yml` identified these exact mismatches:

1. **RAG directory casing (`rag-postgres`, `rag-api`, `rag-worker`):** References `../Rag-pipeline-customer-support`, which fails on case-sensitive Linux filesystems because the repository directory is `Rag-pipeline-Customer-Support` (`../Rag-pipeline-Customer-Support`).
2. **Frontend directory name (`frontend`):** References `../agentic-frontend`, whereas the sibling frontend repository directory is `../support_ai-frontend-`.
3. **Invalid MCP TLS cert mount (`mcp-server`):** Mounts `../mcp-server/global-bundle.pem:/app/global-bundle.pem:ro`, which does not exist in the sibling repository layout (and is unnecessary with `USE_RDS=false` / `LOCAL_DATABASE_URL` `sslmode=disable`). On Docker for Linux, bind-mounting a missing file path creates an empty directory at `/app/global-bundle.pem`.
4. **RAG PostgreSQL data preservation (`rag-postgres`):** Currently mounts a new Compose-managed `unified_rag_pgdata` volume. In local environments where `rag_ingestion_pgvector_db` has already been initialized, populated development/test records live in the external Docker volume **`rag_ingestion_pgvector_data`** (counts vary by local environment). To reuse existing local data cleanly without project-label warnings or creating a blank DB, declare `rag_ingestion_pgvector_data` as `external: true` with `name: rag_ingestion_pgvector_data` (on fresh machines, pre-create the volume or omit `external: true`).
5. **RAG model cache, offline flags & health readiness (`rag-api`, `rag-worker`):**
   - Add `HF_HUB_OFFLINE=0` and `TRANSFORMERS_OFFLINE=0` alongside `RAG_INGESTION_LOCAL_FILES_ONLY=false` and `RAG_RERANKER_LOCAL_FILES_ONLY=false` so `.env` offline overrides never block first-time downloads into shared `rag_hf_cache`.
   - Increase `rag-api` `start_period` from `120s` to `180s` (measured cold download + dual-model warmup took `173.5s`).
   - Tag both `rag-api` and `rag-worker` with `image: rag-pipeline-customer-support:latest` and add `deploy: replicas: 1` on `rag-worker`.
6. **Backend Bearer & URL configuration (`support_ai-backend/.env` + `docker-compose.unified.yml`):** `docker-compose.unified.yml` sets `RAG_SERVICE_URL=http://rag-api:8004` on `backend`, and `support_ai-backend/.env` now has both `RAG_SERVICE_URL=http://rag-api:8004` and `RAG_SERVICE_TOKEN` set matching `RAG_API_SERVICE_TOKEN` and `support-agent-orchestrator` `RAG_SERVICE_TOKEN` (`env_file: .env` loads it directly into `backend`). Keep `INTERNAL_SERVICE_KEY` (HMAC) strictly separate from `RAG_SERVICE_TOKEN` (Bearer).

---

## 2. Exact Proposed Diff for `support_ai-backend/docker-compose.unified.yml`

```diff
--- a/docker-compose.unified.yml
+++ b/docker-compose.unified.yml
@@ -102,8 +102,6 @@ services:
     extra_hosts:
       - "host.docker.internal:host-gateway"
     ports:
       - "8001:8001"
-    volumes:
-      - ../mcp-server/global-bundle.pem:/app/global-bundle.pem:ro
     healthcheck:
       test:
         [
@@ -216,7 +214,7 @@ services:
       - "host.docker.internal:host-gateway"
 
   frontend:
     build:
-      context: ../agentic-frontend
+      context: ../support_ai-frontend-
       dockerfile: Dockerfile
       args:
         BACKEND_INTERNAL_URL: http://backend:8000
@@ -253,55 +251,63 @@ services:
     ports:
       - "5435:5432"
     volumes:
-      - unified_rag_pgdata:/var/lib/postgresql/data
-      - ../Rag-pipeline-customer-support/docker/init-ingestion-db.sql:/docker-entrypoint-initdb.d/init-ingestion-db.sql:ro
+      - rag_ingestion_pgvector_data:/var/lib/postgresql/data
+      - ../Rag-pipeline-Customer-Support/docker/init-ingestion-db.sql:/docker-entrypoint-initdb.d/init-ingestion-db.sql:ro
     healthcheck:
       test: ["CMD-SHELL", "pg_isready -U postgres -d rag_ingestion_db"]
       interval: 5s
       timeout: 5s
       retries: 10
 
   rag-api:
+    image: rag-pipeline-customer-support:latest
     build:
-      context: ../Rag-pipeline-customer-support
+      context: ../Rag-pipeline-Customer-Support
       dockerfile: Dockerfile
     container_name: support_ai_rag_api
     restart: unless-stopped
     depends_on:
       rag-postgres:
         condition: service_healthy
     env_file:
-      - ../Rag-pipeline-customer-support/.env
+      - ../Rag-pipeline-Customer-Support/.env
     environment:
       - RAG_API_HOST=0.0.0.0
       - RAG_API_PORT=8004
       - RAG_INGESTION_POSTGRES_HOST=rag-postgres
       - RAG_INGESTION_POSTGRES_PORT=5432
       - RAG_INGESTION_DATABASE_URL=postgresql://postgres:postgres@rag-postgres:5432/rag_ingestion_db
       - RAG_INGESTION_STAGING_DIR=/app/var/rag_ingestion_staging
       - RAG_INGESTION_LOCAL_FILES_ONLY=false
       - RAG_RERANKER_LOCAL_FILES_ONLY=false
+      - HF_HUB_OFFLINE=0
+      - TRANSFORMERS_OFFLINE=0
       - HF_HOME=/home/appuser/.cache/huggingface
     volumes:
       - rag_ingestion_staging:/app/var/rag_ingestion_staging
       - rag_hf_cache:/home/appuser/.cache/huggingface
     ports:
       - "8004:8004"
     healthcheck:
       test: ["CMD", "curl", "-f", "http://localhost:8004/health/ready"]
       interval: 15s
       timeout: 10s
       retries: 10
-      start_period: 120s
+      start_period: 180s
 
   rag-worker:
+    image: rag-pipeline-customer-support:latest
     build:
-      context: ../Rag-pipeline-customer-support
+      context: ../Rag-pipeline-Customer-Support
       dockerfile: Dockerfile
     container_name: support_ai_rag_worker
     restart: unless-stopped
     command: ["python", "-m", "src.rag.ingestion.worker"]
+    deploy:
+      replicas: 1
     depends_on:
       rag-postgres:
         condition: service_healthy
       rag-api:
         condition: service_healthy
     env_file:
-      - ../Rag-pipeline-customer-support/.env
+      - ../Rag-pipeline-Customer-Support/.env
     environment:
       - RAG_INGESTION_POSTGRES_HOST=rag-postgres
       - RAG_INGESTION_POSTGRES_PORT=5432
       - RAG_INGESTION_DATABASE_URL=postgresql://postgres:postgres@rag-postgres:5432/rag_ingestion_db
       - RAG_INGESTION_STAGING_DIR=/app/var/rag_ingestion_staging
       - RAG_INGESTION_LOCAL_FILES_ONLY=false
       - RAG_RERANKER_LOCAL_FILES_ONLY=false
+      - HF_HUB_OFFLINE=0
+      - TRANSFORMERS_OFFLINE=0
       - HF_HOME=/home/appuser/.cache/huggingface
       - RAG_API_SERVICE_TOKEN=
       - RAG_API_INTERNAL_SERVICE_KEY=
       - INTERNAL_SERVICE_KEY=
     volumes:
       - rag_ingestion_staging:/app/var/rag_ingestion_staging
       - rag_hf_cache:/home/appuser/.cache/huggingface
 
 volumes:
   postgres_data:
   unified_redis_data:
-  unified_rag_pgdata:
+  rag_ingestion_pgvector_data:
+    external: true
+    name: rag_ingestion_pgvector_data
   rag_ingestion_staging:
   rag_hf_cache:
```

*(Note for fresh machines that have never run `docker/docker-compose.ingestion-db.yml`: create the volume once with `docker volume create rag_ingestion_pgvector_data` before starting unified Compose, or remove `external: true` on greenfield hosts.)*

---

## 3. Authentication & Internal Service URL Summary

| Caller | Target | URL Inside Unified Compose | Auth Header & Required Variable Parity |
|---|---|---|---|
| **Backend** (`backend`) | RAG Ingestion (`/v1/ingestion/*`) | `RAG_SERVICE_URL=http://rag-api:8004` | HMAC-SHA256 (`X-Service-Id: agentic-backend`) using `INTERNAL_SERVICE_KEY` == RAG `RAG_API_INTERNAL_SERVICE_KEY` |
| **Backend** (`backend`) | RAG Retrieval (`POST /v1/kb/retrieve`) | `RAG_SERVICE_URL=http://rag-api:8004` | `Authorization: Bearer <RAG_SERVICE_TOKEN>` == RAG `RAG_API_SERVICE_TOKEN` *(verified matching)* |
| **Orchestrator** (`orchestrator-api` / `orchestrator-worker`) | RAG Retrieval (`POST /v1/kb/retrieve`) | `RAG_BASE_URL=http://rag-api:8004` | `Authorization: Bearer <RAG_SERVICE_TOKEN>` == RAG `RAG_API_SERVICE_TOKEN` *(verified matching)* |

---

## 4. Startup Dependency & Infrastructure Verification

- **Orchestrator migrations (`orchestrator-migrate`):** Included (`python -m alembic upgrade head`, `restart: "no"`, `depends_on: postgres: condition: service_healthy`). Both `orchestrator-api` and `orchestrator-worker` gate on `orchestrator-migrate: condition: service_completed_successfully`, `postgres`, `redis`, `backend`, `mcp-server`, and `rag-api` (`service_healthy`). *(Note: in environment-specific local DBs where `orchestrator_db` exists before Alembic runs, `orchestrator-migrate` initializes `alembic_version` and schema tables before API/worker startup.)*
- **MCP dependencies (`mcp-server`):** Depends on `postgres: service_healthy` and `backend: service_healthy`, connects internally via `BACKEND_URL=http://backend:8000` and `LOCAL_DATABASE_URL=postgresql://app_user:app_pass@postgres:5432/support_ai_db?sslmode=disable`.
- **Internal Docker networking:** All 11 services share the unified Compose default bridge network and communicate by Compose service DNS (`postgres`, `redis`, `backend`, `mcp-server`, `orchestrator-api`, `rag-postgres`, `rag-api`, `rag-worker`, `frontend`).
- **Backend / Redis volumes:** When invoked from `support_ai-backend/`, `postgres_data` maps to `support_ai-backend_postgres_data` (preserving any environment-specific local seeded data), while `support_ai-backend_redis_data` and unified Compose `unified_redis_data` remain separate. Stopping `support_ai-backend` with `docker compose down` (never `-v`) preserves existing database data.
