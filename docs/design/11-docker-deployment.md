# 11 — RAG Docker Packaging & Unified Compose Integration

**Status:** Implemented (`Dockerfile`, `.dockerignore`, `docker/entrypoint.sh`, `docker-compose.yml`)  
**Scope:** Containerizes the FastAPI RAG API (port `8004`) and background PDF ingestion worker (`src.rag.ingestion.worker`) while preserving all existing host scripts (`scripts/start-ingestion.sh`), security boundaries, model configurations, and the `rag_ingestion_pgvector_data` PostgreSQL + `pgvector` volume (`5435`).

---

## 1. Architecture & Container Topology

```text
docker-compose.yml (network: rag_internal)
├── rag-postgres   (pgvector/pgvector:pg16 -> 127.0.0.1:5435:5432, volume rag_ingestion_pgvector_data)
├── rag-api        (CMD ["rag-api"] -> uvicorn 0.0.0.0:8004, /health/live, /health/ready)
└── rag-worker     (CMD ["python", "-m", "src.rag.ingestion.worker"], single replica, API secrets cleared)
```

Both `rag-api` and `rag-worker` are built from the same multi-stage `Dockerfile`:
- **Builder (`python:3.10-slim`):** Creates `/app/.venv`, installs CPU-only PyTorch wheels (`https://download.pytorch.org/whl/cpu`, `torch>=2.2.0,<2.6.0`) first to avoid pulling multi-gigabyte CUDA libraries, then installs `requirements.txt`.
- **Runner (`python:3.10-slim`):** Installs `libpq5`, `curl` (required by `/health/ready` healthchecks), and `tini` (`ENTRYPOINT ["/usr/bin/tini", "--", "/app/entrypoint.sh"]`), runs as non-root `appuser` (`uid=10001`, `gid=10001`, home `/home/appuser`), and excludes `.env`, `var/`, `data/`, `eval/`, `tests/`, `docs/`, and `.venv/` via `.dockerignore`.
- **Signal Handling & Graceful Shutdown:** `tini` + `exec` in `docker/entrypoint.sh` deliver `SIGTERM`/`SIGINT` directly to `uvicorn` or `src.rag.ingestion.worker` (`STOPSIGNAL SIGTERM`).
- **Models & Cache Sharing:** Preserves `sentence-transformers/all-MiniLM-L6-v2` (384-d) and `cross-encoder/ms-marco-MiniLM-L-6-v2` unchanged. `rag-api` and `rag-worker` share named volumes:
  - `rag_hf_cache:/home/appuser/.cache/huggingface` (`HF_HOME`)
  - `rag_ingestion_staging:/app/var/rag_ingestion_staging` (`RAG_INGESTION_STAGING_DIR`)

---

## 2. Security & Environment Boundaries

- **No Baked Secrets:** `.env` files are excluded by `.dockerignore` and loaded only at runtime via optional `env_file` (`.env`, `required: false`).
- **Dual-Auth Separation Preserved:**
  - `/v1/ingestion/*` requires HMAC-SHA256 (`RAG_API_INTERNAL_SERVICE_KEY` / alias `INTERNAL_SERVICE_KEY`) + `X-Service-Id` (`agentic-backend`) + PostgreSQL `hmac_replay_cache` + trusted caller headers.
  - `POST /v1/kb/retrieve` requires Bearer `RAG_API_SERVICE_TOKEN` + `X-Org-ID` + `X-Authorized-Tiers`.
- **Least-Privilege Worker:** `rag-worker` starts only after `rag-postgres` and `rag-api` are healthy, runs with `deploy.replicas: 1`, and explicitly clears `RAG_API_SERVICE_TOKEN`, `RAG_API_INTERNAL_SERVICE_KEY`, and `INTERNAL_SERVICE_KEY`.
- **Loopback Exposure:** Standalone `docker-compose.yml` binds ports to `127.0.0.1` (`127.0.0.1:5435:5432` and `127.0.0.1:8004:8004`), while container-to-container traffic uses Docker service DNS (`rag-postgres:5432`).

---

## 3. Fresh-Install Model Download & Startup Readiness

- **Docker Healthcheck (`rag-api`):** Probes `http://127.0.0.1:8004/health/ready` (`interval: 15s`, `timeout: 10s`, `retries: 10`, `start_period: 180s`). Compose defaults `RAG_DOCKER_LOCAL_FILES_ONLY=false`, `RAG_DOCKER_RERANKER_LOCAL_FILES_ONLY=false`, `HF_HUB_OFFLINE=0`, and `TRANSFORMERS_OFFLINE=0` so first boot downloads weights into persistent `rag_hf_cache`; subsequent restarts reuse cached weights (and can optionally set `RAG_DOCKER_LOCAL_FILES_ONLY=true`).
- **Host Script (`scripts/start-ingestion.sh`):** Replaced the hardcoded 15-second wait with configurable `RAG_API_STARTUP_TIMEOUT_SECONDS` (default `120`, validated `5..600`), defaults `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` to `0` when `RAG_INGESTION_LOCAL_FILES_ONLY=false`, and continues failing immediately if `API_PID` exits during startup.
- **Worker Diagnostics (`src/rag/ingestion/worker.py`):** Logs startup metadata and catches startup/runtime errors in `main()` via `sanitize_error_message()` so credentials/DSNs are masked in container/host logs.

---

## 4. Unified Compose Compatibility Notes (`support_ai-backend/docker-compose.unified.yml`)

Because `appuser` (`uid=10001`), `/home/appuser/.cache/huggingface`, `/app/var/rag_ingestion_staging`, `curl` healthchecks, `RAG_API_PORT=8004`, and `python -m src.rag.ingestion.worker` match the unified Compose conventions:
1. Update the case-sensitive directory paths in `support_ai-backend/docker-compose.unified.yml` from `../Rag-pipeline-customer-support` to `../Rag-pipeline-Customer-Support` (`rag-postgres`, `rag-api`, `rag-worker`).
2. Add `HF_HUB_OFFLINE: "0"`, `TRANSFORMERS_OFFLINE: "0"`, and `start_period: 180s` (with `RAG_INGESTION_DATABASE_URL: ""` or service-DNS URL) on `rag-api` / `rag-worker`.
3. Ensure `support_ai-backend/.env` and `support-agent-orchestrator/.env` both set `RAG_SERVICE_TOKEN` matching RAG's `RAG_API_SERVICE_TOKEN`, and `support_ai-backend/.env` sets `INTERNAL_SERVICE_KEY` matching RAG's `RAG_API_INTERNAL_SERVICE_KEY`.
4. Outside RAG (for unified Compose maintainers): `frontend` references `../agentic-frontend` instead of `../support_ai-frontend-`, and `mcp-server` mounts `../mcp-server/global-bundle.pem` which is absent locally.
