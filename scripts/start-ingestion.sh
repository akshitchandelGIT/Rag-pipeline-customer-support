#!/usr/bin/env bash
# Start the isolated M9 document ingestion stack:
#   1. Isolated PostgreSQL + pgvector container on port 5435
#   2. FastAPI ingestion API on port 8004
#   3. Background PDF ingestion worker process
#
# Never starts, stops, or modifies the M7 evaluation database on port 5434.

set -euo pipefail
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
COMPOSE_FILE="$REPO_ROOT/docker/docker-compose.ingestion-db.yml"
CONTAINER_NAME="rag_ingestion_pgvector_db"

RUNTIME_DIR="$REPO_ROOT/var/rag_ingestion_runtime"
PID_DIR="$RUNTIME_DIR/pids"
LOG_DIR="$RUNTIME_DIR/logs"
TOKEN_FILE="$RUNTIME_DIR/api_service.token"
HMAC_KEY_FILE="$RUNTIME_DIR/internal_service.key"

mkdir -p "$PID_DIR" "$LOG_DIR"
chmod 700 "$RUNTIME_DIR" "$PID_DIR" "$LOG_DIR"

STARTED_API_THIS_RUN=0
STARTED_WORKER_THIS_RUN=0

_print_restart_help() {
    cat >&2 <<EOF

Troubleshooting & Recovery:
  - Inspect API logs:    tail -n 50 "$LOG_DIR/api.log"
  - Inspect worker logs: tail -n 50 "$LOG_DIR/worker.log"
  - Inspect DB logs:     docker logs --tail 50 "$CONTAINER_NAME"
  - Stop partial state:  "$REPO_ROOT/scripts/stop-ingestion.sh"
  - Restart full stack:  "$REPO_ROOT/scripts/start-ingestion.sh"
EOF
}

_cleanup_on_failure() {
    local exit_code=$?
    if [ "$exit_code" -ne 0 ]; then
        if [ "$STARTED_WORKER_THIS_RUN" -eq 1 ] && [ -f "$PID_DIR/worker.pid" ]; then
            local wp
            wp="$(cat "$PID_DIR/worker.pid" 2>/dev/null || true)"
            if [ -n "$wp" ] && kill -0 "$wp" 2>/dev/null; then
                kill -TERM "$wp" 2>/dev/null || true
            fi
            rm -f "$PID_DIR/worker.pid"
        fi
        if [ "$STARTED_API_THIS_RUN" -eq 1 ] && [ -f "$PID_DIR/api.pid" ]; then
            local ap
            ap="$(cat "$PID_DIR/api.pid" 2>/dev/null || true)"
            if [ -n "$ap" ] && kill -0 "$ap" 2>/dev/null; then
                kill -TERM "$ap" 2>/dev/null || true
            fi
            rm -f "$PID_DIR/api.pid"
        fi
    fi
    return "$exit_code"
}
trap _cleanup_on_failure ERR

_load_env_file_safe() {
    local env_file="$1"
    local line key val first_ch last_ch
    while IFS= read -r line || [ -n "$line" ]; do
        # Trim leading/trailing whitespace
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [ -z "$line" ] && continue
        case "$line" in
            \#*) continue ;;
            export\ *) line="${line#export }"; line="${line#"${line%%[![:space:]]*}"}" ;;
        esac
        if [[ "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
            key="${BASH_REMATCH[1]}"
            val="${BASH_REMATCH[2]}"
            # Strip inline comments only for unquoted values
            first_ch="${val:0:1}"
            if [ "$first_ch" = '"' ] || [ "$first_ch" = "'" ]; then
                last_ch="${val: -1}"
                if [ "${#val}" -ge 2 ] && [ "$last_ch" = "$first_ch" ]; then
                    val="${val:1:${#val}-2}"
                fi
            else
                val="${val%%#*}"
                val="${val%"${val##*[![:space:]]}"}"
            fi
            # Respect variables explicitly supplied in the caller shell
            if [ -z "${!key+x}" ]; then
                export "$key=$val"
            fi
        fi
    done < "$env_file"
}

_is_pid_running_matching() {
    local pid_file="$1"
    local pattern="$2"
    [ -f "$pid_file" ] || return 1
    local pid
    pid="$(tr -d '[:space:]' < "$pid_file" 2>/dev/null || true)"
    if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
        rm -f "$pid_file"
        return 1
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
        rm -f "$pid_file"
        return 1
    fi
    local cmdline
    cmdline="$(ps -p "$pid" -o args= 2>/dev/null || true)"
    if [[ "$cmdline" =~ $pattern ]]; then
        return 0
    fi
    rm -f "$pid_file"
    return 1
}

echo "=== Starting M9 Independent Document Ingestion Stack ==="

# -----------------------------------------------------------------------------
# 1. Load environment configuration without overwriting explicit shell overrides
# -----------------------------------------------------------------------------
ENV_SOURCE="defaults (.env not present; matching .env.example)"
if [ -n "${RAG_INGESTION_ENV_FILE:-}" ]; then
    if [ ! -f "$RAG_INGESTION_ENV_FILE" ]; then
        echo "ERROR: RAG_INGESTION_ENV_FILE not found: $RAG_INGESTION_ENV_FILE" >&2
        exit 2
    fi
    _load_env_file_safe "$RAG_INGESTION_ENV_FILE"
    ENV_SOURCE="$RAG_INGESTION_ENV_FILE"
elif [ -f "$REPO_ROOT/.env.ingestion" ]; then
    _load_env_file_safe "$REPO_ROOT/.env.ingestion"
    ENV_SOURCE="$REPO_ROOT/.env.ingestion"
elif [ -f "$REPO_ROOT/.env" ]; then
    _load_env_file_safe "$REPO_ROOT/.env"
    ENV_SOURCE="$REPO_ROOT/.env"
fi

export RAG_INGESTION_POSTGRES_HOST="${RAG_INGESTION_POSTGRES_HOST:-localhost}"
export RAG_INGESTION_POSTGRES_PORT="${RAG_INGESTION_POSTGRES_PORT:-5435}"
export RAG_INGESTION_POSTGRES_DB="${RAG_INGESTION_POSTGRES_DB:-rag_ingestion_db}"
export RAG_INGESTION_POSTGRES_USER="${RAG_INGESTION_POSTGRES_USER:-postgres}"
export RAG_INGESTION_POSTGRES_PASSWORD="${RAG_INGESTION_POSTGRES_PASSWORD:-postgres}"
export RAG_INGESTION_STAGING_DIR="${RAG_INGESTION_STAGING_DIR:-$REPO_ROOT/var/rag_ingestion_staging}"
export RAG_INGESTION_MAX_FILE_BYTES="${RAG_INGESTION_MAX_FILE_BYTES:-26214400}"
export RAG_INGESTION_LOCAL_FILES_ONLY="${RAG_INGESTION_LOCAL_FILES_ONLY:-true}"

export RAG_API_ENV="${RAG_API_ENV:-production}"
export RAG_API_AUTH_REQUIRED="${RAG_API_AUTH_REQUIRED:-true}"
export RAG_API_ALLOWED_INTERNAL_SERVICES="${RAG_API_ALLOWED_INTERNAL_SERVICES:-agentic-backend}"
export RAG_API_HMAC_MAX_SKEW_SECONDS="${RAG_API_HMAC_MAX_SKEW_SECONDS:-60}"
export RAG_API_HMAC_REPLAY_TTL_SECONDS="${RAG_API_HMAC_REPLAY_TTL_SECONDS:-120}"
export RAG_API_MAX_MULTIPART_OVERHEAD_BYTES="${RAG_API_MAX_MULTIPART_OVERHEAD_BYTES:-1048576}"
export RAG_API_HOST="${RAG_API_HOST:-127.0.0.1}"
export RAG_API_PORT="${RAG_API_PORT:-8004}"
export RAG_API_LOG_LEVEL="${RAG_API_LOG_LEVEL:-INFO}"
export RAG_API_STARTUP_TIMEOUT_SECONDS="${RAG_API_STARTUP_TIMEOUT_SECONDS:-120}"

if ! [[ "$RAG_API_STARTUP_TIMEOUT_SECONDS" =~ ^[0-9]+$ ]] || [ "$RAG_API_STARTUP_TIMEOUT_SECONDS" -lt 5 ] || [ "$RAG_API_STARTUP_TIMEOUT_SECONDS" -gt 600 ]; then
    echo "ERROR: RAG_API_STARTUP_TIMEOUT_SECONDS must be an integer between 5 and 600 (got '$RAG_API_STARTUP_TIMEOUT_SECONDS')." >&2
    exit 3
fi

default_hf_offline=1
if [ "$(printf '%s' "$RAG_INGESTION_LOCAL_FILES_ONLY" | tr '[:upper:]' '[:lower:]')" = "false" ] || [ "$RAG_INGESTION_LOCAL_FILES_ONLY" = "0" ]; then
    default_hf_offline=0
fi
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-$default_hf_offline}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-$default_hf_offline}"

if [ "$RAG_INGESTION_POSTGRES_PORT" = "5434" ]; then
    echo "ERROR: RAG_INGESTION_POSTGRES_PORT=5434 collides with the M7 evaluation DB." >&2
    echo "       Use the isolated M9 port 5435 instead." >&2
    exit 3
fi

if [ "$RAG_API_PORT" = "8000" ]; then
    echo "ERROR: RAG_API_PORT=$RAG_API_PORT collides with Backend (8000)." >&2
    echo "       Use the designated M9 port 8004 instead." >&2
    exit 3
fi

# -----------------------------------------------------------------------------
# 2. Check Docker, Compose, Virtualenv, and Staging Directory
# -----------------------------------------------------------------------------
if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: 'docker' CLI not found on PATH. Install Docker Desktop / Docker Engine first." >&2
    exit 2
fi
if ! docker info >/dev/null 2>&1; then
    echo "ERROR: Docker daemon is not running or inaccessible by current user." >&2
    echo "       Start Docker (e.g. 'sudo systemctl start docker') and verify 'docker ps'." >&2
    exit 2
fi
if ! docker compose version >/dev/null 2>&1; then
    echo "ERROR: 'docker compose' plugin is required." >&2
    exit 2
fi
if [ ! -f "$COMPOSE_FILE" ]; then
    echo "ERROR: Compose file missing: $COMPOSE_FILE" >&2
    exit 2
fi

VENV_DIR="${RAG_VENV_DIR:-$REPO_ROOT/.venv}"
VENV_PYTHON="$VENV_DIR/bin/python3"
VENV_UVICORN="$VENV_DIR/bin/uvicorn"

if [ ! -x "$VENV_PYTHON" ] || [ ! -x "$VENV_UVICORN" ]; then
    echo "ERROR: Project virtual environment missing or incomplete at: $VENV_DIR" >&2
    echo "       Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
    exit 2
fi

if ! "$VENV_PYTHON" -c "import fastapi, uvicorn, pydantic, multipart, psycopg, pypdf, pdfplumber, sentence_transformers" 2>/dev/null; then
    echo "ERROR: Required Python packages missing in $VENV_DIR." >&2
    echo "       Run: .venv/bin/pip install -r requirements.txt" >&2
    exit 2
fi

mkdir -p "$RAG_INGESTION_STAGING_DIR"
chmod 700 "$RAG_INGESTION_STAGING_DIR"

echo "[1/5] Environment loaded from: $ENV_SOURCE"

# -----------------------------------------------------------------------------
# 3. Start isolated M9 database container on port 5435 and wait for readiness
# -----------------------------------------------------------------------------
echo "[2/5] Starting isolated M9 database container ($CONTAINER_NAME on port $RAG_INGESTION_POSTGRES_PORT)..."
docker compose -f "$COMPOSE_FILE" up -d >/dev/null

db_ready=0
for _ in $(seq 1 30); do
    if docker exec "$CONTAINER_NAME" pg_isready \
        -U "$RAG_INGESTION_POSTGRES_USER" \
        -d "$RAG_INGESTION_POSTGRES_DB" >/dev/null 2>&1; then
        if docker exec "$CONTAINER_NAME" psql \
            -U "$RAG_INGESTION_POSTGRES_USER" \
            -d "$RAG_INGESTION_POSTGRES_DB" \
            -t -A -c "SELECT 1 FROM ingestion_jobs LIMIT 0; SELECT 1 FROM knowledge_base_articles LIMIT 0;" >/dev/null 2>&1; then
            db_ready=1
            break
        fi
    fi
    sleep 1
done

if [ "$db_ready" -ne 1 ]; then
    echo "ERROR: Isolated M9 PostgreSQL database ($CONTAINER_NAME) did not become ready within 30s." >&2
    docker logs --tail 25 "$CONTAINER_NAME" >&2 || true
    _print_restart_help
    exit 4
fi
echo "      Database ready on 127.0.0.1:$RAG_INGESTION_POSTGRES_PORT/$RAG_INGESTION_POSTGRES_DB."

# -----------------------------------------------------------------------------
# 4. Securely resolve HMAC key & Bearer token without printing values
# -----------------------------------------------------------------------------
if [ "${RAG_API_INTERNAL_SERVICE_KEY:-}" = "replace-with-hmac-shared-secret" ]; then
    echo "ERROR: RAG_API_INTERNAL_SERVICE_KEY is still set to the .env.example placeholder." >&2
    echo "       Unset it or supply a real key before starting." >&2
    exit 4
fi

HMAC_KEY_NOTICE="provided via environment"
if [ -z "${RAG_API_INTERNAL_SERVICE_KEY:-}" ] && [ -n "${INTERNAL_SERVICE_KEY:-}" ]; then
    export RAG_API_INTERNAL_SERVICE_KEY="$INTERNAL_SERVICE_KEY"
    HMAC_KEY_NOTICE="provided via INTERNAL_SERVICE_KEY environment"
elif [ -z "${RAG_API_INTERNAL_SERVICE_KEY:-}" ]; then
    if [ -s "$HMAC_KEY_FILE" ]; then
        RAG_API_INTERNAL_SERVICE_KEY="$(tr -d '\r\n' < "$HMAC_KEY_FILE")"
        export RAG_API_INTERNAL_SERVICE_KEY
        HMAC_KEY_NOTICE="loaded from $HMAC_KEY_FILE (0600)"
    else
        "$VENV_PYTHON" -c "import secrets, sys; sys.stdout.write(secrets.token_hex(32))" > "$HMAC_KEY_FILE"
        chmod 600 "$HMAC_KEY_FILE"
        RAG_API_INTERNAL_SERVICE_KEY="$(tr -d '\r\n' < "$HMAC_KEY_FILE")"
        export RAG_API_INTERNAL_SERVICE_KEY
        HMAC_KEY_NOTICE="generated securely at $HMAC_KEY_FILE (0600)"
    fi
fi

if [ "${RAG_API_SERVICE_TOKEN:-}" = "replace-with-internal-service-token" ]; then
    echo "ERROR: RAG_API_SERVICE_TOKEN is still set to the .env.example placeholder." >&2
    echo "       Unset it or supply a real token before starting." >&2
    exit 4
fi

TOKEN_NOTICE="provided via environment"
auth_norm="$(printf '%s' "$RAG_API_AUTH_REQUIRED" | tr '[:upper:]' '[:lower:]')"
if [ -z "${RAG_API_SERVICE_TOKEN:-}" ]; then
    if [ "$auth_norm" != "false" ] && [ "$auth_norm" != "0" ]; then
        if [ -s "$TOKEN_FILE" ]; then
            RAG_API_SERVICE_TOKEN="$(tr -d '\r\n' < "$TOKEN_FILE")"
            export RAG_API_SERVICE_TOKEN
            TOKEN_NOTICE="loaded from $TOKEN_FILE (0600)"
        else
            "$VENV_PYTHON" -c "import secrets, sys; sys.stdout.write(secrets.token_urlsafe(32))" > "$TOKEN_FILE"
            chmod 600 "$TOKEN_FILE"
            RAG_API_SERVICE_TOKEN="$(tr -d '\r\n' < "$TOKEN_FILE")"
            export RAG_API_SERVICE_TOKEN
            TOKEN_NOTICE="generated securely at $TOKEN_FILE (0600)"
        fi
    else
        TOKEN_NOTICE="disabled (development mode)"
    fi
fi

# -----------------------------------------------------------------------------
# 5. Start FastAPI ingestion API (port 8004) and verify health/ready
# -----------------------------------------------------------------------------
CHECK_HOST="$RAG_API_HOST"
if [ "$CHECK_HOST" = "0.0.0.0" ] || [ "$CHECK_HOST" = "::" ]; then
    CHECK_HOST="127.0.0.1"
fi

if _is_pid_running_matching "$PID_DIR/api.pid" "src\.rag\.api\.app"; then
    API_PID="$(tr -d '[:space:]' < "$PID_DIR/api.pid")"
    echo "[3/5] FastAPI ingestion API already running (PID $API_PID)."
else
    if "$VENV_PYTHON" -c "import socket, sys; s = socket.socket(); s.settimeout(0.5); rc = s.connect_ex(('$CHECK_HOST', int('$RAG_API_PORT'))); s.close(); sys.exit(0 if rc == 0 else 1)" 2>/dev/null; then
        echo "ERROR: Port $RAG_API_PORT on $CHECK_HOST is already bound by an untracked process." >&2
        echo "       Free port $RAG_API_PORT or run scripts/stop-ingestion.sh before starting." >&2
        _print_restart_help
        exit 5
    fi

    UVICORN_LOG_LEVEL="$(printf '%s' "$RAG_API_LOG_LEVEL" | tr '[:upper:]' '[:lower:]')"
    echo "[3/5] Starting FastAPI ingestion API on $RAG_API_HOST:$RAG_API_PORT..."
    (
        cd "$REPO_ROOT"
        nohup env PYTHONUNBUFFERED=1 "$VENV_UVICORN" src.rag.api.app:create_app --factory \
            --host "$RAG_API_HOST" \
            --port "$RAG_API_PORT" \
            --log-level "$UVICORN_LOG_LEVEL" \
            > "$LOG_DIR/api.log" 2>&1 < /dev/null &
        echo $! > "$PID_DIR/api.pid"
    )
    STARTED_API_THIS_RUN=1
    API_PID="$(tr -d '[:space:]' < "$PID_DIR/api.pid")"
fi

api_ready=0
api_checks=$((RAG_API_STARTUP_TIMEOUT_SECONDS * 2))
for _ in $(seq 1 "$api_checks"); do
    if ! kill -0 "$API_PID" 2>/dev/null; then
        echo "ERROR: FastAPI ingestion API (PID $API_PID) exited unexpectedly during startup." >&2
        rm -f "$PID_DIR/api.pid"
        echo "--- Last 25 lines of $LOG_DIR/api.log ---" >&2
        tail -n 25 "$LOG_DIR/api.log" >&2 || true
        _print_restart_help
        exit 6
    fi
    if "$VENV_PYTHON" -c "import json, sys, urllib.request
try:
    with urllib.request.urlopen('http://$CHECK_HOST:$RAG_API_PORT/health/ready', timeout=1.0) as r:
        data = json.load(r)
        sys.exit(0 if r.status == 200 and data.get('status') == 'ready' else 1)
except Exception:
    sys.exit(1)" 2>/dev/null; then
        api_ready=1
        break
    fi
    sleep 0.5
done

if [ "$api_ready" -ne 1 ]; then
    echo "ERROR: FastAPI ingestion API did not pass /health/ready within ${RAG_API_STARTUP_TIMEOUT_SECONDS}s." >&2
    tail -n 25 "$LOG_DIR/api.log" >&2 || true
    _print_restart_help
    exit 6
fi
echo "      API healthy (PID $API_PID)."

# -----------------------------------------------------------------------------
# 6. Start Background Worker (separate OS process, without API service token)
# -----------------------------------------------------------------------------
if _is_pid_running_matching "$PID_DIR/worker.pid" "src\.rag\.ingestion\.worker"; then
    WORKER_PID="$(tr -d '[:space:]' < "$PID_DIR/worker.pid")"
    echo "[4/5] Background ingestion worker already running (PID $WORKER_PID)."
else
    echo "[4/5] Starting background ingestion worker..."
    (
        cd "$REPO_ROOT"
        nohup env -u RAG_API_SERVICE_TOKEN -u RAG_API_INTERNAL_SERVICE_KEY -u INTERNAL_SERVICE_KEY PYTHONUNBUFFERED=1 "$VENV_PYTHON" -m src.rag.ingestion.worker \
            > "$LOG_DIR/worker.log" 2>&1 < /dev/null &
        echo $! > "$PID_DIR/worker.pid"
    )
    STARTED_WORKER_THIS_RUN=1
    WORKER_PID="$(tr -d '[:space:]' < "$PID_DIR/worker.pid")"
fi

worker_ok=1
for _ in $(seq 1 6); do
    if ! kill -0 "$WORKER_PID" 2>/dev/null; then
        worker_ok=0
        break
    fi
    sleep 0.5
done

if [ "$worker_ok" -ne 1 ]; then
    echo "ERROR: Background ingestion worker (PID $WORKER_PID) exited unexpectedly during startup." >&2
    rm -f "$PID_DIR/worker.pid"
    echo "--- Last 25 lines of $LOG_DIR/worker.log ---" >&2
    tail -n 25 "$LOG_DIR/worker.log" >&2 || true
    _print_restart_help
    exit 7
fi
echo "      Worker running cleanly (PID $WORKER_PID)."

# -----------------------------------------------------------------------------
# 7. Startup summary & usage instructions
# -----------------------------------------------------------------------------
echo "[5/5] M9 document ingestion stack is UP."
echo ""
echo "Service Endpoints:"
echo "  Base URL:        http://${CHECK_HOST}:${RAG_API_PORT}"
echo "  Liveness probe:  http://${CHECK_HOST}:${RAG_API_PORT}/health/live"
echo "  Readiness probe: http://${CHECK_HOST}:${RAG_API_PORT}/health/ready"
if [ "$RAG_API_ENV" = "development" ]; then
    echo "  Swagger UI:      http://${CHECK_HOST}:${RAG_API_PORT}/docs (development mode; API auth still required)"
    echo "  ReDoc / OpenAPI: http://${CHECK_HOST}:${RAG_API_PORT}/redoc | /openapi.json"
else
    echo "  Swagger UI:      disabled in production (use RAG_API_ENV=development for local docs)"
fi
echo "  Upload PDF:      POST http://${CHECK_HOST}:${RAG_API_PORT}/v1/ingestion/documents"
echo "  Retrieve KB:     POST http://${CHECK_HOST}:${RAG_API_PORT}/v1/kb/retrieve"
echo "  List documents:  GET  http://${CHECK_HOST}:${RAG_API_PORT}/v1/ingestion/documents"
echo "  Job status:      GET  http://${CHECK_HOST}:${RAG_API_PORT}/v1/ingestion/jobs/{job_id}"
echo "  Document status: GET  http://${CHECK_HOST}:${RAG_API_PORT}/v1/ingestion/documents/{document_id}"
echo "  Delete document: DELETE http://${CHECK_HOST}:${RAG_API_PORT}/v1/ingestion/documents/{document_id}"
echo ""
echo "Isolated Infrastructure & Auth:"
echo "  M9 PostgreSQL:   127.0.0.1:${RAG_INGESTION_POSTGRES_PORT}/${RAG_INGESTION_POSTGRES_DB} ($CONTAINER_NAME)"
echo "  Staging dir:     ${RAG_INGESTION_STAGING_DIR}"
echo "  HMAC auth key:   ${HMAC_KEY_NOTICE} (secret intentionally not printed)"
if [ -f "$HMAC_KEY_FILE" ]; then
    echo "  Load HMAC CLI:   export RAG_API_INTERNAL_SERVICE_KEY=\"\$(cat \"$HMAC_KEY_FILE\")\""
fi
echo "  Bearer token:    ${TOKEN_NOTICE} (secret intentionally not printed)"
if [ -f "$TOKEN_FILE" ]; then
    echo "  Load token CLI:  export RAG_API_SERVICE_TOKEN=\"\$(cat \"$TOKEN_FILE\")\""
fi
echo ""
echo "PIDs, Logs & Restart Commands:"
echo "  API PID / Log:     $API_PID  | $LOG_DIR/api.log"
echo "  Worker PID / Log:  $WORKER_PID  | $LOG_DIR/worker.log"
echo "  Stop M9 only:      $REPO_ROOT/scripts/stop-ingestion.sh"
echo "  Restart dead proc: $REPO_ROOT/scripts/start-ingestion.sh"
