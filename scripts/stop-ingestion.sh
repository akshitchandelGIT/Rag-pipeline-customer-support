#!/usr/bin/env bash
# Stop ONLY the isolated M9 document ingestion processes and database:
#   1. FastAPI ingestion API (port 8004)
#   2. Background PDF ingestion worker process
#   3. Isolated M9 PostgreSQL container (port 5435)
#
# Never stops, signals, or modifies the M7 evaluation database (port 5434).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
COMPOSE_FILE="$REPO_ROOT/docker/docker-compose.ingestion-db.yml"
CONTAINER_NAME="rag_ingestion_pgvector_db"

RUNTIME_DIR="$REPO_ROOT/var/rag_ingestion_runtime"
PID_DIR="$RUNTIME_DIR/pids"
LOG_DIR="$RUNTIME_DIR/logs"
TOKEN_FILE="$RUNTIME_DIR/api_service.token"
HMAC_KEY_FILE="$RUNTIME_DIR/internal_service.key"

_stop_tracked_process() {
    local label="$1"
    local pid_file="$2"
    local pattern="$3"

    if [ ! -f "$pid_file" ]; then
        echo "  $label: not running (no PID file)"
        return 0
    fi

    local pid
    pid="$(tr -d '[:space:]' < "$pid_file" 2>/dev/null || true)"
    if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
        echo "  $label: removing invalid PID file ($pid_file)"
        rm -f "$pid_file"
        return 0
    fi

    if ! kill -0 "$pid" 2>/dev/null; then
        echo "  $label: already stopped (stale PID $pid cleared)"
        rm -f "$pid_file"
        return 0
    fi

    local cmdline
    cmdline="$(ps -p "$pid" -o args= 2>/dev/null || true)"
    if [[ ! "$cmdline" =~ $pattern ]]; then
        echo "  WARNING: PID $pid does not match $label ('$pattern'); leaving OS process untouched and clearing PID file." >&2
        rm -f "$pid_file"
        return 0
    fi

    echo "  $label: sending SIGTERM to PID $pid..."
    kill -TERM "$pid" 2>/dev/null || true

    local stopped=0
    for _ in $(seq 1 30); do
        if ! kill -0 "$pid" 2>/dev/null; then
            stopped=1
            break
        fi
        sleep 0.5
    done

    if [ "$stopped" -ne 1 ]; then
        echo "  $label: PID $pid did not exit within 15s; sending SIGKILL..." >&2
        kill -KILL "$pid" 2>/dev/null || true
        sleep 0.5
    fi

    rm -f "$pid_file"
    echo "  $label: stopped."
}

echo "=== Stopping M9 Independent Document Ingestion Stack ==="

# 1. Stop API first so new uploads are refused while worker drains gracefully
echo "[1/3] Stopping M9 FastAPI API & background worker..."
_stop_tracked_process "FastAPI ingestion API" "$PID_DIR/api.pid" "src\.rag\.api\.app"
_stop_tracked_process "Background worker" "$PID_DIR/worker.pid" "src\.rag\.ingestion\.worker"

# 2. Remove ephemeral generated token file while preserving diagnostic logs
if [ -f "$TOKEN_FILE" ]; then
    rm -f "$TOKEN_FILE"
    echo "  Cleared ephemeral API token file: $TOKEN_FILE"
fi
if [ -f "$HMAC_KEY_FILE" ]; then
    rm -f "$HMAC_KEY_FILE"
    echo "  Cleared ephemeral HMAC key file: $HMAC_KEY_FILE"
fi

# 3. Stop ONLY the isolated M9 database container (port 5435)
echo "[2/3] Stopping isolated M9 database container ($CONTAINER_NAME on port 5435)..."
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1 && [ -f "$COMPOSE_FILE" ]; then
    if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
        docker compose -f "$COMPOSE_FILE" stop >/dev/null
        echo "  $CONTAINER_NAME stopped (volume preserved; M7 container untouched)."
    else
        echo "  $CONTAINER_NAME container does not exist (already stopped/absent)."
    fi
else
    echo "  WARNING: Docker daemon or $COMPOSE_FILE unavailable; skipped container stop." >&2
fi

# 4. Confirm M7 evaluation database (port 5434) remains untouched
echo "[3/3] Shutdown complete."
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    m7_status="$(docker ps --filter "name=^/rag_pgvector_db$" --format '{{.Status}}' 2>/dev/null || true)"
    if [ -n "$m7_status" ]; then
        echo "  M7 DB check: rag_pgvector_db (port 5434) untouched [$m7_status]"
    fi
fi
echo "  Diagnostic logs retained at: $LOG_DIR"
echo "  Restart stack anytime with: $REPO_ROOT/scripts/start-ingestion.sh"
