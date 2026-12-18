"""Unit tests for RAG Docker assets, startup timeout guard, and worker error handling."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from src.rag.ingestion import worker as worker_mod

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_security_and_dual_entrypoint() -> None:
    content = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.10-slim AS builder" in content
    assert "FROM python:3.10-slim AS runner" in content
    assert "https://download.pytorch.org/whl/cpu" in content
    assert "USER appuser" in content
    assert "EXPOSE 8004" in content
    assert "STOPSIGNAL SIGTERM" in content
    assert 'ENTRYPOINT ["/usr/bin/tini", "--", "/app/entrypoint.sh"]' in content
    assert "COPY .env" not in content
    assert "COPY var" not in content


def test_dockerignore_excludes_secrets_runtime_and_datasets() -> None:
    lines = {
        line.strip()
        for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for expected in (".env", ".env.*", ".venv/", "var/", "data/", "eval/", "tests/", ".git/"):
        assert expected in lines


def test_compose_separates_worker_secrets_and_shares_hf_cache() -> None:
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "pgvector/pgvector:pg16" in compose_text
    assert "./docker/init-ingestion-db.sql:/docker-entrypoint-initdb.d/init-ingestion-db.sql:ro" in compose_text
    assert "start_period: 180s" in compose_text
    assert 'command: ["python", "-m", "src.rag.ingestion.worker"]' in compose_text
    assert 'RAG_API_SERVICE_TOKEN: ""' in compose_text
    assert 'RAG_API_INTERNAL_SERVICE_KEY: ""' in compose_text
    assert 'INTERNAL_SERVICE_KEY: ""' in compose_text
    assert "rag_hf_cache:/home/appuser/.cache/huggingface" in compose_text
    assert "rag_ingestion_staging:/app/var/rag_ingestion_staging" in compose_text


def test_worker_main_sanitizes_and_reports_startup_failure(caplog) -> None:
    with patch.object(
        worker_mod,
        "IngestionWorker",
        side_effect=RuntimeError("could not connect to postgresql://postgres:secretpw@rag-postgres:5432/rag_ingestion_db"),
    ):
        with caplog.at_level("CRITICAL"):
            rc = worker_mod.main()

    assert rc == 1
    assert "Ingestion worker startup/runtime failed (RuntimeError)" in caplog.text
    assert "secretpw" not in caplog.text
    assert "postgresql://postgres:***@" in caplog.text


def test_start_ingestion_script_rejects_invalid_startup_timeout() -> None:
    env = dict(os.environ)
    env["RAG_API_STARTUP_TIMEOUT_SECONDS"] = "2"
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts/start-ingestion.sh")],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 3
    assert "RAG_API_STARTUP_TIMEOUT_SECONDS must be an integer between 5 and 600" in proc.stderr
