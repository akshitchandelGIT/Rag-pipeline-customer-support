"""PostgreSQL-backed ingestion job queue, lease management, and status repository.

Stage 4 deliverable grounded in:
- docs/plans/09-document-ingestion-plan.md (§4)
- docs/specs/SPEC-09-document-ingestion.md (§4.3, §5.2, §6, §9 Option A)
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import FrozenSet, Optional, Sequence, Tuple

import psycopg
from psycopg_pool import ConnectionPool

from src.rag.embeddings.models import EmbeddedChunk
from src.rag.ingestion.exceptions import (
    IngestionConfigError,
    IngestionValidationError,
    JobConflictError,
    JobLeaseLostError,
    JobNotFoundError,
)
from src.rag.ingestion.file_storage import BaseStagingStore
from src.rag.ingestion.models import (
    CallerContext,
    DEFAULT_MAX_ATTEMPTS,
    DocumentStatusSummary,
    IngestionJob,
    NON_RETRYABLE_ERROR_CODES,
    load_ingestion_storage_config,
)
from src.rag.storage.connection import (
    create_connection_pool,
    set_tenant_session_context,
    validate_storage_uuid_v4,
)
from src.rag.storage.exceptions import (
    StorageConfigError,
    StorageConnectionError,
    StorageQueryError,
    StorageValidationError,
)
from src.rag.storage.models import StorageConfig
from src.rag.storage.store import PgVectorStore

logger = logging.getLogger(__name__)

_JOB_COLUMNS = (
    "id, org_id, document_id, title, access_level, category, source, "
    "original_filename, file_sha256, file_size_bytes, staging_path, "
    "idempotency_key, replace_existing, status, attempt_count, max_attempts, "
    "page_count, chunk_count, error_code, error_message, locked_by, "
    "heartbeat_at, next_retry_at, created_at, started_at, completed_at"
)
_JOB_COLUMNS_J = ", ".join(f"j.{col.strip()}" for col in _JOB_COLUMNS.split(","))

_DSN_SECRET_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:/\s]+):([^@\s]+)@")
_ABS_PATH_RE = re.compile(r"(?:/[\w.\-]+){2,}")


def sanitize_error_message(raw: str, *, max_len: int = 500) -> str:
    """Strip DSN credentials, filesystem paths, control chars, and cap length."""
    cleaned = raw.replace("\x00", "").replace("\r", " ").replace("\n", " ").strip()
    cleaned = _DSN_SECRET_RE.sub(r"\1:***@", cleaned)
    cleaned = _ABS_PATH_RE.sub("[path]", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    return cleaned or "Ingestion processing failed."


def _row_to_job(row: Tuple[object, ...]) -> IngestionJob:
    return IngestionJob(
        id=str(row[0]),
        org_id=str(row[1]),
        document_id=str(row[2]),
        title=str(row[3]),
        access_level=str(row[4]),
        category=str(row[5]) if row[5] is not None else None,
        source=str(row[6]) if row[6] is not None else None,
        original_filename=str(row[7]),
        file_sha256=str(row[8]),
        file_size_bytes=int(row[9]),  # type: ignore[arg-type]
        staging_path=str(row[10]) if row[10] is not None else None,
        idempotency_key=str(row[11]) if row[11] is not None else None,
        replace_existing=bool(row[12]),
        status=str(row[13]),
        attempt_count=int(row[14]),  # type: ignore[arg-type]
        max_attempts=int(row[15]),  # type: ignore[arg-type]
        page_count=int(row[16]) if row[16] is not None else None,  # type: ignore[arg-type]
        chunk_count=int(row[17]) if row[17] is not None else None,  # type: ignore[arg-type]
        error_code=str(row[18]) if row[18] is not None else None,
        error_message=str(row[19]) if row[19] is not None else None,
        locked_by=str(row[20]) if row[20] is not None else None,
        heartbeat_at=row[21],  # type: ignore[arg-type]
        next_retry_at=row[22],  # type: ignore[arg-type]
        created_at=row[23],  # type: ignore[arg-type]
        started_at=row[24],  # type: ignore[arg-type]
        completed_at=row[25],  # type: ignore[arg-type]
    )


def _validate_uuid(value: str, field_name: str) -> str:
    try:
        validate_storage_uuid_v4(value, field_name=field_name)
    except StorageValidationError as exc:
        raise IngestionValidationError(str(exc)) from exc
    return value


class IngestionJobRepository:
    """Durable PostgreSQL job queue, lease fencer, and status store for M9."""

    def __init__(
        self,
        config: Optional[StorageConfig] = None,
        pool: Optional[ConnectionPool] = None,
    ) -> None:
        if config is not None and not isinstance(config, StorageConfig):
            raise IngestionConfigError("config must be a StorageConfig instance")
        if pool is not None and not isinstance(pool, ConnectionPool):
            raise IngestionConfigError("pool must be a ConnectionPool instance")

        self.config = config or load_ingestion_storage_config()
        self._pool: Optional[ConnectionPool] = pool
        self._owns_pool: bool = pool is None

    @property
    def pool(self) -> ConnectionPool:
        if self._pool is None:
            try:
                self._pool = create_connection_pool(self.config)
            except (StorageConfigError, StorageConnectionError):
                raise
        return self._pool

    def close(self) -> None:
        if self._pool is not None and self._owns_pool:
            try:
                self._pool.close()
            except Exception as exc:
                logger.warning("Error closing ingestion job pool: %s", exc)
            finally:
                self._pool = None

    def __enter__(self) -> IngestionJobRepository:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _check_idempotency_match(
        self,
        existing: IngestionJob,
        *,
        document_id: str,
        explicit_document_id: bool,
        file_sha256: str,
        access_level: str,
        title: str,
        replace_existing: bool,
    ) -> None:
        mismatch = (
            existing.file_sha256 != file_sha256
            or existing.access_level != access_level
            or existing.title != title
            or existing.replace_existing != replace_existing
            or (explicit_document_id and existing.document_id != document_id)
        )
        if mismatch:
            raise JobConflictError(
                "Idempotency-Key was already used for a different upload payload."
            )

    def create_job(#Creates a new ingestion job in PostgreSQL with status queued.
        self,
        *,
        job_id: str,
        org_id: str,
        document_id: str,
        title: str,
        access_level: str,
        original_filename: str,
        file_sha256: str,
        file_size_bytes: int,
        staging_path: str,
        replace_existing: bool = False,
        category: Optional[str] = None,
        source: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        explicit_document_id: bool = True,
        caller: Optional[CallerContext] = None,
    ) -> Tuple[IngestionJob, bool]:
        """Insert a queued ingestion job atomically with idempotency and conflict checks.

        Returns:
            Tuple of (IngestionJob, created_new) where created_new is False on
            Idempotency-Key replay.
        """
        _validate_uuid(job_id, "job_id")
        _validate_uuid(org_id, "org_id")
        _validate_uuid(document_id, "document_id")

        # Validate job fields early via IngestionJob constructor
        IngestionJob(
            id=job_id,
            org_id=org_id,
            document_id=document_id,
            title=title,
            access_level=access_level,
            original_filename=original_filename,
            file_sha256=file_sha256,
            file_size_bytes=file_size_bytes,
            status="queued",
            max_attempts=max_attempts,
            replace_existing=replace_existing,
            category=category,
            source=source,
            staging_path=staging_path,
            idempotency_key=idempotency_key,
        )

        insert_sql = f"""
        INSERT INTO ingestion_jobs (
            id, org_id, document_id, title, access_level, category, source,
            original_filename, file_sha256, file_size_bytes, staging_path,
            idempotency_key, replace_existing, status, attempt_count, max_attempts
        ) VALUES (
            %(id)s, %(org_id)s, %(document_id)s, %(title)s, %(access_level)s, %(category)s, %(source)s,
            %(original_filename)s, %(file_sha256)s, %(file_size_bytes)s, %(staging_path)s,
            %(idempotency_key)s, %(replace_existing)s, 'queued', 0, %(max_attempts)s
        )
        RETURNING {_JOB_COLUMNS};
        """

        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(conn, org_id)
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT pg_advisory_xact_lock(hashtext(%s));",
                            (f"{org_id}:{document_id}",),
                        )

                        # 1. Idempotency check BEFORE active/existing document conflict checks
                        if idempotency_key is not None:
                            cur.execute(
                                f"SELECT {_JOB_COLUMNS} FROM ingestion_jobs WHERE org_id = %s AND idempotency_key = %s;",
                                (org_id, idempotency_key),
                            )
                            existing_row = cur.fetchone()
                            if existing_row is not None:
                                existing = _row_to_job(existing_row)
                                self._check_idempotency_match(
                                    existing,
                                    document_id=document_id,
                                    explicit_document_id=explicit_document_id,
                                    file_sha256=file_sha256,
                                    access_level=access_level,
                                    title=title,
                                    replace_existing=replace_existing,
                                )
                                return existing, False

                        # 2. Active job guard
                        cur.execute(
                            """
                            SELECT id, access_level
                            FROM ingestion_jobs
                            WHERE org_id = %s AND document_id = %s
                              AND status IN ('queued', 'processing');
                            """,
                            (org_id, document_id),
                        )
                        if cur.fetchone() is not None:
                            raise JobConflictError(
                                "An active ingestion job already exists for this document."
                            )

                        # 3. Existing indexed chunks & tier-downgrade check
                        cur.execute(
                            """
                            SELECT COUNT(*), MAX(access_level)
                            FROM knowledge_base_articles
                            WHERE org_id = %s AND document_id = %s;
                            """,
                            (org_id, document_id),
                        )
                        kb_row = cur.fetchone()
                        existing_chunks = int(kb_row[0]) if kb_row else 0
                        existing_tier = str(kb_row[1]) if kb_row and kb_row[1] is not None else None

                        if existing_chunks > 0 and not replace_existing:
                            raise JobConflictError(
                                "Document already exists in knowledge base; set replace_existing=true to replace."
                            )

                        if (
                            existing_chunks > 0
                            and replace_existing
                            and existing_tier is not None
                            and caller is not None
                            and not caller.can_write(
                                access_level, existing_access_level=existing_tier
                            )
                        ):
                            raise IngestionValidationError(
                                "Caller lacks permission for the existing document access level.",
                                error_code="FORBIDDEN",
                            )

                        # 4. Insert queued job inside SAVEPOINT so UniqueViolation/FK can recover cleanly
                        params = {
                            "id": job_id,
                            "org_id": org_id,
                            "document_id": document_id,
                            "title": title,
                            "access_level": access_level,
                            "category": category,
                            "source": source,
                            "original_filename": original_filename,
                            "file_sha256": file_sha256,
                            "file_size_bytes": file_size_bytes,
                            "staging_path": staging_path,
                            "idempotency_key": idempotency_key,
                            "replace_existing": replace_existing,
                            "max_attempts": max_attempts,
                        }
                        try:
                            with conn.transaction():
                                cur.execute(insert_sql, params)
                                created_row = cur.fetchone()
                                assert created_row is not None
                                return _row_to_job(created_row), True
                        except psycopg.errors.UniqueViolation as uv:
                            constraint = getattr(uv.diag, "constraint_name", "") or ""
                            if (
                                idempotency_key is not None
                                and "idempotency" in constraint
                            ):
                                cur.execute(
                                    f"SELECT {_JOB_COLUMNS} FROM ingestion_jobs WHERE org_id = %s AND idempotency_key = %s;",
                                    (org_id, idempotency_key),
                                )
                                race_row = cur.fetchone()
                                if race_row is not None:
                                    existing = _row_to_job(race_row)
                                    self._check_idempotency_match(
                                        existing,
                                        document_id=document_id,
                                        explicit_document_id=explicit_document_id,
                                        file_sha256=file_sha256,
                                        access_level=access_level,
                                        title=title,
                                        replace_existing=replace_existing,
                                    )
                                    return existing, False
                            raise JobConflictError(
                                "Concurrent ingestion conflict for this document or idempotency key."
                            ) from uv
                        except psycopg.errors.ForeignKeyViolation as fk:
                            raise JobNotFoundError("Organization was not found.") from fk
        except psycopg.Error as exc:
            raise StorageQueryError(f"Failed creating ingestion job: {exc}") from exc

    def claim_next_job(self, worker_id: str) -> Optional[IngestionJob]: #Allows a worker to pick up a pending job and changes its status to processing.
        """Atomically claim one ready queued job via SELECT ... FOR UPDATE SKIP LOCKED."""
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise IngestionValidationError("worker_id must be a non-empty string")
        cleaned_worker = worker_id.strip()

        claim_sql = f"""
        WITH next_job AS (
            SELECT id
            FROM ingestion_jobs
            WHERE status = 'queued'
              AND (next_retry_at IS NULL OR next_retry_at <= NOW())
            ORDER BY created_at ASC
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        )
        UPDATE ingestion_jobs AS j
        SET status = 'processing',
            attempt_count = j.attempt_count + 1,
            locked_by = %(worker_id)s,
            started_at = COALESCE(j.started_at, NOW()),
            heartbeat_at = NOW()
        FROM next_job
        WHERE j.id = next_job.id
        RETURNING {_JOB_COLUMNS_J};
        """
        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(claim_sql, {"worker_id": cleaned_worker})
                        row = cur.fetchone()
                        return _row_to_job(row) if row is not None else None
        except psycopg.Error as exc:
            raise StorageQueryError(f"Failed claiming next ingestion job: {exc}") from exc

    def heartbeat_job(self, job_id: str, org_id: str, worker_id: str) -> bool:#Updates the worker's heartbeat to show that it is still working.
        """Refresh heartbeat_at for an actively owned processing job."""
        _validate_uuid(job_id, "job_id")
        _validate_uuid(org_id, "org_id")
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise IngestionValidationError("worker_id must be non-empty")

        sql = """
        UPDATE ingestion_jobs
        SET heartbeat_at = NOW()
        WHERE id = %s
          AND org_id = %s
          AND status = 'processing'
          AND locked_by = %s;
        """
        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(conn, org_id)
                    with conn.cursor() as cur:
                        cur.execute(sql, (job_id, org_id, worker_id.strip()))
                        return cur.rowcount == 1
        except psycopg.Error as exc:
            raise StorageQueryError(f"Failed updating job heartbeat: {exc}") from exc

    def finalize_job_completion(#Saves embedded chunks and marks the job completed.
        self,
        *,
        job_id: str,
        org_id: str,
        worker_id: str,
        document_id: str,
        embedded_chunks: Sequence[EmbeddedChunk],
        store: PgVectorStore,
        page_count: int,
        statement_timeout_ms: int = 30_000,
    ) -> bool:
        """Option A Single-Transaction Finalization: lease lock + replace chunks + completed."""
        _validate_uuid(job_id, "job_id")
        _validate_uuid(org_id, "org_id")
        _validate_uuid(document_id, "document_id")
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise IngestionValidationError("worker_id must be non-empty")
        cleaned_worker = worker_id.strip()

        if not embedded_chunks:
            raise IngestionValidationError(
                "Refusing finalization with zero embedded chunks."
            )

        lock_sql = """
        SELECT status, locked_by
        FROM ingestion_jobs
        WHERE id = %(job_id)s AND org_id = %(org_id)s
        FOR UPDATE;
        """
        complete_sql = """
        UPDATE ingestion_jobs
        SET status = 'completed',
            chunk_count = %(chunk_count)s,
            page_count = %(page_count)s,
            staging_path = NULL,
            completed_at = NOW(),
            error_code = NULL,
            error_message = NULL
        WHERE id = %(job_id)s
          AND org_id = %(org_id)s
          AND status = 'processing'
          AND locked_by = %(worker_id)s;
        """

        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(conn, org_id)
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT set_config('statement_timeout', %s, true);",
                            (str(int(statement_timeout_ms)),),
                        )
                        cur.execute(lock_sql, {"job_id": job_id, "org_id": org_id})
                        row = cur.fetchone()
                        if row is None or row[0] != "processing" or row[1] != cleaned_worker:
                            raise JobLeaseLostError(
                                f"Worker '{cleaned_worker}' no longer owns active lease for job '{job_id}'."
                            )

                    # Runs DELETE + INSERT on the exact same conn & outer transaction
                    inserted_count = store.replace_document_chunks(
                        document_id=document_id,
                        org_id=org_id,
                        chunks=embedded_chunks,
                        conn=conn,
                    )

                    with conn.cursor() as cur:
                        cur.execute(
                            complete_sql,
                            {
                                "chunk_count": inserted_count,
                                "page_count": page_count,
                                "job_id": job_id,
                                "org_id": org_id,
                                "worker_id": cleaned_worker,
                            },
                        )
                        if cur.rowcount != 1:
                            raise JobLeaseLostError(
                                f"Worker '{cleaned_worker}' failed fenced completion update for job '{job_id}'."
                            )
                    return True
        except (JobLeaseLostError, StorageValidationError, StorageConnectionError, StorageQueryError):
            raise
        except psycopg.Error as exc:
            raise StorageQueryError(
                f"Failed atomic completion for job '{job_id}': {exc}"
            ) from exc

    def fail_or_retry_job(#Marks a job as failed or schedules it for another attempt.
        self,
        *,
        job_id: str,
        org_id: str,
        worker_id: str,
        error_code: str,
        error_message: str,
        retryable: bool,
        retry_base_seconds: float = 15.0,
    ) -> Tuple[bool, str]:
        """Atomically transition owned job to retry ('queued') or terminal 'failed'."""
        _validate_uuid(job_id, "job_id")
        _validate_uuid(org_id, "org_id")
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise IngestionValidationError("worker_id must be non-empty")

        allow_retry = bool(retryable) and (error_code not in NON_RETRYABLE_ERROR_CODES)
        safe_msg = sanitize_error_message(error_message)
        safe_code = (error_code or "INGESTION_ERROR")[:64]

        sql = """
        UPDATE ingestion_jobs
        SET status = CASE
                WHEN %(allow_retry)s AND attempt_count < max_attempts THEN 'queued'
                ELSE 'failed'
            END,
            locked_by = NULL,
            heartbeat_at = NULL,
            next_retry_at = CASE
                WHEN %(allow_retry)s AND attempt_count < max_attempts
                THEN NOW() + make_interval(
                    secs => (%(retry_base)s * POWER(2.0, GREATEST(attempt_count - 1, 0)))
                )
                ELSE NULL
            END,
            staging_path = CASE
                WHEN %(allow_retry)s AND attempt_count < max_attempts THEN staging_path
                ELSE NULL
            END,
            completed_at = CASE
                WHEN %(allow_retry)s AND attempt_count < max_attempts THEN NULL
                ELSE NOW()
            END,
            error_code = %(error_code)s,
            error_message = %(error_message)s
        WHERE id = %(job_id)s
          AND org_id = %(org_id)s
          AND status = 'processing'
          AND locked_by = %(worker_id)s
        RETURNING status;
        """
        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(conn, org_id)
                    with conn.cursor() as cur:
                        cur.execute(
                            sql,
                            {
                                "allow_retry": allow_retry,
                                "retry_base": float(retry_base_seconds),
                                "error_code": safe_code,
                                "error_message": safe_msg,
                                "job_id": job_id,
                                "org_id": org_id,
                                "worker_id": worker_id.strip(),
                            },
                        )
                        row = cur.fetchone()
                        if row is None:
                            return False, "lease_lost"
                        return True, str(row[0])
        except psycopg.Error as exc:
            raise StorageQueryError(
                f"Failed updating error status for job '{job_id}': {exc}"
            ) from exc

    def recover_stale_jobs(#Recovers jobs abandoned by crashed or unresponsive workers.
        self,
        *,
        lease_timeout_seconds: float,
        staging_store: Optional[BaseStagingStore] = None,
    ) -> Tuple[int, int]:
        """Re-queue or fail crashed/expired processing jobs via FOR UPDATE SKIP LOCKED.

        Returns:
            Tuple (requeued_count, failed_count).
        """
        select_stale_sql = """
        SELECT id, org_id, attempt_count, max_attempts, staging_path
        FROM ingestion_jobs
        WHERE status = 'processing'
          AND COALESCE(heartbeat_at, started_at, created_at)
              < NOW() - make_interval(secs => %(lease_timeout)s)
        FOR UPDATE SKIP LOCKED;
        """
        requeue_sql = """
        UPDATE ingestion_jobs
        SET status = 'queued',
            locked_by = NULL,
            heartbeat_at = NULL,
            next_retry_at = NOW(),
            error_code = 'WORKER_LEASE_EXPIRED',
            error_message = 'Worker lease expired before completion; job re-queued.'
        WHERE id = %s;
        """
        fail_sql = """
        UPDATE ingestion_jobs
        SET status = 'failed',
            locked_by = NULL,
            heartbeat_at = NULL,
            next_retry_at = NULL,
            staging_path = NULL,
            completed_at = NOW(),
            error_code = %s,
            error_message = %s
        WHERE id = %s;
        """

        requeued = 0
        failed_ids: list[str] = []

        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            select_stale_sql,
                            {"lease_timeout": float(lease_timeout_seconds)},
                        )
                        stale_rows = cur.fetchall()
                        for j_id, _org_id, attempts, max_att, s_path in stale_rows:
                            job_id_str = str(j_id)
                            if staging_store is not None:
                                has_file = staging_store.exists(job_id_str)
                            else:
                                has_file = bool(s_path) and Path(str(s_path)).is_file()

                            if int(attempts) < int(max_att) and has_file:
                                cur.execute(requeue_sql, (job_id_str,))
                                requeued += 1
                            else:
                                err_code = (
                                    "WORKER_CRASH_OR_TIMEOUT"
                                    if int(attempts) >= int(max_att)
                                    else "MISSING_STAGED_FILE"
                                )
                                msg = (
                                    "Maximum retry attempts exhausted after worker crash or lease timeout."
                                    if err_code == "WORKER_CRASH_OR_TIMEOUT"
                                    else "Staged PDF file missing during stale lease recovery."
                                )
                                cur.execute(fail_sql, (err_code, msg, job_id_str))
                                failed_ids.append(job_id_str)
        except psycopg.Error as exc:
            raise StorageQueryError(f"Failed recovering stale jobs: {exc}") from exc

        if staging_store is not None:
            for j_id in failed_ids:
                try:
                    staging_store.delete(j_id)
                except Exception as exc:
                    logger.warning("Failed deleting expired staged PDF %s: %s", j_id, exc)

        return requeued, len(failed_ids)

    def get_job(self, job_id: str, org_id: str) -> Optional[IngestionJob]:#Retrieves a job's status.
        """Fetch an ingestion job strictly scoped by org_id + RLS."""
        _validate_uuid(job_id, "job_id")
        _validate_uuid(org_id, "org_id")

        sql = f"SELECT {_JOB_COLUMNS} FROM ingestion_jobs WHERE id = %s AND org_id = %s;"
        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(conn, org_id)
                    with conn.cursor() as cur:
                        cur.execute(sql, (job_id, org_id))
                        row = cur.fetchone()
                        return _row_to_job(row) if row is not None else None
        except psycopg.Error as exc:
            raise StorageQueryError(f"Failed querying job '{job_id}': {exc}") from exc

    def get_document_status(#Retrieves a document's indexing status.
        self, document_id: str, org_id: str
    ) -> Optional[DocumentStatusSummary]:
        """Return indexed chunk summary + latest job strictly scoped by org_id + RLS."""
        _validate_uuid(document_id, "document_id")
        _validate_uuid(org_id, "org_id")

        kb_sql = """
        SELECT COUNT(*), MAX(title), MAX(access_level)
        FROM knowledge_base_articles
        WHERE org_id = %s AND document_id = %s;
        """
        job_sql = f"""
        SELECT {_JOB_COLUMNS}
        FROM ingestion_jobs
        WHERE org_id = %s AND document_id = %s
        ORDER BY created_at DESC
        LIMIT 1;
        """
        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(conn, org_id)
                    with conn.cursor() as cur:
                        cur.execute(kb_sql, (org_id, document_id))
                        kb_row = cur.fetchone()
                        chunk_count = int(kb_row[0]) if kb_row else 0
                        kb_title = str(kb_row[1]) if kb_row and kb_row[1] is not None else None
                        kb_tier = str(kb_row[2]) if kb_row and kb_row[2] is not None else None

                        cur.execute(job_sql, (org_id, document_id))
                        job_row = cur.fetchone()
                        latest_job = _row_to_job(job_row) if job_row is not None else None
        except psycopg.Error as exc:
            raise StorageQueryError(
                f"Failed querying document status '{document_id}': {exc}"
            ) from exc

        if chunk_count == 0 and latest_job is None:
            return None

        return DocumentStatusSummary(
            document_id=document_id,
            org_id=org_id,
            exists_in_index=(chunk_count > 0),
            active_chunk_count=chunk_count,
            title=kb_title or (latest_job.title if latest_job else None),
            access_level=kb_tier or (latest_job.access_level if latest_job else None),
            latest_job=latest_job,
        )

    def delete_document_with_guard(#	Deletes document chunks after checking that no active ingestion job exists.
        self,
        document_id: str,
        org_id: str,
        *,
        caller: Optional[CallerContext] = None,
    ) -> int:
        """Delete document chunks under advisory lock when zero active jobs exist."""
        _validate_uuid(document_id, "document_id")
        _validate_uuid(org_id, "org_id")

        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(conn, org_id)
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT pg_advisory_xact_lock(hashtext(%s));",
                            (f"{org_id}:{document_id}",),
                        )
                        cur.execute(
                            """
                            SELECT 1 FROM ingestion_jobs
                            WHERE org_id = %s AND document_id = %s
                              AND status IN ('queued', 'processing');
                            """,
                            (org_id, document_id),
                        )
                        if cur.fetchone() is not None:
                            raise JobConflictError(
                                "Cannot delete document while an ingestion job is queued or processing."
                            )

                        if caller is not None:
                            cur.execute(
                                """
                                SELECT MAX(access_level)
                                FROM knowledge_base_articles
                                WHERE org_id = %s AND document_id = %s;
                                """,
                                (org_id, document_id),
                            )
                            tier_row = cur.fetchone()
                            existing_tier = (
                                str(tier_row[0]) if tier_row and tier_row[0] is not None else None
                            )
                            if not caller.can_delete(existing_access_level=existing_tier):
                                raise IngestionValidationError(
                                    "Caller lacks permission for deleting this document tier.",
                                    error_code="FORBIDDEN",
                                )

                        cur.execute(
                            """
                            DELETE FROM knowledge_base_articles
                            WHERE org_id = %s AND document_id = %s;
                            """,
                            (org_id, document_id),
                        )
                        return int(cur.rowcount)
        except (JobConflictError, IngestionValidationError):
            raise
        except psycopg.Error as exc:
            raise StorageQueryError(
                f"Failed deleting document '{document_id}': {exc}"
            ) from exc

    def list_active_job_ids(self) -> FrozenSet[str]:
        """Return all currently queued or processing job IDs across orgs."""
        sql = "SELECT id::text FROM ingestion_jobs WHERE status IN ('queued', 'processing');"
        try:
            with self.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql)
                    return frozenset(str(r[0]) for r in cur.fetchall())
        except psycopg.Error as exc:
            raise StorageQueryError(f"Failed listing active job IDs: {exc}") from exc
