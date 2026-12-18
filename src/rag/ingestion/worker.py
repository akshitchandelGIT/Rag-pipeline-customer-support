"""Standalone background ingestion worker process (`python -m src.rag.ingestion.worker`).

Stage 4 deliverable grounded in:
- docs/plans/09-document-ingestion-plan.md (§4.2)
- docs/specs/SPEC-09-document-ingestion.md (§2.1 FR-03, FR-04, §6.1–§6.3, §9 Option A)
"""

from __future__ import annotations

from dataclasses import replace
import logging
import os
import signal
import socket
import sys
import threading
import time
from typing import Optional

from psycopg_pool import ConnectionPool

from src.rag.embeddings.client import (
    BaseEmbeddingClient,
    SentenceTransformerEmbeddingClient,
)
from src.rag.embeddings.models import EmbeddingError
from src.rag.ingestion.exceptions import (
    IngestionConfigError,
    IngestionError,
    IngestionValidationError,
    JobLeaseLostError,
    PdfExtractionError,
    StagingStorageError,
)
from src.rag.ingestion.file_storage import BaseStagingStore, LocalStagingStore
from src.rag.ingestion.jobs import IngestionJobRepository, sanitize_error_message
from src.rag.ingestion.models import (
    IngestionConfig,
    IngestionJob,
    NON_RETRYABLE_ERROR_CODES,
    load_ingestion_storage_config,
)
from src.rag.ingestion.pdf_extractor import BasePdfExtractor, PdfPlumberExtractor
from src.rag.ingestion.pipeline import DocumentIngestionPipeline
from src.rag.storage.connection import create_connection_pool
from src.rag.storage.exceptions import (
    StorageConnectionError,
    StorageError,
    StorageQueryError,
)
from src.rag.storage.models import StorageConfig
from src.rag.storage.store import PgVectorStore

logger = logging.getLogger(__name__)

DEFAULT_STALE_RECOVERY_INTERVAL_SECONDS = 60.0


def _default_worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"[:128]


class IngestionWorker:
    """Single-responsibility background worker executing durable PDF ingestion jobs."""

    def __init__(
        self,
        *,
        config: Optional[IngestionConfig] = None,
        storage_config: Optional[StorageConfig] = None,
        pool: Optional[ConnectionPool] = None,
        repo: Optional[IngestionJobRepository] = None,
        store: Optional[PgVectorStore] = None,
        staging_store: Optional[BaseStagingStore] = None,
        extractor: Optional[BasePdfExtractor] = None,
        embedding_client: Optional[BaseEmbeddingClient] = None,
        worker_id: Optional[str] = None,
        stale_recovery_interval_seconds: float = DEFAULT_STALE_RECOVERY_INTERVAL_SECONDS,
    ) -> None:
        self.config = config or IngestionConfig.from_env()
        self.worker_id = (worker_id or _default_worker_id()).strip()
        if not self.worker_id:
            raise IngestionConfigError("worker_id must not be empty")

        if pool is not None:
            self._shared_pool: Optional[ConnectionPool] = pool
            self._owns_pool = False
            resolved_storage_cfg = storage_config or load_ingestion_storage_config()
        else:
            raw_cfg = storage_config or load_ingestion_storage_config()
            if raw_cfg.max_connections < 3:
                raw_cfg = replace(raw_cfg, max_connections=3)
            resolved_storage_cfg = raw_cfg
            self._shared_pool = (
                None if (repo is not None and store is not None) else create_connection_pool(resolved_storage_cfg)
            )
            self._owns_pool = self._shared_pool is not None

        self.repo = repo or IngestionJobRepository(
            config=resolved_storage_cfg, pool=self._shared_pool
        )
        self.store = store or PgVectorStore(
            config=resolved_storage_cfg,
            pool=self._shared_pool,
            allow_non_v4_identifiers=True,
        )
        self.staging_store = staging_store or LocalStagingStore(self.config.staging_dir)
        self.embedding_client = embedding_client or SentenceTransformerEmbeddingClient(
            local_files_only=self.config.local_files_only
        )
        self.extractor = extractor or PdfPlumberExtractor(self.config)
        self.pipeline = DocumentIngestionPipeline(
            embedding_client=self.embedding_client,
            store=self.store,
            extractor=self.extractor,
            config=self.config,
        )
        self.stale_recovery_interval_seconds = float(stale_recovery_interval_seconds)
        self._last_recovery_at: float = 0.0

    def close(self) -> None:
        """Release model weights, store, repo, and owned connection pool cleanly."""
        if hasattr(self.embedding_client, "unload_model"):
            try:
                self.embedding_client.unload_model()
            except Exception as exc:
                logger.warning("Error unloading embedding model: %s", exc)
        try:
            self.store.close()
        finally:
            try:
                self.repo.close()
            finally:
                if self._shared_pool is not None and self._owns_pool:
                    try:
                        self._shared_pool.close()
                    except Exception as exc:
                        logger.warning("Error closing shared worker pool: %s", exc)
                    finally:
                        self._shared_pool = None

    def _record_failure_resilient(
        self,
        job: IngestionJob,
        *,
        error_code: str,
        error_message: str,
        retryable: bool,
    ) -> str:
        """Persist failure/retry state with short retries; preserve file on DB outage."""
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                updated, new_status = self.repo.fail_or_retry_job(
                    job_id=job.id,
                    org_id=job.org_id,
                    worker_id=self.worker_id,
                    error_code=error_code,
                    error_message=error_message,
                    retryable=retryable,
                    retry_base_seconds=self.config.retry_base_seconds,
                )
                if updated and new_status == "failed":
                    self.staging_store.delete(job.id)
                return new_status
            except (StorageConnectionError, StorageQueryError) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.05)

        logger.error(
            "Unable to record failure for job %s due to storage outage (%s); "
            "preserving staged PDF for lease recovery.",
            job.id,
            type(last_exc).__name__ if last_exc else "unknown",
        )
        return "db_error"

    def process_job(self, job: IngestionJob) -> str:#Performs the actual PDF processing.
        """Execute one claimed job with heartbeat thread and single-tx finalization."""
        stop_hb = threading.Event()

        def _hb_loop() -> None:
            while not stop_hb.wait(self.config.heartbeat_interval_seconds):
                try:
                    ok = self.repo.heartbeat_job(job.id, job.org_id, self.worker_id)
                    if not ok:
                        break
                except Exception as exc:
                    logger.warning("Heartbeat failed for job %s: %s", job.id, exc)

        hb_thread = threading.Thread(
            target=_hb_loop,
            name=f"hb-{job.id[:8]}",
            daemon=True,
        )
        hb_thread.start()

        def _stop_hb() -> None:
            if not stop_hb.is_set():
                stop_hb.set()
                hb_thread.join(timeout=5.0)

        try:
            staged_path = self.staging_store.open_path(job.id)
            extracted = self.pipeline.extractor.extract(staged_path)
            resolved_source = job.source or f"pdf_upload:{job.original_filename}"
            chunks, _tables = self.pipeline.build_chunks(
                extracted,
                document_id=job.document_id,
                org_id=job.org_id,
                access_level=job.access_level,
                title=job.title,
                category=job.category,
                source=resolved_source,
            )
            embedded = self.pipeline.embedding_pipeline.embed_chunks(chunks)

            # Stop heartbeat before opening single-transaction finalization
            _stop_hb()

            committed = self.repo.finalize_job_completion(
                job_id=job.id,
                org_id=job.org_id,
                worker_id=self.worker_id,
                document_id=job.document_id,
                embedded_chunks=embedded,
                store=self.store,
                page_count=extracted.page_count,
            )
            if committed:
                self.staging_store.delete(job.id)
                return "completed"
            return "lease_lost"

        except JobLeaseLostError as exc:
            _stop_hb()
            logger.warning("Aborting stale worker commit for job %s: %s", job.id, exc)
            return "lease_lost"

        except PdfExtractionError as exc:
            _stop_hb()
            return self._record_failure_resilient(#Records job failure or retry information.
                job,
                error_code=exc.error_code,
                error_message=str(exc),
                retryable=False,
            )

        except IngestionValidationError as exc:
            _stop_hb()
            return self._record_failure_resilient(
                job,
                error_code=exc.error_code,
                error_message=str(exc),
                retryable=False,
            )

        except StagingStorageError as exc:
            _stop_hb()
            is_retryable = exc.error_code not in NON_RETRYABLE_ERROR_CODES
            return self._record_failure_resilient(
                job,
                error_code=exc.error_code,
                error_message=str(exc),
                retryable=is_retryable,
            )

        except (StorageConnectionError, StorageQueryError) as exc:
            _stop_hb()
            return self._record_failure_resilient(
                job,
                error_code="TRANSIENT_STORAGE_ERROR",
                error_message=str(exc),
                retryable=True,
            )

        except (StorageError, EmbeddingError, IngestionError, Exception) as exc:
            _stop_hb()
            logger.exception("Unexpected error processing job %s", job.id)
            return self._record_failure_resilient(
                job,
                error_code="WORKER_PROCESSING_ERROR",
                error_message=str(exc),
                retryable=True,
            )

        finally:
            _stop_hb()

    def maybe_run_maintenance(self, *, force: bool = False) -> Tuple[int, int, int]:#Recovers stuck jobs and cleans up unnecessary temporary files.
        """Run stale-job lease recovery and DB-checked staging orphan cleanup."""
        now = time.monotonic()
        if not force and (now - self._last_recovery_at) < self.stale_recovery_interval_seconds:
            return 0, 0, 0
        self._last_recovery_at = now
        requeued, failed = self.repo.recover_stale_jobs(
            lease_timeout_seconds=self.config.lease_timeout_seconds,
            staging_store=self.staging_store,
        )
        orphans = 0
        try:
            active_ids = self.repo.list_active_job_ids()
            orphans = self.staging_store.cleanup_orphans(
                active_job_ids=active_ids,
                staging_ttl_seconds=self.config.staging_ttl_seconds,
                part_ttl_seconds=self.config.part_ttl_seconds,
            )
        except Exception as exc:
            logger.warning("Orphan staging cleanup skipped: %s", exc)
        return requeued, failed, orphans

    def run_once(self) -> Optional[str]:#Picks one available job and processes it.
        """Perform periodic recovery, claim one ready job, and process it."""
        self.maybe_run_maintenance(force=False)
        job = self.repo.claim_next_job(self.worker_id)
        if job is None:
            return None
        return self.process_job(job)

    def run_forever(self, stop_event: Optional[threading.Event] = None) -> None:#Continuously checks for new jobs and processes them.
        """Poll and process ingestion jobs until stop_event is signaled."""
        stop = stop_event or threading.Event()
        if hasattr(self.embedding_client, "load_model"):
            self.embedding_client.load_model()

        # Run immediate recovery on worker boot before claiming new work
        self.maybe_run_maintenance(force=True)
        logger.info(
            "Ingestion worker started (worker_id=%s, poll_interval=%.2fs, local_files_only=%s).",
            self.worker_id,
            self.config.poll_interval_seconds,
            self.config.local_files_only,
        )

        while not stop.is_set():
            try:
                outcome = self.run_once()
            except Exception as exc:
                logger.warning("Worker poll cycle failed: %s", exc)
                outcome = None
            if outcome is None and not stop.is_set():
                stop.wait(self.config.poll_interval_seconds)


def run_worker(#Starts the worker and handles shutdown signals.
    worker: IngestionWorker,
    *,
    stop_event: Optional[threading.Event] = None,
) -> int:
    """Run IngestionWorker with SIGINT/SIGTERM handlers and guaranteed cleanup."""
    stop = stop_event or threading.Event()

    if threading.current_thread() is threading.main_thread():
        def _handle_signal(_signum: int, _frame: object) -> None:
            logger.info("Shutdown signal received; draining active job.")
            stop.set()

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        worker.run_forever(stop_event=stop)
        return 0
    finally:
        worker.close()#Releases resources when the worker stops.


def main() -> int:#Entry point for running the worker from the command line.
    """CLI entrypoint for `python -m src.rag.ingestion.worker`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        worker = IngestionWorker()
        return run_worker(worker)
    except Exception as exc:
        logger.critical(
            "Ingestion worker startup/runtime failed (%s): %s",
            type(exc).__name__,
            sanitize_error_message(str(exc)),
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
