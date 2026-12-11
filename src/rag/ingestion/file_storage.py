"""Staging filesystem abstraction and local UUID-only PDF staging store.

Stage 2 deliverable grounded in:
- docs/plans/09-document-ingestion-plan.md (§3.2, §6.2)
- docs/specs/SPEC-09-document-ingestion.md (§2.1 FR-04, §6.3, §10 SEC-06)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import os
from pathlib import Path
import time
from typing import AbstractSet, Iterable, Optional, Tuple
import uuid

from src.rag.ingestion.exceptions import (
    IngestionValidationError,
    StagingStorageError,
)
from src.rag.storage.connection import validate_storage_uuid_v4
from src.rag.storage.exceptions import StorageValidationError

DEFAULT_STREAM_CHUNK_SIZE = 65_536  # 64 KiB


def _validate_job_id(job_id: str) -> str:
    try:
        validate_storage_uuid_v4(job_id, field_name="job_id")
    except StorageValidationError as exc:
        raise IngestionValidationError(str(exc)) from exc
    return job_id


class BaseStagingStore(ABC):
    """Protocol-agnostic interface for temporary PDF staging storage."""

    @abstractmethod
    def save_stream(
        self,
        job_id: str,
        chunks: Iterable[bytes],
        *,
        max_file_bytes: int,
    ) -> Tuple[str, str, int]:
        """Atomically persist byte chunks for job_id, enforcing max_file_bytes.

        Returns:
            Tuple of (staging_path_str, sha256_hex, size_bytes).
        """

    def save_bytes(
        self,
        job_id: str,
        data: bytes,
        *,
        max_file_bytes: int,
    ) -> Tuple[str, str, int]:
        """Atomically persist an in-memory byte buffer for job_id."""
        if not isinstance(data, (bytes, bytearray)):
            raise IngestionValidationError("data must be bytes")
        mv = memoryview(data)
        chunk_iter = (
            bytes(mv[i : i + DEFAULT_STREAM_CHUNK_SIZE])
            for i in range(0, len(mv), DEFAULT_STREAM_CHUNK_SIZE)
        )
        return self.save_stream(job_id, chunk_iter, max_file_bytes=max_file_bytes)

    @abstractmethod
    def open_path(self, job_id: str) -> Path:
        """Resolve and verify an existing staged PDF path for job_id."""

    @abstractmethod
    def exists(self, job_id: str) -> bool:
        """Return True if staged PDF exists for job_id."""

    @abstractmethod
    def delete(self, job_id: str) -> bool:
        """Delete staged PDF for job_id if present. Returns True if unlinked."""

    @abstractmethod
    def cleanup_orphans(
        self,
        *,
        active_job_ids: Optional[AbstractSet[str]] = None,
        staging_ttl_seconds: int = 86_400,
        part_ttl_seconds: int = 3_600,
    ) -> int:
        """Sweep expired .part files and non-active orphan .pdf files."""

    @abstractmethod
    def check_writable(self) -> bool:
        """Verify staging storage is writable without leaving leftover probe files."""


class LocalStagingStore(BaseStagingStore):
    """Local disk staging store enforcing UUID-only filenames and 0600 permissions."""

    def __init__(self, staging_dir: str | Path) -> None:
        if not isinstance(staging_dir, (str, Path)) or not str(staging_dir).strip():
            raise StagingStorageError("staging_dir must be a non-empty path")
        root = Path(staging_dir).expanduser().resolve()
        try:
            root.mkdir(parents=True, exist_ok=True)
            os.chmod(root, 0o700)
        except OSError as exc:
            raise StagingStorageError(
                f"Failed to initialize staging directory: {exc}"
            ) from exc
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def _safe_path(self, filename: str) -> Path:
        candidate = (self._root / filename).resolve()
        if candidate.parent != self._root:
            raise IngestionValidationError("Resolved staging path escapes root directory")
        return candidate

    def _final_path(self, job_id: str) -> Path:
        valid_id = _validate_job_id(job_id)
        return self._safe_path(f"{valid_id}.pdf")

    def _part_path(self, job_id: str) -> Path:
        valid_id = _validate_job_id(job_id)
        return self._safe_path(f".{valid_id}.part")

    def save_stream(
        self,
        job_id: str,
        chunks: Iterable[bytes],
        *,
        max_file_bytes: int,
    ) -> Tuple[str, str, int]:
        if isinstance(max_file_bytes, bool) or max_file_bytes <= 0:
            raise IngestionValidationError("max_file_bytes must be > 0")

        part_path = self._part_path(job_id)
        final_path = self._final_path(job_id)
        hasher = hashlib.sha256()
        total_bytes = 0

        try:
            fd = os.open(part_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.chmod(part_path, 0o600)
                with os.fdopen(fd, "wb") as handle:
                    for chunk in chunks:
                        if not chunk:
                            continue
                        total_bytes += len(chunk)
                        if total_bytes > max_file_bytes:
                            raise IngestionValidationError(
                                f"Uploaded PDF exceeds maximum allowed size of {max_file_bytes} bytes.",
                                error_code="PAYLOAD_TOO_LARGE",
                            )
                        hasher.update(chunk)
                        handle.write(chunk)
                    handle.flush()
                    os.fsync(handle.fileno())
            except Exception:
                # fdopen closes fd on context exit; clean .part before re-raising
                raise

            if total_bytes == 0:
                raise IngestionValidationError(
                    "Uploaded PDF file is empty (0 bytes).",
                    error_code="EMPTY_PDF",
                )

            os.replace(part_path, final_path)
            os.chmod(final_path, 0o600)
            return str(final_path), hasher.hexdigest(), total_bytes
        except IngestionValidationError:
            part_path.unlink(missing_ok=True)
            raise
        except OSError as exc:
            part_path.unlink(missing_ok=True)
            raise StagingStorageError(f"Failed writing staged PDF: {exc}") from exc

    def open_path(self, job_id: str) -> Path:
        final_path = self._final_path(job_id)
        if not final_path.is_file():
            raise StagingStorageError(
                f"Staged PDF missing for job '{job_id}'.",
                error_code="MISSING_STAGED_FILE",
            )
        return final_path

    def exists(self, job_id: str) -> bool:
        return self._final_path(job_id).is_file()

    def delete(self, job_id: str) -> bool:
        final_path = self._final_path(job_id)
        part_path = self._part_path(job_id)
        part_path.unlink(missing_ok=True)
        try:
            final_path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise StagingStorageError(f"Failed deleting staged PDF: {exc}") from exc

    def cleanup_orphans(
        self,
        *,
        active_job_ids: Optional[AbstractSet[str]] = None,
        staging_ttl_seconds: int = 86_400,
        part_ttl_seconds: int = 3_600,
    ) -> int:
        now = time.time()
        active_set = active_job_ids or frozenset()
        removed = 0

        try:
            entries = list(self._root.iterdir())
        except OSError as exc:
            raise StagingStorageError(f"Failed scanning staging directory: {exc}") from exc

        for entry in entries:
            if not entry.is_file():
                continue
            try:
                mtime = entry.stat().st_mtime
            except FileNotFoundError:
                continue

            age = now - mtime
            name = entry.name
            if name.startswith(".") and name.endswith(".part"):
                if age > part_ttl_seconds:
                    entry.unlink(missing_ok=True)
                    removed += 1
            elif name.endswith(".pdf"):
                stem = entry.stem
                if stem in active_set:
                    continue
                if age > staging_ttl_seconds:
                    entry.unlink(missing_ok=True)
                    removed += 1

        return removed

    def check_writable(self) -> bool:
        probe = self._root / f".probe-{uuid.uuid4()}.tmp"
        try:
            fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)
            probe.unlink(missing_ok=True)
            return True
        except OSError:
            probe.unlink(missing_ok=True)
            return False
