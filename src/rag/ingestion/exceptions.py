"""Exception hierarchy for the M9 independent document ingestion pipeline.

Grounded in:
- docs/plans/09-document-ingestion-plan.md
- docs/specs/SPEC-09-document-ingestion.md (§7.1, §10)
"""

from __future__ import annotations

from typing import Optional


class IngestionError(Exception):
    """Base exception for all document ingestion pipeline errors."""

    default_error_code: str = "INGESTION_ERROR"

    def __init__(self, message: str, *, error_code: Optional[str] = None) -> None:
        super().__init__(message)
        self.error_code: str = error_code or self.default_error_code


class IngestionConfigError(IngestionError):
    """Raised when M9 ingestion configuration or DB settings violate constraints."""

    default_error_code = "INGESTION_CONFIG_ERROR"


class IngestionValidationError(IngestionError):
    """Raised when request inputs, UUIDs, tiers, or metadata fail validation."""

    default_error_code = "VALIDATION_ERROR"


class StagingStorageError(IngestionError):
    """Raised on transient or unexpected staging filesystem failures."""

    default_error_code = "STAGING_STORAGE_ERROR"


class JobConflictError(IngestionError):
    """Raised on concurrent active-document or idempotency payload conflicts."""

    default_error_code = "CONFLICT"


class JobNotFoundError(IngestionError):
    """Raised when a requested job or document is missing for the tenant."""

    default_error_code = "NOT_FOUND"


class JobLeaseLostError(IngestionError):
    """Raised when a worker loses lease ownership prior to atomic finalization."""

    default_error_code = "WORKER_LEASE_EXPIRED"


class PdfExtractionError(IngestionError):
    """Base exception for PDF preflight, parsing, and extraction errors."""

    default_error_code = "CORRUPT_PDF"


class CorruptPdfError(PdfExtractionError):
    """Raised when a PDF stream is malformed, truncated, or unparseable."""

    default_error_code = "CORRUPT_PDF"


class EncryptedPdfError(PdfExtractionError):
    """Raised when a PDF is password-protected or encrypted."""

    default_error_code = "ENCRYPTED_PDF"


class EmptyPdfError(PdfExtractionError):
    """Raised when a PDF has 0 bytes, 0 pages, or zero usable content."""

    default_error_code = "EMPTY_PDF"


class ScannedPdfError(PdfExtractionError):
    """Raised when a PDF is image-only/scanned and requires unavailable OCR."""

    default_error_code = "SCANNED_PDF_UNSUPPORTED"


class PdfLimitError(PdfExtractionError):
    """Raised when a PDF exceeds configured page, character, or table limits."""

    default_error_code = "PAGE_LIMIT_EXCEEDED"
