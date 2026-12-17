"""Immutable models, configuration, caller context, and DB helpers for M9 ingestion.

Stage 1 deliverable grounded in:
- docs/plans/09-document-ingestion-plan.md
- docs/specs/SPEC-09-document-ingestion.md (§3.2, §3.3, §4.2, §5.2, §6.2)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import os
import re
from typing import Any, FrozenSet, Optional, Tuple

from src.rag.chunking.models import VALID_ACCESS_LEVELS
from src.rag.ingestion.exceptions import (
    IngestionConfigError,
    IngestionValidationError,
)
from src.rag.storage.connection import validate_canonical_uuid
from src.rag.storage.exceptions import StorageConfigError, StorageValidationError
from src.rag.storage.models import StorageConfig

# -----------------------------------------------------------------------------
# Locked Defaults & Controlled Vocabularies (SPEC-09 §3.2, §4.2, §6.2)
# -----------------------------------------------------------------------------

DEFAULT_STAGING_DIR = "./var/rag_ingestion_staging"
DEFAULT_MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MiB (26,214,400 bytes)
HARD_MAX_FILE_BYTES = 100 * 1024 * 1024  # 100 MiB
DEFAULT_MAX_PDF_PAGES = 200
HARD_MAX_PDF_PAGES = 2000
DEFAULT_MAX_EXTRACTED_CHARS = 2_000_000
HARD_MAX_EXTRACTED_CHARS = 20_000_000
DEFAULT_MAX_TABLES_PER_DOC = 200
HARD_MAX_TABLES_PER_DOC = 1000
DEFAULT_MIN_TEXT_CHARS = 20
DEFAULT_PROSE_CEILING_TOKENS = 180
DEFAULT_PROSE_ZONE2_TOKENS = 220
DEFAULT_EMBED_MAX_TOKENS = 256
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_RETRY_BASE_SECONDS = 15.0
DEFAULT_POLL_INTERVAL_SECONDS = 1.0
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 30.0
DEFAULT_LEASE_TIMEOUT_SECONDS = 300.0
DEFAULT_STAGING_TTL_SECONDS = 86_400
DEFAULT_PART_TTL_SECONDS = 3_600
DEFAULT_LOCAL_FILES_ONLY = True
DEFAULT_STRUCTURE_AWARE_V2 = False
DEFAULT_PROSE_OVERLAP_TOKENS = 0
DEFAULT_LEVEL2_PROSE_WINDOW_TOKENS: Optional[int] = None

DEFAULT_INGESTION_POSTGRES_HOST = "localhost"
DEFAULT_INGESTION_POSTGRES_PORT = 5435
DEFAULT_INGESTION_POSTGRES_DB = "rag_ingestion_db"
DEFAULT_INGESTION_POSTGRES_USER = "postgres"
DEFAULT_INGESTION_POSTGRES_PASSWORD = "postgres"
DEFAULT_INGESTION_MIN_CONNECTIONS = 1
DEFAULT_INGESTION_MAX_CONNECTIONS = 10
DEFAULT_INGESTION_TIMEOUT_SECONDS = 5.0

VALID_JOB_STATUSES = frozenset({"queued", "processing", "completed", "failed"})
TERMINAL_JOB_STATUSES = frozenset({"completed", "failed"})
NON_RETRYABLE_ERROR_CODES = frozenset(
    {
        "VALIDATION_ERROR",
        "CORRUPT_PDF",
        "EMPTY_PDF",
        "ENCRYPTED_PDF",
        "SCANNED_PDF_UNSUPPORTED",
        "PAGE_LIMIT_EXCEEDED",
        "EXTRACTED_TEXT_LIMIT_EXCEEDED",
        "TABLE_LIMIT_EXCEEDED",
        "MISSING_STAGED_FILE",
    }
)
VALID_DETECTION_STRATEGIES = frozenset({"lines", "text"})

_SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}\Z", re.IGNORECASE)


# -----------------------------------------------------------------------------
# Validation & Environment Parsing Helpers
# -----------------------------------------------------------------------------


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise IngestionConfigError(f"{field_name} must be a non-empty string")
    return value.strip()


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise IngestionConfigError(
            f"{field_name} must be a boolean, got {type(value).__name__}"
        )
    return value


def _require_int_range(
    value: Any,
    field_name: str,
    *,
    minimum: int,
    maximum: Optional[int] = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise IngestionConfigError(
            f"{field_name} must be an integer >= {minimum}, got {value!r}"
        )
    if maximum is not None and value > maximum:
        raise IngestionConfigError(
            f"{field_name} must be <= {maximum}, got {value!r}"
        )
    return value


def _require_positive_float(
    value: Any, field_name: str, *, greater_than: float = 0.0
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IngestionConfigError(
            f"{field_name} must be a finite number, got {value!r}"
        )
    fval = float(value)
    if not math.isfinite(fval) or fval <= greater_than:
        raise IngestionConfigError(
            f"{field_name} must be a finite number > {greater_than}, got {value!r}"
        )
    return fval


def _parse_env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise IngestionConfigError(
        f"Invalid {name} value {raw!r}: expected boolean ('true'/'false')"
    )


def _parse_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise IngestionConfigError(
            f"Invalid {name} value {raw!r}: must be integer"
        ) from exc


def _parse_env_optional_int(name: str, default: Optional[int]) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise IngestionConfigError(
            f"Invalid {name} value {raw!r}: must be integer"
        ) from exc


def _parse_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise IngestionConfigError(
            f"Invalid {name} value {raw!r}: must be float"
        ) from exc


def _validate_canonical_uuid_input(value: str, field_name: str) -> str:
    try:
        validate_canonical_uuid(value, field_name=field_name)
    except StorageValidationError as exc:
        raise IngestionValidationError(str(exc)) from exc
    return value


def _validate_access_level(value: str, field_name: str = "access_level") -> str:
    if not isinstance(value, str) or value not in VALID_ACCESS_LEVELS:
        raise IngestionValidationError(
            f"Invalid {field_name} {value!r}; must be one of {sorted(VALID_ACCESS_LEVELS)}"
        )
    return value


# -----------------------------------------------------------------------------
# Isolated Ingestion Database Config Builder (SPEC-09 §3.2 C)
# -----------------------------------------------------------------------------


def load_ingestion_storage_config() -> StorageConfig:
    """Build an isolated M6 StorageConfig exclusively from RAG_INGESTION_* env vars.

    Defaults to 127.0.0.1/localhost port 5435 and database 'rag_ingestion_db' so
    local M9 development and tests never touch M7's 5434/rag_storage_db container.
    Never reads RAG_POSTGRES_* or RAG_DATABASE_URL.
    """
    url = os.environ.get("RAG_INGESTION_DATABASE_URL")
    if url is not None and url.strip():
        try:
            return StorageConfig(database_url=url.strip())
        except StorageConfigError as exc:
            raise IngestionConfigError(str(exc)) from exc

    host = os.environ.get("RAG_INGESTION_POSTGRES_HOST", DEFAULT_INGESTION_POSTGRES_HOST)
    port = _parse_env_int("RAG_INGESTION_POSTGRES_PORT", DEFAULT_INGESTION_POSTGRES_PORT)
    database = os.environ.get("RAG_INGESTION_POSTGRES_DB", DEFAULT_INGESTION_POSTGRES_DB)
    user = os.environ.get("RAG_INGESTION_POSTGRES_USER", DEFAULT_INGESTION_POSTGRES_USER)
    password = os.environ.get(
        "RAG_INGESTION_POSTGRES_PASSWORD", DEFAULT_INGESTION_POSTGRES_PASSWORD
    )
    min_conn = _parse_env_int(
        "RAG_INGESTION_POSTGRES_MIN_CONNECTIONS", DEFAULT_INGESTION_MIN_CONNECTIONS
    )
    max_conn = _parse_env_int(
        "RAG_INGESTION_POSTGRES_MAX_CONNECTIONS", DEFAULT_INGESTION_MAX_CONNECTIONS
    )
    timeout = _parse_env_float(
        "RAG_INGESTION_POSTGRES_TIMEOUT_SECONDS", DEFAULT_INGESTION_TIMEOUT_SECONDS
    )

    try:
        return StorageConfig(
            host=host,
            port=port,
            database=database,
            user=user,
            password=password,
            min_connections=min_conn,
            max_connections=max_conn,
            connection_timeout_seconds=timeout,
        )
    except StorageConfigError as exc:
        raise IngestionConfigError(str(exc)) from exc


# -----------------------------------------------------------------------------
# Ingestion Configuration Dataclass (SPEC-09 §3.2 A)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class IngestionConfig:
    """Immutable runtime configuration for M9 PDF ingestion, chunking, and worker."""

    staging_dir: str = DEFAULT_STAGING_DIR
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES
    max_extracted_chars: int = DEFAULT_MAX_EXTRACTED_CHARS
    max_tables_per_doc: int = DEFAULT_MAX_TABLES_PER_DOC
    min_text_chars: int = DEFAULT_MIN_TEXT_CHARS
    prose_ceiling_tokens: int = DEFAULT_PROSE_CEILING_TOKENS
    prose_zone2_tokens: int = DEFAULT_PROSE_ZONE2_TOKENS
    embed_max_tokens: int = DEFAULT_EMBED_MAX_TOKENS
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    lease_timeout_seconds: float = DEFAULT_LEASE_TIMEOUT_SECONDS
    staging_ttl_seconds: int = DEFAULT_STAGING_TTL_SECONDS
    part_ttl_seconds: int = DEFAULT_PART_TTL_SECONDS
    local_files_only: bool = DEFAULT_LOCAL_FILES_ONLY
    structure_aware_v2: bool = DEFAULT_STRUCTURE_AWARE_V2
    prose_overlap_tokens: int = DEFAULT_PROSE_OVERLAP_TOKENS
    level2_window_tokens: Optional[int] = DEFAULT_LEVEL2_PROSE_WINDOW_TOKENS

    def __post_init__(self) -> None:
        cleaned_dir = _require_non_empty_str(self.staging_dir, "staging_dir")
        object.__setattr__(self, "staging_dir", cleaned_dir)

        _require_int_range(
            self.max_file_bytes,
            "max_file_bytes",
            minimum=1,
            maximum=HARD_MAX_FILE_BYTES,
        )
        _require_int_range(
            self.max_pdf_pages,
            "max_pdf_pages",
            minimum=1,
            maximum=HARD_MAX_PDF_PAGES,
        )
        _require_int_range(
            self.max_extracted_chars,
            "max_extracted_chars",
            minimum=1000,
            maximum=HARD_MAX_EXTRACTED_CHARS,
        )
        _require_int_range(
            self.max_tables_per_doc,
            "max_tables_per_doc",
            minimum=1,
            maximum=HARD_MAX_TABLES_PER_DOC,
        )
        _require_int_range(self.min_text_chars, "min_text_chars", minimum=1)
        _require_int_range(
            self.embed_max_tokens, "embed_max_tokens", minimum=16, maximum=256
        )
        _require_int_range(
            self.prose_ceiling_tokens,
            "prose_ceiling_tokens",
            minimum=1,
            maximum=self.embed_max_tokens,
        )
        _require_int_range(
            self.prose_zone2_tokens,
            "prose_zone2_tokens",
            minimum=self.prose_ceiling_tokens,
        )
        _require_int_range(self.max_attempts, "max_attempts", minimum=1, maximum=10)

        object.__setattr__(
            self,
            "retry_base_seconds",
            _require_positive_float(self.retry_base_seconds, "retry_base_seconds"),
        )
        object.__setattr__(
            self,
            "poll_interval_seconds",
            _require_positive_float(self.poll_interval_seconds, "poll_interval_seconds"),
        )
        hb = _require_positive_float(
            self.heartbeat_interval_seconds, "heartbeat_interval_seconds"
        )
        object.__setattr__(self, "heartbeat_interval_seconds", hb)
        object.__setattr__(
            self,
            "lease_timeout_seconds",
            _require_positive_float(
                self.lease_timeout_seconds,
                "lease_timeout_seconds",
                greater_than=hb,
            ),
        )
        _require_int_range(self.staging_ttl_seconds, "staging_ttl_seconds", minimum=60)
        _require_int_range(self.part_ttl_seconds, "part_ttl_seconds", minimum=60)
        _require_bool(self.local_files_only, "local_files_only")
        _require_bool(self.structure_aware_v2, "structure_aware_v2")
        if self.level2_window_tokens is not None:
            _require_int_range(
                self.level2_window_tokens,
                "level2_window_tokens",
                minimum=64,
                maximum=self.embed_max_tokens,
            )
        active_window = (
            self.level2_window_tokens
            if self.level2_window_tokens is not None
            else self.embed_max_tokens
        )
        _require_int_range(
            self.prose_overlap_tokens,
            "prose_overlap_tokens",
            minimum=0,
            maximum=min(128, max(0, active_window - 33)),
        )

    @classmethod
    def from_env(cls) -> IngestionConfig:
        """Build IngestionConfig from RAG_INGESTION_* environment variables."""
        return cls(
            staging_dir=os.environ.get("RAG_INGESTION_STAGING_DIR", DEFAULT_STAGING_DIR),
            max_file_bytes=_parse_env_int(
                "RAG_INGESTION_MAX_FILE_BYTES", DEFAULT_MAX_FILE_BYTES
            ),
            max_pdf_pages=_parse_env_int(
                "RAG_INGESTION_MAX_PDF_PAGES", DEFAULT_MAX_PDF_PAGES
            ),
            max_extracted_chars=_parse_env_int(
                "RAG_INGESTION_MAX_EXTRACTED_CHARS", DEFAULT_MAX_EXTRACTED_CHARS
            ),
            max_tables_per_doc=_parse_env_int(
                "RAG_INGESTION_MAX_TABLES_PER_DOC", DEFAULT_MAX_TABLES_PER_DOC
            ),
            min_text_chars=_parse_env_int(
                "RAG_INGESTION_MIN_TEXT_CHARS", DEFAULT_MIN_TEXT_CHARS
            ),
            prose_ceiling_tokens=_parse_env_int(
                "RAG_INGESTION_PROSE_CEILING_TOKENS", DEFAULT_PROSE_CEILING_TOKENS
            ),
            prose_zone2_tokens=_parse_env_int(
                "RAG_INGESTION_PROSE_ZONE2_TOKENS", DEFAULT_PROSE_ZONE2_TOKENS
            ),
            embed_max_tokens=_parse_env_int(
                "RAG_INGESTION_EMBED_MAX_TOKENS", DEFAULT_EMBED_MAX_TOKENS
            ),
            max_attempts=_parse_env_int(
                "RAG_INGESTION_MAX_ATTEMPTS", DEFAULT_MAX_ATTEMPTS
            ),
            retry_base_seconds=_parse_env_float(
                "RAG_INGESTION_RETRY_BASE_SECONDS", DEFAULT_RETRY_BASE_SECONDS
            ),
            poll_interval_seconds=_parse_env_float(
                "RAG_INGESTION_POLL_INTERVAL_SECONDS", DEFAULT_POLL_INTERVAL_SECONDS
            ),
            heartbeat_interval_seconds=_parse_env_float(
                "RAG_INGESTION_HEARTBEAT_INTERVAL_SECONDS",
                DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
            ),
            lease_timeout_seconds=_parse_env_float(
                "RAG_INGESTION_LEASE_TIMEOUT_SECONDS", DEFAULT_LEASE_TIMEOUT_SECONDS
            ),
            staging_ttl_seconds=_parse_env_int(
                "RAG_INGESTION_STAGING_TTL_SECONDS", DEFAULT_STAGING_TTL_SECONDS
            ),
            part_ttl_seconds=_parse_env_int(
                "RAG_INGESTION_PART_TTL_SECONDS", DEFAULT_PART_TTL_SECONDS
            ),
            local_files_only=_parse_env_bool(
                "RAG_INGESTION_LOCAL_FILES_ONLY", DEFAULT_LOCAL_FILES_ONLY
            ),
            structure_aware_v2=_parse_env_bool(
                "RAG_INGESTION_STRUCTURE_AWARE_V2", DEFAULT_STRUCTURE_AWARE_V2
            ),
            prose_overlap_tokens=_parse_env_int(
                "RAG_INGESTION_PROSE_OVERLAP_TOKENS", DEFAULT_PROSE_OVERLAP_TOKENS
            ),
            level2_window_tokens=_parse_env_optional_int(
                "RAG_INGESTION_LEVEL2_WINDOW_TOKENS", DEFAULT_LEVEL2_PROSE_WINDOW_TOKENS
            ),
        )


# -----------------------------------------------------------------------------
# Trusted Caller Context & Permission Evaluation (SPEC-09 §4.2)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class CallerContext:
    """Verified multi-tenant caller context derived solely from trusted headers."""

    org_id: str
    permissions: FrozenSet[str]
    authorized_tiers: Optional[Tuple[str, ...]] = None
    actor_id: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_canonical_uuid_input(self.org_id, "org_id")
        if self.actor_id is not None:
            _validate_canonical_uuid_input(self.actor_id, "actor_id")

        if not isinstance(self.permissions, (frozenset, set, list, tuple)):
            raise IngestionValidationError("permissions must be a collection of strings")

        cleaned_perms = frozenset(
            p.strip() for p in self.permissions if isinstance(p, str) and p.strip()
        )
        if not cleaned_perms:
            raise IngestionValidationError(
                "permissions must contain at least one non-empty permission token"
            )
        object.__setattr__(self, "permissions", cleaned_perms)

        if self.authorized_tiers is not None:
            if not isinstance(self.authorized_tiers, (list, tuple, set, frozenset)):
                raise IngestionValidationError(
                    "authorized_tiers must be a sequence of valid access levels"
                )
            deduped_tiers: list[str] = []
            for tier in self.authorized_tiers:
                _validate_access_level(tier, "authorized_tiers")
                if tier not in deduped_tiers:
                    deduped_tiers.append(tier)
            if not deduped_tiers:
                raise IngestionValidationError(
                    "authorized_tiers cannot be empty when explicitly supplied"
                )
            object.__setattr__(self, "authorized_tiers", tuple(deduped_tiers))

    def _has_wildcard_or_global_write(self) -> bool:
        return "*" in self.permissions or "kb.write" in self.permissions

    def is_tier_allowed(self, access_level: str) -> bool:
        """Return True if optional X-Authorized-Tiers permits the given tier."""
        _validate_access_level(access_level, "access_level")
        if self.authorized_tiers is None:
            return True
        return access_level in self.authorized_tiers

    def can_write(
        self,
        access_level: str,
        *,
        existing_access_level: Optional[str] = None,
    ) -> bool:
        """Verify caller permission and optional tier boundary for upload/replacement."""
        _validate_access_level(access_level, "access_level")
        if not self.is_tier_allowed(access_level):
            return False

        has_target_perm = (
            self._has_wildcard_or_global_write()
            or f"kb.write:{access_level}" in self.permissions
        )
        if not has_target_perm:
            return False

        if existing_access_level is not None:
            _validate_access_level(existing_access_level, "existing_access_level")
            if not self.is_tier_allowed(existing_access_level):
                return False
            if not (
                self._has_wildcard_or_global_write()
                or f"kb.write:{existing_access_level}" in self.permissions
            ):
                return False
        return True

    def can_read(self, access_level: str) -> bool:
        """Verify caller permission and optional tier boundary for job/doc reads."""
        _validate_access_level(access_level, "access_level")
        if not self.is_tier_allowed(access_level):
            return False
        return (
            self._has_wildcard_or_global_write()
            or "kb.delete" in self.permissions
            or f"kb.read:{access_level}" in self.permissions
        )

    def can_delete(self, existing_access_level: Optional[str] = None) -> bool:
        """Verify caller permission and optional tier boundary for document deletion."""
        if not (self._has_wildcard_or_global_write() or "kb.delete" in self.permissions):
            return False
        if existing_access_level is not None:
            _validate_access_level(existing_access_level, "existing_access_level")
            if not self.is_tier_allowed(existing_access_level):
                return False
        return True


# -----------------------------------------------------------------------------
# Spatial Extraction, Normalized Table & Job Models (SPEC-09 §3.3, §5.2)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractedProseBlock:
    """Spatial non-table prose block preserving PDF coordinates and heading context."""

    page_number: int
    y_top: float
    x_left: float
    block_seq: int
    section_heading: str
    text: str

    def __post_init__(self) -> None:
        if isinstance(self.page_number, bool) or self.page_number < 1:
            raise IngestionValidationError("page_number must be >= 1")
        if isinstance(self.block_seq, bool) or self.block_seq < 0:
            raise IngestionValidationError("block_seq must be >= 0")
        object.__setattr__(self, "y_top", round(float(self.y_top), 1))
        object.__setattr__(self, "x_left", round(float(self.x_left), 1))
        if not isinstance(self.section_heading, str) or not self.section_heading.strip():
            raise IngestionValidationError("section_heading must be non-empty")
        if not isinstance(self.text, str):
            raise IngestionValidationError("text must be a string")


@dataclass(frozen=True)
class ExtractedTable:
    """Raw extracted PDF table preserving bbox geometry, strategy, and captions."""

    page_number: int
    y_top: float
    y_bottom: float
    x_left: float
    block_seq: int
    section_heading: str
    table_title: Optional[str]
    has_explicit_caption: bool
    raw_rows: Tuple[Tuple[Optional[str], ...], ...]
    header_row_count: int
    detection_strategy: str

    def __post_init__(self) -> None:
        if isinstance(self.page_number, bool) or self.page_number < 1:
            raise IngestionValidationError("page_number must be >= 1")
        if isinstance(self.block_seq, bool) or self.block_seq < 0:
            raise IngestionValidationError("block_seq must be >= 0")
        if isinstance(self.header_row_count, bool) or self.header_row_count < 1:
            raise IngestionValidationError("header_row_count must be >= 1")
        if self.detection_strategy not in VALID_DETECTION_STRATEGIES:
            raise IngestionValidationError(
                f"detection_strategy must be in {sorted(VALID_DETECTION_STRATEGIES)}"
            )
        if not self.raw_rows:
            raise IngestionValidationError("raw_rows must not be empty")
        object.__setattr__(self, "y_top", round(float(self.y_top), 1))
        object.__setattr__(self, "y_bottom", round(float(self.y_bottom), 1))
        object.__setattr__(self, "x_left", round(float(self.x_left), 1))


@dataclass(frozen=True)
class NormalizedTable:
    """Normalized, stitched table binding flattened column headers to row values."""

    table_id: str
    table_index: int
    table_title: str
    section_heading: str
    page_start: int
    page_end: int
    last_y_bottom: float
    y_top: float
    x_left: float
    block_seq: int
    headers: Tuple[str, ...]
    header_row_count: int
    rows: Tuple[Tuple[Tuple[str, str], ...], ...]
    document_id: str
    org_id: str
    access_level: str
    title: str

    def __post_init__(self) -> None:
        _validate_canonical_uuid_input(self.document_id, "document_id")
        _validate_canonical_uuid_input(self.org_id, "org_id")
        _validate_access_level(self.access_level, "access_level")
        if not isinstance(self.table_id, str) or not self.table_id.strip():
            raise IngestionValidationError("table_id must be a non-empty string")
        if isinstance(self.table_index, bool) or self.table_index < 0:
            raise IngestionValidationError("table_index must be >= 0")
        if isinstance(self.page_start, bool) or self.page_start < 1:
            raise IngestionValidationError("page_start must be >= 1")
        if isinstance(self.page_end, bool) or self.page_end < self.page_start:
            raise IngestionValidationError("page_end must be >= page_start")
        if not self.headers:
            raise IngestionValidationError("headers must not be empty")
        object.__setattr__(self, "last_y_bottom", round(float(self.last_y_bottom), 1))
        object.__setattr__(self, "y_top", round(float(self.y_top), 1))
        object.__setattr__(self, "x_left", round(float(self.x_left), 1))


@dataclass(frozen=True)
class ExtractedPdfPage:
    """Structured per-page output separating non-table prose blocks from tables."""

    page_number: int
    width: float
    height: float
    prose_blocks: Tuple[ExtractedProseBlock, ...]
    tables: Tuple[ExtractedTable, ...]
    has_images: bool = False


@dataclass(frozen=True)
class ExtractedPdfDocument:
    """Complete pre-chunking output emitted by BasePdfExtractor."""

    page_count: int
    pages: Tuple[ExtractedPdfPage, ...]
    extracted_char_count: int


@dataclass(frozen=True)
class IngestionJob:
    """Durable job record mapping to PostgreSQL table `ingestion_jobs`."""

    id: str
    org_id: str
    document_id: str
    title: str
    access_level: str
    original_filename: str
    file_sha256: str
    file_size_bytes: int
    status: str
    attempt_count: int = 0
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    replace_existing: bool = False
    actor_id: Optional[str] = None
    category: Optional[str] = None
    source: Optional[str] = None
    staging_path: Optional[str] = None
    idempotency_key: Optional[str] = None
    page_count: Optional[int] = None
    chunk_count: Optional[int] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    locked_by: Optional[str] = None
    heartbeat_at: Optional[datetime] = None
    next_retry_at: Optional[datetime] = None
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    def __post_init__(self) -> None:
        _validate_canonical_uuid_input(self.id, "id")
        _validate_canonical_uuid_input(self.org_id, "org_id")
        _validate_canonical_uuid_input(self.document_id, "document_id")
        if self.actor_id is not None:
            _validate_canonical_uuid_input(self.actor_id, "actor_id")
        _validate_access_level(self.access_level, "access_level")
        if self.status not in VALID_JOB_STATUSES:
            raise IngestionValidationError(
                f"Invalid job status {self.status!r}; expected one of {sorted(VALID_JOB_STATUSES)}"
            )
        if not isinstance(self.title, str) or not self.title.strip():
            raise IngestionValidationError("title must be non-empty")
        if not isinstance(self.original_filename, str) or not self.original_filename.strip():
            raise IngestionValidationError("original_filename must be non-empty")
        if not isinstance(self.file_sha256, str) or not _SHA256_HEX_PATTERN.match(
            self.file_sha256
        ):
            raise IngestionValidationError("file_sha256 must be a 64-char hex digest")
        if isinstance(self.file_size_bytes, bool) or self.file_size_bytes <= 0:
            raise IngestionValidationError("file_size_bytes must be > 0")
        if isinstance(self.attempt_count, bool) or self.attempt_count < 0:
            raise IngestionValidationError("attempt_count must be >= 0")
        if isinstance(self.max_attempts, bool) or self.max_attempts < 1:
            raise IngestionValidationError("max_attempts must be >= 1")


@dataclass(frozen=True)
class DocumentStatusSummary:
    """Document index presence paired with the latest ingestion job metadata."""

    document_id: str
    org_id: str
    exists_in_index: bool
    active_chunk_count: int
    title: Optional[str] = None
    access_level: Optional[str] = None
    latest_job: Optional[IngestionJob] = None

    def __post_init__(self) -> None:
        _validate_canonical_uuid_input(self.document_id, "document_id")
        _validate_canonical_uuid_input(self.org_id, "org_id")
        if isinstance(self.active_chunk_count, bool) or self.active_chunk_count < 0:
            raise IngestionValidationError("active_chunk_count must be >= 0")
        if self.access_level is not None:
            _validate_access_level(self.access_level, "access_level")
