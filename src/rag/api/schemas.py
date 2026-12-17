"""Pydantic v2 response schemas for the M9 HTTP document ingestion API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.rag.ingestion.models import DocumentStatusSummary, IngestionJob


class ErrorDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    details: Optional[dict[str, Any]] = None


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: ErrorDetail


class HealthLiveResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["alive"] = "alive"


class HealthReadyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ready"]
    db: Literal["ok", "error"]
    staging_writable: bool


class UploadAcceptedResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    document_id: str
    org_id: str
    actor_id: Optional[str] = None
    title: str
    access_level: str
    status: str
    idempotency_replayed: bool = False
    created_at: Optional[datetime] = None

    @classmethod
    def from_job(
        cls, job: IngestionJob, *, idempotency_replayed: bool
    ) -> UploadAcceptedResponse:
        return cls(
            job_id=job.id,
            document_id=job.document_id,
            org_id=job.org_id,
            actor_id=job.actor_id,
            title=job.title,
            access_level=job.access_level,
            status=job.status,
            idempotency_replayed=idempotency_replayed,
            created_at=job.created_at,
        )


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    org_id: str
    document_id: str
    actor_id: Optional[str] = None
    title: str
    access_level: str
    original_filename: str
    file_sha256: str
    file_size_bytes: int
    status: str
    attempt_count: int
    max_attempts: int
    replace_existing: bool
    category: Optional[str] = None
    source: Optional[str] = None
    page_count: Optional[int] = None
    chunk_count: Optional[int] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    next_retry_at: Optional[datetime] = None

    @classmethod
    def from_job(cls, job: IngestionJob) -> JobStatusResponse:
        return cls(
            job_id=job.id,
            org_id=job.org_id,
            document_id=job.document_id,
            actor_id=job.actor_id,
            title=job.title,
            access_level=job.access_level,
            original_filename=job.original_filename,
            file_sha256=job.file_sha256,
            file_size_bytes=job.file_size_bytes,
            status=job.status,
            attempt_count=job.attempt_count,
            max_attempts=job.max_attempts,
            replace_existing=job.replace_existing,
            category=job.category,
            source=job.source,
            page_count=job.page_count,
            chunk_count=job.chunk_count,
            error_code=job.error_code,
            error_message=job.error_message,
            created_at=job.created_at,
            started_at=job.started_at,
            completed_at=job.completed_at,
            next_retry_at=job.next_retry_at,
        )


class DocumentStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    org_id: str
    exists_in_index: bool
    active_chunk_count: int
    title: Optional[str] = None
    access_level: Optional[str] = None
    latest_job: Optional[JobStatusResponse] = None

    @classmethod
    def from_summary(cls, summary: DocumentStatusSummary) -> DocumentStatusResponse:
        return cls(
            document_id=summary.document_id,
            org_id=summary.org_id,
            exists_in_index=summary.exists_in_index,
            active_chunk_count=summary.active_chunk_count,
            title=summary.title,
            access_level=summary.access_level,
            latest_job=(
                JobStatusResponse.from_job(summary.latest_job)
                if summary.latest_job is not None
                else None
            ),
        )


class DocumentListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[DocumentStatusResponse]
    total: int
    limit: int
    offset: int


class DocumentDeleteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    org_id: str
    deleted_chunks: int
    status: Literal["deleted"] = "deleted"


class KBRetrieveRequest(BaseModel):
    """Contract-aligned request payload for Orchestrator `POST /v1/kb/retrieve`."""

    model_config = ConfigDict(extra="forbid")

    query: str
    limit: int = Field(default=5, ge=1, le=50)

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("query must be a string")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must be a non-empty string")
        if len(cleaned) > 4096:
            raise ValueError("query exceeds maximum length of 4096 characters")
        return cleaned

    @field_validator("limit", mode="before")
    @classmethod
    def _reject_bool_limit(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("limit must be an integer between 1 and 50, not boolean")
        return value


class KBRetrieveItem(BaseModel):
    """Shared Team Contract v3.0 §5 retrieval passage shape."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    chunk_index: int = Field(ge=0)
    title: str = Field(max_length=255)
    content: str
    access_level: Literal["public", "internal_staff", "admin_only"]
    similarity_score: float


class KBRetrieveResponse(BaseModel):
    """Response envelope returned by `POST /v1/kb/retrieve`."""

    model_config = ConfigDict(extra="forbid")

    results: list[KBRetrieveItem]
