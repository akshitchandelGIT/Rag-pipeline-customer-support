"""FastAPI routes for M9 PDF document ingestion, status queries, and deletion."""

from __future__ import annotations

import os
from typing import Any, Iterator, Optional
import uuid

from fastapi import APIRouter, Depends, File, Form, Header, Query, Request, UploadFile, status
from starlette.concurrency import run_in_threadpool

from src.rag.api.auth import resolve_caller_context
from src.rag.api.errors import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    PayloadTooLargeError,
    UnprocessableError,
)
from src.rag.api.schemas import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentStatusResponse,
    JobStatusResponse,
    UploadAcceptedResponse,
)
from src.rag.ingestion.file_storage import DEFAULT_STREAM_CHUNK_SIZE
from src.rag.ingestion.models import CallerContext, VALID_ACCESS_LEVELS, VALID_JOB_STATUSES
from src.rag.ingestion.pdf_extractor import has_pdf_magic_bytes
from src.rag.storage.connection import validate_canonical_uuid
from src.rag.storage.exceptions import StorageValidationError

router = APIRouter(prefix="/v1/ingestion", tags=["ingestion"])

ALLOWED_PDF_CONTENT_TYPES = frozenset({"application/pdf", "application/octet-stream"})
MAX_FILENAME_LENGTH = 255
MAX_TITLE_LENGTH = 255
MAX_CATEGORY_LENGTH = 128
MAX_SOURCE_LENGTH = 255
MAX_IDEMPOTENCY_KEY_LENGTH = 128


def _validate_uuid_param(value: str, field_name: str) -> str:
    try:
        validate_canonical_uuid(value, field_name=field_name)
    except StorageValidationError as exc:
        raise UnprocessableError(str(exc)) from exc
    return value


def _sanitize_and_validate_filename(raw_filename: Optional[str]) -> str:
    if not raw_filename or not isinstance(raw_filename, str):
        raise UnprocessableError("Uploaded file must include a .pdf filename.")
    # Normalize Windows separators before taking basename so directories cannot leak.
    base = os.path.basename(raw_filename.replace("\\", "/"))
    cleaned = "".join(ch for ch in base if ord(ch) >= 32 and ord(ch) != 127).strip()
    if not cleaned or not cleaned.lower().endswith(".pdf"):
        raise UnprocessableError("Uploaded file must have a '.pdf' extension.")
    if len(cleaned) > MAX_FILENAME_LENGTH:
        suffix = cleaned[-4:]
        cleaned = cleaned[: MAX_FILENAME_LENGTH - len(suffix)] + suffix
    if not cleaned[:-4].strip():
        raise UnprocessableError("Uploaded PDF filename stem cannot be empty.")
    return cleaned


def _validate_content_type(content_type: Optional[str]) -> str:
    base_type = (content_type or "").split(";", 1)[0].strip().lower()
    if base_type not in ALLOWED_PDF_CONTENT_TYPES:
        raise UnprocessableError(
            "Unsupported media type; expected 'application/pdf' (or 'application/octet-stream' with .pdf filename)."
        )
    return base_type


def _validate_optional_text(
    value: Optional[str], *, field_name: str, max_length: int
) -> Optional[str]:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if len(stripped) > max_length:
        raise UnprocessableError(
            f"{field_name} exceeds maximum length of {max_length} characters."
        )
    return stripped


def _validate_idempotency_key(raw_key: Optional[str]) -> Optional[str]:
    if raw_key is None:
        return None
    stripped = raw_key.strip()
    if not stripped:
        raise UnprocessableError("Idempotency-Key cannot be empty when header is supplied.")
    if len(stripped) > MAX_IDEMPOTENCY_KEY_LENGTH:
        raise UnprocessableError(
            f"Idempotency-Key exceeds {MAX_IDEMPOTENCY_KEY_LENGTH} characters."
        )
    if any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in stripped):
        raise UnprocessableError(
            "Idempotency-Key must contain only printable ASCII characters."
        )
    return stripped


def _iter_prefetched_and_file(
    head: bytes, file_obj: Any, chunk_size: int = DEFAULT_STREAM_CHUNK_SIZE
) -> Iterator[bytes]:
    if head:
        yield head
    while True:
        chunk = file_obj.read(chunk_size)
        if not chunk:
            break
        yield chunk


@router.post(
    "/documents",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=UploadAcceptedResponse,
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(...),
    access_level: str = Form(...),
    document_id: Optional[str] = Form(default=None),
    replace_existing: bool = Form(default=False),
    category: Optional[str] = Form(default=None),
    source: Optional[str] = Form(default=None),
    idempotency_key: Optional[str] = Header(
        default=None,
        alias="Idempotency-Key",
        description="Optional 1..128 printable ASCII retry deduplication key.",
    ),
    caller: CallerContext = Depends(resolve_caller_context),
) -> UploadAcceptedResponse:
    """Validate, stage to disk, and enqueue an asynchronous PDF ingestion job."""
    try:
        if access_level not in VALID_ACCESS_LEVELS:
            raise UnprocessableError(
                f"Invalid access_level {access_level!r}; allowed: {sorted(VALID_ACCESS_LEVELS)}."
            )
        if not caller.can_write(access_level):
            raise ForbiddenError(
                f"Caller lacks permission to upload access_level {access_level!r}."
            )

        clean_title = title.strip()
        if not clean_title or len(clean_title) > MAX_TITLE_LENGTH:
            raise UnprocessableError(
                f"title must be between 1 and {MAX_TITLE_LENGTH} non-whitespace characters."
            )

        clean_category = _validate_optional_text(
            category, field_name="category", max_length=MAX_CATEGORY_LENGTH
        )
        clean_source = _validate_optional_text(
            source, field_name="source", max_length=MAX_SOURCE_LENGTH
        )
        raw_idem = (
            idempotency_key
            if idempotency_key is not None
            else request.headers.get("Idempotency-Key")
        )
        clean_idempotency_key = _validate_idempotency_key(raw_idem)

        explicit_document_id = False
        if document_id is not None and document_id.strip():
            resolved_document_id = _validate_uuid_param(
                document_id.strip(), "document_id"
            )
            explicit_document_id = True
        else:
            resolved_document_id = str(uuid.uuid4())

        clean_filename = _sanitize_and_validate_filename(file.filename)
        _validate_content_type(file.content_type)

        ingestion_config = request.app.state.ingestion_config
        staging_store = request.app.state.staging_store
        repo = request.app.state.repo

        head = await file.read(DEFAULT_STREAM_CHUNK_SIZE)
        if not head:
            raise UnprocessableError("Uploaded PDF file is empty (0 bytes).")
        if not has_pdf_magic_bytes(head[:1024]):
            raise UnprocessableError(
                "Uploaded file is not a valid PDF document (%PDF- header missing)."
            )
        if len(head) > ingestion_config.max_file_bytes:
            raise PayloadTooLargeError(
                f"Uploaded PDF exceeds maximum allowed size of {ingestion_config.max_file_bytes} bytes."
            )

        job_id = str(uuid.uuid4())

        def _stage_and_enqueue() -> tuple[Any, bool]:
            staging_path, file_sha256, file_size_bytes = staging_store.save_stream(
                job_id,
                _iter_prefetched_and_file(head, file.file, DEFAULT_STREAM_CHUNK_SIZE),
                max_file_bytes=ingestion_config.max_file_bytes,
            )
            try:
                created_job, created_new = repo.create_job(
                    job_id=job_id,
                    org_id=caller.org_id,
                    document_id=resolved_document_id,
                    title=clean_title,
                    access_level=access_level,
                    original_filename=clean_filename,
                    file_sha256=file_sha256,
                    file_size_bytes=file_size_bytes,
                    staging_path=staging_path,
                    replace_existing=replace_existing,
                    actor_id=caller.actor_id,
                    category=clean_category,
                    source=clean_source,
                    idempotency_key=clean_idempotency_key,
                    max_attempts=ingestion_config.max_attempts,
                    explicit_document_id=explicit_document_id,
                    caller=caller,
                )
            except BaseException:
                try:
                    staging_store.delete(job_id)
                except OSError:
                    pass
                raise

            if not created_new and created_job.id != job_id:
                try:
                    staging_store.delete(job_id)
                except OSError:
                    pass
            return created_job, (not created_new)

        job, replayed = await run_in_threadpool(_stage_and_enqueue)
        return UploadAcceptedResponse.from_job(job, idempotency_replayed=replayed)
    finally:
        await file.close()


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_ingestion_job(
    request: Request,
    job_id: str,
    caller: CallerContext = Depends(resolve_caller_context),
) -> JobStatusResponse:
    """Fetch tenant-scoped ingestion job status with RBAC tier verification."""
    valid_job_id = _validate_uuid_param(job_id, "job_id")
    repo = request.app.state.repo
    job = repo.get_job(valid_job_id, caller.org_id)
    if job is None:
        raise NotFoundError(f"Ingestion job '{valid_job_id}' was not found.")
    if not caller.can_read(job.access_level):
        raise ForbiddenError(
            "Caller lacks permission to inspect this ingestion job tier."
        )
    return JobStatusResponse.from_job(job)


@router.get("/documents", response_model=DocumentListResponse)
def list_documents(
    request: Request,
    access_level: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    caller: CallerContext = Depends(resolve_caller_context),
) -> DocumentListResponse:
    """List tenant-scoped documents filtered by caller access tiers with pagination."""
    if access_level is not None:
        if access_level not in VALID_ACCESS_LEVELS:
            raise UnprocessableError(
                f"Invalid access_level {access_level!r}; allowed: {sorted(VALID_ACCESS_LEVELS)}."
            )
        if not caller.can_read(access_level):
            raise ForbiddenError(
                f"Caller lacks permission to list access_level {access_level!r}."
            )
    if status is not None and status not in VALID_JOB_STATUSES:
        raise UnprocessableError(
            f"Invalid status {status!r}; allowed: {sorted(VALID_JOB_STATUSES)}."
        )

    readable_tiers = [
        tier for tier in sorted(VALID_ACCESS_LEVELS) if caller.can_read(tier)
    ]
    repo = request.app.state.repo
    items, total = repo.list_documents(
        caller.org_id,
        authorized_tiers=readable_tiers,
        access_level=access_level,
        status=status,
        limit=limit,
        offset=offset,
    )
    return DocumentListResponse(
        items=[DocumentStatusResponse.from_summary(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/documents/{document_id}", response_model=DocumentStatusResponse)
def get_document_status(
    request: Request,
    document_id: str,
    caller: CallerContext = Depends(resolve_caller_context),
) -> DocumentStatusResponse:
    """Fetch tenant-scoped document index presence and latest job status."""
    valid_document_id = _validate_uuid_param(document_id, "document_id")
    repo = request.app.state.repo
    summary = repo.get_document_status(valid_document_id, caller.org_id)
    if summary is None:
        raise NotFoundError(f"Document '{valid_document_id}' was not found.")
    if summary.access_level is not None and not caller.can_read(summary.access_level):
        raise ForbiddenError("Caller lacks permission to view this document tier.")
    if summary.latest_job is not None and not caller.can_read(
        summary.latest_job.access_level
    ):
        raise ForbiddenError(
            "Caller lacks permission to view the latest ingestion job for this document."
        )
    return DocumentStatusResponse.from_summary(summary)


@router.delete("/documents/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(
    request: Request,
    document_id: str,
    caller: CallerContext = Depends(resolve_caller_context),
) -> DocumentDeleteResponse:
    """Safely delete document chunks from pgvector when no active jobs exist."""
    valid_document_id = _validate_uuid_param(document_id, "document_id")
    if not caller.can_delete():
        raise ForbiddenError("Caller lacks permission to delete documents.")

    repo = request.app.state.repo
    deleted_chunks = repo.delete_document_with_guard(
        valid_document_id,
        caller.org_id,
        caller=caller,
    )
    if deleted_chunks <= 0:
        raise NotFoundError(f"Document '{valid_document_id}' was not found.")
    return DocumentDeleteResponse(
        document_id=valid_document_id,
        org_id=caller.org_id,
        deleted_chunks=deleted_chunks,
        status="deleted",
    )
