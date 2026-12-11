"""Canonical HTTP error envelopes and exception handlers for the M9 API."""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.rag.ingestion.exceptions import (
    IngestionError,
    IngestionValidationError,
    JobConflictError,
    JobNotFoundError,
    StagingStorageError,
)
from src.rag.storage.exceptions import StorageError

logger = logging.getLogger(__name__)


def build_error_envelope(
    code: str,
    message: str,
    details: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Return the shared Contract §3 JSON error envelope."""
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details,
        }
    }


class ApiError(Exception):
    """HTTP-mapped API error rendered using Contract §3 error envelopes."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


class UnauthorizedError(ApiError):
    def __init__(
        self,
        message: str = "Missing or invalid authentication credentials.",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            status.HTTP_401_UNAUTHORIZED, "UNAUTHORIZED", message, details
        )


class ForbiddenError(ApiError):
    def __init__(
        self,
        message: str = "Caller lacks permission for this operation.",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(status.HTTP_403_FORBIDDEN, "FORBIDDEN", message, details)


class NotFoundError(ApiError):
    def __init__(
        self,
        message: str = "Requested resource was not found.",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(status.HTTP_404_NOT_FOUND, "NOT_FOUND", message, details)


class ConflictError(ApiError):
    def __init__(
        self,
        message: str = "Resource conflict.",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(status.HTTP_409_CONFLICT, "CONFLICT", message, details)


class PayloadTooLargeError(ApiError):
    def __init__(
        self,
        message: str = "Uploaded file exceeds maximum allowed byte size.",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            "PAYLOAD_TOO_LARGE",
            message,
            details,
        )


class UnprocessableError(ApiError):
    def __init__(
        self,
        message: str = "Request validation failed.",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "VALIDATION_ERROR",
            message,
            details,
        )


class ServiceUnavailableError(ApiError):
    def __init__(
        self,
        message: str = "Service dependencies are unavailable.",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "SERVICE_UNAVAILABLE",
            message,
            details,
        )


def map_ingestion_error(exc: IngestionError) -> ApiError:
    """Translate domain ingestion exceptions into HTTP status and canonical codes."""
    code = getattr(exc, "error_code", "") or ""
    if code == "FORBIDDEN":
        return ForbiddenError(str(exc))
    if code == "PAYLOAD_TOO_LARGE":
        return PayloadTooLargeError(str(exc))
    if isinstance(exc, JobNotFoundError) or code == "NOT_FOUND":
        return NotFoundError(str(exc))
    if isinstance(exc, JobConflictError) or code == "CONFLICT":
        return ConflictError(str(exc))
    if isinstance(exc, IngestionValidationError) or code == "VALIDATION_ERROR":
        return UnprocessableError(str(exc))
    if isinstance(exc, StagingStorageError):
        logger.error("Staging storage failure (%s): %s", code, exc)
        return ApiError(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INTERNAL_ERROR",
            "Failed to stage document due to an internal storage error.",
        )
    logger.error("Unexpected ingestion failure (%s): %s", code, exc)
    return ApiError(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "INTERNAL_ERROR",
        "An internal ingestion error occurred.",
    )


def _sanitize_validation_errors(errors: Any) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for err in errors:
        sanitized.append(
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "value_error")),
            }
        )
    return sanitized


def register_exception_handlers(app: FastAPI) -> None:
    """Attach canonical JSON error handlers to the FastAPI application."""

    @app.exception_handler(ApiError)
    async def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_envelope(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(IngestionError)
    async def handle_ingestion_error(
        _request: Request, exc: IngestionError
    ) -> JSONResponse:
        mapped = map_ingestion_error(exc)
        return JSONResponse(
            status_code=mapped.status_code,
            content=build_error_envelope(mapped.code, mapped.message, mapped.details),
        )

    @app.exception_handler(StorageError)
    async def handle_storage_error(_request: Request, exc: StorageError) -> JSONResponse:
        logger.error("Storage layer failure: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=build_error_envelope(
                "INTERNAL_ERROR",
                "An internal database error occurred.",
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=build_error_envelope(
                "VALIDATION_ERROR",
                "Request validation failed.",
                {"errors": _sanitize_validation_errors(exc.errors())},
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code_by_status = {
            401: "UNAUTHORIZED",
            403: "FORBIDDEN",
            404: "NOT_FOUND",
            405: "METHOD_NOT_ALLOWED",
            409: "CONFLICT",
            413: "PAYLOAD_TOO_LARGE",
            422: "VALIDATION_ERROR",
            503: "SERVICE_UNAVAILABLE",
        }
        code = code_by_status.get(exc.status_code, "HTTP_ERROR")
        detail = str(exc.detail) if exc.detail else code
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_envelope(code, detail),
        )

    @app.exception_handler(Exception)
    async def handle_unhandled_error(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled API exception: %s", exc.__class__.__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=build_error_envelope(
                "INTERNAL_ERROR",
                "An unexpected internal error occurred.",
            ),
        )
