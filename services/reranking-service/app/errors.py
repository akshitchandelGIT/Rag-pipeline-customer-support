"""Contract §3 error envelope and exception handlers for the reranking service.

Milestone M8 Stage 2 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§6.1, §18)
- docs/CONTRACTS.md (§3A, §3B)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

_HTTP_STATUS_TO_CODE = {
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    409: "CONFLICT",
    422: "VALIDATION_ERROR",
    503: "SERVICE_UNAVAILABLE",
}


class ServiceError(Exception):
    """Base HTTP-mapped exception for the reranking service."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ServiceAuthError(ServiceError):
    """Raised on missing or invalid internal service token."""

    status_code = 401
    error_code = "UNAUTHORIZED"


class ServiceValidationError(ServiceError):
    """Raised when request parameters violate service constraints."""

    status_code = 422
    error_code = "VALIDATION_ERROR"


class ServiceUnavailableError(ServiceError):
    """Raised when model is unready or inference concurrency queue is saturated."""

    status_code = 503
    error_code = "SERVICE_UNAVAILABLE"


class ServiceInferenceError(ServiceError):
    """Raised on unexpected model inference failures or non-finite scores."""

    status_code = 500
    error_code = "INTERNAL_ERROR"


def build_error_envelope(
    code: str,
    message: str,
    details: Any = None,
) -> Dict[str, Any]:
    """Build Shared Team Contract v3.0 §3 standardized error envelope."""
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details,
        }
    }


def _sanitize_validation_locs(errors: List[Dict[str, Any]]) -> str:
    """Format safe field-location summary without echoing raw user input values."""
    locs: List[str] = []
    for err in errors:
        raw_loc = err.get("loc", ())
        path = ".".join(str(part) for part in raw_loc)
        err_type = str(err.get("type", "invalid"))
        if path:
            locs.append(f"{path} ({err_type})")
        else:
            locs.append(err_type)
    unique_locs = list(dict.fromkeys(locs))
    if not unique_locs:
        return "Request validation failed."
    preview = ", ".join(unique_locs[:5])
    if len(unique_locs) > 5:
        preview += f", ... (+{len(unique_locs) - 5} more)"
    return f"Request validation failed for: {preview}"


def register_exception_handlers(app: FastAPI) -> None:
    """Register Contract §3 error handlers ensuring zero raw payload/secret echo."""

    @app.exception_handler(ServiceError)
    async def _handle_service_error(request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_envelope(exc.error_code, exc.message, details=None),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        safe_msg = _sanitize_validation_locs(list(exc.errors()))
        return JSONResponse(
            status_code=422,
            content=build_error_envelope("VALIDATION_ERROR", safe_msg, details=None),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = _HTTP_STATUS_TO_CODE.get(exc.status_code, "INTERNAL_ERROR")
        if exc.status_code == 404:
            msg = "Requested endpoint was not found."
        elif exc.status_code == 405:
            msg = "HTTP method not allowed for this endpoint."
        elif exc.status_code in _HTTP_STATUS_TO_CODE:
            msg = str(exc.detail) if isinstance(exc.detail, str) else code
        else:
            msg = "Request failed."
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_envelope(code, msg, details=None),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled exception in reranking service.",
            extra={"category": "unhandled_service_error", "error_type": type(exc).__name__},
        )
        return JSONResponse(
            status_code=500,
            content=build_error_envelope(
                "INTERNAL_ERROR",
                "Internal reranking service error.",
                details=None,
            ),
        )
