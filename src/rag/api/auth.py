"""Authentication and trusted caller-context dependencies for the M9 API."""

from __future__ import annotations

import hmac
from typing import FrozenSet, Optional, Tuple

from fastapi import Header, Request, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.rag.api.config import ApiSettings
from src.rag.api.errors import ForbiddenError, UnauthorizedError, UnprocessableError
from src.rag.ingestion.exceptions import IngestionValidationError
from src.rag.ingestion.models import CallerContext, VALID_ACCESS_LEVELS
from src.rag.storage.connection import validate_storage_uuid_v4
from src.rag.storage.exceptions import StorageValidationError

RECOGNIZED_CALLER_PERMISSIONS: FrozenSet[str] = frozenset(
    {
        "*",
        "kb.write",
        "kb.delete",
        "kb.write:public",
        "kb.write:internal_staff",
        "kb.write:admin_only",
        "kb.read:public",
        "kb.read:internal_staff",
        "kb.read:admin_only",
    }
)


_bearer_scheme = HTTPBearer(
    scheme_name="BearerServiceToken",
    description="Internal service token matching RAG_API_SERVICE_TOKEN.",
    auto_error=False,
)


def _extract_bearer_token(auth_header: Optional[str]) -> Optional[str]:
    if auth_header is None:
        return None
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return ""  # Explicitly malformed Authorization header
    return parts[1].strip()


def _extract_service_token(request: Request) -> str:
    """Extract and cross-check bearer and internal service tokens."""
    auth_header = request.headers.get("Authorization")
    internal_header = request.headers.get("X-Internal-Service-Token")

    bearer_token = _extract_bearer_token(auth_header)
    internal_token = (
        internal_header.strip() if internal_header is not None else None
    )

    if bearer_token is None and internal_token is None:
        raise UnauthorizedError("Missing or invalid service authentication token.")

    if bearer_token == "" or (internal_token is not None and not internal_token):
        raise UnauthorizedError("Missing or invalid service authentication token.")

    if bearer_token is not None and internal_token is not None:
        if not hmac.compare_digest(
            bearer_token.encode("utf-8"), internal_token.encode("utf-8")
        ):
            raise UnauthorizedError(
                "Conflicting service authentication headers supplied."
            )

    presented = bearer_token if bearer_token is not None else internal_token
    if not presented:
        raise UnauthorizedError("Missing or invalid service authentication token.")
    return presented


def verify_service_auth(request: Request) -> None:
    """Enforce internal service authentication token when `auth_required=True`."""
    settings: ApiSettings = request.app.state.settings
    if not settings.auth_required:
        if settings.env != "development":
            raise UnauthorizedError(
                "Service authentication cannot be disabled outside development."
            )
        return

    expected = settings.service_token or ""
    if not expected:
        raise UnauthorizedError("Service authentication is misconfigured.")

    presented = _extract_service_token(request)
    if not hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8")):
        raise UnauthorizedError("Missing or invalid service authentication token.")


def _parse_authorized_tiers(raw_tiers: Optional[str]) -> Optional[Tuple[str, ...]]:
    if raw_tiers is None:
        return None
    tokens = [part.strip() for part in raw_tiers.split(",") if part.strip()]
    if not tokens:
        raise UnprocessableError(
            "X-Authorized-Tiers cannot be empty when header is supplied."
        )
    deduped: list[str] = []
    for tier in tokens:
        if tier not in VALID_ACCESS_LEVELS:
            raise UnprocessableError(
                f"Invalid tier {tier!r} in X-Authorized-Tiers; allowed: {sorted(VALID_ACCESS_LEVELS)}."
            )
        if tier not in deduped:
            deduped.append(tier)
    return tuple(deduped)


def resolve_caller_context(
    request: Request,
    _bearer_creds: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
    x_org_id: Optional[str] = Header(
        default=None,
        alias="X-Org-ID",
        description="Required RFC 4122 UUID v4 tenant identifier.",
    ),
    x_caller_permissions: Optional[str] = Header(
        default=None,
        alias="X-Caller-Permissions",
        description="Required comma-separated caller permissions (e.g. 'kb.write:public,kb.read:public', 'kb.delete', or '*').",
    ),
    x_authorized_tiers: Optional[str] = Header(
        default=None,
        alias="X-Authorized-Tiers",
        description="Optional comma-separated tier boundary (public, internal_staff, admin_only).",
    ),
) -> CallerContext:
    """Verify service token and build CallerContext strictly from trusted headers."""
    verify_service_auth(request)

    raw_org_id = x_org_id if x_org_id is not None else request.headers.get("X-Org-ID")
    if raw_org_id is None or not raw_org_id.strip():
        raise UnauthorizedError("Missing X-Org-ID header.")
    org_id = raw_org_id.strip()

    try:
        validate_storage_uuid_v4(org_id, field_name="X-Org-ID")
    except StorageValidationError as exc:
        raise UnprocessableError(str(exc)) from exc

    raw_permissions = (
        x_caller_permissions
        if x_caller_permissions is not None
        else request.headers.get("X-Caller-Permissions")
    )
    if raw_permissions is None or not raw_permissions.strip():
        raise ForbiddenError("Missing X-Caller-Permissions header.")

    parsed_tokens = [
        token.strip() for token in raw_permissions.split(",") if token.strip()
    ]
    recognized = frozenset(
        token for token in parsed_tokens if token in RECOGNIZED_CALLER_PERMISSIONS
    )
    if not recognized:
        raise ForbiddenError(
            "X-Caller-Permissions contains no recognized ingestion permissions."
        )

    raw_tiers = (
        x_authorized_tiers
        if x_authorized_tiers is not None
        else request.headers.get("X-Authorized-Tiers")
    )
    authorized_tiers = _parse_authorized_tiers(raw_tiers)

    try:
        return CallerContext(
            org_id=org_id,
            permissions=recognized,
            authorized_tiers=authorized_tiers,
        )
    except IngestionValidationError as exc:
        raise UnprocessableError(str(exc)) from exc
