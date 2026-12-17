"""Authentication and trusted caller-context dependencies for the M9 API."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import re
import time
from typing import Any, FrozenSet, Mapping, Optional, Tuple

from fastapi import Header, Request
from fastapi.security import HTTPBearer

from src.rag.api.config import ApiSettings
from src.rag.api.errors import (
    ForbiddenError,
    ServiceUnavailableError,
    UnauthorizedError,
    UnprocessableError,
)
from src.rag.ingestion.exceptions import IngestionValidationError
from src.rag.ingestion.models import CallerContext, VALID_ACCESS_LEVELS
from src.rag.storage.connection import validate_canonical_uuid, validate_storage_uuid_v4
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

_HEX_SHA256_LOWER_RE = re.compile(r"^[0-9a-f]{64}$")

_bearer_scheme = HTTPBearer(
    scheme_name="BearerServiceToken",
    description="Internal service token matching RAG_API_SERVICE_TOKEN (reserved for Orchestrator retrieval).",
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
    """Enforce internal Bearer service token when `auth_required=True`.

    Preserved for future `POST /v1/kb/retrieve` Orchestrator integration.
    """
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


def build_hmac_signature(
    *,
    service_id: str,
    timestamp: int,
    request_id: str,
    method: str,
    path: str,
    body_sha256: str,
    secret: str,
) -> str:
    """Compute lowercase hexadecimal HMAC-SHA256 over the canonical request string."""
    canonical = f"{service_id}:{timestamp}:{request_id}:{method.upper()}:{path}:{body_sha256}"
    return hmac.new(
        secret.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def validate_hmac_pre_body_headers(
    headers: Mapping[str, str],
    settings: ApiSettings,
    *,
    now_epoch: Optional[int] = None,
) -> Tuple[str, int, str, str]:
    """Validate X-Service-Id, X-Timestamp, X-Request-ID, and X-Service-Signature."""
    if not (settings.internal_service_key or "").strip():
        raise UnauthorizedError("Internal HMAC service authentication is misconfigured.")

    raw_service_id = headers.get("x-service-id") or headers.get("X-Service-Id")
    raw_timestamp = headers.get("x-timestamp") or headers.get("X-Timestamp")
    raw_request_id = headers.get("x-request-id") or headers.get("X-Request-ID")
    raw_signature = headers.get("x-service-signature") or headers.get("X-Service-Signature")

    if not raw_service_id or not raw_timestamp or not raw_request_id or not raw_signature:
        raise UnauthorizedError("Missing internal HMAC authentication headers.")

    service_id = raw_service_id.strip()
    if service_id not in settings.allowed_internal_services:
        raise UnauthorizedError("Unknown internal service identity.")

    try:
        req_ts = int(raw_timestamp.strip())
    except ValueError as exc:
        raise UnauthorizedError("Malformed X-Timestamp header.") from exc

    current_ts = int(time.time()) if now_epoch is None else int(now_epoch)
    if abs(current_ts - req_ts) > settings.hmac_max_skew_seconds:
        raise UnauthorizedError(
            "Internal request signature expired or clock skew exceeded."
        )

    try:
        validate_storage_uuid_v4(raw_request_id, field_name="X-Request-ID")
    except StorageValidationError as exc:
        raise UnauthorizedError(
            "Invalid X-Request-ID header; expected canonical lowercase UUIDv4."
        ) from exc

    signature = raw_signature.strip()
    if not _HEX_SHA256_LOWER_RE.match(signature):
        raise UnauthorizedError("Invalid internal service signature.")

    return service_id, req_ts, raw_request_id, signature


def verify_hmac_signature_and_replay(
    *,
    service_id: str,
    timestamp: int,
    request_id: str,
    method: str,
    path: str,
    body_sha256: str,
    signature: str,
    settings: ApiSettings,
    replay_store: Any,
) -> str:
    """Verify constant-time HMAC-SHA256 signature and single-use PostgreSQL replay claim."""
    secret = settings.internal_service_key or ""
    if not secret:
        raise UnauthorizedError("Internal HMAC service authentication is misconfigured.")

    expected_sig = build_hmac_signature(
        service_id=service_id,
        timestamp=timestamp,
        request_id=request_id,
        method=method.upper(),
        path=path,
        body_sha256=body_sha256,
        secret=secret,
    )
    if not hmac.compare_digest(signature.encode("utf-8"), expected_sig.encode("utf-8")):
        raise UnauthorizedError("Invalid internal service signature.")

    if replay_store is None or not hasattr(replay_store, "claim_hmac_request"):
        raise ServiceUnavailableError("HMAC replay protection store is unavailable.")

    try:
        claimed = bool(
            replay_store.claim_hmac_request(
                service_id=service_id,
                request_id=request_id,
                ttl_seconds=settings.hmac_replay_ttl_seconds,
            )
        )
    except Exception as exc:
        raise ServiceUnavailableError(
            "HMAC replay protection check failed; failing closed."
        ) from exc

    if not claimed:
        raise UnauthorizedError("Replayed X-Request-ID rejected.")

    return service_id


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
    x_service_id: Optional[str] = Header(
        default=None,
        alias="X-Service-Id",
        description="Trusted calling internal service ID (agentic-backend).",
    ),
    x_timestamp: Optional[str] = Header(
        default=None,
        alias="X-Timestamp",
        description="Unix epoch seconds for HMAC signature freshness (<= 60s skew).",
    ),
    x_request_id: Optional[str] = Header(
        default=None,
        alias="X-Request-ID",
        description="Required lowercase UUIDv4 single-use request ID.",
    ),
    x_service_signature: Optional[str] = Header(
        default=None,
        alias="X-Service-Signature",
        description="Lowercase hex HMAC-SHA256 over service_id:timestamp:request_id:METHOD:path:sha256(raw_body).",
    ),
    x_org_id: Optional[str] = Header(
        default=None,
        alias="X-Org-ID",
        description="Required canonical UUID tenant identifier.",
    ),
    x_actor_id: Optional[str] = Header(
        default=None,
        alias="X-Actor-ID",
        description="Required canonical UUID actor/user identifier.",
    ),
    x_permissions: Optional[str] = Header(
        default=None,
        alias="X-Permissions",
        description="Required comma-separated canonical permissions (e.g. '*', 'kb.write,kb.read:public').",
    ),
    x_authorized_tiers: Optional[str] = Header(
        default=None,
        alias="X-Authorized-Tiers",
        description="Required server-derived comma-separated tier boundary (public, internal_staff, admin_only).",
    ),
) -> CallerContext:
    """Verify HMAC auth state and build CallerContext strictly from trusted headers."""
    del x_service_id, x_timestamp, x_request_id, x_service_signature  # Validated by HmacIngestionMiddleware
    settings: ApiSettings = request.app.state.settings
    if settings.auth_required:
        if not getattr(request.state, "hmac_verified", False):
            raise UnauthorizedError("Missing or unverified internal HMAC authentication.")
    elif settings.env != "development":
        raise UnauthorizedError(
            "Service authentication cannot be disabled outside development."
        )

    raw_org_id = x_org_id if x_org_id is not None else request.headers.get("X-Org-ID")
    if raw_org_id is None or not raw_org_id.strip():
        raise UnauthorizedError("Missing X-Org-ID header.")
    org_id = raw_org_id.strip()

    try:
        validate_canonical_uuid(org_id, field_name="X-Org-ID")
    except StorageValidationError as exc:
        raise UnprocessableError(str(exc)) from exc

    raw_actor_id = (
        x_actor_id if x_actor_id is not None else request.headers.get("X-Actor-ID")
    )
    if raw_actor_id is None or not raw_actor_id.strip():
        raise UnauthorizedError("Missing X-Actor-ID header.")
    actor_id = raw_actor_id.strip()

    try:
        validate_canonical_uuid(actor_id, field_name="X-Actor-ID")
    except StorageValidationError as exc:
        raise UnprocessableError(str(exc)) from exc

    raw_permissions = (
        x_permissions
        if x_permissions is not None
        else request.headers.get("X-Permissions")
    )
    if raw_permissions is None or not raw_permissions.strip():
        raise ForbiddenError("Missing X-Permissions header.")

    parsed_tokens = [
        token.strip() for token in raw_permissions.split(",") if token.strip()
    ]
    if not parsed_tokens or any(
        token not in RECOGNIZED_CALLER_PERMISSIONS for token in parsed_tokens
    ):
        raise ForbiddenError(
            "X-Permissions contains missing or unrecognized permission slugs."
        )
    recognized = frozenset(parsed_tokens)

    raw_tiers = (
        x_authorized_tiers
        if x_authorized_tiers is not None
        else request.headers.get("X-Authorized-Tiers")
    )
    if raw_tiers is None or not raw_tiers.strip():
        raise ForbiddenError("Missing X-Authorized-Tiers header.")
    authorized_tiers = _parse_authorized_tiers(raw_tiers)

    try:
        return CallerContext(
            org_id=org_id,
            actor_id=actor_id,
            permissions=recognized,
            authorized_tiers=authorized_tiers,
        )
    except IngestionValidationError as exc:
        raise UnprocessableError(str(exc)) from exc


@dataclass(frozen=True)
class RetrievalScope:
    """Verified tenant and authorized access-tier boundary for `POST /v1/kb/retrieve`."""

    org_id: str
    authorized_tiers: Tuple[str, ...]


def resolve_retrieval_scope(
    request: Request,
    x_org_id: Optional[str] = Header(
        default=None,
        alias="X-Org-ID",
        description="Required canonical UUID tenant identifier.",
    ),
    x_authorized_tiers: Optional[str] = Header(
        default=None,
        alias="X-Authorized-Tiers",
        description="Required server-derived comma-separated tier boundary (public, internal_staff, admin_only).",
    ),
) -> RetrievalScope:
    """Enforce Bearer service auth and extract trusted tenant/tier scope for retrieval."""
    verify_service_auth(request)

    raw_org_id = x_org_id if x_org_id is not None else request.headers.get("X-Org-ID")
    if raw_org_id is None or not raw_org_id.strip():
        raise UnauthorizedError("Missing X-Org-ID header.")
    org_id = raw_org_id.strip()

    try:
        validate_canonical_uuid(org_id, field_name="X-Org-ID")
    except StorageValidationError as exc:
        raise UnprocessableError(str(exc)) from exc

    raw_tiers = (
        x_authorized_tiers
        if x_authorized_tiers is not None
        else request.headers.get("X-Authorized-Tiers")
    )
    if raw_tiers is None or not raw_tiers.strip():
        raise ForbiddenError("Missing X-Authorized-Tiers header.")

    authorized_tiers = _parse_authorized_tiers(raw_tiers)
    assert authorized_tiers is not None
    return RetrievalScope(
        org_id=org_id,
        authorized_tiers=authorized_tiers,
    )
