"""Service-to-service constant-time token authentication for /v1/rerank.

Milestone M8 Stage 2 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§10.1, §18)
- docs/plans/08-reranking-service-plan.md
"""

from __future__ import annotations

import hmac
import logging
from typing import Optional

from fastapi import Request

from app.config import ServiceSettings
from app.errors import ServiceAuthError

logger = logging.getLogger(__name__)


def _extract_bearer_token(auth_header: Optional[str]) -> Optional[str]:
    if auth_header is None:
        return None
    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return ""  # Explicitly malformed Authorization header
    return parts[1].strip()


def verify_service_auth(request: Request) -> None:
    """FastAPI dependency enforcing fail-closed internal service-token authentication."""
    settings: ServiceSettings = request.app.state.settings

    if not settings.auth_required:
        # Defense-in-depth: never allow unauthenticated requests in production
        if settings.env != "development":
            raise ServiceAuthError("Authentication is required.")
        return

    expected_key = settings.api_key
    if not expected_key:
        raise ServiceAuthError("Service authentication is misconfigured.")

    auth_header = request.headers.get("authorization")
    service_header = request.headers.get("x-internal-service-token")

    bearer_token = _extract_bearer_token(auth_header)
    internal_token = service_header.strip() if service_header is not None else None

    if bearer_token is None and internal_token is None:
        logger.warning(
            "Rejected unauthenticated rerank request.",
            extra={"category": "reranker_auth_rejected", "reason": "missing_token"},
        )
        raise ServiceAuthError("Missing internal service authentication token.")

    if bearer_token == "" or (internal_token is not None and not internal_token):
        logger.warning(
            "Rejected malformed rerank authentication header.",
            extra={"category": "reranker_auth_rejected", "reason": "malformed_header"},
        )
        raise ServiceAuthError("Invalid internal service authentication token.")

    if bearer_token is not None and internal_token is not None:
        if not hmac.compare_digest(
            bearer_token.encode("utf-8"), internal_token.encode("utf-8")
        ):
            logger.warning(
                "Rejected conflicting rerank authentication headers.",
                extra={"category": "reranker_auth_rejected", "reason": "conflicting_tokens"},
            )
            raise ServiceAuthError("Invalid internal service authentication token.")

    presented = bearer_token if bearer_token is not None else internal_token
    if presented is None or not hmac.compare_digest(
        presented.encode("utf-8"), expected_key.encode("utf-8")
    ):
        logger.warning(
            "Rejected unauthorized rerank request.",
            extra={"category": "reranker_auth_rejected", "reason": "invalid_token"},
        )
        raise ServiceAuthError("Invalid internal service authentication token.")
