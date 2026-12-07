"""Custom exception hierarchy for the RAG-side reranking subsystem.

Milestone M8 Stage 1 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§4.1)
- docs/plans/08-reranking-service-plan.md
"""

from __future__ import annotations


class RerankerError(Exception):
    """Base exception for all RAG-side reranking errors."""


class RerankerConfigError(RerankerError):
    """Raised when RerankerConfig or environment configuration is invalid."""


class RerankerValidationError(RerankerError):
    """Raised when caller inputs (query, candidates, top_k) fail pre-flight validation."""


class RerankerConnectionError(RerankerError):
    """Raised when the reranking service is unreachable or returns 5xx after retries."""


class RerankerTimeoutError(RerankerError):
    """Raised when HTTP connect or read timeout is exceeded."""


class RerankerAuthError(RerankerError):
    """Raised on HTTP 401/403 authentication failure with the reranking service."""


class RerankerResponseError(RerankerError):
    """Raised when service payload fails schema, integrity, count, or index validation."""
