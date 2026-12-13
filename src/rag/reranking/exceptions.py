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


class RerankerTimeoutError(RerankerError):
    """Raised when bounded inference concurrency slot acquisition times out."""


class RerankerResponseError(RerankerError):
    """Raised when reranker scoring output fails integrity, count, or index validation."""


class RerankerUnavailableError(RerankerError):
    """Raised when the internal cross-encoder model cannot be loaded or is not ready."""


class RerankerInferenceError(RerankerError):
    """Raised when internal cross-encoder scoring fails or produces non-finite logits."""
