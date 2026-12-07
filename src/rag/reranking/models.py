"""Immutable configuration and data models for the RAG-side reranking subsystem.

Milestone M8 Stage 1 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§4.2, §11.1, §14, §15)
- docs/plans/08-reranking-service-plan.md
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from src.rag.chunking.models import VALID_ACCESS_LEVELS
from src.rag.reranking.exceptions import RerankerConfigError, RerankerResponseError

# -----------------------------------------------------------------------------
# Constants & Approved Defaults (SPEC-08 §4.2, §11.1, Decision A & B)
# -----------------------------------------------------------------------------

DEFAULT_RERANKER_ENABLED = True
DEFAULT_RERANKER_BASE_URL = "http://127.0.0.1:8001"
DEFAULT_CONNECT_TIMEOUT_SECONDS = 2.0
DEFAULT_READ_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_RETRIES = 1
DEFAULT_RETRY_BACKOFF_SECONDS = 0.1
DEFAULT_CANDIDATE_K = 20
DEFAULT_FALLBACK_ON_ERROR = False  # Decision A: strict fail-closed default
DEFAULT_SKIP_SINGLE_CANDIDATE = False  # Decision B: send single candidates by default


# -----------------------------------------------------------------------------
# Validation Helpers
# -----------------------------------------------------------------------------


def _require_bool(value: Any, field_name: str, exc_cls: type[Exception]) -> bool:
    if not isinstance(value, bool):
        raise exc_cls(f"{field_name} must be a boolean, got {type(value).__name__}")
    return value


def _require_int(
    value: Any,
    field_name: str,
    *,
    minimum: int,
    exc_cls: type[Exception],
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise exc_cls(f"{field_name} must be an integer >= {minimum}, got {value!r}")
    return value


def _require_finite_float(
    value: Any,
    field_name: str,
    *,
    exc_cls: type[Exception],
    minimum: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc_cls(f"{field_name} must be a finite float, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise exc_cls(f"{field_name} must be finite, got {value!r}")
    if strictly_positive and fval <= 0.0:
        raise exc_cls(f"{field_name} must be > 0.0, got {value!r}")
    if minimum is not None and fval < minimum:
        raise exc_cls(f"{field_name} must be >= {minimum}, got {value!r}")
    return fval


def _normalize_base_url(raw_url: Any) -> str:
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise RerankerConfigError("base_url must be a non-empty string")
    candidate = raw_url.strip()
    if any(ch.isspace() for ch in candidate):
        raise RerankerConfigError("base_url must not contain whitespace")
    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"}:
        raise RerankerConfigError(
            f"base_url must use 'http' or 'https' scheme, got {parsed.scheme!r}"
        )
    if not parsed.netloc or not parsed.hostname:
        raise RerankerConfigError("base_url must include a valid hostname")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise RerankerConfigError(f"base_url contains an invalid port: {exc}") from exc
    if parsed.query or parsed.fragment:
        raise RerankerConfigError("base_url must not include query parameters or fragments")
    return candidate.rstrip("/")


def _parse_env_bool(env_name: str, default: bool) -> bool:
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise RerankerConfigError(
        f"Invalid {env_name} value {raw!r}: expected boolean ('true'/'false')"
    )


def _parse_env_int(env_name: str, default: int) -> int:
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise RerankerConfigError(f"Invalid {env_name} '{raw}': must be integer") from exc


def _parse_env_float(env_name: str, default: float) -> float:
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise RerankerConfigError(f"Invalid {env_name} '{raw}': must be float") from exc


# -----------------------------------------------------------------------------
# Configuration Dataclass (SPEC-08 §4.2, §11.1)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RerankerConfig:
    """Immutable configuration for the RAG-side reranking HTTP client.

    Secrets (`api_key`) are excluded from `repr()` and `str()` outputs.
    """

    enabled: bool = DEFAULT_RERANKER_ENABLED
    base_url: str = DEFAULT_RERANKER_BASE_URL
    api_key: Optional[str] = field(default=None, repr=False)
    connect_timeout_seconds: float = DEFAULT_CONNECT_TIMEOUT_SECONDS
    read_timeout_seconds: float = DEFAULT_READ_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS
    default_candidate_k: int = DEFAULT_CANDIDATE_K
    fallback_on_error: bool = DEFAULT_FALLBACK_ON_ERROR
    skip_single_candidate: bool = DEFAULT_SKIP_SINGLE_CANDIDATE

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enabled", RerankerConfigError)
        normalized_url = _normalize_base_url(self.base_url)
        object.__setattr__(self, "base_url", normalized_url)

        if self.api_key is not None:
            if not isinstance(self.api_key, str) or not self.api_key.strip():
                raise RerankerConfigError(
                    "api_key must be a non-empty string when provided"
                )
            object.__setattr__(self, "api_key", self.api_key.strip())

        connect_t = _require_finite_float(
            self.connect_timeout_seconds,
            "connect_timeout_seconds",
            exc_cls=RerankerConfigError,
            strictly_positive=True,
        )
        object.__setattr__(self, "connect_timeout_seconds", connect_t)

        read_t = _require_finite_float(
            self.read_timeout_seconds,
            "read_timeout_seconds",
            exc_cls=RerankerConfigError,
            strictly_positive=True,
        )
        object.__setattr__(self, "read_timeout_seconds", read_t)

        _require_int(
            self.max_retries,
            "max_retries",
            minimum=0,
            exc_cls=RerankerConfigError,
        )

        backoff = _require_finite_float(
            self.retry_backoff_seconds,
            "retry_backoff_seconds",
            exc_cls=RerankerConfigError,
            minimum=0.0,
        )
        object.__setattr__(self, "retry_backoff_seconds", backoff)

        _require_int(
            self.default_candidate_k,
            "default_candidate_k",
            minimum=1,
            exc_cls=RerankerConfigError,
        )
        _require_bool(self.fallback_on_error, "fallback_on_error", RerankerConfigError)
        _require_bool(
            self.skip_single_candidate, "skip_single_candidate", RerankerConfigError
        )

    def __str__(self) -> str:
        """Return safe representation omitting secrets."""
        return self.__repr__()

    @classmethod
    def from_env(cls) -> RerankerConfig:
        """Create RerankerConfig from RAG_RERANKER_* environment variables."""
        raw_api_key = os.environ.get("RAG_RERANKER_API_KEY")
        api_key = raw_api_key.strip() if raw_api_key and raw_api_key.strip() else None

        return cls(
            enabled=_parse_env_bool("RAG_RERANKER_ENABLED", DEFAULT_RERANKER_ENABLED),
            base_url=os.environ.get("RAG_RERANKER_BASE_URL", DEFAULT_RERANKER_BASE_URL),
            api_key=api_key,
            connect_timeout_seconds=_parse_env_float(
                "RAG_RERANKER_CONNECT_TIMEOUT_SECONDS", DEFAULT_CONNECT_TIMEOUT_SECONDS
            ),
            read_timeout_seconds=_parse_env_float(
                "RAG_RERANKER_READ_TIMEOUT_SECONDS", DEFAULT_READ_TIMEOUT_SECONDS
            ),
            max_retries=_parse_env_int("RAG_RERANKER_MAX_RETRIES", DEFAULT_MAX_RETRIES),
            retry_backoff_seconds=_parse_env_float(
                "RAG_RERANKER_RETRY_BACKOFF_SECONDS", DEFAULT_RETRY_BACKOFF_SECONDS
            ),
            default_candidate_k=_parse_env_int(
                "RAG_RERANKER_CANDIDATE_K", DEFAULT_CANDIDATE_K
            ),
            fallback_on_error=_parse_env_bool(
                "RAG_RERANKER_FALLBACK_ON_ERROR", DEFAULT_FALLBACK_ON_ERROR
            ),
            skip_single_candidate=_parse_env_bool(
                "RAG_RERANKER_SKIP_SINGLE_CANDIDATE", DEFAULT_SKIP_SINGLE_CANDIDATE
            ),
        )


# -----------------------------------------------------------------------------
# Wire Score & Reconstructed Result Models (SPEC-08 §4.2, §7)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RerankItemScore:
    """Validated score item returned by the reranking service for one candidate_index."""

    candidate_index: int
    rerank_score: float
    rerank_rank: int

    def __post_init__(self) -> None:
        _require_int(
            self.candidate_index,
            "candidate_index",
            minimum=0,
            exc_cls=RerankerResponseError,
        )
        score = _require_finite_float(
            self.rerank_score,
            "rerank_score",
            exc_cls=RerankerResponseError,
        )
        object.__setattr__(self, "rerank_score", score)
        _require_int(
            self.rerank_rank,
            "rerank_rank",
            minimum=1,
            exc_cls=RerankerResponseError,
        )


@dataclass(frozen=True)
class RerankedResult:
    """Authoritative locally reconstructed result pairing Stage-1 metadata with rerank score.

    Preserves Stage-1 cosine `retrieval_score` untouched and stores cross-encoder
    logit `rerank_score` separately. Exposes `similarity_score` property for
    structural compatibility with `RetrievedChunkProtocol` in M7 metrics.
    """

    document_id: str
    chunk_index: int
    title: str
    content: str
    access_level: str
    retrieval_score: float
    rerank_score: Optional[float]
    original_rank: int
    rerank_rank: int
    chunk_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise RerankerResponseError("document_id must be a non-empty string")
        _require_int(
            self.chunk_index,
            "chunk_index",
            minimum=0,
            exc_cls=RerankerResponseError,
        )
        if not isinstance(self.title, str):
            raise RerankerResponseError("title must be a string")
        if not isinstance(self.content, str):
            raise RerankerResponseError("content must be a string")
        if self.access_level not in VALID_ACCESS_LEVELS:
            raise RerankerResponseError(
                f"access_level '{self.access_level}' is not in valid set {VALID_ACCESS_LEVELS}"
            )
        ret_score = _require_finite_float(
            self.retrieval_score,
            "retrieval_score",
            exc_cls=RerankerResponseError,
        )
        object.__setattr__(self, "retrieval_score", ret_score)

        if self.rerank_score is not None:
            r_score = _require_finite_float(
                self.rerank_score,
                "rerank_score",
                exc_cls=RerankerResponseError,
            )
            object.__setattr__(self, "rerank_score", r_score)

        _require_int(
            self.original_rank,
            "original_rank",
            minimum=1,
            exc_cls=RerankerResponseError,
        )
        _require_int(
            self.rerank_rank,
            "rerank_rank",
            minimum=1,
            exc_cls=RerankerResponseError,
        )
        if self.chunk_id is not None and (
            not isinstance(self.chunk_id, str) or not self.chunk_id.strip()
        ):
            raise RerankerResponseError("chunk_id must be a non-empty string when provided")

    @property
    def similarity_score(self) -> float:
        """Alias Stage-1 cosine similarity for RetrievedChunkProtocol compatibility."""
        return self.retrieval_score

    def to_contract_dict(self) -> Dict[str, Any]:
        """Serialize result to Shared Team Contract v3.0 §5 retrieve_kb format."""
        return {
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "title": self.title,
            "content": self.content,
            "access_level": self.access_level,
            "similarity_score": round(float(self.retrieval_score), 4),
        }


@dataclass(frozen=True)
class RerankBatchResult:
    """Output returned by BaseRerankerClient.rerank()."""

    results: Tuple[RerankedResult, ...]
    reranked: bool
    model_name: Optional[str]
    rerank_ms: float
    request_id: Optional[str] = None
    fallback_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.results, tuple) or not all(
            isinstance(item, RerankedResult) for item in self.results
        ):
            raise RerankerResponseError("results must be a tuple of RerankedResult instances")
        _require_bool(self.reranked, "reranked", RerankerResponseError)
        ms = _require_finite_float(
            self.rerank_ms,
            "rerank_ms",
            exc_cls=RerankerResponseError,
            minimum=0.0,
        )
        object.__setattr__(self, "rerank_ms", ms)


@dataclass(frozen=True)
class TwoStageRetrievalResult:
    """Combined Stage-1 retrieval + Stage-2 reranking output from RerankingRetriever."""

    results: Tuple[RerankedResult, ...]
    reranked: bool
    candidate_count: int
    embed_ms: float
    db_ms: float
    rerank_ms: float
    total_ms: float
    model_name: Optional[str] = None
    request_id: Optional[str] = None
    fallback_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.results, tuple) or not all(
            isinstance(item, RerankedResult) for item in self.results
        ):
            raise RerankerResponseError("results must be a tuple of RerankedResult instances")
        _require_bool(self.reranked, "reranked", RerankerResponseError)
        _require_int(
            self.candidate_count,
            "candidate_count",
            minimum=0,
            exc_cls=RerankerResponseError,
        )
        for field_name in ("embed_ms", "db_ms", "rerank_ms", "total_ms"):
            val = _require_finite_float(
                getattr(self, field_name),
                field_name,
                exc_cls=RerankerResponseError,
                minimum=0.0,
            )
            object.__setattr__(self, field_name, val)
