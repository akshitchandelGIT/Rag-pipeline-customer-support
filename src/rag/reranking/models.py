"""Immutable configuration and data models for the RAG-side reranking subsystem.

Milestone M8 Stage 1 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§4.2, §11.1, §14, §15)
- docs/plans/08-reranking-service-plan.md
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any, Dict, Optional, Tuple

from src.rag.chunking.models import VALID_ACCESS_LEVELS
from src.rag.reranking.exceptions import RerankerConfigError, RerankerResponseError

# -----------------------------------------------------------------------------
# Constants & Approved Defaults (SPEC-08 §4.2, Decision A & B, M10 Consolidation)
# -----------------------------------------------------------------------------

DEFAULT_RERANKER_ENABLED = True
DEFAULT_CANDIDATE_K = 20
DEFAULT_FALLBACK_ON_ERROR = False  # Decision A: strict fail-closed default
DEFAULT_SKIP_SINGLE_CANDIDATE = False  # Decision B: send single candidates by default
DEFAULT_RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_DEVICE = "cpu"
DEFAULT_RERANKER_MAX_LENGTH = 512
DEFAULT_RERANKER_BATCH_SIZE = 32
DEFAULT_RERANKER_LOCAL_FILES_ONLY = False
DEFAULT_RERANKER_MAX_CANDIDATES = 50
DEFAULT_RERANKER_MAX_QUERY_CHARS = 4096
DEFAULT_RERANKER_MAX_CONTENT_CHARS = 16384
DEFAULT_RERANKER_MAX_CONCURRENT_REQUESTS = 2
DEFAULT_RERANKER_QUEUE_TIMEOUT_SECONDS = 5.0
DEFAULT_RERANKER_LENGTH_BUCKET_BATCHING = True
DEFAULT_RERANKER_DYNAMIC_QUANTIZATION = False
VALID_RERANKER_DEVICES = frozenset({"cpu", "cuda", "auto"})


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
    """Immutable configuration for the internal cross-encoder reranking subsystem."""

    enabled: bool = DEFAULT_RERANKER_ENABLED
    default_candidate_k: int = DEFAULT_CANDIDATE_K
    fallback_on_error: bool = DEFAULT_FALLBACK_ON_ERROR
    skip_single_candidate: bool = DEFAULT_SKIP_SINGLE_CANDIDATE
    model_name: str = DEFAULT_RERANKER_MODEL_NAME
    device: str = DEFAULT_RERANKER_DEVICE
    max_length: int = DEFAULT_RERANKER_MAX_LENGTH
    batch_size: int = DEFAULT_RERANKER_BATCH_SIZE
    local_files_only: bool = DEFAULT_RERANKER_LOCAL_FILES_ONLY
    max_candidates: int = DEFAULT_RERANKER_MAX_CANDIDATES
    max_query_chars: int = DEFAULT_RERANKER_MAX_QUERY_CHARS
    max_content_chars: int = DEFAULT_RERANKER_MAX_CONTENT_CHARS
    max_concurrent_requests: int = DEFAULT_RERANKER_MAX_CONCURRENT_REQUESTS
    queue_timeout_seconds: float = DEFAULT_RERANKER_QUEUE_TIMEOUT_SECONDS
    length_bucket_batching: bool = DEFAULT_RERANKER_LENGTH_BUCKET_BATCHING
    dynamic_quantization: bool = DEFAULT_RERANKER_DYNAMIC_QUANTIZATION

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enabled", RerankerConfigError)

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

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise RerankerConfigError("model_name must be a non-empty string")
        object.__setattr__(self, "model_name", self.model_name.strip())

        if (
            not isinstance(self.device, str)
            or self.device.strip().lower() not in VALID_RERANKER_DEVICES
        ):
            raise RerankerConfigError(
                f"device must be one of {sorted(VALID_RERANKER_DEVICES)}, got {self.device!r}"
            )
        object.__setattr__(self, "device", self.device.strip().lower())

        _require_int(
            self.max_length, "max_length", minimum=8, exc_cls=RerankerConfigError
        )
        _require_int(
            self.batch_size, "batch_size", minimum=1, exc_cls=RerankerConfigError
        )
        _require_bool(self.local_files_only, "local_files_only", RerankerConfigError)
        _require_int(
            self.max_candidates,
            "max_candidates",
            minimum=1,
            exc_cls=RerankerConfigError,
        )
        _require_int(
            self.max_query_chars,
            "max_query_chars",
            minimum=1,
            exc_cls=RerankerConfigError,
        )
        _require_int(
            self.max_content_chars,
            "max_content_chars",
            minimum=1,
            exc_cls=RerankerConfigError,
        )
        _require_int(
            self.max_concurrent_requests,
            "max_concurrent_requests",
            minimum=1,
            exc_cls=RerankerConfigError,
        )
        q_timeout = _require_finite_float(
            self.queue_timeout_seconds,
            "queue_timeout_seconds",
            exc_cls=RerankerConfigError,
            strictly_positive=True,
        )
        object.__setattr__(self, "queue_timeout_seconds", q_timeout)
        _require_bool(
            self.length_bucket_batching,
            "length_bucket_batching",
            RerankerConfigError,
        )
        _require_bool(
            self.dynamic_quantization,
            "dynamic_quantization",
            RerankerConfigError,
        )
        if self.dynamic_quantization and self.device == "cuda":
            raise RerankerConfigError(
                "dynamic_quantization is only supported on CPU, not device='cuda'"
            )

    def __str__(self) -> str:
        """Return safe representation omitting secrets."""
        return self.__repr__()

    @classmethod
    def from_env(cls) -> RerankerConfig:
        """Create RerankerConfig from RAG_RERANKER_* environment variables."""
        return cls(
            enabled=_parse_env_bool("RAG_RERANKER_ENABLED", DEFAULT_RERANKER_ENABLED),
            default_candidate_k=_parse_env_int(
                "RAG_RERANKER_CANDIDATE_K", DEFAULT_CANDIDATE_K
            ),
            fallback_on_error=_parse_env_bool(
                "RAG_RERANKER_FALLBACK_ON_ERROR", DEFAULT_FALLBACK_ON_ERROR
            ),
            skip_single_candidate=_parse_env_bool(
                "RAG_RERANKER_SKIP_SINGLE_CANDIDATE", DEFAULT_SKIP_SINGLE_CANDIDATE
            ),
            model_name=os.environ.get(
                "RAG_RERANKER_MODEL_NAME", DEFAULT_RERANKER_MODEL_NAME
            ),
            device=os.environ.get("RAG_RERANKER_DEVICE", DEFAULT_RERANKER_DEVICE),
            max_length=_parse_env_int(
                "RAG_RERANKER_MAX_LENGTH", DEFAULT_RERANKER_MAX_LENGTH
            ),
            batch_size=_parse_env_int(
                "RAG_RERANKER_BATCH_SIZE", DEFAULT_RERANKER_BATCH_SIZE
            ),
            local_files_only=_parse_env_bool(
                "RAG_RERANKER_LOCAL_FILES_ONLY", DEFAULT_RERANKER_LOCAL_FILES_ONLY
            ),
            max_candidates=_parse_env_int(
                "RAG_RERANKER_MAX_CANDIDATES", DEFAULT_RERANKER_MAX_CANDIDATES
            ),
            max_query_chars=_parse_env_int(
                "RAG_RERANKER_MAX_QUERY_CHARS", DEFAULT_RERANKER_MAX_QUERY_CHARS
            ),
            max_content_chars=_parse_env_int(
                "RAG_RERANKER_MAX_CONTENT_CHARS", DEFAULT_RERANKER_MAX_CONTENT_CHARS
            ),
            max_concurrent_requests=_parse_env_int(
                "RAG_RERANKER_MAX_CONCURRENT_REQUESTS",
                DEFAULT_RERANKER_MAX_CONCURRENT_REQUESTS,
            ),
            queue_timeout_seconds=_parse_env_float(
                "RAG_RERANKER_QUEUE_TIMEOUT_SECONDS",
                DEFAULT_RERANKER_QUEUE_TIMEOUT_SECONDS,
            ),
            length_bucket_batching=_parse_env_bool(
                "RAG_RERANKER_LENGTH_BUCKET_BATCHING",
                DEFAULT_RERANKER_LENGTH_BUCKET_BATCHING,
            ),
            dynamic_quantization=_parse_env_bool(
                "RAG_RERANKER_DYNAMIC_QUANTIZATION",
                DEFAULT_RERANKER_DYNAMIC_QUANTIZATION,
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
