"""Base reranker contract, authoritative reconstruction, mock client, and HTTP client.

Milestone M8 Stage 1 + Stage 3 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§4.3, §6, §7, §13, §14, §15, §18)
- docs/plans/08-reranking-service-plan.md
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
import math
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import uuid

import httpx

from src.rag.reranking.exceptions import (
    RerankerAuthError,
    RerankerConfigError,
    RerankerConnectionError,
    RerankerError,
    RerankerResponseError,
    RerankerTimeoutError,
    RerankerValidationError,
)
from src.rag.reranking.models import (
    RerankBatchResult,
    RerankedResult,
    RerankerConfig,
    RerankItemScore,
)
from src.rag.storage.models import KBArticleResult

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_VALID_MOCK_MODES = frozenset({"token_overlap", "reverse", "identity"})
_RETRYABLE_STATUS_CODES = frozenset({502, 503, 504})
DEFAULT_HTTP_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# -----------------------------------------------------------------------------
# Shared Validation, Reconstruction & Fallback Helpers (SPEC-08 §7, §14, §15)
# -----------------------------------------------------------------------------


def _validate_top_k(top_k: Optional[int]) -> Optional[int]:
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise RerankerValidationError(
                f"top_k must be a positive integer >= 1 or None, got {top_k!r}"
            )
    return top_k


def validate_rerank_inputs(
    query: str,
    candidates: Sequence[KBArticleResult],
    top_k: Optional[int],
) -> Tuple[str, Tuple[KBArticleResult, ...], Optional[int]]:
    """Validate rerank inputs fail-closed before any transport or scoring call."""
    if not isinstance(query, str) or not query.strip():
        raise RerankerValidationError("query must be a non-empty, non-whitespace string")

    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise RerankerValidationError("candidates must be a sequence of KBArticleResult")

    auth_candidates = tuple(candidates)
    for idx, candidate in enumerate(auth_candidates):
        if not isinstance(candidate, KBArticleResult):
            raise RerankerValidationError(
                f"candidates[{idx}] must be an instance of KBArticleResult, "
                f"got {type(candidate).__name__}"
            )
        if not candidate.content.strip():
            raise RerankerValidationError(
                f"candidates[{idx}].content must be a non-empty, non-whitespace string"
            )

    _validate_top_k(top_k)

    return query.strip(), auth_candidates, top_k


def reconstruct_reranked_results(
    candidates: Sequence[KBArticleResult],
    scored_items: Sequence[RerankItemScore],
    *,
    top_k: Optional[int] = None,
    expected_candidate_count: Optional[int] = None,
    expected_returned_count: Optional[int] = None,
) -> Tuple[RerankedResult, ...]:
    """Verify wire scores fail-closed and reconstruct results from local KBArticleResult objects."""
    auth_candidates = tuple(candidates)
    n = len(auth_candidates)
    expected_count = n if top_k is None else min(top_k, n)

    if expected_candidate_count is not None and expected_candidate_count != n:
        raise RerankerResponseError(
            f"candidate_count mismatch: expected {n}, got {expected_candidate_count}"
        )
    if expected_returned_count is not None and expected_returned_count != expected_count:
        raise RerankerResponseError(
            f"returned_count mismatch: expected {expected_count}, got {expected_returned_count}"
        )
    if len(scored_items) != expected_count:
        raise RerankerResponseError(
            f"Expected {expected_count} reranked item(s), got {len(scored_items)}"
        )

    seen_indices: Set[int] = set()
    reconstructed: List[RerankedResult] = []

    for pos, item in enumerate(scored_items, start=1):
        if not isinstance(item, RerankItemScore):
            raise RerankerResponseError(
                f"scored_items[{pos - 1}] must be RerankItemScore, got {type(item).__name__}"
            )
        idx = item.candidate_index
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= n:
            raise RerankerResponseError(
                f"candidate_index {idx!r} at rank {pos} is out of bounds [0, {n - 1}]"
            )
        if idx in seen_indices:
            raise RerankerResponseError(
                f"Duplicate candidate_index {idx} detected in reranker response"
            )
        if item.rerank_rank != pos:
            raise RerankerResponseError(
                f"Expected sequential rerank_rank {pos}, got {item.rerank_rank}"
            )
        if not math.isfinite(item.rerank_score):
            raise RerankerResponseError(
                f"Non-finite rerank_score at rank {pos}: {item.rerank_score!r}"
            )

        seen_indices.add(idx)
        orig = auth_candidates[idx]
        reconstructed.append(
            RerankedResult(
                document_id=orig.document_id,
                chunk_index=orig.chunk_index,
                title=orig.title,
                content=orig.content,
                access_level=orig.access_level,
                retrieval_score=orig.similarity_score,
                rerank_score=float(item.rerank_score),
                original_rank=idx + 1,
                rerank_rank=pos,
                chunk_id=orig.chunk_id,
            )
        )

    return tuple(reconstructed)


def build_unreranked_batch_result(
    candidates: Sequence[KBArticleResult],
    *,
    top_k: Optional[int],
    model_name: Optional[str],
    rerank_ms: float = 0.0,
    request_id: Optional[str] = None,
    fallback_reason: Optional[str] = None,
) -> RerankBatchResult:
    """Wrap Stage-1 candidates in original order without reranking (bypass or fallback)."""
    _validate_top_k(top_k)
    auth_candidates = tuple(candidates)
    sliced = auth_candidates if top_k is None else auth_candidates[:top_k]
    wrapped = tuple(
        RerankedResult(
            document_id=orig.document_id,
            chunk_index=orig.chunk_index,
            title=orig.title,
            content=orig.content,
            access_level=orig.access_level,
            retrieval_score=orig.similarity_score,
            rerank_score=None,
            original_rank=idx + 1,
            rerank_rank=idx + 1,
            chunk_id=orig.chunk_id,
        )
        for idx, orig in enumerate(sliced)
    )
    return RerankBatchResult(
        results=wrapped,
        reranked=False,
        model_name=model_name,
        rerank_ms=rerank_ms,
        request_id=request_id,
        fallback_reason=fallback_reason,
    )


def _handle_rerank_exception(
    exc: RerankerError,
    *,
    config: RerankerConfig,
    candidates: Sequence[KBArticleResult],
    top_k: Optional[int],
    model_name: Optional[str],
    elapsed_ms: float,
    request_id: Optional[str],
) -> RerankBatchResult:
    """Apply Decision A: only transient timeout/connection errors may fall back when opted in."""
    if config.fallback_on_error and isinstance(
        exc, (RerankerTimeoutError, RerankerConnectionError)
    ):
        logger.warning(
            "Reranker fallback activated on transient error.",
            extra={
                "category": "reranker_fallback_activated",
                "error_type": type(exc).__name__,
                "request_id": request_id,
                "candidate_count": len(candidates),
            },
        )
        return build_unreranked_batch_result(
            candidates,
            top_k=top_k,
            model_name=model_name,
            rerank_ms=elapsed_ms,
            request_id=request_id,
            fallback_reason=type(exc).__name__,
        )
    raise exc


# -----------------------------------------------------------------------------
# Abstract Client Protocol (SPEC-08 §4.3)
# -----------------------------------------------------------------------------


class BaseRerankerClient(ABC):
    """Abstract base class defining the transport-independent reranker client interface."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: Sequence[KBArticleResult],
        *,
        top_k: Optional[int] = None,
    ) -> RerankBatchResult:
        """Score and reorder authoritative KBArticleResult candidates."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the reranker backend is ready, False otherwise."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the configured or active reranker model."""


# -----------------------------------------------------------------------------
# Deterministic Offline Mock Client (SPEC-08 §4.3, Stage 1)
# -----------------------------------------------------------------------------


class MockRerankerClient(BaseRerankerClient):
    """Offline, deterministic mock reranker client for Tier 1 testing.

    Executes the exact input validation, Decision A/B handling, and authoritative
    local reconstruction path without network calls or model weights.
    """

    def __init__(
        self,
        *,
        mode: str = "token_overlap",
        model_name: str = "mock-cross-encoder",
        config: Optional[RerankerConfig] = None,
        healthy: bool = True,
        score_fn: Optional[Callable[[str, KBArticleResult, int], float]] = None,
        simulate_error: Optional[RerankerError] = None,
    ) -> None:
        if mode not in _VALID_MOCK_MODES and score_fn is None:
            raise RerankerConfigError(
                f"mode must be one of {sorted(_VALID_MOCK_MODES)}, got {mode!r}"
            )
        if not isinstance(model_name, str) or not model_name.strip():
            raise RerankerConfigError("model_name must be a non-empty string")
        if config is None:
            config = RerankerConfig()
        elif not isinstance(config, RerankerConfig):
            raise RerankerConfigError(
                f"config must be RerankerConfig, got {type(config).__name__}"
            )
        if not isinstance(healthy, bool):
            raise RerankerConfigError("healthy must be a boolean")
        if simulate_error is not None and not isinstance(simulate_error, RerankerError):
            raise RerankerConfigError("simulate_error must be a RerankerError instance")

        self._mode = mode
        self._model_name = model_name.strip()
        self._config = config
        self._healthy = healthy
        self._score_fn = score_fn
        self._simulate_error = simulate_error

    @property
    def model_name(self) -> str:
        """Configured mock model identifier."""
        return self._model_name

    @property
    def config(self) -> RerankerConfig:
        """Client configuration governing Decision A/B behavior."""
        return self._config

    def health_check(self) -> bool:
        """Return configured readiness state without network calls."""
        return self._healthy

    def _score_candidate(
        self,
        query: str,
        candidate: KBArticleResult,
        idx: int,
        total: int,
    ) -> float:
        if self._score_fn is not None:
            return float(self._score_fn(query, candidate, idx))
        if self._mode == "reverse":
            return float(idx)
        if self._mode == "identity":
            return float(total - idx)
        query_tokens = set(_TOKEN_PATTERN.findall(query.lower()))
        if not query_tokens:
            return 0.0
        doc_tokens = set(_TOKEN_PATTERN.findall(candidate.content.lower()))
        overlap = len(query_tokens & doc_tokens)
        return (overlap / len(query_tokens)) * 10.0 - 5.0

    def rerank(
        self,
        query: str,
        candidates: Sequence[KBArticleResult],
        *,
        top_k: Optional[int] = None,
    ) -> RerankBatchResult:
        """Deterministically score, sort, and reconstruct reranked results offline."""
        t0 = time.perf_counter()
        cleaned_query, auth_candidates, resolved_top_k = validate_rerank_inputs(
            query, candidates, top_k
        )
        n = len(auth_candidates)

        if n == 0:
            return build_unreranked_batch_result(
                auth_candidates,
                top_k=resolved_top_k,
                model_name=self._model_name,
                rerank_ms=0.0,
            )

        if n == 1 and self._config.skip_single_candidate:
            return build_unreranked_batch_result(
                auth_candidates,
                top_k=resolved_top_k,
                model_name=self._model_name,
                rerank_ms=0.0,
            )

        if self._simulate_error is not None:
            return _handle_rerank_exception(
                self._simulate_error,
                config=self._config,
                candidates=auth_candidates,
                top_k=resolved_top_k,
                model_name=self._model_name,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                request_id="mock-request",
            )

        raw_pairs = [
            (idx, self._score_candidate(cleaned_query, cand, idx, n))
            for idx, cand in enumerate(auth_candidates)
        ]
        raw_pairs.sort(key=lambda pair: (-pair[1], pair[0]))

        sliced = raw_pairs if resolved_top_k is None else raw_pairs[:resolved_top_k]
        scored_items = tuple(
            RerankItemScore(
                candidate_index=orig_idx,
                rerank_score=score,
                rerank_rank=pos,
            )
            for pos, (orig_idx, score) in enumerate(sliced, start=1)
        )

        reconstructed = reconstruct_reranked_results(
            auth_candidates,
            scored_items,
            top_k=resolved_top_k,
            expected_candidate_count=n,
            expected_returned_count=len(sliced),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RerankBatchResult(
            results=reconstructed,
            reranked=True,
            model_name=self._model_name,
            rerank_ms=elapsed_ms,
            request_id="mock-request",
        )


# -----------------------------------------------------------------------------
# HTTP Client Using httpx (SPEC-08 §4.3, §6, §7, §13, Stage 3)
# -----------------------------------------------------------------------------


class HttpRerankerClient(BaseRerankerClient):
    """HTTP client communicating with the independent FastAPI reranking service via httpx.

    Enforces connection pooling, separate connect/read timeouts, bounded transient
    retries, minimal wire payload ({query, top_k, candidates: [{candidate_index, content}]}),
    fail-closed candidate-index verification, and authoritative local reconstruction.
    """

    def __init__(
        self,
        config: Optional[RerankerConfig] = None,
        *,
        client: Optional[httpx.Client] = None,
        transport: Optional[httpx.BaseTransport] = None,
        model_name: str = DEFAULT_HTTP_MODEL_NAME,
    ) -> None:
        if config is None:
            config = RerankerConfig()
        elif not isinstance(config, RerankerConfig):
            raise RerankerConfigError(
                f"config must be RerankerConfig, got {type(config).__name__}"
            )
        if client is not None and transport is not None:
            raise RerankerConfigError(
                "Provide either an explicit httpx.Client or transport, not both"
            )
        if client is not None and not isinstance(client, httpx.Client):
            raise RerankerConfigError(
                f"client must be an instance of httpx.Client, got {type(client).__name__}"
            )
        if transport is not None and not isinstance(transport, httpx.BaseTransport):
            raise RerankerConfigError(
                f"transport must be an instance of httpx.BaseTransport, got {type(transport).__name__}"
            )
        if not isinstance(model_name, str) or not model_name.strip():
            raise RerankerConfigError("model_name must be a non-empty string")

        self._config = config
        self._model_name = model_name.strip()
        self._transport = transport
        self._client: Optional[httpx.Client] = client
        self._owns_client: bool = client is None

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            timeout = httpx.Timeout(
                timeout=self._config.read_timeout_seconds,
                connect=self._config.connect_timeout_seconds,
                read=self._config.read_timeout_seconds,
                write=self._config.read_timeout_seconds,
                pool=self._config.connect_timeout_seconds,
            )
            limits = httpx.Limits(
                max_keepalive_connections=10,
                max_connections=20,
            )
            kwargs: Dict[str, Any] = {
                "base_url": self._config.base_url,
                "timeout": timeout,
                "limits": limits,
            }
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.Client(**kwargs)
        return self._client

    def close(self) -> None:
        """Close owned httpx.Client connection pool."""
        if self._client is not None and self._owns_client:
            try:
                self._client.close()
            finally:
                self._client = None

    def __enter__(self) -> HttpRerankerClient:
        self._get_client()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    @property
    def config(self) -> RerankerConfig:
        """Client configuration."""
        return self._config

    @property
    def model_name(self) -> str:
        """Configured or last server-reported reranker model identifier."""
        return self._model_name

    def _build_headers(self, request_id: str) -> Dict[str, str]:
        headers = {"X-Request-ID": request_id}
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"
        return headers

    @staticmethod
    def _extract_safe_error_code(response: httpx.Response) -> str:
        try:
            body = response.json()
        except ValueError:
            return f"HTTP_{response.status_code}"
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            code = body["error"].get("code")
            if isinstance(code, str) and code.strip():
                return code.strip()
        return f"HTTP_{response.status_code}"

    def health_check(self) -> bool:
        """Check GET /health/ready without throwing or leaking secrets."""
        try:
            resp = self._get_client().get("/health/ready")
            if resp.status_code != 200:
                return False
            data = resp.json()
            return isinstance(data, dict) and data.get("status") == "ready"
        except (httpx.HTTPError, ValueError):
            return False

    def _dispatch_with_retries(
        self,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        *,
        request_id: str,
    ) -> httpx.Response:
        client = self._get_client()
        max_attempts = self._config.max_retries + 1

        for attempt in range(max_attempts):
            try:
                resp = client.post("/v1/rerank", json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                if attempt + 1 < max_attempts:
                    self._sleep_backoff(attempt)
                    continue
                raise RerankerTimeoutError(
                    f"Reranking request timed out ({type(exc).__name__})."
                ) from exc
            except httpx.TransportError as exc:
                if attempt + 1 < max_attempts:
                    self._sleep_backoff(attempt)
                    continue
                raise RerankerConnectionError(
                    f"Failed to connect to reranking service ({type(exc).__name__})."
                ) from exc

            if resp.status_code == 200:
                return resp

            if resp.status_code in _RETRYABLE_STATUS_CODES:
                if attempt + 1 < max_attempts:
                    self._sleep_backoff(attempt)
                    continue
                safe_code = self._extract_safe_error_code(resp)
                raise RerankerConnectionError(
                    f"Reranking service unavailable (HTTP {resp.status_code}: {safe_code})."
                )

            if resp.status_code in (401, 403):
                raise RerankerAuthError(
                    f"Reranking service authentication failed (HTTP {resp.status_code})."
                )

            if resp.status_code in (400, 422):
                safe_code = self._extract_safe_error_code(resp)
                raise RerankerResponseError(
                    f"Reranking service rejected request (HTTP {resp.status_code}: {safe_code})."
                )

            if resp.status_code >= 500:
                safe_code = self._extract_safe_error_code(resp)
                raise RerankerConnectionError(
                    f"Reranking service server error (HTTP {resp.status_code}: {safe_code})."
                )

            raise RerankerResponseError(
                f"Unexpected HTTP status {resp.status_code} from reranking service."
            )

        raise RerankerConnectionError("Reranking retries exhausted.")

    def _sleep_backoff(self, attempt: int) -> None:
        if self._config.retry_backoff_seconds > 0.0:
            time.sleep(self._config.retry_backoff_seconds * (2**attempt))

    @staticmethod
    def _parse_wire_response(
        resp: httpx.Response,
        *,
        fallback_request_id: str,
        default_model_name: str,
    ) -> Tuple[Optional[str], str, int, int, Tuple[RerankItemScore, ...]]:
        try:
            data = resp.json()
        except ValueError as exc:
            raise RerankerResponseError("Reranking service returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise RerankerResponseError("Reranking service JSON root must be an object.")

        candidate_count = data.get("candidate_count")
        returned_count = data.get("returned_count")
        raw_results = data.get("results")
        raw_model = data.get("model_name")
        raw_req_id = data.get("request_id")

        if isinstance(candidate_count, bool) or not isinstance(candidate_count, int):
            raise RerankerResponseError("Response candidate_count must be an integer.")
        if isinstance(returned_count, bool) or not isinstance(returned_count, int):
            raise RerankerResponseError("Response returned_count must be an integer.")
        if not isinstance(raw_results, list):
            raise RerankerResponseError("Response results must be a list.")

        model_name = (
            raw_model.strip()
            if isinstance(raw_model, str) and raw_model.strip()
            else default_model_name
        )
        req_id = (
            raw_req_id.strip()
            if isinstance(raw_req_id, str) and raw_req_id.strip()
            else fallback_request_id
        )

        scored_items: List[RerankItemScore] = []
        for idx, item in enumerate(raw_results):
            if not isinstance(item, dict):
                raise RerankerResponseError(
                    f"Response results[{idx}] must be an object."
                )
            for key in ("candidate_index", "rerank_score", "rerank_rank"):
                if key not in item:
                    raise RerankerResponseError(
                        f"Response results[{idx}] is missing required field '{key}'."
                    )
            scored_items.append(
                RerankItemScore(
                    candidate_index=item["candidate_index"],
                    rerank_score=item["rerank_score"],
                    rerank_rank=item["rerank_rank"],
                )
            )

        return req_id, model_name, candidate_count, returned_count, tuple(scored_items)

    def rerank(
        self,
        query: str,
        candidates: Sequence[KBArticleResult],
        *,
        top_k: Optional[int] = None,
    ) -> RerankBatchResult:
        """Send minimal candidate payload over HTTP and reconstruct authoritative results."""
        t0 = time.perf_counter()
        cleaned_query, auth_candidates, resolved_top_k = validate_rerank_inputs(
            query, candidates, top_k
        )
        n = len(auth_candidates)

        if n == 0:
            return build_unreranked_batch_result(
                auth_candidates,
                top_k=resolved_top_k,
                model_name=self._model_name,
                rerank_ms=0.0,
            )

        if n == 1 and self._config.skip_single_candidate:
            return build_unreranked_batch_result(
                auth_candidates,
                top_k=resolved_top_k,
                model_name=self._model_name,
                rerank_ms=0.0,
            )

        request_id = str(uuid.uuid4())
        payload: Dict[str, Any] = {
            "query": cleaned_query,
            "top_k": resolved_top_k,
            "candidates": [
                {"candidate_index": idx, "content": cand.content}
                for idx, cand in enumerate(auth_candidates)
            ],
        }
        headers = self._build_headers(request_id)

        try:
            resp = self._dispatch_with_retries(payload, headers, request_id=request_id)
            (
                resp_request_id,
                resp_model_name,
                cand_count,
                ret_count,
                scored_items,
            ) = self._parse_wire_response(
                resp,
                fallback_request_id=request_id,
                default_model_name=self._model_name,
            )
            reconstructed = reconstruct_reranked_results(
                auth_candidates,
                scored_items,
                top_k=resolved_top_k,
                expected_candidate_count=cand_count,
                expected_returned_count=ret_count,
            )
            self._model_name = resp_model_name
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.debug(
                "Completed HTTP rerank request.",
                extra={
                    "category": "http_rerank_completed",
                    "request_id": resp_request_id,
                    "candidate_count": n,
                    "returned_count": len(reconstructed),
                    "rerank_ms": round(elapsed_ms, 3),
                },
            )
            return RerankBatchResult(
                results=reconstructed,
                reranked=True,
                model_name=resp_model_name,
                rerank_ms=elapsed_ms,
                request_id=resp_request_id,
            )
        except RerankerError as exc:
            return _handle_rerank_exception(
                exc,
                config=self._config,
                candidates=auth_candidates,
                top_k=resolved_top_k,
                model_name=self._model_name,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                request_id=request_id,
            )
