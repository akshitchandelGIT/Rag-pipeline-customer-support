"""Composable two-stage retriever combining embedding, pgvector storage, and reranking.

Milestone M8 Stage 3 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§4.4, §7, §16)
- docs/plans/08-reranking-service-plan.md
"""

from __future__ import annotations

import time
from typing import List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from src.rag.reranking.client import (
    BaseRerankerClient,
    build_unreranked_batch_result,
)
from src.rag.reranking.exceptions import RerankerConfigError, RerankerValidationError
from src.rag.reranking.models import DEFAULT_CANDIDATE_K, TwoStageRetrievalResult
from src.rag.storage.models import KBArticleResult


@runtime_checkable
class QueryEmbedderProtocol(Protocol):
    """Structural interface matching M4/M5 EmbeddingPipeline."""

    def embed_query(self, query: str) -> Tuple[float, ...]: ...


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """Structural interface matching M6 PgVectorStore."""

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[KBArticleResult]: ...


class RerankingRetriever:
    """Orchestrates Stage-1 SQL-prefiltered retrieval followed by Stage-2 reranking."""

    def __init__(
        self,
        pipeline: QueryEmbedderProtocol,
        store: VectorStoreProtocol,
        reranker: Optional[BaseRerankerClient] = None,
        *,
        default_candidate_k: int = DEFAULT_CANDIDATE_K,
    ) -> None:
        if not isinstance(pipeline, QueryEmbedderProtocol):
            raise RerankerConfigError(
                "pipeline must implement embed_query(query: str) -> Tuple[float, ...]"
            )
        if not isinstance(store, VectorStoreProtocol):
            raise RerankerConfigError(
                "store must implement query_similar(query_vector, org_id, authorized_tiers, limit)"
            )
        if reranker is not None and not isinstance(reranker, BaseRerankerClient):
            raise RerankerConfigError(
                f"reranker must be BaseRerankerClient or None, got {type(reranker).__name__}"
            )
        if (
            isinstance(default_candidate_k, bool)
            or not isinstance(default_candidate_k, int)
            or default_candidate_k < 1
        ):
            raise RerankerConfigError(
                f"default_candidate_k must be an integer >= 1, got {default_candidate_k!r}"
            )

        self._pipeline = pipeline
        self._store = store
        self._reranker = reranker
        self._default_candidate_k = default_candidate_k

    @property
    def reranker(self) -> Optional[BaseRerankerClient]:
        """Configured Stage-2 reranker client, if any."""
        return self._reranker

    def _is_reranking_enabled(self) -> bool:
        if self._reranker is None:
            return False
        cfg = getattr(self._reranker, "config", None)
        if cfg is not None and hasattr(cfg, "enabled"):
            return bool(cfg.enabled)
        return True

    def retrieve(
        self,
        query: str,
        org_id: str,
        authorized_tiers: Sequence[str],
        *,
        top_k: int = 5,
        candidate_k: Optional[int] = None,
    ) -> TwoStageRetrievalResult:
        """Execute Stage-1 authorized retrieval and optional Stage-2 reranking."""
        if not isinstance(query, str) or not query.strip():
            raise RerankerValidationError("query must be a non-empty, non-whitespace string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise RerankerValidationError(
                f"top_k must be an integer >= 1, got {top_k!r}"
            )

        if candidate_k is not None:
            if (
                isinstance(candidate_k, bool)
                or not isinstance(candidate_k, int)
                or candidate_k < 1
            ):
                raise RerankerValidationError(
                    f"candidate_k must be an integer >= 1, got {candidate_k!r}"
                )
            if candidate_k < top_k:
                raise RerankerValidationError(
                    f"candidate_k ({candidate_k}) must be >= top_k ({top_k})"
                )
            resolved_candidate_k = candidate_k
        else:
            resolved_candidate_k = max(top_k, self._default_candidate_k)

        rerank_enabled = self._is_reranking_enabled()
        stage1_limit = resolved_candidate_k if rerank_enabled else top_k

        t0 = time.perf_counter()
        query_vector = self._pipeline.embed_query(query.strip())
        t1 = time.perf_counter()
        candidates = self._store.query_similar(
            query_vector,
            org_id=org_id,
            authorized_tiers=authorized_tiers,
            limit=stage1_limit,
        )
        t2 = time.perf_counter()

        embed_ms = (t1 - t0) * 1000.0
        db_ms = (t2 - t1) * 1000.0

        if not rerank_enabled or self._reranker is None:
            unreranked = build_unreranked_batch_result(
                candidates,
                top_k=top_k,
                model_name=None,
                rerank_ms=0.0,
            )
            return TwoStageRetrievalResult(
                results=unreranked.results,
                reranked=False,
                candidate_count=len(candidates),
                embed_ms=embed_ms,
                db_ms=db_ms,
                rerank_ms=0.0,
                total_ms=embed_ms + db_ms,
                model_name=None,
                request_id=None,
                fallback_reason=None,
            )

        batch = self._reranker.rerank(query, candidates, top_k=top_k)
        return TwoStageRetrievalResult(
            results=batch.results,
            reranked=batch.reranked,
            candidate_count=len(candidates),
            embed_ms=embed_ms,
            db_ms=db_ms,
            rerank_ms=batch.rerank_ms,
            total_ms=embed_ms + db_ms + batch.rerank_ms,
            model_name=batch.model_name,
            request_id=batch.request_id,
            fallback_reason=batch.fallback_reason,
        )
