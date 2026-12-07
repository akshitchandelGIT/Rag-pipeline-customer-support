"""RAG-side reranking client subsystem.

Milestone M8 Stage 1 & Stage 3 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§4)
- docs/plans/08-reranking-service-plan.md
"""

from src.rag.reranking.client import (
    DEFAULT_HTTP_MODEL_NAME,
    BaseRerankerClient,
    HttpRerankerClient,
    MockRerankerClient,
    build_unreranked_batch_result,
    reconstruct_reranked_results,
    validate_rerank_inputs,
)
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
    DEFAULT_CANDIDATE_K,
    DEFAULT_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_FALLBACK_ON_ERROR,
    DEFAULT_MAX_RETRIES,
    DEFAULT_READ_TIMEOUT_SECONDS,
    DEFAULT_RERANKER_BASE_URL,
    DEFAULT_RERANKER_ENABLED,
    DEFAULT_RETRY_BACKOFF_SECONDS,
    DEFAULT_SKIP_SINGLE_CANDIDATE,
    RerankBatchResult,
    RerankedResult,
    RerankerConfig,
    RerankItemScore,
    TwoStageRetrievalResult,
)
from src.rag.reranking.retriever import (
    QueryEmbedderProtocol,
    RerankingRetriever,
    VectorStoreProtocol,
)

__all__ = [
    "BaseRerankerClient",
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_CONNECT_TIMEOUT_SECONDS",
    "DEFAULT_FALLBACK_ON_ERROR",
    "DEFAULT_HTTP_MODEL_NAME",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_READ_TIMEOUT_SECONDS",
    "DEFAULT_RERANKER_BASE_URL",
    "DEFAULT_RERANKER_ENABLED",
    "DEFAULT_RETRY_BACKOFF_SECONDS",
    "DEFAULT_SKIP_SINGLE_CANDIDATE",
    "HttpRerankerClient",
    "MockRerankerClient",
    "QueryEmbedderProtocol",
    "RerankBatchResult",
    "RerankItemScore",
    "RerankedResult",
    "RerankerAuthError",
    "RerankerConfig",
    "RerankerConfigError",
    "RerankerConnectionError",
    "RerankerError",
    "RerankerResponseError",
    "RerankerTimeoutError",
    "RerankerValidationError",
    "RerankingRetriever",
    "TwoStageRetrievalResult",
    "VectorStoreProtocol",
    "build_unreranked_batch_result",
    "reconstruct_reranked_results",
    "validate_rerank_inputs",
]
