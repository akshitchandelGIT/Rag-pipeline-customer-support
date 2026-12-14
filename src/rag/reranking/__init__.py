"""RAG-side reranking client subsystem.

Milestone M8 Stage 1 & Stage 3 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§4)
- docs/plans/08-reranking-service-plan.md
"""

from src.rag.reranking.client import (
    BaseRerankerClient,
    CrossEncoderRerankerClient,
    MockRerankerClient,
    build_unreranked_batch_result,
    reconstruct_reranked_results,
    validate_rerank_inputs,
)
from src.rag.reranking.exceptions import (
    RerankerConfigError,
    RerankerError,
    RerankerInferenceError,
    RerankerResponseError,
    RerankerTimeoutError,
    RerankerUnavailableError,
    RerankerValidationError,
)
from src.rag.reranking.models import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_FALLBACK_ON_ERROR,
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_DEVICE,
    DEFAULT_RERANKER_DYNAMIC_QUANTIZATION,
    DEFAULT_RERANKER_ENABLED,
    DEFAULT_RERANKER_LENGTH_BUCKET_BATCHING,
    DEFAULT_RERANKER_LOCAL_FILES_ONLY,
    DEFAULT_RERANKER_MAX_CANDIDATES,
    DEFAULT_RERANKER_MAX_CONCURRENT_REQUESTS,
    DEFAULT_RERANKER_MAX_CONTENT_CHARS,
    DEFAULT_RERANKER_MAX_LENGTH,
    DEFAULT_RERANKER_MAX_QUERY_CHARS,
    DEFAULT_RERANKER_MODEL_NAME,
    DEFAULT_RERANKER_QUEUE_TIMEOUT_SECONDS,
    DEFAULT_SKIP_SINGLE_CANDIDATE,
    VALID_RERANKER_DEVICES,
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
    "CrossEncoderRerankerClient",
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_FALLBACK_ON_ERROR",
    "DEFAULT_RERANKER_BATCH_SIZE",
    "DEFAULT_RERANKER_DEVICE",
    "DEFAULT_RERANKER_DYNAMIC_QUANTIZATION",
    "DEFAULT_RERANKER_ENABLED",
    "DEFAULT_RERANKER_LENGTH_BUCKET_BATCHING",
    "DEFAULT_RERANKER_LOCAL_FILES_ONLY",
    "DEFAULT_RERANKER_MAX_CANDIDATES",
    "DEFAULT_RERANKER_MAX_CONCURRENT_REQUESTS",
    "DEFAULT_RERANKER_MAX_CONTENT_CHARS",
    "DEFAULT_RERANKER_MAX_LENGTH",
    "DEFAULT_RERANKER_MAX_QUERY_CHARS",
    "DEFAULT_RERANKER_MODEL_NAME",
    "DEFAULT_RERANKER_QUEUE_TIMEOUT_SECONDS",
    "DEFAULT_SKIP_SINGLE_CANDIDATE",
    "MockRerankerClient",
    "QueryEmbedderProtocol",
    "RerankBatchResult",
    "RerankItemScore",
    "RerankedResult",
    "RerankerConfig",
    "RerankerConfigError",
    "RerankerError",
    "RerankerInferenceError",
    "RerankerResponseError",
    "RerankerTimeoutError",
    "RerankerUnavailableError",
    "RerankerValidationError",
    "RerankingRetriever",
    "TwoStageRetrievalResult",
    "VALID_RERANKER_DEVICES",
    "VectorStoreProtocol",
    "build_unreranked_batch_result",
    "reconstruct_reranked_results",
    "validate_rerank_inputs",
]
