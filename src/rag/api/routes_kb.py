"""FastAPI routes for Orchestrator knowledge-base retrieval (`POST /v1/kb/retrieve`)."""

from __future__ import annotations

from contextlib import nullcontext
import logging
from typing import Any

from fastapi import APIRouter, Depends, Request, status

from src.rag.api.auth import RetrievalScope, resolve_retrieval_scope
from src.rag.api.errors import ServiceUnavailableError, UnprocessableError
from src.rag.api.schemas import KBRetrieveItem, KBRetrieveRequest, KBRetrieveResponse
from src.rag.embeddings.models import EmbeddingError, EmbeddingValidationError
from src.rag.reranking.exceptions import (
    RerankerError,
    RerankerValidationError,
)
from src.rag.storage.exceptions import (
    StorageConnectionError,
    StorageError,
    StorageValidationError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/kb", tags=["retrieval"])


@router.post(
    "/retrieve",
    status_code=status.HTTP_200_OK,
    response_model=KBRetrieveResponse,
)
def retrieve_kb(
    request: Request,
    payload: KBRetrieveRequest,
    scope: RetrievalScope = Depends(resolve_retrieval_scope),
) -> KBRetrieveResponse:
    """Execute SQL-prefiltered, tenant- and tier-isolated two-stage KB retrieval."""
    retriever: Any = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise ServiceUnavailableError("Knowledge retrieval service is not initialized.")

    retrieval_lock = getattr(request.app.state, "retrieval_lock", None)
    lock_ctx = retrieval_lock if retrieval_lock is not None else nullcontext()

    try:
        with lock_ctx:
            batch = retriever.retrieve(
                payload.query,
                org_id=scope.org_id,
                authorized_tiers=scope.authorized_tiers,
                top_k=payload.limit,
            )
    except (
        EmbeddingValidationError,
        RerankerValidationError,
        StorageValidationError,
    ) as exc:
        raise UnprocessableError(str(exc)) from exc
    except (EmbeddingError, RerankerError, StorageConnectionError, StorageError) as exc:
        logger.error(
            "Knowledge retrieval backend failed.",
            extra={
                "category": "kb_retrieve_failed",
                "org_id": scope.org_id,
                "error_type": type(exc).__name__,
            },
        )
        raise ServiceUnavailableError(
            "Knowledge retrieval dependencies are temporarily unavailable."
        ) from exc

    items = [
        KBRetrieveItem(**result.to_contract_dict())
        for result in batch.results
    ]
    logger.info(
        "Completed knowledge retrieval request.",
        extra={
            "category": "kb_retrieve_completed",
            "org_id": scope.org_id,
            "tier_count": len(scope.authorized_tiers),
            "limit": payload.limit,
            "result_count": len(items),
            "reranked": bool(getattr(batch, "reranked", False)),
            "total_ms": round(float(getattr(batch, "total_ms", 0.0)), 2),
        },
    )
    return KBRetrieveResponse(results=items)
