"""FastAPI application factory, lifespan lifecycle, and reranking/health endpoints.

Milestone M8 Stage 2 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§5, §6, §9, §10, §18)
- docs/plans/08-reranking-service-plan.md
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import re
import time
from typing import AsyncIterator, Optional
import uuid

from fastapi import Depends, FastAPI, Request, Response

from app.auth import verify_service_auth
from app.config import ServiceSettings
from app.errors import ServiceUnavailableError, register_exception_handlers
from app.model import BaseRerankerModelManager, CrossEncoderManager
from app.schemas import (
    HealthLiveResponse,
    HealthReadyResponse,
    RerankCandidateOut,
    RerankRequest,
    RerankResponse,
    validate_request_bounds,
)

logger = logging.getLogger(__name__)

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _resolve_request_id(raw_header: Optional[str]) -> str:
    if raw_header is not None:
        cleaned = raw_header.strip()
        if _REQUEST_ID_PATTERN.match(cleaned):
            return cleaned
    return str(uuid.uuid4())


def create_app(
    settings: Optional[ServiceSettings] = None,
    model_manager: Optional[BaseRerankerModelManager] = None,
    *,
    manage_lifecycle: Optional[bool] = None,
) -> FastAPI:
    """Create configured FastAPI reranking service application.

    Args:
        settings: Optional ServiceSettings. Defaults to ServiceSettings.from_env().
        model_manager: Optional injected model manager (for Tier 1 stub tests).
        manage_lifecycle: Whether lifespan calls load()/unload(). Defaults to True
            when model_manager is omitted, False when a test manager is injected.
    """
    resolved_settings = settings if settings is not None else ServiceSettings.from_env()
    resolved_manager: BaseRerankerModelManager = (
        model_manager
        if model_manager is not None
        else CrossEncoderManager(resolved_settings)
    )
    should_manage = (
        (model_manager is None) if manage_lifecycle is None else bool(manage_lifecycle)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if should_manage:
            app.state.model_manager.load()
        try:
            yield
        finally:
            if should_manage:
                app.state.model_manager.unload()

    app = FastAPI(
        title="RAG Reranking Service",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.model_manager = resolved_manager

    register_exception_handlers(app)

    @app.get("/health/live", response_model=HealthLiveResponse)
    def health_live() -> HealthLiveResponse:
        """Non-blocking liveness probe returning process availability."""
        return HealthLiveResponse(status="alive")

    @app.get("/health/ready", response_model=HealthReadyResponse)
    def health_ready(request: Request) -> HealthReadyResponse:
        """Readiness probe verifying model weights are loaded in memory."""
        manager: BaseRerankerModelManager = request.app.state.model_manager
        if not manager.is_ready:
            raise ServiceUnavailableError("Reranking model is not loaded.")
        return HealthReadyResponse(
            status="ready",
            model_name=manager.model_name,
            device=manager.device,
            max_length=manager.max_length,
        )

    @app.post(
        "/v1/rerank",
        response_model=RerankResponse,
        dependencies=[Depends(verify_service_auth)],
    )
    def rerank_candidates(
        payload: RerankRequest,
        request: Request,
        response: Response,
    ) -> RerankResponse:
        """Score and reorder supplied candidates in a worker threadpool."""
        cfg: ServiceSettings = request.app.state.settings
        manager: BaseRerankerModelManager = request.app.state.model_manager
        request_id = _resolve_request_id(request.headers.get("x-request-id"))
        response.headers["X-Request-ID"] = request_id

        validate_request_bounds(payload, cfg)

        candidate_count = len(payload.candidates)
        if candidate_count == 0:
            logger.info(
                "Completed empty rerank request.",
                extra={
                    "category": "rerank_completed",
                    "request_id": request_id,
                    "candidate_count": 0,
                    "returned_count": 0,
                    "inference_ms": 0.0,
                    "status_code": 200,
                },
            )
            return RerankResponse(
                request_id=request_id,
                model_name=manager.model_name,
                candidate_count=0,
                returned_count=0,
                inference_ms=0.0,
                results=[],
            )

        t0 = time.perf_counter()
        contents = [cand.content for cand in payload.candidates]
        scores = manager.score(payload.query, contents, request_id=request_id)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        scored_pairs = [
            (cand.candidate_index, float(score))
            for cand, score in zip(payload.candidates, scores)
        ]
        # Deterministic sort: descending score, tie-break ascending candidate_index
        scored_pairs.sort(key=lambda pair: (-pair[1], pair[0]))

        sliced = (
            scored_pairs if payload.top_k is None else scored_pairs[: payload.top_k]
        )
        results = [
            RerankCandidateOut(
                candidate_index=cand_idx,
                rerank_score=score,
                rerank_rank=pos,
            )
            for pos, (cand_idx, score) in enumerate(sliced, start=1)
        ]

        logger.info(
            "Completed rerank request.",
            extra={
                "category": "rerank_completed",
                "request_id": request_id,
                "candidate_count": candidate_count,
                "returned_count": len(results),
                "inference_ms": round(inference_ms, 3),
                "status_code": 200,
            },
        )
        return RerankResponse(
            request_id=request_id,
            model_name=manager.model_name,
            candidate_count=candidate_count,
            returned_count=len(results),
            inference_ms=round(inference_ms, 3),
            results=results,
        )

    return app
