"""Strict Pydantic v2 request and response schemas for the reranking service.

Milestone M8 Stage 2 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§6.2, §6.3, §7)
- docs/plans/08-reranking-service-plan.md
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from app.config import ServiceSettings
from app.errors import ServiceValidationError


class RerankCandidateIn(BaseModel):
    """Minimal candidate payload containing only index and text to score."""

    model_config = ConfigDict(extra="forbid")

    candidate_index: StrictInt = Field(..., ge=0)
    content: StrictStr

    @field_validator("content")
    @classmethod
    def _validate_content_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must be non-empty")
        return value


class RerankRequest(BaseModel):
    """Minimal reranking request rejecting extra fields and duplicate candidate indices."""

    model_config = ConfigDict(extra="forbid")

    query: StrictStr
    top_k: Optional[StrictInt] = Field(default=None, ge=1)
    candidates: List[RerankCandidateIn]

    @field_validator("query")
    @classmethod
    def _validate_query_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must be non-empty")
        return value

    @model_validator(mode="after")
    def _validate_unique_candidate_indices(self) -> RerankRequest:
        indices = [cand.candidate_index for cand in self.candidates]
        if len(set(indices)) != len(indices):
            raise ValueError("candidate_index values must be unique within request")
        return self


class RerankCandidateOut(BaseModel):
    """Minimal scored output referencing candidate_index without mutating identity."""

    candidate_index: int
    rerank_score: float
    rerank_rank: int


class RerankResponse(BaseModel):
    """Response envelope returned by POST /v1/rerank."""

    request_id: str
    model_name: str
    candidate_count: int
    returned_count: int
    inference_ms: float
    results: List[RerankCandidateOut]


class HealthLiveResponse(BaseModel):
    """Liveness probe response."""

    status: Literal["alive"] = "alive"


class HealthReadyResponse(BaseModel):
    """Readiness probe response exposing non-sensitive model metadata only."""

    status: Literal["ready"] = "ready"
    model_name: str
    device: str
    max_length: int


def validate_request_bounds(payload: RerankRequest, settings: ServiceSettings) -> None:
    """Enforce dynamic ServiceSettings size bounds without echoing sensitive text."""
    if len(payload.query) > settings.max_query_chars:
        raise ServiceValidationError(
            f"query exceeds maximum length of {settings.max_query_chars} characters."
        )
    if len(payload.candidates) > settings.max_candidates:
        raise ServiceValidationError(
            f"candidates count exceeds maximum of {settings.max_candidates}."
        )
    if payload.top_k is not None and payload.top_k > settings.max_candidates:
        raise ServiceValidationError(
            f"top_k exceeds maximum of {settings.max_candidates}."
        )
    for idx, cand in enumerate(payload.candidates):
        if len(cand.content) > settings.max_content_chars:
            raise ServiceValidationError(
                f"candidates[{idx}].content exceeds maximum length of "
                f"{settings.max_content_chars} characters."
            )
