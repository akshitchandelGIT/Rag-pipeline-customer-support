"""Tier 2 live CrossEncoder model tests for the independent reranking service.

Milestone M8 Stage 4 test suite verifying SPEC-08 (§8, §9, §10, §19.1, §20 Stage 4):
- Real cross-encoder/ms-marco-MiniLM-L-6-v2 loading, CPU inference, and unloading
- Semantic preference of policy/SOP chunks over generic Purpose/Scope intros
- Deterministic raw logits (Identity activation, unbounded negative/positive values)
- 512-token truncation='only_second' candidate truncation + >509-token query rejection
- Model loading failures & /health/ready 503 vs 200 readiness lifecycle
- Full FastAPI lifespan + authenticated POST /v1/rerank with 20 candidates on CPU
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import sys
import time
from typing import List

import pytest

fastapi = pytest.importorskip("fastapi")
torch = pytest.importorskip("torch")
sentence_transformers = pytest.importorskip("sentence_transformers")

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from huggingface_hub.errors import LocalEntryNotFoundError  # noqa: E402

from app.config import ServiceSettings  # noqa: E402
from app.errors import ServiceUnavailableError, ServiceValidationError  # noqa: E402
from app.main import create_app  # noqa: E402
from app.model import CrossEncoderManager  # noqa: E402

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _has_cached_cross_encoder() -> bool:
    try:
        from sentence_transformers import CrossEncoder

        CrossEncoder(MODEL_NAME, device="cpu", local_files_only=True)
        return True
    except (OSError, ValueError, LocalEntryNotFoundError):
        return False


HAS_CACHED_CROSS_ENCODER = _has_cached_cross_encoder()
requires_cached_model = pytest.mark.skipif(
    not HAS_CACHED_CROSS_ENCODER,
    reason=f"Cached weights for '{MODEL_NAME}' are not present locally (local_files_only=True).",
)


def _settings(**overrides) -> ServiceSettings:
    params = {
        "env": "production",
        "auth_required": True,
        "api_key": "stage4-service-test-secret",
        "device": "cpu",
        "max_length": 512,
        "local_files_only": True,
    }
    params.update(overrides)
    return ServiceSettings(**params)


def test_model_load_failure_marks_unready_and_returns_503() -> None:
    bad_settings = _settings(model_name="invalid-org/nonexistent-cross-encoder-xyz")
    manager = CrossEncoderManager(bad_settings)
    assert manager.is_ready is False

    with pytest.raises(ServiceUnavailableError):
        manager.load()
    assert manager.is_ready is False

    app = create_app(settings=bad_settings, model_manager=manager, manage_lifecycle=False)
    client = TestClient(app)
    assert client.get("/health/live").status_code == 200
    ready_resp = client.get("/health/ready")
    assert ready_resp.status_code == 503
    assert ready_resp.json()["error"]["code"] == "SERVICE_UNAVAILABLE"


@requires_cached_model
def test_real_model_lifecycle_semantic_ranking_and_raw_logits() -> None:
    settings = _settings()
    manager = CrossEncoderManager(settings)
    assert manager.is_ready is False

    t0 = time.perf_counter()
    manager.load()
    load_ms = (time.perf_counter() - t0) * 1000.0
    assert manager.is_ready is True
    assert load_ms >= 0.0

    try:
        query = "What is the refund window for monthly vs annual plans?"
        boilerplate_purpose = (
            "[Document: Refund Eligibility and Approval Policy > Purpose]\n"
            "This policy establishes guidelines for processing refund requests across customer plans."
        )
        boilerplate_scope = (
            "[Document: Refund Eligibility and Approval Policy > Scope]\n"
            "Applies to all customer billing tiers and workspace administrators."
        )
        target_refund = (
            "[Document: Refund Eligibility and Approval Policy > Standard Refund Window]\n"
            "Monthly subscribers may request a full refund within 7 days of initial billing. "
            "Annual subscribers are eligible for a full refund within 21 days of purchase."
        )
        unrelated_mfa = (
            "[Document: Account Security and MFA Guide > Enabling TOTP]\n"
            "Open Security Settings and scan the QR code with your authenticator application."
        )

        contents = [boilerplate_purpose, boilerplate_scope, unrelated_mfa, target_refund]
        scores_run1 = manager.score(query, contents, request_id="stage4-sem-1")
        scores_run2 = manager.score(query, contents, request_id="stage4-sem-2")

        assert len(scores_run1) == 4
        assert all(isinstance(s, float) and math.isfinite(s) for s in scores_run1)
        # Deterministic CPU inference across repeated calls
        assert scores_run1 == pytest.approx(scores_run2, abs=1e-5)

        # Target policy chunk must strictly outrank generic Purpose/Scope and unrelated chunks
        assert scores_run1[3] > scores_run1[0]
        assert scores_run1[3] > scores_run1[1]
        assert scores_run1[3] > scores_run1[2]

        # Raw MS MARCO logits are unbounded (unrelated passage must score negative, not [0,1] sigmoid)
        assert scores_run1[2] < 0.0
    finally:
        manager.unload()
        assert manager.is_ready is False

    with pytest.raises(ServiceUnavailableError):
        manager.score("refund window", ["some text"])


@requires_cached_model
def test_only_second_truncation_and_query_length_rejection(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _settings()
    manager = CrossEncoderManager(settings)
    manager.load()
    try:
        query = "How do I escalate an unresolved P1 outage ticket?"
        # Build >600-token candidate content with relevant lead and trailing filler
        lead = (
            "[Document: Incident Escalation SOP > P1 Escalation]\n"
            "For unresolved P1 outage tickets, page the on-call Duty Lead within 15 minutes."
        )
        filler = " ".join(["archive"] * 650)
        long_candidate = f"{lead} {filler}"
        irrelevant_candidate = "[Document: Onboarding Guide > Welcome]\nWelcome to the workspace."

        with caplog.at_level(logging.WARNING, logger="app.model"):
            scores = manager.score(
                query,
                [irrelevant_candidate, long_candidate],
                request_id="stage4-trunc-1",
            )

        assert len(scores) == 2
        assert all(math.isfinite(s) for s in scores)
        # Full query preserved and relevant lead survived truncation -> ranks above irrelevant
        assert scores[1] > scores[0]

        trunc_logs = [
            rec
            for rec in caplog.records
            if getattr(rec, "category", "") == "reranker_input_truncated"
        ]
        assert len(trunc_logs) == 1
        assert trunc_logs[0].candidate_index == 1
        assert trunc_logs[0].max_length == 512
        joined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "escalate" not in joined_logs
        assert "archive" not in joined_logs

        # Query exceeding 509 WordPiece tokens fails closed without truncating query
        oversized_query = " ".join(["token"] * 520)
        with pytest.raises(ServiceValidationError, match="token budget"):
            manager.score(oversized_query, [irrelevant_candidate], request_id="stage4-q-over")
    finally:
        manager.unload()


@requires_cached_model
def test_live_http_endpoint_lifespan_and_20_candidate_cpu_latency() -> None:
    secret = "stage4-live-http-secret"
    settings = _settings(api_key=secret)
    app = create_app(settings=settings, model_manager=None)

    candidates: List[dict] = [
        {
            "candidate_index": i,
            "content": (
                f"[Document: Policy Doc {i} > Purpose]\n"
                "This section outlines general scope and high-level customer support principles."
            ),
        }
        for i in range(19)
    ]
    # Place true SOP answer at Stage-1 index 14
    candidates.insert(
        14,
        {
            "candidate_index": 14,
            "content": (
                "[Document: Refund Approval SOP > Supervisor Threshold]\n"
                "Refunds exceeding $100 require Org_Admin supervisor approval within 3 business days."
            ),
        },
    )
    # Fix candidate_index sequentially 0..19
    for idx, item in enumerate(candidates):
        item["candidate_index"] = idx

    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json() == {
            "status": "ready",
            "model_name": MODEL_NAME,
            "device": "cpu",
            "max_length": 512,
        }

        resp = client.post(
            "/v1/rerank",
            headers={"Authorization": f"Bearer {secret}", "X-Request-ID": "stage4-http-20"},
            json={
                "query": "Which refunds require Org_Admin supervisor approval?",
                "top_k": 5,
                "candidates": candidates,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["request_id"] == "stage4-http-20"
        assert body["model_name"] == MODEL_NAME
        assert body["candidate_count"] == 20
        assert body["returned_count"] == 5
        assert body["inference_ms"] > 0.0
        assert body["results"][0]["candidate_index"] == 14
        assert body["results"][0]["rerank_rank"] == 1
        assert body["results"][0]["rerank_score"] > body["results"][1]["rerank_score"]
