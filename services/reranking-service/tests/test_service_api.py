"""Tier 1 offline API, auth, validation, concurrency, and privacy tests for reranking service.

Milestone M8 Stage 2 test suite verifying SPEC-08 (§5, §6, §8.2, §9, §10, §18, §19.1):
- Zero model weights downloaded; uses injected stub / pure-Python fake CrossEncoder
- Zero PostgreSQL or src.rag imports
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Sequence
from unittest import mock

import pytest

fastapi = pytest.importorskip("fastapi")

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import ServiceConfigError, ServiceSettings  # noqa: E402
from app.errors import ServiceInferenceError  # noqa: E402
from app.main import create_app  # noqa: E402
from app.model import BaseRerankerModelManager, CrossEncoderManager  # noqa: E402


# -----------------------------------------------------------------------------
# Offline Test Doubles (Zero PyTorch / HuggingFace Dependency)
# -----------------------------------------------------------------------------


class StubModelManager(BaseRerankerModelManager):
    """Deterministic stub model manager for Tier 1 FastAPI endpoint testing."""

    def __init__(
        self,
        *,
        ready: bool = True,
        scores_by_substr: OptionalDict = None,
        delay_seconds: float = 0.0,
        raise_error: Exception | None = None,
        block_event: threading.Event | None = None,
        entered_event: threading.Event | None = None,
    ) -> None:
        self._ready = ready
        self._scores_by_substr: Dict[str, float] = scores_by_substr or {}
        self._delay_seconds = delay_seconds
        self._raise_error = raise_error
        self._block_event = block_event
        self._entered_event = entered_event
        self.load_calls = 0
        self.unload_calls = 0

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def model_name(self) -> str:
        return "cross-encoder/ms-marco-MiniLM-L-6-v2"

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def max_length(self) -> int:
        return 512

    def load(self) -> None:
        self.load_calls += 1
        self._ready = True

    def unload(self) -> None:
        self.unload_calls += 1
        self._ready = False

    def score(
        self,
        query: str,
        contents: Sequence[str],
        *,
        request_id: str = "",
    ) -> List[float]:
        if not self._ready:
            from app.errors import ServiceUnavailableError

            raise ServiceUnavailableError("Reranking model is not loaded.")
        if self._entered_event is not None:
            self._entered_event.set()
        if self._block_event is not None:
            self._block_event.wait(timeout=5.0)
        if self._delay_seconds > 0:
            time.sleep(self._delay_seconds)
        if self._raise_error is not None:
            raise self._raise_error

        q_words = set(query.lower().split())
        out: List[float] = []
        for idx, text in enumerate(contents):
            matched_score = None
            for key, val in self._scores_by_substr.items():
                if key in text:
                    matched_score = val
                    break
            if matched_score is not None:
                out.append(float(matched_score))
            else:
                overlap = len(q_words & set(text.lower().split()))
                out.append(float(overlap) * 2.5 - 3.0 - idx * 0.01)
        return out


OptionalDict = Dict[str, float] | None


class _FakeTensor:
    """Minimal tensor-like container supporting .detach().cpu().tolist()."""

    def __init__(self, data: Any) -> None:
        self._data = data

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def to(self, _device: Any) -> _FakeTensor:
        return self

    def list(self) -> Any:
        return self._data

    def tolist(self) -> Any:
        return self._data


class _FakeTokenizer:
    """Pure-Python whitespace tokenizer capturing truncation/max_length args."""

    def __init__(self) -> None:
        self.batch_calls: List[Dict[str, Any]] = []

    def __call__(
        self,
        text_or_queries: Any,
        text_pair: Any = None,
        *,
        add_special_tokens: bool = True,
        padding: bool = False,
        truncation: Any = False,
        max_length: int | None = None,
        return_tensors: str | None = None,
    ) -> Dict[str, Any]:
        if text_pair is None:
            if isinstance(text_or_queries, str):
                return {"input_ids": list(range(len(text_or_queries.split())))}
            return {
                "input_ids": [list(range(len(item.split()))) for item in text_or_queries]
            }

        self.batch_calls.append(
            {
                "queries": list(text_or_queries),
                "contents": list(text_pair),
                "padding": padding,
                "truncation": truncation,
                "max_length": max_length,
                "return_tensors": return_tensors,
            }
        )
        # Preserve query tokens and truncate second sequence if truncation == "only_second"
        input_ids: List[List[int]] = []
        for q, c in zip(text_or_queries, text_pair):
            q_len = len(q.split())
            c_len = len(c.split())
            if truncation == "only_second" and max_length is not None:
                allowed_c = max(0, max_length - q_len - 3)
                c_len = min(c_len, allowed_c)
            input_ids.append([101] + [1] * q_len + [102] + [2] * c_len + [102])
        return {"input_ids": _FakeTensor(input_ids)}


class _FakeHFModel:
    """Minimal sequence-classification model stub returning raw logits."""

    def __init__(self, logits_fn: Any) -> None:
        self._logits_fn = logits_fn
        self.eval_called = False

    def eval(self) -> None:
        self.eval_called = True

    def __call__(self, **kwargs: Any) -> Any:
        class _Output:
            def __init__(self, logits: Any) -> None:
                self.logits = logits

        return _Output(self._logits_fn(kwargs))


class _FakeCrossEncoder:
    def __init__(self, tokenizer: _FakeTokenizer, model: _FakeHFModel) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self._target_device = "cpu"


def _dev_settings(**overrides: Any) -> ServiceSettings:
    params: Dict[str, Any] = {
        "env": "development",
        "auth_required": False,
        "api_key": None,
    }
    params.update(overrides)
    return ServiceSettings(**params)


def _prod_settings(api_key: str = "prod-internal-secret-991", **overrides: Any) -> ServiceSettings:
    params: Dict[str, Any] = {
        "env": "production",
        "auth_required": True,
        "api_key": api_key,
    }
    params.update(overrides)
    return ServiceSettings(**params)


# -----------------------------------------------------------------------------
# 1. Configuration & Fail-Closed Auth Startup Tests
# -----------------------------------------------------------------------------


def test_settings_fail_closed_when_auth_required_without_secret() -> None:
    with pytest.raises(ServiceConfigError, match="RERANKER_API_KEY"):
        ServiceSettings(env="production", auth_required=True, api_key=None)
    with pytest.raises(ServiceConfigError, match="RERANKER_API_KEY"):
        ServiceSettings(env="production", auth_required=True, api_key="   ")
    with pytest.raises(ServiceConfigError, match="RERANKER_API_KEY"):
        ServiceSettings(env="development", auth_required=True, api_key="")


def test_settings_forbid_unauthenticated_production() -> None:
    with pytest.raises(ServiceConfigError, match="production"):
        ServiceSettings(
            env="production",
            auth_required=False,
            api_key="some-secret",
        )


def test_settings_allow_explicit_dev_opt_out_and_mask_secret() -> None:
    dev = _dev_settings()
    assert dev.env == "development"
    assert dev.auth_required is False

    secret = "super-secret-reranker-key-8842"
    prod = _prod_settings(api_key=f"  {secret}  ")
    assert prod.api_key == secret
    assert secret not in repr(prod)
    assert secret not in str(prod)
    assert "api_key" not in repr(prod)
    safe_dict = prod.to_safe_dict()
    assert "api_key" not in safe_dict
    assert secret not in str(safe_dict)


def test_settings_from_env_parses_and_rejects_invalid() -> None:
    env = {
        "RERANKER_ENV": "development",
        "RERANKER_AUTH_REQUIRED": "false",
        "RERANKER_PORT": "8012",
        "RERANKER_MAX_CANDIDATES": "25",
        "RERANKER_LOCAL_FILES_ONLY": "true",
    }
    with mock.patch.dict(os.environ, env, clear=True):
        s = ServiceSettings.from_env()
    assert s.env == "development"
    assert s.auth_required is False
    assert s.port == 8012
    assert s.max_candidates == 25
    assert s.local_files_only is True

    # Default from_env without API key fails closed in production
    with mock.patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ServiceConfigError):
            ServiceSettings.from_env()


# -----------------------------------------------------------------------------
# 2. Health Probes & Exposure Tests
# -----------------------------------------------------------------------------


def test_health_live_and_ready_states_exclude_secrets() -> None:
    secret = "secret-health-token-771"
    settings = _prod_settings(api_key=secret)
    stub = StubModelManager(ready=False)
    app = create_app(settings=settings, model_manager=stub)
    client = TestClient(app)

    # /health/live works unauthenticated even when model is unready
    live_resp = client.get("/health/live")
    assert live_resp.status_code == 200
    assert live_resp.json() == {"status": "alive"}
    assert secret not in live_resp.text

    # /health/ready returns 503 Contract §3 envelope before model load
    unready_resp = client.get("/health/ready")
    assert unready_resp.status_code == 503
    assert unready_resp.json() == {
        "error": {
            "code": "SERVICE_UNAVAILABLE",
            "message": "Reranking model is not loaded.",
            "details": None,
        }
    }
    assert secret not in unready_resp.text

    # /health/ready returns 200 non-sensitive metadata once loaded
    stub.load()
    ready_resp = client.get("/health/ready")
    assert ready_resp.status_code == 200
    assert ready_resp.json() == {
        "status": "ready",
        "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "device": "cpu",
        "max_length": 512,
    }
    assert secret not in ready_resp.text


# -----------------------------------------------------------------------------
# 3. Authentication Enforcement Tests
# -----------------------------------------------------------------------------


def test_rerank_authentication_matrix() -> None:
    secret = "valid-service-secret-5521"
    app = create_app(
        settings=_prod_settings(api_key=secret),
        model_manager=StubModelManager(ready=True),
    )
    client = TestClient(app)
    payload = {
        "query": "refund window",
        "candidates": [{"candidate_index": 0, "content": "14 days refund window"}],
    }

    # Missing auth -> 401 Contract §3 envelope
    r_missing = client.post("/v1/rerank", json=payload)
    assert r_missing.status_code == 401
    assert r_missing.json()["error"]["code"] == "UNAUTHORIZED"
    assert secret not in r_missing.text

    # Wrong token -> 401 without echoing invalid token or expected secret
    bad_token = "attacker-wrong-token-999"
    r_wrong = client.post(
        "/v1/rerank",
        json=payload,
        headers={"Authorization": f"Bearer {bad_token}"},
    )
    assert r_wrong.status_code == 401
    assert bad_token not in r_wrong.text
    assert secret not in r_wrong.text

    # Malformed scheme -> 401
    r_malformed = client.post(
        "/v1/rerank",
        json=payload,
        headers={"Authorization": f"Basic {secret}"},
    )
    assert r_malformed.status_code == 401

    # Conflicting headers -> 401
    r_conflict = client.post(
        "/v1/rerank",
        json=payload,
        headers={
            "Authorization": f"Bearer {secret}",
            "X-Internal-Service-Token": bad_token,
        },
    )
    assert r_conflict.status_code == 401

    # Valid Bearer token -> 200
    r_bearer = client.post(
        "/v1/rerank",
        json=payload,
        headers={"Authorization": f"Bearer {secret}"},
    )
    assert r_bearer.status_code == 200

    # Valid X-Internal-Service-Token -> 200
    r_header = client.post(
        "/v1/rerank",
        json=payload,
        headers={"X-Internal-Service-Token": secret},
    )
    assert r_header.status_code == 200


# -----------------------------------------------------------------------------
# 4. Reranking Ordering, Tie-Breaking, Slicing & Request ID
# -----------------------------------------------------------------------------


def test_rerank_ordering_tie_breaking_top_k_and_empty_candidates() -> None:
    stub = StubModelManager(
        ready=True,
        scores_by_substr={
            "BOILERPLATE": -2.5,
            "TARGET_ALPHA": 6.4,
            "TIE_ONE": 1.25,
            "TIE_TWO": 1.25,
        },
    )
    app = create_app(settings=_dev_settings(), model_manager=stub)
    client = TestClient(app)

    # Ordering + tie-breaking: candidate_index 1 (6.4), then 2 (1.25), 3 (1.25), 0 (-2.5)
    resp = client.post(
        "/v1/rerank",
        headers={"X-Request-ID": "req-abc_123"},
        json={
            "query": "What is the refund policy?",
            "top_k": None,
            "candidates": [
                {"candidate_index": 0, "content": "BOILERPLATE intro"},
                {"candidate_index": 1, "content": "TARGET_ALPHA 30 days"},
                {"candidate_index": 2, "content": "TIE_ONE clause"},
                {"candidate_index": 3, "content": "TIE_TWO clause"},
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req-abc_123"
    body = resp.json()
    assert body["request_id"] == "req-abc_123"
    assert body["candidate_count"] == 4
    assert body["returned_count"] == 4
    assert [item["candidate_index"] for item in body["results"]] == [1, 2, 3, 0]
    assert [item["rerank_rank"] for item in body["results"]] == [1, 2, 3, 4]
    assert body["results"][0]["rerank_score"] == pytest.approx(6.4)
    assert body["results"][3]["rerank_score"] == pytest.approx(-2.5)

    # top_k slicing
    resp_top2 = client.post(
        "/v1/rerank",
        json={
            "query": "refund policy",
            "top_k": 2,
            "candidates": [
                {"candidate_index": 0, "content": "BOILERPLATE intro"},
                {"candidate_index": 1, "content": "TARGET_ALPHA 30 days"},
                {"candidate_index": 2, "content": "TIE_ONE clause"},
            ],
        },
    )
    assert resp_top2.status_code == 200
    assert resp_top2.json()["returned_count"] == 2
    assert [i["candidate_index"] for i in resp_top2.json()["results"]] == [1, 2]

    # top_k > len(candidates) clamped cleanly
    resp_clamped = client.post(
        "/v1/rerank",
        json={
            "query": "refund policy",
            "top_k": 10,
            "candidates": [
                {"candidate_index": 0, "content": "TARGET_ALPHA"},
            ],
        },
    )
    assert resp_clamped.status_code == 200
    assert resp_clamped.json()["returned_count"] == 1

    # Empty candidates list returns 200 with empty results
    resp_empty = client.post(
        "/v1/rerank",
        json={"query": "refund policy", "candidates": []},
    )
    assert resp_empty.status_code == 200
    assert resp_empty.json()["candidate_count"] == 0
    assert resp_empty.json()["returned_count"] == 0
    assert resp_empty.json()["results"] == []


# -----------------------------------------------------------------------------
# 5. Schema Validation & Privacy Envelope Tests (422)
# -----------------------------------------------------------------------------


def test_validation_rejects_extra_fields_duplicates_bools_and_bounds_without_echo() -> None:
    settings = _dev_settings(max_candidates=2, max_query_chars=30, max_content_chars=40)
    app = create_app(settings=settings, model_manager=StubModelManager(ready=True))
    client = TestClient(app)

    sensitive_text = "CONFIDENTIAL_CUSTOMER_DATA_9981"

    invalid_payloads = [
        # extra forbidden fields on candidate (metadata / access_level / document_id)
        {
            "query": "refund",
            "candidates": [
                {
                    "candidate_index": 0,
                    "content": sensitive_text,
                    "metadata": {"org_id": "secret"},
                }
            ],
        },
        {
            "query": "refund",
            "candidates": [
                {
                    "candidate_index": 0,
                    "content": sensitive_text,
                    "access_level": "admin_only",
                }
            ],
        },
        # extra forbidden field on root
        {
            "query": "refund",
            "org_id": "11111111-1111-4111-8111-111111111111",
            "candidates": [{"candidate_index": 0, "content": sensitive_text}],
        },
        # empty query / empty content
        {"query": "   ", "candidates": [{"candidate_index": 0, "content": "ok"}]},
        {"query": "ok", "candidates": [{"candidate_index": 0, "content": "   "}]},
        # duplicate candidate_index
        {
            "query": "ok",
            "candidates": [
                {"candidate_index": 0, "content": sensitive_text},
                {"candidate_index": 0, "content": "other"},
            ],
        },
        # negative & bool values
        {"query": "ok", "candidates": [{"candidate_index": -1, "content": "ok"}]},
        {"query": "ok", "candidates": [{"candidate_index": True, "content": "ok"}]},
        {"query": "ok", "top_k": True, "candidates": [{"candidate_index": 0, "content": "ok"}]},
        {"query": "ok", "top_k": 0, "candidates": [{"candidate_index": 0, "content": "ok"}]},
        # dynamic bounds exceeded
        {
            "query": "x" * 31,
            "candidates": [{"candidate_index": 0, "content": "ok"}],
        },
        {
            "query": "ok",
            "candidates": [
                {"candidate_index": 0, "content": "a"},
                {"candidate_index": 1, "content": "b"},
                {"candidate_index": 2, "content": "c"},
            ],
        },
        {
            "query": "ok",
            "top_k": 3,
            "candidates": [{"candidate_index": 0, "content": "a"}],
        },
        {
            "query": "ok",
            "candidates": [{"candidate_index": 0, "content": "y" * 41}],
        },
    ]

    for payload in invalid_payloads:
        resp = client.post("/v1/rerank", json=payload)
        assert resp.status_code == 422, f"Expected 422 for {payload}"
        body = resp.json()
        assert body["error"]["code"] == "VALIDATION_ERROR"
        assert body["error"]["details"] is None
        assert sensitive_text not in resp.text
        assert ("x" * 31) not in resp.text
        assert ("y" * 41) not in resp.text

    # Malformed JSON also returns sanitized 422 envelope
    raw_bad = client.post(
        "/v1/rerank",
        content=b"{bad json",
        headers={"Content-Type": "application/json"},
    )
    assert raw_bad.status_code == 422
    assert raw_bad.json()["error"]["code"] == "VALIDATION_ERROR"


# -----------------------------------------------------------------------------
# 6. CrossEncoderManager Truncation ('only_second'), Raw Logits & Concurrency
# -----------------------------------------------------------------------------


def test_cross_encoder_manager_only_second_truncation_and_raw_logits(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_tok = _FakeTokenizer()
    # Emit raw negative and positive logits in (B, 1) shape (NOT sigmoid)
    fake_model = _FakeHFModel(lambda kw: _FakeTensor([[-4.25], [7.75]]))
    fake_ce = _FakeCrossEncoder(fake_tok, fake_model)

    settings = _dev_settings(max_length=16, batch_size=2)
    manager = CrossEncoderManager(settings, cross_encoder=fake_ce)

    long_cand = " ".join(f"candword{i}" for i in range(25))
    short_cand = "short passage"
    query = "QUERY_TOKEN_ONE QUERY_TOKEN_TWO QUERY_TOKEN_THREE"

    with caplog.at_level(logging.WARNING, logger="app.model"):
        scores = manager.score(
            query,
            [long_cand, short_cand],
            request_id="req-trunc-1",
        )

    assert scores == pytest.approx([-4.25, 7.75])
    assert fake_model.eval_called is True
    assert len(fake_tok.batch_calls) == 1
    assert fake_tok.batch_calls[0]["truncation"] == "only_second"
    assert fake_tok.batch_calls[0]["max_length"] == 16
    assert fake_tok.batch_calls[0]["queries"] == [query, query]

    # Truncation warning emitted without logging raw query or candidate content
    trunc_records = [r for r in caplog.records if getattr(r, "category", "") == "reranker_input_truncated"]
    assert len(trunc_records) == 1
    assert trunc_records[0].candidate_index == 0
    assert trunc_records[0].request_id == "req-trunc-1"
    log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert "QUERY_TOKEN_ONE" not in log_text
    assert "candword0" not in log_text

    # Query exceeding max_length - 3 (= 13) fails closed with 422 without truncating query
    oversized_query = " ".join(f"q{i}" for i in range(14))
    app = create_app(settings=settings, model_manager=manager)
    client = TestClient(app)
    resp = client.post(
        "/v1/rerank",
        json={
            "query": oversized_query,
            "candidates": [{"candidate_index": 0, "content": short_cand}],
        },
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "q0" not in resp.text


def test_cross_encoder_manager_nonfinite_score_returns_500() -> None:
    fake_tok = _FakeTokenizer()
    fake_model = _FakeHFModel(lambda kw: _FakeTensor([[float("nan")]]))
    manager = CrossEncoderManager(_dev_settings(), cross_encoder=_FakeCrossEncoder(fake_tok, fake_model))
    with pytest.raises(ServiceInferenceError):
        manager.score("query", ["content"])

    app = create_app(
        settings=_dev_settings(),
        model_manager=StubModelManager(ready=True, raise_error=RuntimeError("boom SENSITIVE_TXT")),
    )
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/v1/rerank",
        json={"query": "q", "candidates": [{"candidate_index": 0, "content": "c"}]},
    )
    assert resp.status_code == 500
    assert resp.json()["error"]["code"] == "INTERNAL_ERROR"
    assert "SENSITIVE_TXT" not in resp.text


def test_concurrency_semaphore_returns_503_while_health_live_stays_responsive() -> None:
    fake_tok = _FakeTokenizer()
    entered = threading.Event()
    release = threading.Event()

    def blocking_logits(_kw: Any) -> _FakeTensor:
        entered.set()
        release.wait(timeout=5.0)
        return _FakeTensor([[1.0]])

    manager = CrossEncoderManager(
        _dev_settings(max_concurrent_requests=1, queue_timeout_seconds=0.05),
        cross_encoder=_FakeCrossEncoder(fake_tok, _FakeHFModel(blocking_logits)),
    )
    app = create_app(settings=_dev_settings(max_concurrent_requests=1, queue_timeout_seconds=0.05), model_manager=manager)
    client = TestClient(app)

    first_result: List[int] = []

    def run_first() -> None:
        r = client.post(
            "/v1/rerank",
            json={"query": "q", "candidates": [{"candidate_index": 0, "content": "c"}]},
        )
        first_result.append(r.status_code)

    t1 = threading.Thread(target=run_first)
    t1.start()
    assert entered.wait(timeout=2.0)

    # While inference slot is held, /health/live stays 200 and second /v1/rerank gets 503
    assert client.get("/health/live").status_code == 200
    second = client.post(
        "/v1/rerank",
        json={"query": "q", "candidates": [{"candidate_index": 0, "content": "c"}]},
    )
    assert second.status_code == 503
    assert second.json()["error"]["code"] == "SERVICE_UNAVAILABLE"

    release.set()
    t1.join(timeout=2.0)
    assert first_result == [200]


# -----------------------------------------------------------------------------
# 7. Zero Raw Content / Secret Logging Verification
# -----------------------------------------------------------------------------


def test_zero_raw_query_content_or_secret_in_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "TOP_SECRET_SERVICE_KEY_4419"
    secret_query = "SECRET_QUERY_PII_8821"
    secret_content = "SECRET_ADMIN_CONTENT_7732"

    app = create_app(
        settings=_prod_settings(api_key=secret),
        model_manager=StubModelManager(ready=True),
    )
    client = TestClient(app)

    with caplog.at_level(logging.DEBUG):
        # Success request
        r_ok = client.post(
            "/v1/rerank",
            headers={"Authorization": f"Bearer {secret}"},
            json={
                "query": secret_query,
                "candidates": [{"candidate_index": 0, "content": secret_content}],
            },
        )
        assert r_ok.status_code == 200

        # Auth failure
        r_auth = client.post(
            "/v1/rerank",
            headers={"Authorization": "Bearer WRONG_TOKEN_331"},
            json={
                "query": secret_query,
                "candidates": [{"candidate_index": 0, "content": secret_content}],
            },
        )
        assert r_auth.status_code == 401

        # Validation failure
        r_val = client.post(
            "/v1/rerank",
            headers={"Authorization": f"Bearer {secret}"},
            json={
                "query": secret_query,
                "candidates": [
                    {
                        "candidate_index": 0,
                        "content": secret_content,
                        "metadata": {"leak": "no"},
                    }
                ],
            },
        )
        assert r_val.status_code == 422

    combined_logs = "\n".join(
        f"{rec.getMessage()} {getattr(rec, '__dict__', {})}" for rec in caplog.records
    )
    assert secret not in combined_logs
    assert "WRONG_TOKEN_331" not in combined_logs
    assert secret_query not in combined_logs
    assert secret_content not in combined_logs
