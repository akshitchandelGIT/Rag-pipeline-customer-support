"""Automated unit, security-boundary, and live DB tests for `POST /v1/kb/retrieve`."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence
import uuid

from fastapi.testclient import TestClient
import psycopg
import pytest

from src.rag.api.app import create_app
from src.rag.api.auth import build_hmac_signature
from src.rag.api.config import ApiSettings
from src.rag.chunking.models import DocumentChunk, compute_content_hash
from src.rag.embeddings.client import (
    DeterministicMockEmbeddingClient,
    HAS_SENTENCE_TRANSFORMERS,
    SentenceTransformerEmbeddingClient,
)
from src.rag.embeddings.models import EmbeddingConfig
from src.rag.embeddings.pipeline import EmbeddingPipeline
from src.rag.ingestion.file_storage import LocalStagingStore
from src.rag.ingestion.jobs import IngestionJobRepository
from src.rag.ingestion.models import (
    DEFAULT_INGESTION_POSTGRES_DB,
    DEFAULT_INGESTION_POSTGRES_PORT,
    IngestionConfig,
    load_ingestion_storage_config,
)
from src.rag.reranking.client import CrossEncoderRerankerClient
from src.rag.reranking.models import RerankedResult, RerankerConfig, TwoStageRetrievalResult
from src.rag.reranking.retriever import RerankingRetriever
from src.rag.storage.connection import check_connection
from src.rag.storage.models import KBArticleResult
from src.rag.storage.store import PgVectorStore


CONTRACT_ORG_A = "11111111-1111-1111-1111-111111111111"
CONTRACT_ORG_B = "22222222-2222-2222-2222-222222222222"
CONTRACT_ALICE_ID = "aaaaaaa1-1111-1111-1111-111111111111"

INGESTION_DB_CONFIG = load_ingestion_storage_config()


def _ingestion_db_available() -> bool:
    try:
        return check_connection(INGESTION_DB_CONFIG)
    except Exception:
        return False


class _FakeReplayRepo:
    """Minimal in-memory repo preserving HMAC replay state for regression checks."""

    def __init__(self) -> None:
        self.replay_cache: dict[tuple[str, str], float] = {}
        self.jobs: dict[str, Any] = {}

    def claim_hmac_request(
        self,
        *,
        service_id: str,
        request_id: str,
        ttl_seconds: int = 120,
    ) -> bool:
        now = time.time()
        expired = [k for k, exp in self.replay_cache.items() if exp <= now]
        for key in expired:
            del self.replay_cache[key]
        cache_key = (service_id, request_id)
        if cache_key in self.replay_cache:
            return False
        self.replay_cache[cache_key] = now + float(ttl_seconds)
        return True

    def list_documents(
        self,
        org_id: str,
        *,
        authorized_tiers: Sequence[str],
        access_level: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[Any], int]:
        del org_id, authorized_tiers, access_level, status, limit, offset
        return [], 0

    def get_job(self, job_id: str, org_id: str) -> Any:
        del job_id, org_id
        return None


class _FakeStore:
    """In-memory VectorStoreProtocol double enforcing org_id + authorized_tiers prefilter."""

    def __init__(self, rows: Sequence[tuple[str, KBArticleResult]]) -> None:
        self._rows = list(rows)
        self.calls: list[dict[str, Any]] = []

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[KBArticleResult]:
        self.calls.append(
            {
                "dim": len(query_vector),
                "org_id": org_id,
                "authorized_tiers": tuple(authorized_tiers),
                "limit": limit,
            }
        )
        allowed = set(authorized_tiers)
        return [
            article
            for row_org, article in self._rows
            if row_org == org_id and article.access_level in allowed
        ][:limit]


class _RecordingRetriever:
    """Minimal retriever double capturing scope passed from FastAPI route."""

    def __init__(self, results: Sequence[RerankedResult] = ()) -> None:
        self._results = tuple(results)
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        org_id: str,
        authorized_tiers: Sequence[str],
        *,
        top_k: int = 5,
        candidate_k: Optional[int] = None,
    ) -> TwoStageRetrievalResult:
        self.calls.append(
            {
                "query": query,
                "org_id": org_id,
                "authorized_tiers": tuple(authorized_tiers),
                "top_k": top_k,
                "candidate_k": candidate_k,
            }
        )
        return TwoStageRetrievalResult(
            results=self._results[:top_k],
            reranked=True,
            candidate_count=len(self._results),
            embed_ms=1.2,
            db_ms=2.3,
            rerank_ms=3.4,
            total_ms=6.9,
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        )


def _signed_hmac_headers(
    *,
    method: str,
    path: str,
    raw_body: bytes,
    hmac_key: str,
    org_id: str,
    actor_id: str = CONTRACT_ALICE_ID,
    permissions: str = "kb.write,kb.read:public",
    authorized_tiers: str = "public,internal_staff,admin_only",
    service_id: str = "agentic-backend",
) -> dict[str, str]:
    ts = int(time.time())
    req_id = str(uuid.uuid4())
    body_sha256 = hashlib.sha256(raw_body).hexdigest()
    signature = build_hmac_signature(
        service_id=service_id,
        timestamp=ts,
        request_id=req_id,
        method=method.upper(),
        path=path,
        body_sha256=body_sha256,
        secret=hmac_key,
    )
    return {
        "X-Service-Id": service_id,
        "X-Timestamp": str(ts),
        "X-Request-ID": req_id,
        "X-Service-Signature": signature,
        "X-Org-ID": org_id,
        "X-Actor-ID": actor_id,
        "X-Permissions": permissions,
        "X-Authorized-Tiers": authorized_tiers,
    }


def _build_offline_app(
    tmp_path: Path,
    *,
    retriever: Any,
    service_token: Optional[str] = "orch-bearer-secret-token",
    hmac_key: Optional[str] = "backend-hmac-secret-key",
    env: str = "production",
    auth_required: bool = True,
) -> tuple[TestClient, _FakeReplayRepo]:
    staging = LocalStagingStore(tmp_path / "staging")
    repo = _FakeReplayRepo()
    settings = ApiSettings(
        env=env,
        auth_required=auth_required,
        service_token=service_token,
        internal_service_key=hmac_key,
    )
    app = create_app(
        settings=settings,
        ingestion_config=IngestionConfig(staging_dir=str(staging.root)),
        repo=repo,
        replay_store=repo,
        staging_store=staging,
        retriever=retriever,
        db_health_check=lambda: True,
        manage_lifecycle=False,
    )
    return TestClient(app), repo


def _sample_seeded_articles() -> list[tuple[str, KBArticleResult]]:
    return [
        (
            CONTRACT_ORG_A,
            KBArticleResult(
                chunk_id=str(uuid.uuid4()),
                document_id=str(uuid.uuid4()),
                chunk_index=0,
                title="Org A Public Shipping Policy",
                content="Standard delivery takes 3 to 5 business days.",
                access_level="public",
                similarity_score=0.91,
            ),
        ),
        (
            CONTRACT_ORG_A,
            KBArticleResult(
                chunk_id=str(uuid.uuid4()),
                document_id=str(uuid.uuid4()),
                chunk_index=1,
                title="Org A Internal Refund Escalation SOP",
                content="Support agents escalate claims above $100 to an Org_Admin.",
                access_level="internal_staff",
                similarity_score=0.87,
            ),
        ),
        (
            CONTRACT_ORG_A,
            KBArticleResult(
                chunk_id=str(uuid.uuid4()),
                document_id=str(uuid.uuid4()),
                chunk_index=2,
                title="Org A Admin Billing Override Runbook",
                content="Admins apply credit memos inside ledger reconciliation.",
                access_level="admin_only",
                similarity_score=0.85,
            ),
        ),
        (
            CONTRACT_ORG_B,
            KBArticleResult(
                chunk_id=str(uuid.uuid4()),
                document_id=str(uuid.uuid4()),
                chunk_index=0,
                title="Org B Public SLA Guide",
                content="Org B uptime commitment is 99.95%.",
                access_level="public",
                similarity_score=0.95,
            ),
        ),
    ]


class TestKBRetrieveOffline:
    """Offline unit, auth, validation, and HMAC regression tests for POST /v1/kb/retrieve."""

    def test_valid_bearer_token_returns_contract_response(self, tmp_path: Path) -> None:
        doc_id = str(uuid.uuid4())
        retriever = _RecordingRetriever(
            results=[
                RerankedResult(
                    document_id=doc_id,
                    chunk_index=2,
                    title="Refund Policy SOP",
                    content="Refunds above $100 require supervisor approval.",
                    access_level="internal_staff",
                    retrieval_score=0.89244,
                    rerank_score=5.2,
                    original_rank=2,
                    rerank_rank=1,
                )
            ]
        )
        client, _ = _build_offline_app(tmp_path, retriever=retriever)

        resp = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Org-ID": CONTRACT_ORG_A,
                "X-Authorized-Tiers": "public, internal_staff",
            },
            json={"query": "  refund approval threshold  ", "limit": 5},
        )
        assert resp.status_code == 200
        assert resp.json() == {
            "results": [
                {
                    "document_id": doc_id,
                    "chunk_index": 2,
                    "title": "Refund Policy SOP",
                    "content": "Refunds above $100 require supervisor approval.",
                    "access_level": "internal_staff",
                    "similarity_score": 0.8924,
                }
            ]
        }
        assert retriever.calls == [
            {
                "query": "refund approval threshold",
                "org_id": CONTRACT_ORG_A,
                "authorized_tiers": ("public", "internal_staff"),
                "top_k": 5,
                "candidate_k": None,
            }
        ]

    def test_missing_bearer_token_rejected_401(self, tmp_path: Path) -> None:
        retriever = _RecordingRetriever()
        client, _ = _build_offline_app(tmp_path, retriever=retriever)

        resp = client.post(
            "/v1/kb/retrieve",
            headers={
                "X-Org-ID": CONTRACT_ORG_A,
                "X-Authorized-Tiers": "public",
            },
            json={"query": "refund policy", "limit": 5},
        )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "UNAUTHORIZED"
        assert retriever.calls == []

    def test_invalid_bearer_token_rejected_401_and_never_logged(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "super-secret-orch-token-xyz"
        bad_token = "wrong-token-attempt-999"
        retriever = _RecordingRetriever()
        client, _ = _build_offline_app(
            tmp_path, retriever=retriever, service_token=secret
        )

        with caplog.at_level(logging.DEBUG):
            resp = client.post(
                "/v1/kb/retrieve",
                headers={
                    "Authorization": f"Bearer {bad_token}",
                    "X-Org-ID": CONTRACT_ORG_A,
                    "X-Authorized-Tiers": "public",
                },
                json={"query": "refund policy"},
            )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "UNAUTHORIZED"
        assert secret not in resp.text
        assert secret not in caplog.text
        assert bad_token not in caplog.text
        assert retriever.calls == []

    def test_unconfigured_service_token_fails_closed_401(self, tmp_path: Path) -> None:
        retriever = _RecordingRetriever()
        client, _ = _build_offline_app(
            tmp_path, retriever=retriever, service_token=None
        )
        resp = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer any-token",
                "X-Org-ID": CONTRACT_ORG_A,
                "X-Authorized-Tiers": "public",
            },
            json={"query": "refund policy"},
        )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "UNAUTHORIZED"

    def test_missing_org_id_rejected_401(self, tmp_path: Path) -> None:
        retriever = _RecordingRetriever()
        client, _ = _build_offline_app(tmp_path, retriever=retriever)

        resp = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Authorized-Tiers": "public",
            },
            json={"query": "refund policy"},
        )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "UNAUTHORIZED"
        assert retriever.calls == []

    @pytest.mark.parametrize(
        "bad_org_id",
        ["not-a-uuid", "11111111-1111-1111-1111-11111111111Z", "AAAA1111-1111-1111-1111-111111111111"],
    )
    def test_invalid_org_uuid_rejected_422(
        self, tmp_path: Path, bad_org_id: str
    ) -> None:
        retriever = _RecordingRetriever()
        client, _ = _build_offline_app(tmp_path, retriever=retriever)

        resp = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Org-ID": bad_org_id,
                "X-Authorized-Tiers": "public",
            },
            json={"query": "refund policy"},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VALIDATION_ERROR"
        assert retriever.calls == []

    @pytest.mark.parametrize("bad_header", [None, "", "   "])
    def test_missing_authorized_tiers_rejected_403(
        self, tmp_path: Path, bad_header: Optional[str]
    ) -> None:
        retriever = _RecordingRetriever()
        client, _ = _build_offline_app(tmp_path, retriever=retriever)
        headers = {
            "Authorization": "Bearer orch-bearer-secret-token",
            "X-Org-ID": CONTRACT_ORG_A,
        }
        if bad_header is not None:
            headers["X-Authorized-Tiers"] = bad_header

        resp = client.post("/v1/kb/retrieve", headers=headers, json={"query": "refund policy"})
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "FORBIDDEN"
        assert retriever.calls == []

    @pytest.mark.parametrize("bad_tier", ["superadmin", "public,secret_tier", " , "])
    def test_invalid_authorized_tier_rejected_422(
        self, tmp_path: Path, bad_tier: str
    ) -> None:
        retriever = _RecordingRetriever()
        client, _ = _build_offline_app(tmp_path, retriever=retriever)

        resp = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Org-ID": CONTRACT_ORG_A,
                "X-Authorized-Tiers": bad_tier,
            },
            json={"query": "refund policy"},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VALIDATION_ERROR"
        assert retriever.calls == []

    def test_tenant_isolation_and_tier_filtering_via_reranking_retriever(
        self, tmp_path: Path
    ) -> None:
        store = _FakeStore(_sample_seeded_articles())
        pipeline = EmbeddingPipeline(DeterministicMockEmbeddingClient(dimensions=384))
        retriever = RerankingRetriever(pipeline=pipeline, store=store, reranker=None)
        client, _ = _build_offline_app(tmp_path, retriever=retriever)

        # Org A End_Customer: public only, 0 Org B documents
        r_pub = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Org-ID": CONTRACT_ORG_A,
                "X-Authorized-Tiers": "public",
            },
            json={"query": "policy", "limit": 10},
        )
        assert r_pub.status_code == 200
        pub_titles = [item["title"] for item in r_pub.json()["results"]]
        assert pub_titles == ["Org A Public Shipping Policy"]

        # Org A Support_Agent: public + internal_staff, excludes admin_only and Org B
        r_staff = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Org-ID": CONTRACT_ORG_A,
                "X-Authorized-Tiers": "public,internal_staff",
            },
            json={"query": "policy", "limit": 10},
        )
        assert r_staff.status_code == 200
        staff_titles = {item["title"] for item in r_staff.json()["results"]}
        assert staff_titles == {
            "Org A Public Shipping Policy",
            "Org A Internal Refund Escalation SOP",
        }

        # Org A Org_Admin: public + internal_staff + admin_only, excludes Org B
        r_admin = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Org-ID": CONTRACT_ORG_A,
                "X-Authorized-Tiers": "public,internal_staff,admin_only",
            },
            json={"query": "policy", "limit": 10},
        )
        assert r_admin.status_code == 200
        admin_titles = {item["title"] for item in r_admin.json()["results"]}
        assert admin_titles == {
            "Org A Public Shipping Policy",
            "Org A Internal Refund Escalation SOP",
            "Org A Admin Billing Override Runbook",
        }

        # Org B Org_Admin: Org B only, 0 Org A documents
        r_org_b = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Org-ID": CONTRACT_ORG_B,
                "X-Authorized-Tiers": "public,internal_staff,admin_only",
            },
            json={"query": "policy", "limit": 10},
        )
        assert r_org_b.status_code == 200
        assert [item["title"] for item in r_org_b.json()["results"]] == [
            "Org B Public SLA Guide"
        ]
        assert all(call["dim"] == 384 for call in store.calls)

    @pytest.mark.parametrize(
        "body",
        [
            {"query": "", "limit": 5},
            {"query": "   \t\n  ", "limit": 5},
            {"query": "a" * 4097, "limit": 5},
            {"query": "valid query", "limit": 0},
            {"query": "valid query", "limit": 51},
            {"query": "valid query", "limit": True},
            {"query": "valid query", "org_id": CONTRACT_ORG_B},
            {"query": "valid query", "access_level": "admin_only"},
            {},
        ],
    )
    def test_invalid_query_limit_or_extra_body_fields_rejected_422(
        self, tmp_path: Path, body: dict[str, Any]
    ) -> None:
        retriever = _RecordingRetriever()
        client, _ = _build_offline_app(tmp_path, retriever=retriever)

        resp = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Org-ID": CONTRACT_ORG_A,
                "X-Authorized-Tiers": "public",
            },
            json=body,
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VALIDATION_ERROR"
        assert retriever.calls == []

    @pytest.mark.skipif(
        not HAS_SENTENCE_TRANSFORMERS,
        reason="sentence-transformers is not installed",
    )
    def test_oversized_wordpiece_query_rejected_422_and_embedder_is_384d(
        self, tmp_path: Path
    ) -> None:
        emb = SentenceTransformerEmbeddingClient(local_files_only=True)
        assert emb.dimensions == 384
        assert emb.model_name == "sentence-transformers/all-MiniLM-L6-v2"
        pipeline = EmbeddingPipeline(emb)
        store = _FakeStore(_sample_seeded_articles())
        retriever = RerankingRetriever(pipeline=pipeline, store=store, reranker=None)
        client, _ = _build_offline_app(tmp_path, retriever=retriever)

        long_query = " ".join(["refund"] * 300)
        assert len(long_query) <= 4096
        resp = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Org-ID": CONTRACT_ORG_A,
                "X-Authorized-Tiers": "public",
            },
            json={"query": long_query, "limit": 5},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VALIDATION_ERROR"
        assert store.calls == []

    def test_uninitialized_retriever_fails_closed_503(self, tmp_path: Path) -> None:
        client, _ = _build_offline_app(tmp_path, retriever=None)
        resp = client.post(
            "/v1/kb/retrieve",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Org-ID": CONTRACT_ORG_A,
                "X-Authorized-Tiers": "public",
            },
            json={"query": "refund policy"},
        )
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "SERVICE_UNAVAILABLE"

    def test_existing_hmac_ingestion_auth_and_endpoints_unaffected(
        self, tmp_path: Path
    ) -> None:
        retriever = _RecordingRetriever()
        hmac_key = "backend-hmac-secret-key"
        client, _ = _build_offline_app(
            tmp_path, retriever=retriever, hmac_key=hmac_key
        )

        # 1. Ingestion endpoints still reject Bearer-only auth (must require HMAC).
        r_no_hmac = client.get(
            "/v1/ingestion/documents",
            headers={
                "Authorization": "Bearer orch-bearer-secret-token",
                "X-Org-ID": CONTRACT_ORG_A,
                "X-Actor-ID": CONTRACT_ALICE_ID,
                "X-Permissions": "kb.read:public",
                "X-Authorized-Tiers": "public",
            },
        )
        assert r_no_hmac.status_code == 401
        assert r_no_hmac.json()["error"]["code"] == "UNAUTHORIZED"

        # 2. Retrieval rejects HMAC-only without Bearer token.
        hmac_for_retrieve = _signed_hmac_headers(
            method="POST",
            path="/v1/kb/retrieve",
            raw_body=b'{"query":"refund"}',
            hmac_key=hmac_key,
            org_id=CONTRACT_ORG_A,
        )
        r_hmac_on_retrieve = client.post(
            "/v1/kb/retrieve",
            headers=hmac_for_retrieve,
            content=b'{"query":"refund"}',
        )
        assert r_hmac_on_retrieve.status_code == 401
        assert r_hmac_on_retrieve.json()["error"]["code"] == "UNAUTHORIZED"

        # 3. Signed HMAC requests to existing ingestion endpoints work normally.
        list_headers = _signed_hmac_headers(
            method="GET",
            path="/v1/ingestion/documents",
            raw_body=b"",
            hmac_key=hmac_key,
            org_id=CONTRACT_ORG_A,
        )
        r_list = client.get("/v1/ingestion/documents", headers=list_headers)
        assert r_list.status_code == 200
        assert r_list.json() == {"items": [], "total": 0, "limit": 20, "offset": 0}

        # 4. Health checks unaffected.
        assert client.get("/health/live").json() == {"status": "alive"}
        assert client.get("/health/ready").json() == {
            "status": "ready",
            "db": "ok",
            "staging_writable": True,
        }

    def test_dev_openapi_attaches_bearer_scheme_to_retrieve_and_hmac_to_ingestion(
        self, tmp_path: Path
    ) -> None:
        retriever = _RecordingRetriever()
        client, _ = _build_offline_app(
            tmp_path, retriever=retriever, env="development"
        )
        spec = client.get("/openapi.json").json()
        assert spec["paths"]["/v1/kb/retrieve"]["post"]["security"] == [
            {"BearerServiceToken": []}
        ]
        assert spec["paths"]["/v1/ingestion/documents"]["get"]["security"] == [
            {
                "ServiceIdHeader": [],
                "ServiceTimestampHeader": [],
                "ServiceRequestIdHeader": [],
                "ServiceSignatureHeader": [],
            }
        ]


@pytest.mark.skipif(
    not HAS_SENTENCE_TRANSFORMERS or not _ingestion_db_available(),
    reason="sentence-transformers or isolated port-5435 ingestion DB unavailable",
)
class TestKBRetrieveLiveIngestionDB:
    """Live port-5435 DB + real all-MiniLM-L6-v2 + CrossEncoder integration tests."""

    def test_ingestion_db_config_is_port_5435_with_384d_column(self) -> None:
        assert INGESTION_DB_CONFIG.port == DEFAULT_INGESTION_POSTGRES_PORT == 5435
        assert INGESTION_DB_CONFIG.database == DEFAULT_INGESTION_POSTGRES_DB
        with psycopg.connect(INGESTION_DB_CONFIG.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT format_type(atttypid, atttypmod) "
                    "FROM pg_attribute "
                    "WHERE attrelid = 'knowledge_base_articles'::regclass "
                    "AND attname = 'embedding';"
                )
                row = cur.fetchone()
                assert row is not None and row[0] == "vector(384)"

    def test_live_e2e_retrieval_isolation_tiers_latency_and_hmac_regression(
        self, tmp_path: Path
    ) -> None:
        emb_client = SentenceTransformerEmbeddingClient(local_files_only=True)
        pipeline = EmbeddingPipeline(emb_client, EmbeddingConfig())
        store = PgVectorStore(
            config=INGESTION_DB_CONFIG,
            allow_non_v4_identifiers=True,
        )

        # Synthetic isolated documents under Contract Org A and Org B (cleaned up in finally).
        doc_a_pub = str(uuid.uuid4())
        doc_a_staff = str(uuid.uuid4())
        doc_a_admin = str(uuid.uuid4())
        doc_b_pub = str(uuid.uuid4())

        def _mk_chunk(org_id: str, doc_id: str, title: str, content: str, tier: str) -> DocumentChunk:
            return DocumentChunk(
                chunk_id=str(uuid.uuid4()),
                org_id=org_id,
                document_id=doc_id,
                chunk_index=0,
                title=title,
                content=content,
                access_level=tier,
                heading_path=[title],
                token_count_est=max(1, len(content.split())),
                content_hash=compute_content_hash(content),
            )

        chunks_a_pub = pipeline.embed_chunks(
            [
                _mk_chunk(
                    CONTRACT_ORG_A,
                    doc_a_pub,
                    "M9KB Public Returns Guide",
                    "ORG_A_PUBLIC_MARKER Customers may return unopened hardware within 30 days.",
                    "public",
                )
            ]
        )
        chunks_a_staff = pipeline.embed_chunks(
            [
                _mk_chunk(
                    CONTRACT_ORG_A,
                    doc_a_staff,
                    "M9KB Staff Escalation Matrix",
                    "ORG_A_STAFF_MARKER Support agents escalate refunds over $100 using approval tokens.",
                    "internal_staff",
                )
            ]
        )
        chunks_a_admin = pipeline.embed_chunks(
            [
                _mk_chunk(
                    CONTRACT_ORG_A,
                    doc_a_admin,
                    "M9KB Admin Treasury Key Rotation",
                    "ORG_A_ADMIN_MARKER Org admins rotate treasury webhook keys quarterly.",
                    "admin_only",
                )
            ]
        )
        chunks_b_pub = pipeline.embed_chunks(
            [
                _mk_chunk(
                    CONTRACT_ORG_B,
                    doc_b_pub,
                    "M9KB Org B Secret Roadmap",
                    "ORG_B_PUBLIC_MARKER Org B launches quantum invoicing next quarter.",
                    "public",
                )
            ]
        )

        created_docs: list[tuple[str, str]] = [
            (doc_a_pub, CONTRACT_ORG_A),
            (doc_a_staff, CONTRACT_ORG_A),
            (doc_a_admin, CONTRACT_ORG_A),
            (doc_b_pub, CONTRACT_ORG_B),
        ]
        try:
            store.replace_document_chunks(doc_a_pub, CONTRACT_ORG_A, chunks_a_pub)
            store.replace_document_chunks(doc_a_staff, CONTRACT_ORG_A, chunks_a_staff)
            store.replace_document_chunks(doc_a_admin, CONTRACT_ORG_A, chunks_a_admin)
            store.replace_document_chunks(doc_b_pub, CONTRACT_ORG_B, chunks_b_pub)
            emb_client.unload_model()

            bearer_token = "live-orch-bearer-token"
            hmac_key = "live-backend-hmac-secret"
            staging_dir = tmp_path / "live_staging"
            app = create_app(
                settings=ApiSettings(
                    env="production",
                    auth_required=True,
                    service_token=bearer_token,
                    internal_service_key=hmac_key,
                ),
                ingestion_config=IngestionConfig(
                    staging_dir=str(staging_dir),
                    local_files_only=True,
                ),
                storage_config=INGESTION_DB_CONFIG,
                reranker_config=RerankerConfig(
                    enabled=True,
                    local_files_only=True,
                    default_candidate_k=20,
                ),
            )

            t_start = time.perf_counter()
            with TestClient(app) as client:
                startup_seconds = time.perf_counter() - t_start
                assert app.state.retriever is not None
                # Startup model warmup completes well below scripts/start-ingestion.sh's 15s ready budget.
                assert startup_seconds < 10.0

                # 1. Public tier filtering for Org A (End_Customer)
                t_req0 = time.perf_counter()
                r_pub = client.post(
                    "/v1/kb/retrieve",
                    headers={
                        "Authorization": f"Bearer {bearer_token}",
                        "X-Org-ID": CONTRACT_ORG_A,
                        "X-Authorized-Tiers": "public",
                    },
                    json={"query": "hardware return policy 30 days", "limit": 20},
                )
                req_seconds = time.perf_counter() - t_req0
                assert r_pub.status_code == 200
                # Warm request stays well under Orchestrator's 10.0s HTTP timeout.
                assert req_seconds < 5.0
                pub_items = r_pub.json()["results"]
                assert all(item["access_level"] == "public" for item in pub_items)
                pub_doc_ids = {item["document_id"] for item in pub_items}
                assert doc_a_pub in pub_doc_ids
                assert doc_a_staff not in pub_doc_ids
                assert doc_a_admin not in pub_doc_ids
                assert doc_b_pub not in pub_doc_ids

                # 2. Internal staff tier filtering for Org A (Support_Agent)
                r_staff = client.post(
                    "/v1/kb/retrieve",
                    headers={
                        "Authorization": f"Bearer {bearer_token}",
                        "X-Org-ID": CONTRACT_ORG_A,
                        "X-Authorized-Tiers": "public,internal_staff",
                    },
                    json={"query": "support agents escalate refunds approval tokens", "limit": 20},
                )
                assert r_staff.status_code == 200
                staff_items = r_staff.json()["results"]
                assert all(
                    item["access_level"] in {"public", "internal_staff"}
                    for item in staff_items
                )
                staff_doc_ids = {item["document_id"] for item in staff_items}
                assert doc_a_staff in staff_doc_ids
                assert doc_a_admin not in staff_doc_ids
                assert doc_b_pub not in staff_doc_ids

                # 3. Admin-only tier filtering for Org A (Org_Admin)
                r_admin = client.post(
                    "/v1/kb/retrieve",
                    headers={
                        "Authorization": f"Bearer {bearer_token}",
                        "X-Org-ID": CONTRACT_ORG_A,
                        "X-Authorized-Tiers": "public,internal_staff,admin_only",
                    },
                    json={"query": "rotate treasury webhook keys quarterly", "limit": 20},
                )
                assert r_admin.status_code == 200
                admin_doc_ids = {item["document_id"] for item in r_admin.json()["results"]}
                assert doc_a_admin in admin_doc_ids
                assert doc_b_pub not in admin_doc_ids

                # 4. Cross-tenant isolation: Org B cannot retrieve any Org A document.
                r_org_b = client.post(
                    "/v1/kb/retrieve",
                    headers={
                        "Authorization": f"Bearer {bearer_token}",
                        "X-Org-ID": CONTRACT_ORG_B,
                        "X-Authorized-Tiers": "public,internal_staff,admin_only",
                    },
                    json={
                        "query": "ORG_A_PUBLIC_MARKER ORG_A_STAFF_MARKER ORG_A_ADMIN_MARKER",
                        "limit": 20,
                    },
                )
                assert r_org_b.status_code == 200
                org_b_doc_ids = {item["document_id"] for item in r_org_b.json()["results"]}
                assert doc_b_pub in org_b_doc_ids
                assert doc_a_pub not in org_b_doc_ids
                assert doc_a_staff not in org_b_doc_ids
                assert doc_a_admin not in org_b_doc_ids

                # 5. Live HMAC regression check against port-5435 replay store.
                hmac_headers = _signed_hmac_headers(
                    method="GET",
                    path="/v1/ingestion/documents",
                    raw_body=b"",
                    hmac_key=hmac_key,
                    org_id=CONTRACT_ORG_A,
                )
                r_hmac = client.get("/v1/ingestion/documents", headers=hmac_headers)
                assert r_hmac.status_code == 200
                assert "items" in r_hmac.json()
        finally:
            for doc_id, org_id in created_docs:
                try:
                    store.delete_document(doc_id, org_id)
                except Exception:
                    pass
            store.close()
