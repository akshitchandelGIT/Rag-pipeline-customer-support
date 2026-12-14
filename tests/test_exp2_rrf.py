"""Focused unit and live port-5436 tests for Experiment 2 Reciprocal Rank Fusion (RRF).

Validates:
- RRF math, configurable k_rrf and weights
- Stable (document_id, chunk_index) deduplication across and within lists
- Missing candidates in either list, empty inputs, and deterministic tie-breaking
- Preserved KBArticleResult contract and separate cosine similarity_score vs rrf_score
- Independent SQL tenant/access-tier prefiltering on both paths before limits & fusion
- Query safety (empty/stopword/punctuation/SQLi queries) on port 5436
"""

from __future__ import annotations

import math
from typing import Sequence
from unittest.mock import MagicMock
import uuid

import psycopg
from psycopg_pool import ConnectionPool
import pytest

from src.rag.chunking.models import DocumentChunk
from src.rag.embeddings.models import EmbeddedChunk
from src.rag.storage import (
    HybridFusedCandidate,
    HybridSearchResult,
    KBArticleResult,
    PgVectorStore,
    StorageConfig,
    StorageValidationError,
    check_connection,
    reciprocal_rank_fusion,
)

FTS_TEST_CONFIG = StorageConfig(
    host="127.0.0.1",
    port=5436,
    database="rag_fts_test_db",
)
FTS_DB_AVAILABLE = check_connection(FTS_TEST_CONFIG)
skip_if_no_fts_db = pytest.mark.skipif(
    not FTS_DB_AVAILABLE,
    reason="Isolated Exp 1/2 PostgreSQL container is not running on port 5436",
)


def _article(
    doc_id: str,
    chunk_index: int,
    score: float,
    *,
    access_level: str = "public",
    chunk_id: str | None = None,
) -> KBArticleResult:
    return KBArticleResult(
        document_id=doc_id,
        chunk_index=chunk_index,
        title=f"Doc {doc_id[:8]}",
        content=f"Chunk {chunk_index} content",
        access_level=access_level,
        similarity_score=score,
        chunk_id=chunk_id or str(uuid.uuid4()),
    )


def _embedded_chunk(
    *,
    org_id: str,
    document_id: str,
    access_level: str,
    chunk_index: int = 0,
    title: str = "Sample",
    content: str = "Sample content",
    embedding: Sequence[float] | None = None,
) -> EmbeddedChunk:
    chunk = DocumentChunk(
        chunk_id=str(uuid.uuid4()),
        document_id=document_id,
        org_id=org_id,
        access_level=access_level,
        chunk_index=chunk_index,
        title=title,
        content=content,
        heading_path=[title],
        token_count_est=max(1, len(content.split())),
        content_hash="exp2hash",
    )
    vec = tuple(embedding) if embedding is not None else tuple([1.0] + [0.0] * 383)
    return EmbeddedChunk(chunk=chunk, embedding=vec)


# =============================================================================
# Tier 1: Pure Offline RRF Math, Deduplication, Ties & Validation
# =============================================================================


class TestReciprocalRankFusionOffline:
    """Verify deterministic RRF fusion, deduplication, and fail-closed validation."""

    def test_rrf_math_and_dual_hit_promotion(self) -> None:
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())
        doc_c = str(uuid.uuid4())

        # A is dense #2 + lexical #2 -> RRF = 2/(60+2) = 0.032258 > B (dense #1 only = 1/61 = 0.016393)
        dense = [_article(doc_b, 0, 0.90), _article(doc_a, 1, 0.80)]
        lexical = [_article(doc_c, 0, 0.50), _article(doc_a, 1, 0.40)]

        fused = reciprocal_rank_fusion(dense, lexical, k_rrf=60, dense_weight=1.0, lexical_weight=1.0)
        assert [(f.document_id, f.chunk_index) for f in fused] == [
            (doc_a, 1),
            (doc_b, 0),
            (doc_c, 0),
        ]
        assert fused[0].dense_rank == 2
        assert fused[0].lexical_rank == 2
        assert math.isclose(fused[0].rrf_score, 2.0 / 62.0, rel_tol=1e-12)
        assert fused[0].similarity_score == 0.80  # dense cosine preserved separately

        assert fused[1].dense_rank == 1
        assert fused[1].lexical_rank is None
        assert fused[2].dense_rank is None
        assert fused[2].lexical_rank == 1

    def test_rrf_weights_and_k_parameterization(self) -> None:
        doc_d = str(uuid.uuid4())
        doc_l = str(uuid.uuid4())
        dense = [_article(doc_d, 0, 0.85)]
        lexical = [_article(doc_l, 0, 0.25)]

        fused = reciprocal_rank_fusion(
            dense, lexical, k_rrf=20, dense_weight=1.0, lexical_weight=0.5
        )
        assert [(f.document_id, f.chunk_index) for f in fused] == [(doc_d, 0), (doc_l, 0)]
        assert math.isclose(fused[0].rrf_score, 1.0 / 21.0, rel_tol=1e-12)
        assert math.isclose(fused[1].rrf_score, 0.5 / 21.0, rel_tol=1e-12)

    def test_deduplicates_within_and_across_lists_by_doc_and_chunk_index(self) -> None:
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())
        # Duplicate (doc_a, 0) in dense with different chunk_id & lower score must be ignored
        dense = [
            _article(doc_a, 0, 0.88, chunk_id=str(uuid.uuid4())),
            _article(doc_a, 0, 0.40, chunk_id=str(uuid.uuid4())),
            _article(doc_b, 2, 0.70),
        ]
        # Duplicate (doc_a, 0) in lexical with different chunk_id
        lexical = [
            _article(doc_b, 2, 0.90),
            _article(doc_a, 0, 0.88),
            _article(doc_a, 0, 0.10),
        ]

        fused = reciprocal_rank_fusion(dense, lexical, k_rrf=60)
        assert len(fused) == 2
        keys = [(f.document_id, f.chunk_index) for f in fused]
        assert set(keys) == {(doc_a, 0), (doc_b, 2)}
        # After within-list dedup: doc_a is dense #1 + lexical #2; doc_b is dense #2 + lexical #1
        by_key = {(f.document_id, f.chunk_index): f for f in fused}
        assert by_key[(doc_a, 0)].dense_rank == 1
        assert by_key[(doc_a, 0)].lexical_rank == 2
        assert by_key[(doc_a, 0)].similarity_score == 0.88
        assert by_key[(doc_b, 2)].dense_rank == 2
        assert by_key[(doc_b, 2)].lexical_rank == 1

    def test_deterministic_tie_breaking(self) -> None:
        doc_low = "11111111-1111-4111-8111-111111111111"
        doc_high = "22222222-2222-4222-8222-222222222222"

        # Identical rrf_score (1/61) and identical cosine score (0.75) -> doc_low wins deterministically
        dense = [_article(doc_high, 0, 0.75)]
        lexical = [_article(doc_low, 0, 0.75)]
        fused = reciprocal_rank_fusion(dense, lexical, k_rrf=60)
        assert [f.document_id for f in fused] == [doc_low, doc_high]

        # When cosine differs on equal RRF score, higher cosine wins
        dense2 = [_article(doc_high, 0, 0.85)]
        lexical2 = [_article(doc_low, 0, 0.45)]
        fused2 = reciprocal_rank_fusion(dense2, lexical2, k_rrf=60)
        assert [f.document_id for f in fused2] == [doc_high, doc_low]

    def test_empty_inputs_and_limit_slicing(self) -> None:
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())
        assert reciprocal_rank_fusion([], []) == []

        only_dense = reciprocal_rank_fusion([_article(doc_a, 0, 0.7)], [])
        assert len(only_dense) == 1
        assert only_dense[0].dense_rank == 1 and only_dense[0].lexical_rank is None

        only_lex = reciprocal_rank_fusion([], [_article(doc_b, 0, 0.6)])
        assert len(only_lex) == 1
        assert only_lex[0].dense_rank is None and only_lex[0].lexical_rank == 1

        limited = reciprocal_rank_fusion(
            [_article(doc_a, 0, 0.9), _article(doc_b, 0, 0.8)],
            [],
            limit=1,
        )
        assert len(limited) == 1
        assert limited[0].document_id == doc_a

    def test_invalid_rrf_and_store_inputs_fail_closed_without_db(self) -> None:
        with pytest.raises(StorageValidationError):
            reciprocal_rank_fusion([], [], k_rrf=0)
        with pytest.raises(StorageValidationError):
            reciprocal_rank_fusion([], [], k_rrf=True)  # type: ignore[arg-type]
        with pytest.raises(StorageValidationError):
            reciprocal_rank_fusion([], [], dense_weight=-0.5)
        with pytest.raises(StorageValidationError):
            reciprocal_rank_fusion([], [], dense_weight=0.0, lexical_weight=0.0)
        with pytest.raises(StorageValidationError):
            reciprocal_rank_fusion([], [], limit=0)

        mock_pool = MagicMock(spec=ConnectionPool)
        store = PgVectorStore(FTS_TEST_CONFIG, pool=mock_pool)
        valid_vec = [1.0] + [0.0] * 383
        with pytest.raises(StorageValidationError):
            store.query_hybrid("", valid_vec, str(uuid.uuid4()), ["public"], limit=5)
        with pytest.raises(StorageValidationError):
            store.query_hybrid("ok", [1.0, 2.0], str(uuid.uuid4()), ["public"], limit=5)
        with pytest.raises(StorageValidationError):
            store.query_hybrid("ok", valid_vec, "not-a-uuid", ["public"], limit=5)
        with pytest.raises(StorageValidationError):
            store.query_hybrid("ok", valid_vec, str(uuid.uuid4()), [], limit=5)
        with pytest.raises(StorageValidationError):
            store.query_hybrid("ok", valid_vec, str(uuid.uuid4()), ["public"], limit=5, dense_limit=0)
        mock_pool.connection.assert_not_called()


# =============================================================================
# Tier 2: Live Port-5436 Hybrid RRF Security & Contract Tests
# =============================================================================


@skip_if_no_fts_db
class TestLiveHybridRRF:
    """Verify live RRF SQL prefiltering, RLS, cosine preservation, and query safety on port 5436."""

    def test_hybrid_tenant_tier_isolation_cosine_preservation_and_query_safety(self) -> None:
        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a_pub_dense = str(uuid.uuid4())
        doc_a_pub_lex = str(uuid.uuid4())
        doc_a_admin = str(uuid.uuid4())
        doc_b_pub = str(uuid.uuid4())

        # Unit orthogonal vectors in 384-d space
        q_vec = [1.0, 0.0] + [0.0] * 382
        vec_high = [0.99, 0.141067] + [0.0] * 382  # cos ~ 0.99
        norm_h = math.sqrt(sum(x * x for x in vec_high))
        vec_high = [x / norm_h for x in vec_high]

        vec_med = [0.6, 0.8] + [0.0] * 382  # cos = 0.60
        vec_low = [0.1, math.sqrt(0.99)] + [0.0] * 382  # cos = 0.10

        store = PgVectorStore(FTS_TEST_CONFIG)
        try:
            store.seed_organizations(
                [
                    (org_a, "Exp2 Org A", f"exp2-a-{org_a[:8]}"),
                    (org_b, "Exp2 Org B", f"exp2-b-{org_b[:8]}"),
                ]
            )
            store.replace_document_chunks(
                doc_a_pub_dense,
                org_a,
                [
                    _embedded_chunk(
                        org_id=org_a,
                        document_id=doc_a_pub_dense,
                        access_level="public",
                        title="Cloud Workspace Access",
                        content="General workspace guidance without target terms.",
                        embedding=vec_med,
                    )
                ],
            )
            store.replace_document_chunks(
                doc_a_pub_lex,
                org_a,
                [
                    _embedded_chunk(
                        org_id=org_a,
                        document_id=doc_a_pub_lex,
                        access_level="public",
                        title="Standard Return Window",
                        content="Monthly subscribers receive full refund within 7 days; annual plans 21 days.",
                        embedding=vec_low,
                    )
                ],
            )
            # Admin-only chunk matches BOTH high cosine and exact keywords; must be filtered out for public!
            store.replace_document_chunks(
                doc_a_admin,
                org_a,
                [
                    _embedded_chunk(
                        org_id=org_a,
                        document_id=doc_a_admin,
                        access_level="admin_only",
                        title="Admin Return Window Secret",
                        content="Admin standard return window monthly subscribers 7 days annual plans 21 days.",
                        embedding=vec_high,
                    )
                ],
            )
            # Cross-tenant Org B chunk matches BOTH high cosine and exact keywords; must never leak!
            store.replace_document_chunks(
                doc_b_pub,
                org_b,
                [
                    _embedded_chunk(
                        org_id=org_b,
                        document_id=doc_b_pub,
                        access_level="public",
                        title="Org B Return Window",
                        content="Standard return window monthly subscribers 7 days annual plans 21 days.",
                        embedding=vec_high,
                    )
                ],
            )

            # With dense_limit=1 and lexical_limit=1 for End_Customer (public only):
            # - Dense top-1 is doc_a_pub_dense (cos=0.60); doc_a_admin (0.99) & doc_b_pub (0.99) excluded BEFORE LIMIT!
            # - Lexical top-1 is doc_a_pub_lex; its exact cosine (0.10) is preserved separately from rrf_score!
            detail = store.query_hybrid_detailed(
                "standard return window monthly annual plans",
                q_vec,
                org_a,
                ["public"],
                limit=5,
                dense_limit=1,
                lexical_limit=1,
                k_rrf=60,
            )
            assert isinstance(detail, HybridSearchResult)
            assert {r.document_id for r in detail.results} == {doc_a_pub_dense, doc_a_pub_lex}
            assert all(r.access_level == "public" for r in detail.results)

            fused_by_doc = {f.document_id: f for f in detail.fused}
            assert fused_by_doc[doc_a_pub_dense].dense_rank == 1
            assert fused_by_doc[doc_a_pub_dense].lexical_rank is None
            assert math.isclose(fused_by_doc[doc_a_pub_dense].similarity_score, 0.6, abs_tol=1e-4)
            assert fused_by_doc[doc_a_pub_lex].dense_rank is None
            assert fused_by_doc[doc_a_pub_lex].lexical_rank == 1
            assert math.isclose(fused_by_doc[doc_a_pub_lex].similarity_score, 0.1, abs_tol=1e-4)
            assert fused_by_doc[doc_a_pub_lex].rrf_score != fused_by_doc[doc_a_pub_lex].similarity_score

            # Query safety: stopword/punctuation/SQLi lexical queries still return safe dense results
            for weird_q in ("the and or", "???", "'; DROP TABLE knowledge_base_articles; --"):
                safe_res = store.query_hybrid(
                    weird_q,
                    q_vec,
                    org_a,
                    ["public"],
                    limit=2,
                )
                assert len(safe_res) == 2
                assert {r.document_id for r in safe_res} == {doc_a_pub_dense, doc_a_pub_lex}

            # Non-superuser app_user enforces RLS fail-closed inside query_hybrid
            app_cfg = StorageConfig(
                host="127.0.0.1",
                port=5436,
                database="rag_fts_test_db",
                user="app_user",
                password="app_password",
            )
            with PgVectorStore(app_cfg) as app_store:
                app_res = app_store.query_hybrid(
                    "standard return window",
                    q_vec,
                    org_a,
                    ["public"],
                    limit=5,
                )
                assert {r.document_id for r in app_res} == {doc_a_pub_dense, doc_a_pub_lex}
        finally:
            with psycopg.connect(FTS_TEST_CONFIG.dsn) as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            "DELETE FROM organizations WHERE id = ANY(%s);",
                            ([org_a, org_b],),
                        )
            store.close()
