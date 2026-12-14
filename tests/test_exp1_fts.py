"""Focused unit and live port-5436 tests for Experiment 1 PostgreSQL FTS retrieval.

Validates:
- Fail-closed validation (org_id, authorized_tiers, limit, empty/oversized query_text)
- Tenant isolation and access-tier SQL prefiltering before LIMIT
- Non-superuser app_user RLS enforcement
- Parameterized websearch_to_tsquery safety (SQLi, unclosed quotes, stopword/punctuation queries)
- GIN expression index creation without schema column changes
"""

from __future__ import annotations

from typing import Optional
from unittest.mock import MagicMock
import uuid

import psycopg
from psycopg_pool import ConnectionPool
import pytest

from src.rag.chunking.models import DocumentChunk
from src.rag.embeddings.models import EmbeddedChunk
from src.rag.storage import (
    KBArticleResult,
    PgVectorStore,
    StorageConfig,
    StorageValidationError,
    check_connection,
    ensure_fts_index,
    set_tenant_session_context,
)

FTS_TEST_CONFIG = StorageConfig(
    host="127.0.0.1",
    port=5436,
    database="rag_fts_test_db",
)
FTS_DB_AVAILABLE = check_connection(FTS_TEST_CONFIG)
skip_if_no_fts_db = pytest.mark.skipif(
    not FTS_DB_AVAILABLE,
    reason="Isolated Exp 1 PostgreSQL FTS container is not running on port 5436",
)


def _make_chunk(
    *,
    org_id: str,
    document_id: str,
    access_level: str,
    chunk_index: int = 0,
    title: str = "Test Article",
    content: str = "Test content",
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
        content_hash="exp1hash",
    )
    vec = tuple([1.0] + [0.0] * 383)
    return EmbeddedChunk(chunk=chunk, embedding=vec)


# =============================================================================
# Tier 1: Offline Validation & Query Normalization Tests (0 DB Calls)
# =============================================================================


class TestLexicalValidationOffline:
    """Verify fail-closed validation before any database connection is acquired."""

    def _store_with_mock_pool(self) -> tuple[PgVectorStore, MagicMock]:
        mock_pool = MagicMock(spec=ConnectionPool)
        store = PgVectorStore(FTS_TEST_CONFIG, pool=mock_pool)
        return store, mock_pool

    def test_rejects_empty_and_whitespace_queries(self) -> None:
        store, mock_pool = self._store_with_mock_pool()
        org_id = str(uuid.uuid4())
        for bad_query in ("", "   ", "\n\t  "):
            with pytest.raises(StorageValidationError, match="non-empty"):
                store.query_lexical(bad_query, org_id, ["public"], limit=5)
        mock_pool.connection.assert_not_called()

    @pytest.mark.parametrize("bad_query", [None, 123, ["hello"], {"q": "hello"}])
    def test_rejects_non_string_query(self, bad_query: object) -> None:
        store, mock_pool = self._store_with_mock_pool()
        with pytest.raises(StorageValidationError, match="string"):
            store.query_lexical(bad_query, str(uuid.uuid4()), ["public"], limit=5)  # type: ignore[arg-type]
        mock_pool.connection.assert_not_called()

    def test_rejects_oversized_query(self) -> None:
        store, mock_pool = self._store_with_mock_pool()
        with pytest.raises(StorageValidationError, match="maximum length"):
            store.query_lexical("a" * 4097, str(uuid.uuid4()), ["public"], limit=5)
        mock_pool.connection.assert_not_called()

    @pytest.mark.parametrize(
        "bad_org_id",
        [
            "11111111-1111-1111-1111-111111111111",  # Contract §1 non-v4 placeholder
            "not-a-uuid",
            "'; DROP TABLE knowledge_base_articles; --",
        ],
    )
    def test_rejects_invalid_org_id(self, bad_org_id: str) -> None:
        store, mock_pool = self._store_with_mock_pool()
        with pytest.raises(StorageValidationError):
            store.query_lexical("refund policy", bad_org_id, ["public"], limit=5)
        mock_pool.connection.assert_not_called()

    @pytest.mark.parametrize(
        "bad_tiers",
        [[], (), ["superadmin"], ["public", "unknown"], "public"],
    )
    def test_rejects_invalid_authorized_tiers(self, bad_tiers: object) -> None:
        store, mock_pool = self._store_with_mock_pool()
        with pytest.raises(StorageValidationError):
            store.query_lexical("refund", str(uuid.uuid4()), bad_tiers, limit=5)  # type: ignore[arg-type]
        mock_pool.connection.assert_not_called()

    @pytest.mark.parametrize("bad_limit", [0, -5, True, False, "5"])
    def test_rejects_invalid_limit(self, bad_limit: object) -> None:
        store, mock_pool = self._store_with_mock_pool()
        with pytest.raises(StorageValidationError):
            store.query_lexical("refund", str(uuid.uuid4()), ["public"], limit=bad_limit)  # type: ignore[arg-type]
        mock_pool.connection.assert_not_called()

    def test_prepare_lexical_queries_handles_prose_and_explicit_websearch(self) -> None:
        strict_q, match_q = PgVectorStore._prepare_lexical_queries(
            "DO NOT reset password AND check Sev 1"
        )
        assert strict_q == "DO NOT reset password AND check Sev 1"
        assert match_q == "do OR not OR reset OR password OR and OR check OR sev OR 1"

        strict_ws, match_ws = PgVectorStore._prepare_lexical_queries(
            '"72 hours" -expired'
        )
        assert strict_ws == '"72 hours" -expired'
        assert match_ws == '"72 hours" -expired'


# =============================================================================
# Tier 2: Live Port-5436 PostgreSQL FTS & Security Integration Tests
# =============================================================================


@skip_if_no_fts_db
class TestLivePostgreSQLFTS:
    """Run live FTS, GIN index, tenant isolation, RLS, and safety tests on port 5436."""

    def test_fts_index_present_and_zero_extra_table_columns(self) -> None:
        ensure_fts_index(FTS_TEST_CONFIG)
        with psycopg.connect(FTS_TEST_CONFIG.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = 'public'
                      AND table_name = 'knowledge_base_articles'
                    ORDER BY ordinal_position;
                    """
                )
                cols = [r[0] for r in cur.fetchall()]
                assert cols == [
                    "id",
                    "org_id",
                    "document_id",
                    "chunk_index",
                    "title",
                    "content",
                    "access_level",
                    "embedding",
                    "created_at",
                ]

                cur.execute(
                    """
                    SELECT indexname
                    FROM pg_indexes
                    WHERE tablename = 'knowledge_base_articles'
                      AND indexname = 'idx_kb_fts_en';
                    """
                )
                assert cur.fetchone() == ("idx_kb_fts_en",)

    def test_tenant_isolation_access_tiers_and_prefilter_before_limit(self) -> None:
        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a_pub = str(uuid.uuid4())
        doc_a_staff = str(uuid.uuid4())
        doc_a_admin = str(uuid.uuid4())
        doc_b_pub = str(uuid.uuid4())

        store = PgVectorStore(FTS_TEST_CONFIG)
        try:
            store.seed_organizations(
                [
                    (org_a, "Exp1 Test Org A", f"exp1-a-{org_a[:8]}"),
                    (org_b, "Exp1 Test Org B", f"exp1-b-{org_b[:8]}"),
                ]
            )
            store.replace_document_chunks(
                doc_a_pub,
                org_a,
                [
                    _make_chunk(
                        org_id=org_a,
                        document_id=doc_a_pub,
                        access_level="public",
                        title="Standard Return Window",
                        content="Monthly subscribers receive a full refund within 7 days. Annual plans qualify within 21 days.",
                    )
                ],
            )
            store.replace_document_chunks(
                doc_a_staff,
                org_a,
                [
                    _make_chunk(
                        org_id=org_a,
                        document_id=doc_a_staff,
                        access_level="internal_staff",
                        title="Agent Refund Override",
                        content="Internal staff override for refund escalation window annual plans 21 days.",
                    )
                ],
            )
            store.replace_document_chunks(
                doc_a_admin,
                org_a,
                [
                    _make_chunk(
                        org_id=org_a,
                        document_id=doc_a_admin,
                        access_level="admin_only",
                        title="Executive Refund Escalation Window",
                        content="Admin secret return window monthly subscribers 7 days annual plans 21 days exact match.",
                    )
                ],
            )
            store.replace_document_chunks(
                doc_b_pub,
                org_b,
                [
                    _make_chunk(
                        org_id=org_b,
                        document_id=doc_b_pub,
                        access_level="public",
                        title="Org B Return Window",
                        content="Org B monthly subscribers 7 days annual plans 21 days exact match.",
                    )
                ],
            )

            # End_Customer (public only) with limit=1 must skip higher-scoring admin_only/internal_staff chunks
            pub_results = store.query_lexical(
                "monthly subscribers 7 days annual plans 21 days exact match",
                org_id=org_a,
                authorized_tiers=["public"],
                limit=1,
            )
            assert len(pub_results) == 1
            assert pub_results[0].document_id == doc_a_pub
            assert pub_results[0].access_level == "public"
            assert isinstance(pub_results[0], KBArticleResult)
            contract = pub_results[0].to_contract_dict()
            assert set(contract.keys()) == {
                "document_id",
                "chunk_index",
                "title",
                "content",
                "access_level",
                "similarity_score",
            }

            # Support_Agent sees public + internal_staff, never admin_only or Org B
            agent_results = store.query_lexical(
                "return window annual plans 21 days",
                org_id=org_a,
                authorized_tiers=["public", "internal_staff"],
                limit=10,
            )
            assert {r.document_id for r in agent_results} == {doc_a_pub, doc_a_staff}

            # Org_Admin sees all Org A tiers, zero Org B chunks
            admin_results = store.query_lexical(
                "return window annual plans 21 days",
                org_id=org_a,
                authorized_tiers=["public", "internal_staff", "admin_only"],
                limit=10,
            )
            assert {r.document_id for r in admin_results} == {
                doc_a_pub,
                doc_a_staff,
                doc_a_admin,
            }

            # Org B isolation
            org_b_results = store.query_lexical(
                "return window annual plans 21 days",
                org_id=org_b,
                authorized_tiers=["public", "internal_staff", "admin_only"],
                limit=10,
            )
            assert [r.document_id for r in org_b_results] == [doc_b_pub]
        finally:
            with psycopg.connect(FTS_TEST_CONFIG.dsn) as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            "DELETE FROM organizations WHERE id = ANY(%s);",
                            ([org_a, org_b],),
                        )
            store.close()

    def test_query_safety_edge_cases_and_rls_app_user(self) -> None:
        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())

        store = PgVectorStore(FTS_TEST_CONFIG)
        try:
            store.seed_organizations(
                [
                    (org_a, "Exp1 Safe Org A", f"exp1-safe-a-{org_a[:8]}"),
                    (org_b, "Exp1 Safe Org B", f"exp1-safe-b-{org_b[:8]}"),
                ]
            )
            store.replace_document_chunks(
                doc_a,
                org_a,
                [
                    _make_chunk(
                        org_id=org_a,
                        document_id=doc_a,
                        access_level="public",
                        title="Invitation Link Expiry",
                        content="Workspace invitation links remain valid for 72 hours. Resend from Members page.",
                    )
                ],
            )
            store.replace_document_chunks(
                doc_b,
                org_b,
                [
                    _make_chunk(
                        org_id=org_b,
                        document_id=doc_b,
                        access_level="public",
                        title="Org B Invitation",
                        content="Workspace invitation links remain valid for 72 hours.",
                    )
                ],
            )

            # Stopword-only, punctuation-only, unclosed quote, and SQLi payloads must never fail or leak
            for safe_empty_q in ("the and or", "???", "---", "AND OR NOT"):
                assert store.query_lexical(safe_empty_q, org_a, ["public"], limit=5) == []

            sqli_results = store.query_lexical(
                "'; DROP TABLE knowledge_base_articles; --",
                org_a,
                ["public"],
                limit=5,
            )
            assert sqli_results == []
            assert store.get_chunk_count(org_id=org_a) == 1

            unclosed_results = store.query_lexical(
                '"72 hours',
                org_a,
                ["public"],
                limit=5,
            )
            assert [r.document_id for r in unclosed_results] == [doc_a]

            # Explicit websearch phrase + negation
            phrase_hit = store.query_lexical('"72 hours" -expired', org_a, ["public"], limit=5)
            assert [r.document_id for r in phrase_hit] == [doc_a]
            phrase_excluded = store.query_lexical('"72 hours" -Members', org_a, ["public"], limit=5)
            assert phrase_excluded == []

            # Verify non-superuser app_user enforces RLS fail-closed on lexical queries
            app_dsn = "postgresql://app_user:app_password@127.0.0.1:5436/rag_fts_test_db"
            with psycopg.connect(app_dsn) as app_conn:
                with app_conn.transaction():
                    with app_conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT id FROM knowledge_base_articles
                            WHERE to_tsvector('english', coalesce(title, '') || ' ' || content)
                                  @@ websearch_to_tsquery('english', 'invitation');
                            """
                        )
                        assert cur.fetchall() == []

                        set_tenant_session_context(app_conn, org_a)
                        cur.execute(
                            """
                            SELECT document_id::text FROM knowledge_base_articles
                            WHERE to_tsvector('english', coalesce(title, '') || ' ' || content)
                                  @@ websearch_to_tsquery('english', 'invitation');
                            """
                        )
                        assert [r[0] for r in cur.fetchall()] == [doc_a]
        finally:
            with psycopg.connect(FTS_TEST_CONFIG.dsn) as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            "DELETE FROM organizations WHERE id = ANY(%s);",
                            ([org_a, org_b],),
                        )
            store.close()
