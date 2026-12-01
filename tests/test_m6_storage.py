"""Unit tests for RAG storage subsystem (Stage 1: Offline Models and Configuration).

Milestone M6 deliverable grounded in:
- docs/specs/SPEC-06-database-pgvector-integration.md
- docs/plans/06-database-pgvector-implementation-plan.md
- Shared Team Contract v3.0 Locked (docs/CONTRACTS.md §5)
"""

import glob
import math
import os
from pathlib import Path
from typing import Optional, Sequence
from unittest.mock import MagicMock, patch
import uuid
import pytest

from src.rag.chunking.engine import chunk_document
from src.rag.chunking.models import DocumentChunk, VALID_ACCESS_LEVELS
from src.rag.embeddings.client import (
    DeterministicMockEmbeddingClient,
    HAS_SENTENCE_TRANSFORMERS,
    SentenceTransformerEmbeddingClient,
)
from src.rag.embeddings.models import DEFAULT_MODEL_NAME, EmbeddedChunk
from src.rag.embeddings.pipeline import EmbeddingPipeline
from src.rag.storage import (
    DEFAULT_MAX_CONNECTIONS,
    DEFAULT_MIN_CONNECTIONS,
    DEFAULT_POSTGRES_DB,
    DEFAULT_POSTGRES_HOST,
    DEFAULT_POSTGRES_PASSWORD,
    DEFAULT_POSTGRES_PORT,
    DEFAULT_POSTGRES_USER,
    DEFAULT_TIMEOUT_SECONDS,
    KBArticleResult,
    PgVectorStore,
    StorageConfig,
    StorageConfigError,
    StorageConnectionError,
    StorageError,
    StorageIntegrityError,
    StorageQueryError,
    StorageValidationError,
    check_connection,
    create_connection_pool,
    initialize_schema,
    reset_tenant_session_context,
    set_tenant_session_context,
    tenant_session_context,
    validate_storage_uuid_v4,
)

DB_AVAILABLE = check_connection(StorageConfig())
skip_if_no_db = pytest.mark.skipif(
    not DB_AVAILABLE,
    reason="Live PostgreSQL container is not running on port 5434",
)


def make_mock_embedded_chunk(
    chunk_id: Optional[str] = None,
    document_id: Optional[str] = None,
    org_id: Optional[str] = None,
    access_level: str = "public",
    chunk_index: int = 0,
    title: str = "Sample Title",
    content: str = "Sample chunk content for testing.",
    embedding: Optional[Sequence[float]] = None,
) -> EmbeddedChunk:
    c_id = chunk_id or str(uuid.uuid4())
    d_id = document_id or str(uuid.uuid4())
    o_id = org_id or str(uuid.uuid4())
    vec = tuple(embedding) if embedding is not None else tuple(0.01 * (i % 10) for i in range(384))
    chunk = DocumentChunk(
        chunk_id=c_id,
        document_id=d_id,
        org_id=o_id,
        access_level=access_level,
        chunk_index=chunk_index,
        title=title,
        content=content,
        heading_path=[title],
        token_count_est=10,
        content_hash="mockhash",
    )
    return EmbeddedChunk(chunk=chunk, embedding=vec)


# =============================================================================
# Exception Hierarchy Tests
# =============================================================================


class TestStorageExceptions:
    """Verify that all custom storage exceptions inherit correctly from StorageError."""

    def test_storage_error_inheritance(self) -> None:
        assert issubclass(StorageConfigError, StorageError)
        assert issubclass(StorageConnectionError, StorageError)
        assert issubclass(StorageValidationError, StorageError)
        assert issubclass(StorageQueryError, StorageError)
        assert issubclass(StorageIntegrityError, StorageError)
        assert issubclass(StorageError, Exception)

    def test_catch_all_with_base_exception(self) -> None:
        for exc_cls in [
            StorageConfigError,
            StorageConnectionError,
            StorageValidationError,
            StorageQueryError,
            StorageIntegrityError,
        ]:
            try:
                raise exc_cls("Test error message")
            except StorageError as caught:
                assert str(caught) == "Test error message"


# =============================================================================
# StorageConfig Tests
# =============================================================================


class TestStorageConfig:
    """Verify StorageConfig initialization, validation, DSN generation, and environment loading."""

    def test_storage_config_defaults(self) -> None:
        cfg = StorageConfig()
        assert cfg.host == DEFAULT_POSTGRES_HOST
        assert cfg.port == DEFAULT_POSTGRES_PORT
        assert cfg.port == 5434
        assert cfg.database == DEFAULT_POSTGRES_DB
        assert cfg.database == "rag_storage_db"
        assert cfg.user == DEFAULT_POSTGRES_USER
        assert cfg.password == DEFAULT_POSTGRES_PASSWORD
        assert cfg.min_connections == DEFAULT_MIN_CONNECTIONS
        assert cfg.min_connections == 1
        assert cfg.max_connections == DEFAULT_MAX_CONNECTIONS
        assert cfg.max_connections == 10
        assert cfg.connection_timeout_seconds == DEFAULT_TIMEOUT_SECONDS
        assert cfg.connection_timeout_seconds == 5.0
        assert cfg.database_url is None
        assert cfg.dsn == "postgresql://postgres:postgres@localhost:5434/rag_storage_db"

    def test_storage_config_custom_values(self) -> None:
        cfg = StorageConfig(
            host="127.0.0.1",
            port=5432,
            database="test_kb_db",
            user="app_agent",
            password="secret_password",
            min_connections=2,
            max_connections=20,
            connection_timeout_seconds=10.5,
        )
        assert cfg.host == "127.0.0.1"
        assert cfg.port == 5432
        assert cfg.database == "test_kb_db"
        assert cfg.user == "app_agent"
        assert cfg.password == "secret_password"
        assert cfg.min_connections == 2
        assert cfg.max_connections == 20
        assert cfg.connection_timeout_seconds == 10.5
        assert cfg.dsn == "postgresql://app_agent:secret_password@127.0.0.1:5432/test_kb_db"

    def test_storage_config_with_custom_database_url(self) -> None:
        custom_url = "postgresql://prod_user:prod_pass@db.example.com:5432/prod_db"
        cfg = StorageConfig(database_url=custom_url)
        assert cfg.database_url == custom_url
        assert cfg.dsn == custom_url

    def test_storage_config_frozen_immutability(self) -> None:
        cfg = StorageConfig()
        with pytest.raises(AttributeError):
            cfg.port = 5432  # type: ignore[misc]

    @pytest.mark.parametrize(
        "invalid_kwargs, expected_match",
        [
            ({"host": ""}, "host must be a non-empty string"),
            ({"host": "   "}, "host must be a non-empty string"),
            ({"port": 0}, "port must be an integer between 1 and 65535"),
            ({"port": -1}, "port must be an integer between 1 and 65535"),
            ({"port": 65536}, "port must be an integer between 1 and 65535"),
            ({"port": "5434"}, "port must be an integer between 1 and 65535"),
            ({"database": ""}, "database must be a non-empty string"),
            ({"database": "  "}, "database must be a non-empty string"),
            ({"user": ""}, "user must be a non-empty string"),
            ({"password": 1234}, "password must be a string"),
            ({"min_connections": 0}, "min_connections must be an integer >= 1"),
            ({"min_connections": -2}, "min_connections must be an integer >= 1"),
            ({"min_connections": 5, "max_connections": 4}, r"max_connections \(4\) must be >= min_connections \(5\)"),
            ({"connection_timeout_seconds": 0.0}, "connection_timeout_seconds must be a positive finite float"),
            ({"connection_timeout_seconds": -1.5}, "connection_timeout_seconds must be a positive finite float"),
            ({"connection_timeout_seconds": float("nan")}, "connection_timeout_seconds must be a positive finite float"),
            ({"connection_timeout_seconds": float("inf")}, "connection_timeout_seconds must be a positive finite float"),
            ({"database_url": ""}, "database_url must be a non-empty string"),
            ({"database_url": "   "}, "database_url must be a non-empty string"),
        ],
    )
    def test_storage_config_validation_errors(self, invalid_kwargs: dict, expected_match: str) -> None:
        with pytest.raises(StorageConfigError, match=expected_match):
            StorageConfig(**invalid_kwargs)

    def test_storage_config_from_env_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for key in list(os.environ.keys()):
            if key.startswith("RAG_POSTGRES_") or key == "RAG_DATABASE_URL":
                monkeypatch.delenv(key, raising=False)

        cfg = StorageConfig.from_env()
        assert cfg.host == DEFAULT_POSTGRES_HOST
        assert cfg.port == DEFAULT_POSTGRES_PORT
        assert cfg.database == DEFAULT_POSTGRES_DB
        assert cfg.user == DEFAULT_POSTGRES_USER
        assert cfg.password == DEFAULT_POSTGRES_PASSWORD
        assert cfg.min_connections == DEFAULT_MIN_CONNECTIONS
        assert cfg.max_connections == DEFAULT_MAX_CONNECTIONS
        assert cfg.connection_timeout_seconds == DEFAULT_TIMEOUT_SECONDS

    def test_storage_config_from_env_custom(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RAG_POSTGRES_HOST", "custom-host")
        monkeypatch.setenv("RAG_POSTGRES_PORT", "5440")
        monkeypatch.setenv("RAG_POSTGRES_DB", "custom_db")
        monkeypatch.setenv("RAG_POSTGRES_USER", "custom_user")
        monkeypatch.setenv("RAG_POSTGRES_PASSWORD", "custom_pass")
        monkeypatch.setenv("RAG_POSTGRES_MIN_CONNECTIONS", "3")
        monkeypatch.setenv("RAG_POSTGRES_MAX_CONNECTIONS", "15")
        monkeypatch.setenv("RAG_POSTGRES_TIMEOUT_SECONDS", "8.5")

        cfg = StorageConfig.from_env()
        assert cfg.host == "custom-host"
        assert cfg.port == 5440
        assert cfg.database == "custom_db"
        assert cfg.user == "custom_user"
        assert cfg.password == "custom_pass"
        assert cfg.min_connections == 3
        assert cfg.max_connections == 15
        assert cfg.connection_timeout_seconds == 8.5
        assert cfg.dsn == "postgresql://custom_user:custom_pass@custom-host:5440/custom_db"

    def test_storage_config_from_env_database_url_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RAG_DATABASE_URL", "postgresql://url_user:url_pass@remote:5432/url_db")
        monkeypatch.setenv("RAG_POSTGRES_PORT", "9999")  # should be ignored when RAG_DATABASE_URL is set

        cfg = StorageConfig.from_env()
        assert cfg.database_url == "postgresql://url_user:url_pass@remote:5432/url_db"
        assert cfg.dsn == "postgresql://url_user:url_pass@remote:5432/url_db"

    @pytest.mark.parametrize(
        "env_var, invalid_val, expected_err",
        [
            ("RAG_POSTGRES_PORT", "not_an_int", "Invalid RAG_POSTGRES_PORT"),
            ("RAG_POSTGRES_MIN_CONNECTIONS", "invalid", "Invalid RAG_POSTGRES_MIN_CONNECTIONS"),
            ("RAG_POSTGRES_MAX_CONNECTIONS", "invalid", "Invalid RAG_POSTGRES_MAX_CONNECTIONS"),
            ("RAG_POSTGRES_TIMEOUT_SECONDS", "invalid", "Invalid RAG_POSTGRES_TIMEOUT_SECONDS"),
        ],
    )
    def test_storage_config_from_env_invalid_numbers(
        self, monkeypatch: pytest.MonkeyPatch, env_var: str, invalid_val: str, expected_err: str
    ) -> None:
        monkeypatch.delenv("RAG_DATABASE_URL", raising=False)
        monkeypatch.setenv(env_var, invalid_val)
        with pytest.raises(StorageConfigError, match=expected_err):
            StorageConfig.from_env()


# =============================================================================
# KBArticleResult Tests
# =============================================================================


class TestKBArticleResult:
    """Verify KBArticleResult initialization, validation, and contract serialization."""

    def test_kb_article_result_valid_instantiation(self) -> None:
        doc_id = str(uuid.uuid4())
        chunk_id = str(uuid.uuid4())
        result = KBArticleResult(
            document_id=doc_id,
            chunk_index=2,
            title="Authentication & Password Reset",
            content="To reset your password, visit the login page and click 'Forgot Password'.",
            access_level="public",
            similarity_score=0.884123,
            chunk_id=chunk_id,
        )
        assert result.document_id == doc_id
        assert result.chunk_index == 2
        assert result.title == "Authentication & Password Reset"
        assert result.content == "To reset your password, visit the login page and click 'Forgot Password'."
        assert result.access_level == "public"
        assert result.similarity_score == 0.884123
        assert result.chunk_id == chunk_id

    def test_kb_article_result_to_contract_dict(self) -> None:
        doc_id = str(uuid.uuid4())
        result = KBArticleResult(
            document_id=doc_id,
            chunk_index=0,
            title="Refund Policy Overview",
            content="Refunds can be requested within 30 days of initial purchase.",
            access_level="internal_staff",
            similarity_score=0.912389,
        )
        contract_dict = result.to_contract_dict()
        assert contract_dict == {
            "document_id": doc_id,
            "chunk_index": 0,
            "title": "Refund Policy Overview",
            "content": "Refunds can be requested within 30 days of initial purchase.",
            "access_level": "internal_staff",
            "similarity_score": 0.9124,  # rounded to 4 decimal places
        }

    @pytest.mark.parametrize("access_level", sorted(VALID_ACCESS_LEVELS))
    def test_kb_article_result_valid_access_levels(self, access_level: str) -> None:
        result = KBArticleResult(
            document_id=str(uuid.uuid4()),
            chunk_index=0,
            title="Valid Article",
            content="Sample text",
            access_level=access_level,
            similarity_score=0.5,
        )
        assert result.access_level == access_level

    @pytest.mark.parametrize(
        "invalid_kwargs, expected_match",
        [
            ({"document_id": ""}, "document_id must be a non-empty string"),
            ({"document_id": "   "}, "document_id must be a non-empty string"),
            ({"chunk_index": -1}, "chunk_index must be an integer >= 0"),
            ({"chunk_index": "0"}, "chunk_index must be an integer >= 0"),
            ({"title": 123}, "title must be a string"),
            ({"content": None}, "content must be a string"),
            ({"access_level": "super_admin"}, "is not in valid set"),
            ({"access_level": "private"}, "is not in valid set"),
            ({"access_level": ""}, "is not in valid set"),
            ({"similarity_score": float("nan")}, "similarity_score must be a finite float"),
            ({"similarity_score": float("inf")}, "similarity_score must be a finite float"),
            ({"similarity_score": "0.9"}, "similarity_score must be a finite float"),
            ({"chunk_id": ""}, "chunk_id must be a non-empty string"),
            ({"chunk_id": "   "}, "chunk_id must be a non-empty string"),
        ],
    )
    def test_kb_article_result_validation_errors(self, invalid_kwargs: dict, expected_match: str) -> None:
        base_kwargs = {
            "document_id": str(uuid.uuid4()),
            "chunk_index": 0,
            "title": "Default Title",
            "content": "Default Content",
            "access_level": "public",
            "similarity_score": 0.75,
        }
        base_kwargs.update(invalid_kwargs)
        with pytest.raises(StorageValidationError, match=expected_match):
            KBArticleResult(**base_kwargs)  # type: ignore[arg-type]


# =============================================================================
# Package Imports & Dependency Smoke Tests
# =============================================================================


class TestDependencyImports:
    """Verify that required PostgreSQL and pgvector driver packages are present and importable."""

    def test_psycopg_import(self) -> None:
        import psycopg  # noqa: F401
        import psycopg_pool  # noqa: F401
        assert hasattr(psycopg, "connect")
        assert hasattr(psycopg_pool, "ConnectionPool")

    def test_pgvector_import(self) -> None:
        import pgvector  # noqa: F401
        from pgvector.psycopg import register_vector  # noqa: F401
        assert callable(register_vector)


# =============================================================================
# Stage 3: UUID Validation Helper Tests
# =============================================================================


class TestStorageUUIDValidation:
    """Verify validate_storage_uuid_v4 behavior and error handling."""

    def test_valid_uuid_v4(self) -> None:
        valid_id = str(uuid.uuid4())
        # Should not raise
        validate_storage_uuid_v4(valid_id, "test_field")

    @pytest.mark.parametrize(
        "invalid_id, expected_substr",
        [
            (12345, "must be a string"),
            (None, "must be a string"),
            ("", "must be exactly 36 characters"),
            ("short-uuid", "must be exactly 36 characters"),
            ("11111111-1111-1111-1111-111111111111-extra", "must be exactly 36 characters"),
            ("11111111-1111-1111-1111-11111111111g", "malformed UUID"),
            (str(uuid.uuid1()), "expected version 4"),
            (str(uuid.uuid5(uuid.NAMESPACE_DNS, "test")), "expected version 4"),
            ("11111111-1111-4111-c111-111111111111", "expected version 4"),
            ("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee".upper(), "not a canonical RFC 4122 UUID v4 string"),
            ("  " + str(uuid.uuid4()), "must be exactly 36 characters"),
        ],
    )
    def test_invalid_uuid_v4(self, invalid_id: object, expected_substr: str) -> None:
        with pytest.raises(StorageValidationError, match=expected_substr):
            validate_storage_uuid_v4(invalid_id, "test_field")  # type: ignore[arg-type]


# =============================================================================
# Stage 3: Connection Pool, Health Probes & Lifecycle Tests
# =============================================================================


class TestConnectionPoolLifecycle:
    """Verify connection pool creation, configuration, error handling, and health probes."""

    def test_check_connection_invalid_config_type(self) -> None:
        assert check_connection("invalid_config") is False  # type: ignore[arg-type]

    def test_check_connection_unreachable_host(self) -> None:
        cfg = StorageConfig(port=5499, connection_timeout_seconds=0.5)
        assert check_connection(cfg) is False

    def test_create_connection_pool_invalid_config_type(self) -> None:
        with pytest.raises(StorageConfigError, match="must be an instance of StorageConfig"):
            create_connection_pool("not_a_config")  # type: ignore[arg-type]

    def test_create_connection_pool_unreachable_host(self) -> None:
        cfg = StorageConfig(port=5499, connection_timeout_seconds=0.5)
        with pytest.raises(StorageConnectionError, match="Failed to initialize connection pool"):
            create_connection_pool(cfg)

    @skip_if_no_db
    def test_check_connection_live(self) -> None:
        cfg = StorageConfig()
        assert check_connection(cfg) is True

    @skip_if_no_db
    def test_create_connection_pool_live_and_pgvector_registered(self) -> None:
        cfg = StorageConfig(min_connections=1, max_connections=2)
        pool = create_connection_pool(cfg)
        try:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT '[1.0, 2.0, 3.0]'::vector;")
                    vec = cur.fetchone()[0]
                    assert list(vec) == [1.0, 2.0, 3.0]
        finally:
            pool.close()


# =============================================================================
# Stage 3: Tenant Session Context & Anti-Leakage Tests
# =============================================================================


class TestTenantSessionContextAndLeakagePrevention:
    """Verify transaction-scoped tenant session management and pool isolation."""

    def test_set_tenant_session_context_invalid_uuid(self) -> None:
        mock_conn = None
        with pytest.raises(StorageValidationError, match="must be exactly 36 characters"):
            set_tenant_session_context(mock_conn, "invalid-uuid")  # type: ignore[arg-type]
        with pytest.raises(StorageValidationError, match="expected version 4"):
            set_tenant_session_context(mock_conn, str(uuid.uuid1()))  # type: ignore[arg-type]

    @skip_if_no_db
    def test_set_tenant_session_context_closed_connection(self) -> None:
        cfg = StorageConfig()
        import psycopg
        conn = psycopg.connect(cfg.dsn)
        conn.close()
        valid_org = str(uuid.uuid4())
        with pytest.raises(StorageConnectionError, match="Cannot set tenant session context on a closed connection"):
            set_tenant_session_context(conn, valid_org)

    @skip_if_no_db
    def test_tenant_session_context_scoping_and_reset(self) -> None:
        cfg = StorageConfig()
        import psycopg
        valid_org = str(uuid.uuid4())

        with psycopg.connect(cfg.dsn) as conn:
            with conn.transaction():
                # Before context manager: session setting is empty
                with conn.cursor() as cur:
                    cur.execute("SELECT current_setting('app.current_org_id', true);")
                    assert cur.fetchone()[0] in ("", None)

                # Inside context manager: session setting matches valid_org
                with tenant_session_context(conn, valid_org):
                    with conn.cursor() as cur:
                        cur.execute("SELECT current_setting('app.current_org_id', true);")
                        assert cur.fetchone()[0] == valid_org

                # After context manager exits: session setting is cleared
                with conn.cursor() as cur:
                    cur.execute("SELECT current_setting('app.current_org_id', true);")
                    assert cur.fetchone()[0] in ("", None)

    @skip_if_no_db
    def test_tenant_session_context_clears_on_exception(self) -> None:
        cfg = StorageConfig()
        import psycopg
        valid_org = str(uuid.uuid4())

        with psycopg.connect(cfg.dsn) as conn:
            with conn.transaction():
                with pytest.raises(RuntimeError, match="Simulated application error"):
                    with tenant_session_context(conn, valid_org):
                        raise RuntimeError("Simulated application error")

                # Verify cleared even after exception
                with conn.cursor() as cur:
                    cur.execute("SELECT current_setting('app.current_org_id', true);")
                    assert cur.fetchone()[0] in ("", None)

    @skip_if_no_db
    def test_pool_anti_leakage_across_reused_connections(self) -> None:
        """CRITICAL SECURITY TEST: Ensure pooled connection reuse cannot leak tenant context."""
        cfg = StorageConfig(min_connections=1, max_connections=1)
        pool = create_connection_pool(cfg)
        tenant_a = str(uuid.uuid4())

        try:
            # Connection 1: sets tenant_a at session level using set_config(..., false)
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT set_config('app.current_org_id', %s, false);", (tenant_a,))
                    conn.commit()

            # Connection 2: exactly the same physical connection reused from pool
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT current_setting('app.current_org_id', true);")
                    val = cur.fetchone()[0]
                    # Must be reset and completely empty!
                    assert val in ("", None), f"Tenant leakage detected! Expected empty, got: {val}"
        finally:
            pool.close()


# =============================================================================
# Stage 3: Programmatic Schema Initialization Tests
# =============================================================================


class TestSchemaInitialization:
    """Verify programmatic schema initialization and idempotency."""

    def test_initialize_schema_invalid_config(self) -> None:
        with pytest.raises(StorageConfigError, match="must be an instance of StorageConfig"):
            initialize_schema("invalid")  # type: ignore[arg-type]

    def test_initialize_schema_unreachable_host(self) -> None:
        cfg = StorageConfig(port=5499, connection_timeout_seconds=0.5)
        with pytest.raises(StorageConnectionError, match="Failed to connect for schema initialization"):
            initialize_schema(cfg)

    @skip_if_no_db
    def test_initialize_schema_idempotency_live(self) -> None:
        cfg = StorageConfig()
        # Should execute cleanly multiple times without error
        initialize_schema(cfg, drop_existing=False)
        initialize_schema(cfg, drop_existing=False)

        # Verify tables and seed orgs are present
        import psycopg
        with psycopg.connect(cfg.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM organizations WHERE slug IN ('org-a', 'org-b');")
                assert cur.fetchone()[0] == 2

    @skip_if_no_db
    def test_initialize_schema_drop_existing_live(self) -> None:
        cfg = StorageConfig()
        # Call with drop_existing=True
        initialize_schema(cfg, drop_existing=True)

        import psycopg
        with psycopg.connect(cfg.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM organizations WHERE slug IN ('org-a', 'org-b');")
                assert cur.fetchone()[0] == 2
                cur.execute("SELECT count(*) FROM knowledge_base_articles;")
                assert cur.fetchone()[0] == 0


# =============================================================================
# Stage 4: PgVectorStore Initialization and Lifecycle Tests
# =============================================================================


class TestPgVectorStoreInitAndClose:
    """Verify PgVectorStore initialization, configuration validation, and pool lifecycle."""

    def test_init_invalid_config_type(self) -> None:
        with pytest.raises(StorageConfigError, match="config must be an instance of StorageConfig"):
            PgVectorStore(config="invalid")  # type: ignore[arg-type]

    def test_init_invalid_pool_type(self) -> None:
        with pytest.raises(StorageConfigError, match="pool must be an instance of ConnectionPool"):
            PgVectorStore(pool="invalid")  # type: ignore[arg-type]

    def test_init_valid_defaults(self) -> None:
        store = PgVectorStore()
        assert store.config is not None
        assert store._pool is None
        assert store._owns_pool is True
        store.close()
        assert store._pool is None

    def test_context_manager_lifecycle(self) -> None:
        with PgVectorStore() as store:
            assert store.config is not None
            assert store._pool is None
        assert store._pool is None

    def test_close_unowned_pool_does_not_close_external_pool(self) -> None:
        from psycopg_pool import ConnectionPool
        mock_pool = MagicMock(spec=ConnectionPool)
        store = PgVectorStore(pool=mock_pool)
        assert store._owns_pool is False
        store.close()
        mock_pool.close.assert_not_called()


# =============================================================================
# Stage 4: PgVectorStore Pre-Flight Validation Tests (Tier 1 - 0 DB Calls)
# =============================================================================


class TestPgVectorStorePreFlightValidation:
    """Verify in-memory pre-flight validation rules before dispatching SQL."""

    def test_seed_organizations_not_sequence(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="must be a sequence of tuples"):
            store.seed_organizations("invalid")  # type: ignore[arg-type]

    def test_seed_organizations_invalid_tuple_length(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="must be a 3-tuple"):
            store.seed_organizations([("org-id", "name")])  # type: ignore[list-item]

    def test_seed_organizations_invalid_uuid(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="expected version 4"):
            store.seed_organizations([("11111111-1111-1111-1111-111111111111", "name", "slug")])

    def test_seed_organizations_empty_name(self) -> None:
        store = PgVectorStore()
        valid_org = str(uuid.uuid4())
        with pytest.raises(StorageValidationError, match="must be a non-empty string"):
            store.seed_organizations([(valid_org, "", "slug")])

    def test_seed_organizations_empty_slug(self) -> None:
        store = PgVectorStore()
        valid_org = str(uuid.uuid4())
        with pytest.raises(StorageValidationError, match="must be a non-empty string"):
            store.seed_organizations([(valid_org, "name", "   ")])

    def test_seed_organizations_empty_list_returns_zero(self) -> None:
        store = PgVectorStore()
        assert store.seed_organizations([]) == 0

    def test_insert_chunks_not_sequence(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="must be a sequence of EmbeddedChunk instances"):
            store.insert_chunks("invalid")  # type: ignore[arg-type]

    def test_insert_chunks_empty_list_returns_zero(self) -> None:
        store = PgVectorStore()
        assert store.insert_chunks([]) == 0

    def test_insert_chunks_element_not_embedded_chunk(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="must be an instance of EmbeddedChunk"):
            store.insert_chunks(["invalid"])  # type: ignore[list-item]

    def test_insert_chunks_invalid_target_org_uuid(self) -> None:
        store = PgVectorStore()
        chunk = make_mock_embedded_chunk(org_id="not-a-valid-uuid")
        with pytest.raises(StorageValidationError, match=r"chunks\[0\]\.org_id"):
            store.insert_chunks([chunk])

    def test_insert_chunks_mixed_tenant_batch(self) -> None:
        store = PgVectorStore()
        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        c1 = make_mock_embedded_chunk(org_id=org_a)
        c2 = make_mock_embedded_chunk(org_id=org_b)
        with pytest.raises(StorageValidationError, match="Mixed-tenant chunk batch detected at index 1"):
            store.insert_chunks([c1, c2])

    def test_insert_chunks_invalid_chunk_id(self) -> None:
        store = PgVectorStore()
        org_id = str(uuid.uuid4())
        c = make_mock_embedded_chunk(org_id=org_id, chunk_id="not-a-uuid")
        with pytest.raises(StorageValidationError, match=r"chunks\[0\]\.id"):
            store.insert_chunks([c])

    def test_insert_chunks_invalid_document_id(self) -> None:
        store = PgVectorStore()
        org_id = str(uuid.uuid4())
        c = make_mock_embedded_chunk(org_id=org_id, document_id="not-a-uuid")
        with pytest.raises(StorageValidationError, match=r"chunks\[0\]\.document_id"):
            store.insert_chunks([c])

    def test_insert_chunks_invalid_access_level(self) -> None:
        store = PgVectorStore()
        org_id = str(uuid.uuid4())
        c = make_mock_embedded_chunk(org_id=org_id, access_level="super_admin")
        with pytest.raises(StorageValidationError, match="access_level 'super_admin' at index 0 is not in valid set"):
            store.insert_chunks([c])

    def test_insert_chunks_invalid_embedding_dimensions(self) -> None:
        store = PgVectorStore()
        org_id = str(uuid.uuid4())
        c = make_mock_embedded_chunk(org_id=org_id, embedding=[0.1] * 128)
        with pytest.raises(StorageValidationError, match="embedding dimension at index 0 must be 384, got 128"):
            store.insert_chunks([c])

    def test_insert_chunks_invalid_chunk_index(self) -> None:
        store = PgVectorStore()
        org_id = str(uuid.uuid4())
        c = make_mock_embedded_chunk(org_id=org_id, chunk_index=-1)
        with pytest.raises(StorageValidationError, match="chunk_index at index 0 must be an integer >= 0"):
            store.insert_chunks([c])

    def test_insert_chunks_empty_content(self) -> None:
        store = PgVectorStore()
        org_id = str(uuid.uuid4())
        c = make_mock_embedded_chunk(org_id=org_id, content="   ")
        with pytest.raises(StorageValidationError, match="content at index 0 must be a non-empty string"):
            store.insert_chunks([c])

    def test_replace_document_chunks_invalid_org_id(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="org_id"):
            store.replace_document_chunks(str(uuid.uuid4()), "not-a-uuid", [])

    def test_replace_document_chunks_invalid_document_id(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="document_id"):
            store.replace_document_chunks("not-a-uuid", str(uuid.uuid4()), [])

    def test_replace_document_chunks_not_sequence(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="must be a sequence of EmbeddedChunk instances"):
            store.replace_document_chunks(str(uuid.uuid4()), str(uuid.uuid4()), "invalid")  # type: ignore[arg-type]

    def test_replace_document_chunks_mismatched_document_id(self) -> None:
        store = PgVectorStore()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())
        other_doc_id = str(uuid.uuid4())
        c = make_mock_embedded_chunk(org_id=org_id, document_id=other_doc_id)
        with pytest.raises(StorageValidationError, match="does not match target document_id"):
            store.replace_document_chunks(doc_id, org_id, [c])

    def test_replace_document_chunks_non_contiguous_indices(self) -> None:
        store = PgVectorStore()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())
        c0 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=0)
        c2 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=2)
        with pytest.raises(StorageValidationError, match=r"Chunk indices must form contiguous sequence 0\.\.1, got \[0, 2\]"):
            store.replace_document_chunks(doc_id, org_id, [c0, c2])

    def test_replace_document_chunks_duplicate_chunk_ids(self) -> None:
        store = PgVectorStore()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())
        shared_cid = str(uuid.uuid4())
        c0 = make_mock_embedded_chunk(chunk_id=shared_cid, org_id=org_id, document_id=doc_id, chunk_index=0)
        c1 = make_mock_embedded_chunk(chunk_id=shared_cid, org_id=org_id, document_id=doc_id, chunk_index=1)
        with pytest.raises(StorageValidationError, match="Duplicate chunk IDs detected in batch"):
            store.replace_document_chunks(doc_id, org_id, [c0, c1])

    def test_delete_document_invalid_uuids(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="org_id"):
            store.delete_document(str(uuid.uuid4()), "not-uuid")
        with pytest.raises(StorageValidationError, match="document_id"):
            store.delete_document("not-uuid", str(uuid.uuid4()))

    def test_get_chunk_count_invalid_uuid(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="org_id"):
            store.get_chunk_count("not-uuid")


# =============================================================================
# Stage 4: PgVectorStore Live Integration Tests (Tier 2 - Isolated DB on Port 5434)
# =============================================================================


class TestPgVectorStoreLiveOperations:
    """Verify live PostgreSQL + pgvector repository operations on isolated container."""

    @skip_if_no_db
    def test_live_seed_organizations_and_idempotency(self) -> None:
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        with PgVectorStore(cfg) as store:
            count = store.seed_organizations([(org_id, "Test Seed Org", f"slug-{org_id[:8]}")])
            assert count == 1
            # Idempotent re-run
            count_again = store.seed_organizations([(org_id, "Test Seed Org", f"slug-{org_id[:8]}")])
            assert count_again == 1

    @skip_if_no_db
    def test_live_insert_chunks_and_get_count(self) -> None:
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())

        with PgVectorStore(cfg) as store:
            store.seed_organizations([(org_id, "Live Org", f"org-{org_id[:8]}")])
            c0 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=0, title="T0")
            c1 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=1, title="T1")

            inserted = store.insert_chunks([c0, c1])
            assert inserted == 2
            assert store.get_chunk_count(org_id) == 2

    @skip_if_no_db
    def test_live_insert_chunks_idempotency(self) -> None:
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())

        with PgVectorStore(cfg) as store:
            store.seed_organizations([(org_id, "Idempotent Org", f"org-{org_id[:8]}")])
            c0 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=0)

            count1 = store.insert_chunks([c0])
            assert count1 >= 1
            assert store.get_chunk_count(org_id) == 1

            # Duplicate insert with ON CONFLICT DO NOTHING should succeed cleanly without increasing count
            count2 = store.insert_chunks([c0])
            assert store.get_chunk_count(org_id) == 1

    @skip_if_no_db
    def test_live_replace_document_chunks_success(self) -> None:
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())

        with PgVectorStore(cfg) as store:
            store.seed_organizations([(org_id, "Replace Org", f"org-{org_id[:8]}")])

            # Initial state: 3 chunks
            old_c0 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=0, content="Old V1")
            old_c1 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=1, content="Old V2")
            old_c2 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=2, content="Old V3")
            store.insert_chunks([old_c0, old_c1, old_c2])
            assert store.get_chunk_count(org_id) == 3

            # Replace with 2 new chunks (new UUIDs, new content)
            new_c0 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=0, content="New V1")
            new_c1 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=1, content="New V2")
            replaced = store.replace_document_chunks(doc_id, org_id, [new_c0, new_c1])
            assert replaced == 2
            assert store.get_chunk_count(org_id) == 2

            # Verify old chunk IDs are gone, new IDs exist
            with store.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT id, content FROM knowledge_base_articles WHERE org_id = %s ORDER BY chunk_index;", (org_id,))
                    rows = cur.fetchall()
                    assert len(rows) == 2
                    assert str(rows[0][0]) == new_c0.id
                    assert rows[0][1] == "New V1"
                    assert str(rows[1][0]) == new_c1.id
                    assert rows[1][1] == "New V2"

    @skip_if_no_db
    def test_live_replace_document_chunks_empty_purge(self) -> None:
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())

        with PgVectorStore(cfg) as store:
            store.seed_organizations([(org_id, "Purge Org", f"org-{org_id[:8]}")])
            c0 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=0)
            store.insert_chunks([c0])
            assert store.get_chunk_count(org_id) == 1

            # Purge document by passing empty chunks
            result = store.replace_document_chunks(doc_id, org_id, [])
            assert result == 0
            assert store.get_chunk_count(org_id) == 0

    @skip_if_no_db
    def test_live_replace_document_chunks_tenant_isolation(self) -> None:
        cfg = StorageConfig()
        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())

        with PgVectorStore(cfg) as store:
            store.seed_organizations([
                (org_a, "Org A", f"org-{org_a[:8]}"),
                (org_b, "Org B", f"org-{org_b[:8]}"),
            ])

            # Tenant A: 2 chunks
            ca0 = make_mock_embedded_chunk(org_id=org_a, document_id=doc_a, chunk_index=0)
            ca1 = make_mock_embedded_chunk(org_id=org_a, document_id=doc_a, chunk_index=1)
            store.insert_chunks([ca0, ca1])

            # Tenant B: 3 chunks
            cb0 = make_mock_embedded_chunk(org_id=org_b, document_id=doc_b, chunk_index=0)
            cb1 = make_mock_embedded_chunk(org_id=org_b, document_id=doc_b, chunk_index=1)
            cb2 = make_mock_embedded_chunk(org_id=org_b, document_id=doc_b, chunk_index=2)
            store.insert_chunks([cb0, cb1, cb2])

            assert store.get_chunk_count(org_a) == 2
            assert store.get_chunk_count(org_b) == 3

            # Tenant A replaces doc_a with 1 chunk
            new_ca0 = make_mock_embedded_chunk(org_id=org_a, document_id=doc_a, chunk_index=0)
            store.replace_document_chunks(doc_a, org_a, [new_ca0])

            # Tenant A updated to 1 chunk, Tenant B remains strictly untouched at 3 chunks
            assert store.get_chunk_count(org_a) == 1
            assert store.get_chunk_count(org_b) == 3

    @skip_if_no_db
    def test_live_replace_document_chunks_atomic_rollback_on_failure(self) -> None:
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())

        with PgVectorStore(cfg) as store:
            store.seed_organizations([(org_id, "Rollback Org", f"org-{org_id[:8]}")])

            # Initial state: 2 chunks
            c0 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=0, content="Initial 0")
            c1 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=1, content="Initial 1")
            store.insert_chunks([c0, c1])
            assert store.get_chunk_count(org_id) == 2

            # Simulate database failure during batch insertion inside transaction
            new_c0 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=0, content="Replaced 0")
            new_c1 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=1, content="Replaced 1")

            import psycopg
            with patch.object(
                psycopg.Cursor,
                "executemany",
                side_effect=psycopg.OperationalError("Simulated write failure during insertion"),
            ):
                with pytest.raises(StorageQueryError, match="Failed to replace document chunks"):
                    store.replace_document_chunks(doc_id, org_id, [new_c0, new_c1])

            # Assert complete rollback: original 2 chunks are still preserved, not deleted!
            assert store.get_chunk_count(org_id) == 2
            with store.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT content FROM knowledge_base_articles WHERE org_id = %s ORDER BY chunk_index;", (org_id,))
                    rows = cur.fetchall()
                    assert len(rows) == 2
                    assert rows[0][0] == "Initial 0"
                    assert rows[1][0] == "Initial 1"

    @skip_if_no_db
    def test_live_delete_document(self) -> None:
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        doc_1 = str(uuid.uuid4())
        doc_2 = str(uuid.uuid4())

        with PgVectorStore(cfg) as store:
            store.seed_organizations([(org_id, "Delete Org", f"org-{org_id[:8]}")])

            d1_c0 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_1, chunk_index=0)
            d1_c1 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_1, chunk_index=1)
            d2_c0 = make_mock_embedded_chunk(org_id=org_id, document_id=doc_2, chunk_index=0)
            store.insert_chunks([d1_c0, d1_c1, d2_c0])

            assert store.get_chunk_count(org_id) == 3

            # Delete doc_1
            deleted = store.delete_document(doc_1, org_id)
            assert deleted == 2
            assert store.get_chunk_count(org_id) == 1

            # Delete doc_2
            deleted = store.delete_document(doc_2, org_id)
            assert deleted == 1
            assert store.get_chunk_count(org_id) == 0

    @skip_if_no_db
    def test_live_get_chunk_count_scoping(self) -> None:
        cfg = StorageConfig()
        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())

        with PgVectorStore(cfg) as store:
            store.seed_organizations([
                (org_a, "Count Org A", f"org-{org_a[:8]}"),
                (org_b, "Count Org B", f"org-{org_b[:8]}"),
            ])
            ca0 = make_mock_embedded_chunk(org_id=org_a, document_id=doc_a, chunk_index=0)
            cb0 = make_mock_embedded_chunk(org_id=org_b, document_id=doc_b, chunk_index=0)
            cb1 = make_mock_embedded_chunk(org_id=org_b, document_id=doc_b, chunk_index=1)
            store.insert_chunks([ca0])
            store.insert_chunks([cb0, cb1])

            assert store.get_chunk_count(org_a) == 1
            assert store.get_chunk_count(org_b) == 2
            assert store.get_chunk_count() >= 3

    @skip_if_no_db
    def test_live_full_corpus_ingestion_smoke(self) -> None:
        raw_files = sorted(glob.glob("data/raw/**/*.md", recursive=True))
        assert len(raw_files) == 10, f"Expected 10 raw documents, found {len(raw_files)}"

        org_a_files = [f for f in raw_files if "/org_a/" in f]
        org_b_files = [f for f in raw_files if "/org_b/" in f]
        assert len(org_a_files) == 5
        assert len(org_b_files) == 5

        # Chunk using M3 engine
        org_a_chunks = []
        for p in org_a_files:
            org_a_chunks.extend(chunk_document(Path(p).read_text(encoding="utf-8")))

        org_b_chunks = []
        for p in org_b_files:
            org_b_chunks.extend(chunk_document(Path(p).read_text(encoding="utf-8")))

        assert len(org_a_chunks) == 56
        assert len(org_b_chunks) == 57

        # Embed using M4/M5 pipeline with deterministic client
        pipeline = EmbeddingPipeline(client=DeterministicMockEmbeddingClient())
        org_a_embedded = pipeline.embed_chunks(org_a_chunks)
        org_b_embedded = pipeline.embed_chunks(org_b_chunks)

        assert len(org_a_embedded) == 56
        assert len(org_b_embedded) == 57

        org_a_id = "11111111-1111-4111-8111-111111111111"
        org_b_id = "22222222-2222-4222-8222-222222222222"

        cfg = StorageConfig()
        with PgVectorStore(cfg) as store:
            # Seed organizations
            store.seed_organizations([
                (org_a_id, "Nexora Cloud", "nexora-cloud"),
                (org_b_id, "VertexFlow Solutions", "vertexflow-solutions"),
            ])

            # Ingest Org A chunks
            count_a = store.insert_chunks(org_a_embedded)
            assert count_a == 56
            assert store.get_chunk_count(org_a_id) == 56

            # Ingest Org B chunks
            count_b = store.insert_chunks(org_b_embedded)
            assert count_b == 57
            assert store.get_chunk_count(org_b_id) == 57

            # Verify total count
            total_count = store.get_chunk_count()
            assert total_count >= 113

            # Direct database verification of row content and vector length
            with store.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT title, access_level, chunk_index, embedding "
                        "FROM knowledge_base_articles WHERE id = %s;",
                        (org_a_embedded[0].id,),
                    )
                    row = cur.fetchone()
                    assert row is not None
                    assert row[0] == org_a_embedded[0].title
                    assert row[1] == org_a_embedded[0].access_level
                    assert row[2] == 0
                    assert len(row[3]) == 384


# =============================================================================
# Stage 5: Vector Similarity Retrieval Tests (Offline & Live)
# =============================================================================


class TestPgVectorStoreQuerySimilarOffline:
    """Verify pre-flight validation of query_similar before any SQL dispatch."""

    def test_query_similar_invalid_org_id(self) -> None:
        store = PgVectorStore()
        vec = [0.1] * 384
        with pytest.raises(StorageValidationError, match="org_id"):
            store.query_similar(vec, "not-a-uuid", ["public"])

    def test_query_similar_empty_authorized_tiers(self) -> None:
        store = PgVectorStore()
        vec = [0.1] * 384
        with pytest.raises(StorageValidationError, match="authorized_tiers must be a non-empty sequence"):
            store.query_similar(vec, str(uuid.uuid4()), [])

    def test_query_similar_invalid_authorized_tiers_type(self) -> None:
        store = PgVectorStore()
        vec = [0.1] * 384
        with pytest.raises(StorageValidationError, match="authorized_tiers must be a non-empty sequence"):
            store.query_similar(vec, str(uuid.uuid4()), "public")  # type: ignore[arg-type]

    def test_query_similar_invalid_tier_value(self) -> None:
        store = PgVectorStore()
        vec = [0.1] * 384
        with pytest.raises(StorageValidationError, match=r"authorized_tiers\[0\] 'super_admin' is not in valid set"):
            store.query_similar(vec, str(uuid.uuid4()), ["super_admin"])

    def test_query_similar_invalid_query_vector_type(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="query_vector must be a sequence"):
            store.query_similar("not-a-vector", str(uuid.uuid4()), ["public"])  # type: ignore[arg-type]

    def test_query_similar_invalid_query_vector_dimensions(self) -> None:
        store = PgVectorStore()
        with pytest.raises(StorageValidationError, match="query_vector dimension must be 384, got 128"):
            store.query_similar([0.1] * 128, str(uuid.uuid4()), ["public"])

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf"), True, "0.1"])
    def test_query_similar_non_finite_query_vector(self, bad_val: object) -> None:
        store = PgVectorStore()
        vec: list = [0.1] * 383 + [bad_val]
        with pytest.raises(StorageValidationError, match="must be a finite float"):
            store.query_similar(vec, str(uuid.uuid4()), ["public"])

    @pytest.mark.parametrize("bad_limit", [0, -1, True, False, "5"])
    def test_query_similar_invalid_limit(self, bad_limit: object) -> None:
        store = PgVectorStore()
        vec = [0.1] * 384
        with pytest.raises(StorageValidationError, match="limit must be a positive integer > 0"):
            store.query_similar(vec, str(uuid.uuid4()), ["public"], limit=bad_limit)  # type: ignore[arg-type]


class TestPgVectorStoreQuerySimilarLive:
    """Verify live exact cosine similarity retrieval, tenant isolation, and tier prefiltering."""

    @staticmethod
    def _basis_vector(index: int, value: float = 1.0) -> list[float]:
        vec = [0.0] * 384
        vec[index] = value
        return vec

    @skip_if_no_db
    def test_live_query_similar_ranking_and_contract_fields(self) -> None:
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())

        # v_exact: [1, 0, ...], v_close: [0.8, 0.6, 0, ...], v_ortho: [0, 1, 0, ...]
        v_exact = self._basis_vector(0, 1.0)
        v_close = [0.8, 0.6] + [0.0] * 382
        v_ortho = self._basis_vector(1, 1.0)

        with PgVectorStore(cfg) as store:
            store.seed_organizations([(org_id, "Ranking Org", f"org-{org_id[:8]}")])
            c_ortho = make_mock_embedded_chunk(
                org_id=org_id, document_id=doc_id, chunk_index=0, title="Ortho", content="Ortho content", embedding=v_ortho
            )
            c_exact = make_mock_embedded_chunk(
                org_id=org_id, document_id=doc_id, chunk_index=1, title="Exact", content="Exact content", embedding=v_exact
            )
            c_close = make_mock_embedded_chunk(
                org_id=org_id, document_id=doc_id, chunk_index=2, title="Close", content="Close content", embedding=v_close
            )
            store.insert_chunks([c_ortho, c_exact, c_close])

            results = store.query_similar(v_exact, org_id, ["public"], limit=3)
            assert len(results) == 3
            assert all(isinstance(r, KBArticleResult) for r in results)

            # Verify descending similarity order
            assert results[0].chunk_id == c_exact.id
            assert results[0].similarity_score == 1.0
            assert results[1].chunk_id == c_close.id
            assert results[1].similarity_score == 0.8
            assert results[2].chunk_id == c_ortho.id
            assert results[2].similarity_score == 0.0

            # Verify Contract v3.0 §5 serialization
            contract = results[0].to_contract_dict()
            assert contract["document_id"] == doc_id
            assert contract["chunk_index"] == 1
            assert contract["title"] == "Exact"
            assert contract["content"] == "Exact content"
            assert contract["access_level"] == "public"
            assert contract["similarity_score"] == 1.0

    @skip_if_no_db
    def test_live_query_similar_tenant_isolation(self) -> None:
        cfg = StorageConfig()
        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())

        query_vec = self._basis_vector(0, 1.0)
        other_vec = self._basis_vector(1, 1.0)

        with PgVectorStore(cfg) as store:
            store.seed_organizations([
                (org_a, "Tenant A", f"org-{org_a[:8]}"),
                (org_b, "Tenant B", f"org-{org_b[:8]}"),
            ])
            # Tenant B has an exact match (score 1.0); Tenant A only has an orthogonal match (score 0.0)
            ca = make_mock_embedded_chunk(org_id=org_a, document_id=doc_a, chunk_index=0, content="Org A chunk", embedding=other_vec)
            cb = make_mock_embedded_chunk(org_id=org_b, document_id=doc_b, chunk_index=0, content="Org B secret", embedding=query_vec)
            store.insert_chunks([ca])
            store.insert_chunks([cb])

            results_a = store.query_similar(query_vec, org_a, ["public", "internal_staff", "admin_only"], limit=5)
            assert len(results_a) == 1
            assert results_a[0].chunk_id == ca.id
            assert results_a[0].content == "Org A chunk"

    @skip_if_no_db
    def test_live_query_similar_access_tier_prefilter_before_limit(self) -> None:
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())

        query_vec = self._basis_vector(0, 1.0)
        public_vec = [0.6, 0.8] + [0.0] * 382

        with PgVectorStore(cfg) as store:
            store.seed_organizations([(org_id, "Tier Org", f"org-{org_id[:8]}")])
            # admin_only and internal_staff have higher similarity (1.0) than public (0.6)
            c_admin = make_mock_embedded_chunk(
                org_id=org_id, document_id=doc_id, chunk_index=0, access_level="admin_only", content="Admin secret", embedding=query_vec
            )
            c_staff = make_mock_embedded_chunk(
                org_id=org_id, document_id=doc_id, chunk_index=1, access_level="internal_staff", content="Staff note", embedding=query_vec
            )
            c_pub = make_mock_embedded_chunk(
                org_id=org_id, document_id=doc_id, chunk_index=2, access_level="public", content="Public doc", embedding=public_vec
            )
            store.insert_chunks([c_admin, c_staff, c_pub])

            # With limit=1 and authorized_tiers=["public"], prefiltering must exclude admin/staff BEFORE LIMIT
            results_pub = store.query_similar(query_vec, org_id, ["public"], limit=1)
            assert len(results_pub) == 1
            assert results_pub[0].chunk_id == c_pub.id
            assert results_pub[0].access_level == "public"

            # Support_Agent: public + internal_staff
            results_staff = store.query_similar(query_vec, org_id, ["public", "internal_staff"], limit=5)
            assert len(results_staff) == 2
            assert {r.access_level for r in results_staff} == {"public", "internal_staff"}

    @skip_if_no_db
    def test_live_query_similar_empty_results_nonexistent_org(self) -> None:
        cfg = StorageConfig()
        nonexistent_org = str(uuid.uuid4())
        with PgVectorStore(cfg) as store:
            results = store.query_similar(self._basis_vector(0), nonexistent_org, ["public"], limit=5)
            assert results == []

    @skip_if_no_db
    def test_live_query_similar_limit_enforcement(self) -> None:
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())

        with PgVectorStore(cfg) as store:
            store.seed_organizations([(org_id, "Limit Org", f"org-{org_id[:8]}")])
            chunks = [
                make_mock_embedded_chunk(org_id=org_id, document_id=doc_id, chunk_index=i, embedding=self._basis_vector(i))
                for i in range(4)
            ]
            store.insert_chunks(chunks)

            results = store.query_similar(self._basis_vector(0), org_id, ["public"], limit=2)
            assert len(results) == 2

    @skip_if_no_db
    def test_live_query_similar_db_error_raises_storage_query_error(self) -> None:
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        import psycopg

        with PgVectorStore(cfg) as store:
            _ = store.pool  # Initialize pool before patching Cursor.execute
            with patch.object(
                psycopg.Cursor,
                "execute",
                side_effect=psycopg.OperationalError("Simulated query failure"),
            ):
                with pytest.raises(
                    StorageQueryError,
                    match="Failed to (set tenant session context|execute similarity search)",
                ):
                    store.query_similar(self._basis_vector(0), org_id, ["public"], limit=5)


# =============================================================================
# Stage 6: Security & Storage Test Hardening
# =============================================================================


class TestM6Stage6SecurityHardening:
    """Targeted adversarial and RLS hardening tests for uncovered Stage 1-5 gaps."""

    @skip_if_no_db
    def test_live_delete_document_cross_tenant_isolation(self) -> None:
        """Verify deleting a document_id for org_a never deletes org_b's chunks with the same document_id."""
        cfg = StorageConfig()
        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        shared_doc_id = str(uuid.uuid4())

        with PgVectorStore(cfg) as store:
            store.seed_organizations([
                (org_a, "Delete Iso A", f"org-{org_a[:8]}"),
                (org_b, "Delete Iso B", f"org-{org_b[:8]}"),
            ])
            ca = make_mock_embedded_chunk(org_id=org_a, document_id=shared_doc_id, chunk_index=0, content="Org A doc")
            cb = make_mock_embedded_chunk(org_id=org_b, document_id=shared_doc_id, chunk_index=0, content="Org B doc")
            store.insert_chunks([ca])
            store.insert_chunks([cb])

            deleted = store.delete_document(shared_doc_id, org_a)
            assert deleted == 1
            assert store.get_chunk_count(org_a) == 0
            assert store.get_chunk_count(org_b) == 1

    @skip_if_no_db
    def test_live_rls_enforced_with_app_user_role(self) -> None:
        """Verify PgVectorStore and fail-closed RLS using non-superuser app_user."""
        app_cfg = StorageConfig(user="app_user", password="app_password")
        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a = str(uuid.uuid4())
        vec = [1.0] + [0.0] * 383

        # Seed orgs as superuser (organizations table has no RLS, but app_user also has privileges)
        with PgVectorStore(app_cfg) as store:
            store.seed_organizations([
                (org_a, "RLS App Org A", f"org-{org_a[:8]}"),
                (org_b, "RLS App Org B", f"org-{org_b[:8]}"),
            ])
            ca = make_mock_embedded_chunk(
                org_id=org_a, document_id=doc_a, chunk_index=0, content="RLS protected", embedding=vec
            )
            assert store.insert_chunks([ca]) == 1

            # Query as org_a succeeds under RLS
            results_a = store.query_similar(vec, org_a, ["public"], limit=5)
            assert len(results_a) == 1
            assert results_a[0].content == "RLS protected"

            # Query as org_b returns empty under RLS
            results_b = store.query_similar(vec, org_b, ["public", "internal_staff", "admin_only"], limit=5)
            assert results_b == []

            # Fail-closed check: raw app_user connection without app.current_org_id sees 0 rows
            with store.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT count(*) FROM knowledge_base_articles;")
                    assert cur.fetchone()[0] == 0

            # Cleanup via delete_document under app_user RLS
            assert store.delete_document(doc_a, org_a) == 1

    @skip_if_no_db
    def test_live_sql_injection_resistance(self) -> None:
        """Verify SQLi payloads in identifiers are rejected and payloads in text are stored verbatim."""
        cfg = StorageConfig()
        org_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())
        sqli_payload = "'; DROP TABLE knowledge_base_articles; --"
        vec = [1.0] + [0.0] * 383

        with PgVectorStore(cfg) as store:
            # 1. Identifiers/tiers reject SQLi in pre-flight validation
            with pytest.raises(StorageValidationError):
                store.query_similar(vec, sqli_payload, ["public"])
            with pytest.raises(StorageValidationError):
                store.query_similar(vec, org_id, [sqli_payload])

            # 2. Text fields store and retrieve SQLi payload verbatim via parameterized SQL
            store.seed_organizations([(org_id, "SQLi Org", f"org-{org_id[:8]}")])
            chunk = make_mock_embedded_chunk(
                org_id=org_id,
                document_id=doc_id,
                chunk_index=0,
                title=sqli_payload,
                content=sqli_payload,
                embedding=vec,
            )
            assert store.insert_chunks([chunk]) == 1
            results = store.query_similar(vec, org_id, ["public"], limit=5)
            assert len(results) == 1
            assert results[0].title == sqli_payload
            assert results[0].content == sqli_payload


# =============================================================================
# Stage 7: Real Corpus Ingestion-to-Retrieval Validation (End-to-End)
# =============================================================================


def _is_real_model_cached(model_name: str) -> bool:
    """Check locally cached SentenceTransformer weights without network access."""
    try:
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(model_name, local_files_only=True)
        return True
    except Exception:
        return False


REAL_MODEL_AVAILABLE = HAS_SENTENCE_TRANSFORMERS and _is_real_model_cached(DEFAULT_MODEL_NAME)
skip_if_no_real_model = pytest.mark.skipif(
    not REAL_MODEL_AVAILABLE,
    reason="sentence-transformers or cached all-MiniLM-L6-v2 weights unavailable",
)


class TestM6Stage7RealCorpusEndToEnd:
    """End-to-end validation: raw corpus -> M3 chunker -> M5 real embeddings -> M6 store -> M6 retrieval."""

    @skip_if_no_db
    @skip_if_no_real_model
    def test_real_corpus_ingestion_and_semantic_retrieval(self) -> None:
        raw_files = sorted(glob.glob("data/raw/**/*.md", recursive=True))
        assert len(raw_files) == 10

        org_a_id = "11111111-1111-4111-8111-111111111111"
        org_b_id = "22222222-2222-4222-8222-222222222222"

        # 1. M3 Chunking across all 10 raw documents
        docs_chunks: dict[str, list[DocumentChunk]] = {}
        all_chunks: list[DocumentChunk] = []
        for path_str in raw_files:
            chunks = chunk_document(Path(path_str).read_text(encoding="utf-8"))
            assert len(chunks) > 0
            doc_id = chunks[0].document_id
            docs_chunks[doc_id] = chunks
            all_chunks.extend(chunks)

        assert len(docs_chunks) == 10
        assert len(all_chunks) == 113

        # 2. M5 Real Embedding Inference (all-MiniLM-L6-v2, 384-d)
        client = SentenceTransformerEmbeddingClient(local_files_only=True)
        pipeline = EmbeddingPipeline(client=client)
        embedded_all = pipeline.embed_chunks(all_chunks)
        assert len(embedded_all) == 113
        assert all(ec.dimensions == 384 for ec in embedded_all)

        # Group embedded chunks by (org_id, document_id) for transactional replacement
        by_doc: dict[tuple[str, str], list[EmbeddedChunk]] = {}
        for ec in embedded_all:
            by_doc.setdefault((ec.org_id, ec.document_id), []).append(ec)

        cfg = StorageConfig()
        with PgVectorStore(cfg) as store:
            store.seed_organizations([
                (org_a_id, "Nexora Cloud", "nexora-cloud"),
                (org_b_id, "VertexFlow Solutions", "vertexflow-solutions"),
            ])

            # 3. Idempotent document-level transactional ingestion (no duplicate accumulation)
            for (o_id, d_id), doc_embedded in by_doc.items():
                replaced = store.replace_document_chunks(d_id, o_id, doc_embedded)
                assert replaced == len(doc_embedded)

            assert store.get_chunk_count(org_a_id) == 56
            assert store.get_chunk_count(org_b_id) == 57

            # 4. Representative natural-language queries & relevance verification
            # Q1: Org A, End_Customer (public) - Password reset
            q1_vec = pipeline.embed_query("How do I reset a forgotten password or recover my locked account?")
            res_q1 = store.query_similar(q1_vec, org_a_id, ["public"], limit=3)
            assert len(res_q1) == 3
            assert res_q1[0].title == "Password Reset and Account Recovery"
            assert res_q1[0].access_level == "public"
            assert res_q1[0].similarity_score > 0.4
            assert "VertexFlow" not in res_q1[0].content

            # Q2: Org A, Support_Agent (public + internal_staff) - Ticket escalation
            q2_vec = pipeline.embed_query("What is the procedure for escalating a P1 critical ticket?")
            res_q2 = store.query_similar(q2_vec, org_a_id, ["public", "internal_staff"], limit=3)
            assert len(res_q2) == 3
            assert res_q2[0].title == "Ticket Prioritization and Escalation SOP"
            assert res_q2[0].access_level == "internal_staff"
            assert res_q2[0].similarity_score > 0.35

            # Q3: Org A, Org_Admin (all tiers) vs End_Customer (public) - Refund policy
            q3_vec = pipeline.embed_query("When is a customer eligible for a refund and who approves it?")
            res_q3_admin = store.query_similar(
                q3_vec, org_a_id, ["public", "internal_staff", "admin_only"], limit=3
            )
            assert len(res_q3_admin) == 3
            assert res_q3_admin[0].title == "Refund Eligibility and Approval Policy"
            assert res_q3_admin[0].access_level == "admin_only"
            assert res_q3_admin[0].similarity_score > 0.4

            # Same refund query as End_Customer must NEVER return admin_only chunks
            res_q3_cust = store.query_similar(q3_vec, org_a_id, ["public"], limit=5)
            assert all(r.access_level == "public" for r in res_q3_cust)
            assert all(r.title != "Refund Eligibility and Approval Policy" for r in res_q3_cust)

            # Q4: Org B, End_Customer (public) - VertexFlow onboarding
            q4_vec = pipeline.embed_query("How do I set up my VertexFlow workspace during the first week?")
            res_q4 = store.query_similar(q4_vec, org_b_id, ["public"], limit=3)
            assert len(res_q4) == 3
            assert res_q4[0].title == "Getting Started with the Support Platform"
            assert res_q4[0].access_level == "public"
            assert "VertexFlow" in res_q4[0].content
            assert "Nexora" not in res_q4[0].content

            # Q5: Cross-tenant isolation check - Org A querying for "VertexFlow Solutions"
            q5_vec = pipeline.embed_query("VertexFlow Solutions workspace setup")
            res_q5 = store.query_similar(
                q5_vec, org_a_id, ["public", "internal_staff", "admin_only"], limit=5
            )
            assert all("VertexFlow" not in r.content for r in res_q5)


class TestM6FinalizationBoolRejection:
    """Verify M6-FU-03 remediation rejecting booleans passed as integer/float fields."""

    @pytest.mark.parametrize(
        "invalid_kwargs,expected_msg",
        [
            ({"port": True}, "port must be an integer between 1 and 65535"),
            ({"min_connections": True}, "min_connections must be an integer >= 1"),
            ({"max_connections": True}, "max_connections"),
            ({"connection_timeout_seconds": True}, "connection_timeout_seconds must be a positive finite float"),
        ],
    )
    def test_storage_config_rejects_bool_numbers(self, invalid_kwargs: dict, expected_msg: str) -> None:
        with pytest.raises(StorageConfigError, match=expected_msg):
            StorageConfig(**invalid_kwargs)

    def test_kb_article_result_rejects_bool_fields(self) -> None:
        with pytest.raises(StorageValidationError, match="chunk_index must be an integer >= 0"):
            KBArticleResult(
                document_id=str(uuid.uuid4()),
                chunk_index=True,  # type: ignore[arg-type]
                title="Title",
                content="Content",
                access_level="public",
                similarity_score=0.5,
            )
        with pytest.raises(StorageValidationError, match="similarity_score must be a finite float"):
            KBArticleResult(
                document_id=str(uuid.uuid4()),
                chunk_index=0,
                title="Title",
                content="Content",
                access_level="public",
                similarity_score=True,  # type: ignore[arg-type]
            )

    def test_insert_chunks_rejects_bool_chunk_index(self) -> None:
        store = PgVectorStore()
        org_id = str(uuid.uuid4())
        bad_chunk = make_mock_embedded_chunk(org_id=org_id, chunk_index=True)  # type: ignore[arg-type]
        with pytest.raises(StorageValidationError, match="chunk_index at index 0 must be an integer >= 0"):
            store.insert_chunks([bad_chunk])
