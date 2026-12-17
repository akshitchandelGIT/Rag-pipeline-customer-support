"""Database connection management, connection pooling, DDL execution, and RLS session hooks.

Milestone M6 Stage 3 deliverable grounded in:
- docs/specs/SPEC-06-database-pgvector-integration.md
- docs/plans/06-database-pgvector-implementation-plan.md
- Shared Team Contract v3.0 Locked (docs/CONTRACTS.md §1 & §5)
- Backend schema parity: migration a60f22bfa6a3
- Backend RLS parity: migration b71e33cfa5d2
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import re
from typing import Generator
import uuid

from pgvector.psycopg import register_vector
import psycopg
from psycopg.pq import TransactionStatus
from psycopg_pool import ConnectionPool, PoolTimeout

from src.rag.storage.exceptions import (
    StorageConfigError,
    StorageConnectionError,
    StorageQueryError,
    StorageValidationError,
)
from src.rag.storage.models import StorageConfig

logger = logging.getLogger(__name__)

# Strict RFC 4122 UUID v4 regex pattern (lowercase canonical format)
UUID_V4_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)
# Standard canonical RFC 4122 UUID pattern (lowercase 8-4-4-4-12 hex, any version)
CANONICAL_UUID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)

# -----------------------------------------------------------------------------
# Embedded DDL Schema & Seeding (Independent of Docker Volume Lifecycle)
# -----------------------------------------------------------------------------

DROP_SCHEMA_SQL = """
DROP TABLE IF EXISTS knowledge_base_articles, organizations CASCADE;
"""

INIT_SCHEMA_SQL = """
-- Extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";

-- Organizations Table
CREATE TABLE IF NOT EXISTS organizations (
    id UUID PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    slug VARCHAR(64) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_organizations_slug ON organizations (slug);

-- Knowledge Base Articles Table
CREATE TABLE IF NOT EXISTS knowledge_base_articles (
    id UUID PRIMARY KEY,
    org_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    document_id UUID NOT NULL,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    access_level VARCHAR(32) NOT NULL,
    embedding VECTOR(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_kb_access_level CHECK (access_level IN ('public', 'internal_staff', 'admin_only'))
);

-- Operational & Prefiltering B-Tree Indexes (Matching backend a60f22bfa6a3)
CREATE INDEX IF NOT EXISTS idx_kb_lookup ON knowledge_base_articles (org_id, access_level);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_document_id ON knowledge_base_articles (document_id);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_org_id ON knowledge_base_articles (org_id);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_access_level ON knowledge_base_articles (access_level);

-- Row-Level Security Configuration (Matching backend b71e33cfa5d2)
ALTER TABLE knowledge_base_articles ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation_policy ON knowledge_base_articles;
CREATE POLICY tenant_isolation_policy ON knowledge_base_articles
    FOR ALL
    USING (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid);

-- Deterministic Test Organizations (Shared Team Contract v3.0 Locked §1)
INSERT INTO organizations (id, name, slug)
VALUES
    ('11111111-1111-1111-1111-111111111111', 'Org A', 'org-a'),
    ('22222222-2222-2222-2222-222222222222', 'Org B', 'org-b')
ON CONFLICT (id) DO NOTHING;
"""

CREATE_FTS_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_kb_fts_en ON knowledge_base_articles
    USING GIN (to_tsvector('english', coalesce(title, '') || ' ' || content));
"""

CREATE_APP_USER_SQL = """
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_user') THEN
        CREATE ROLE app_user WITH LOGIN PASSWORD 'app_password';
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO app_user;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO app_user;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL PRIVILEGES ON TABLES TO app_user;
"""


# -----------------------------------------------------------------------------
# Input Validation Helpers
# -----------------------------------------------------------------------------


def validate_canonical_uuid(value: str, field_name: str = "org_id") -> None:
    """Strictly validate that value is a canonical lowercase 36-char UUID string.

    Accepts standard canonical UUIDs across versions (e.g. v1, v4, v5, seeded
    contract UUIDs) while rejecting non-string types, whitespace, uppercase
    or non-canonical formatting, and injection payloads.

    Raises:
        StorageValidationError: If value is not a canonical UUID string.
    """
    if not isinstance(value, str):
        raise StorageValidationError(f"{field_name} must be a string, got {type(value).__name__}")
    if len(value) != 36:
        raise StorageValidationError(f"{field_name} '{value}' must be exactly 36 characters")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError) as exc:
        raise StorageValidationError(f"{field_name} '{value}' is malformed UUID: {exc}") from exc
    if not CANONICAL_UUID_PATTERN.match(value) or str(parsed) != value:
        raise StorageValidationError(f"{field_name} '{value}' is not a canonical lowercase UUID string")


def validate_storage_uuid_v4(value: str, field_name: str = "org_id") -> None:
    """Strictly validate that value is a canonical RFC 4122 UUID v4 string.

    Guards against untrusted caller inputs or model outputs.
    Raises:
        StorageValidationError: If value is not a canonical UUID v4 string.
    """
    if not isinstance(value, str):
        raise StorageValidationError(f"{field_name} must be a string, got {type(value).__name__}")
    if len(value) != 36:
        raise StorageValidationError(f"{field_name} '{value}' must be exactly 36 characters")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError) as exc:
        raise StorageValidationError(f"{field_name} '{value}' is malformed UUID: {exc}") from exc
    if parsed.version != 4:
        raise StorageValidationError(f"{field_name} '{value}' is UUID version {parsed.version}, expected version 4")
    if not UUID_V4_PATTERN.match(value):
        raise StorageValidationError(f"{field_name} '{value}' is not a canonical RFC 4122 UUID v4 string")


# -----------------------------------------------------------------------------
# Connection Callbacks for ConnectionPool
# -----------------------------------------------------------------------------


def configure_connection(conn: psycopg.Connection) -> None:
    """Register pgvector types on each newly established connection."""
    register_vector(conn)


def reset_connection(conn: psycopg.Connection) -> None:
    """Connection pool callback resetting state before returning connection to pool.

    Prevents any session-level setting or uncommitted transaction state from
    leaking across pooled connections.
    """
    if not conn.closed:
        if conn.info.transaction_status != TransactionStatus.IDLE:
            conn.rollback()
        prev_autocommit = conn.autocommit
        try:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("RESET app.current_org_id;")
        except psycopg.Error:
            pass
        finally:
            conn.autocommit = prev_autocommit


# -----------------------------------------------------------------------------
# Connection Pool & Health Probes
# -----------------------------------------------------------------------------


def create_connection_pool(config: StorageConfig) -> ConnectionPool:
    """Create and open an isolated ConnectionPool configured with pgvector and safe reset.

    Args:
        config: Immutable StorageConfig instance.

    Returns:
        Opened ConnectionPool ready for acquiring connections.

    Raises:
        StorageConfigError: If config is not an instance of StorageConfig.
        StorageConnectionError: If pool creation or initial connection fails.
    """
    if not isinstance(config, StorageConfig):
        raise StorageConfigError(f"config must be an instance of StorageConfig, got {type(config).__name__}")

    try:
        pool = ConnectionPool(
            conninfo=config.dsn,
            min_size=config.min_connections,
            max_size=config.max_connections,
            timeout=config.connection_timeout_seconds,
            configure=configure_connection,
            reset=reset_connection,
            open=False,
        )
        pool.open(wait=True, timeout=config.connection_timeout_seconds)
        return pool
    except (psycopg.Error, PoolTimeout, OSError) as exc:
        raise StorageConnectionError(f"Failed to initialize connection pool for '{config.dsn}': {exc}") from exc


def check_connection(config: StorageConfig) -> bool:
    """Execute a lightweight health check probe (SELECT 1;) against the database.

    Args:
        config: StorageConfig container.

    Returns:
        True if database is reachable and responsive, False otherwise.
    """
    if not isinstance(config, StorageConfig):
        return False
    try:
        connect_timeout = int(max(1, config.connection_timeout_seconds))
        with psycopg.connect(config.dsn, connect_timeout=connect_timeout) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                row = cur.fetchone()
                return bool(row and row[0] == 1)
    except (psycopg.Error, OSError):
        return False


# -----------------------------------------------------------------------------
# Tenant Session Context Hooks (RLS Defense-in-Depth)
# -----------------------------------------------------------------------------


def set_tenant_session_context(
    conn: psycopg.Connection,
    org_id: str,
    *,
    allow_non_v4: bool = False,
) -> None:
    """Set app.current_org_id session context for RLS defense-in-depth within transaction.

    Args:
        conn: Active psycopg connection.
        org_id: Valid RFC 4122 tenant UUID identifier (strict v4 unless allow_non_v4=True).
        allow_non_v4: When True, accept any canonical lowercase UUID (e.g., seeded
            contract orgs or backend-supplied v1/v5/v7 UUIDs).

    Raises:
        StorageValidationError: If org_id fails UUID validation.
        StorageConnectionError: If conn is closed.
        StorageQueryError: If setting the session variable fails in PostgreSQL.
    """
    if allow_non_v4:
        validate_canonical_uuid(org_id, field_name="org_id")
    else:
        validate_storage_uuid_v4(org_id, field_name="org_id")
    if conn.closed:
        raise StorageConnectionError("Cannot set tenant session context on a closed connection")

    try:
        with conn.cursor() as cur:
            # Use PostgreSQL set_config with is_local=true for transaction-scoped parameterization
            cur.execute("SELECT set_config('app.current_org_id', %s, true);", (org_id,))
    except psycopg.Error as exc:
        raise StorageQueryError(f"Failed to set tenant session context for org_id '{org_id}': {exc}") from exc


def reset_tenant_session_context(conn: psycopg.Connection) -> None:
    """Explicitly reset app.current_org_id session context."""
    if conn.closed:
        return

    try:
        with conn.cursor() as cur:
            cur.execute("RESET app.current_org_id;")
    except psycopg.Error as exc:
        raise StorageQueryError(f"Failed to reset tenant session context: {exc}") from exc


@contextmanager
def tenant_session_context(
    conn: psycopg.Connection,
    org_id: str,
    *,
    allow_non_v4: bool = False,
) -> Generator[psycopg.Connection, None, None]:
    """Context manager scoping app.current_org_id for the duration of a transaction block.

    Guarantees that tenant context is safely set at the start and explicitly
    cleared in a finally block, preventing any tenant context leakage.

    Args:
        conn: Active psycopg connection inside an active transaction.
        org_id: Valid tenant UUID identifier.
        allow_non_v4: Whether to accept canonical non-v4 UUIDs.

    Yields:
        The active psycopg connection scoped to org_id.
    """
    set_tenant_session_context(conn, org_id, allow_non_v4=allow_non_v4)
    try:
        yield conn
    finally:
        reset_tenant_session_context(conn)


# -----------------------------------------------------------------------------
# Programmatic Schema Initialization
# -----------------------------------------------------------------------------


def initialize_schema(config: StorageConfig, drop_existing: bool = False) -> None:
    """Idempotently initialize or reset the database schema independently of Docker lifecycle.

    Args:
        config: StorageConfig container.
        drop_existing: If True, drops knowledge_base_articles and organizations tables
                       with CASCADE before creating them.

    Raises:
        StorageConfigError: If config is invalid.
        StorageConnectionError: If connection cannot be established.
        StorageQueryError: If SQL execution fails.
    """
    if not isinstance(config, StorageConfig):
        raise StorageConfigError(f"config must be an instance of StorageConfig, got {type(config).__name__}")

    connect_timeout = int(max(1, config.connection_timeout_seconds))
    try:
        conn = psycopg.connect(config.dsn, connect_timeout=connect_timeout)
    except (psycopg.OperationalError, psycopg.ProgrammingError, OSError) as exc:
        raise StorageConnectionError(f"Failed to connect for schema initialization on '{config.dsn}': {exc}") from exc
    except psycopg.Error as exc:
        raise StorageConnectionError(f"Failed to connect for schema initialization on '{config.dsn}': {exc}") from exc

    try:
        with conn:
            conn.autocommit = False
            with conn.cursor() as cur:
                if drop_existing:
                    logger.info("Dropping existing tables knowledge_base_articles and organizations...")
                    cur.execute(DROP_SCHEMA_SQL)

                logger.info("Executing INIT_SCHEMA_SQL DDL...")
                cur.execute(INIT_SCHEMA_SQL)

                # Attempt to create app_user role if permissions permit
                try:
                    cur.execute(CREATE_APP_USER_SQL)
                except psycopg.Error as role_err:
                    logger.warning("Could not create/grant app_user role (non-fatal): %s", role_err)

            conn.commit()
            logger.info("Schema initialization committed successfully.")
    except psycopg.Error as exc:
        raise StorageQueryError(f"Failed to execute schema initialization DDL on '{config.dsn}': {exc}") from exc


def ensure_fts_index(config: StorageConfig) -> None:
    """Idempotently create the PostgreSQL GIN expression index for lexical FTS.

    Kept separate from initialize_schema() so M6/M7/M9 schema parity stays unchanged
    unless FTS indexing is explicitly requested.
    """
    if not isinstance(config, StorageConfig):
        raise StorageConfigError(f"config must be an instance of StorageConfig, got {type(config).__name__}")

    connect_timeout = int(max(1, config.connection_timeout_seconds))
    try:
        with psycopg.connect(config.dsn, connect_timeout=connect_timeout) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(CREATE_FTS_INDEX_SQL)
    except (psycopg.OperationalError, psycopg.ProgrammingError, OSError) as exc:
        raise StorageConnectionError(f"Failed to create FTS GIN index on '{config.dsn}': {exc}") from exc
    except psycopg.Error as exc:
        raise StorageQueryError(f"Failed to create FTS GIN index on '{config.dsn}': {exc}") from exc
