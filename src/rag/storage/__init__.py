"""Storage subsystem for PostgreSQL + pgvector integration.

Milestone M6 deliverable grounded in:
- docs/specs/SPEC-06-database-pgvector-integration.md
- docs/plans/06-database-pgvector-implementation-plan.md
"""

from src.rag.storage.connection import (
    check_connection,
    create_connection_pool,
    initialize_schema,
    reset_tenant_session_context,
    set_tenant_session_context,
    tenant_session_context,
    validate_storage_uuid_v4,
)
from src.rag.storage.exceptions import (
    StorageConfigError,
    StorageConnectionError,
    StorageError,
    StorageIntegrityError,
    StorageQueryError,
    StorageValidationError,
)
from src.rag.storage.models import (
    DEFAULT_MAX_CONNECTIONS,
    DEFAULT_MIN_CONNECTIONS,
    DEFAULT_POSTGRES_DB,
    DEFAULT_POSTGRES_HOST,
    DEFAULT_POSTGRES_PASSWORD,
    DEFAULT_POSTGRES_PORT,
    DEFAULT_POSTGRES_USER,
    DEFAULT_TIMEOUT_SECONDS,
    KBArticleResult,
    StorageConfig,
)
from src.rag.storage.store import PgVectorStore

__all__ = [
    "StorageError",
    "StorageConfigError",
    "StorageConnectionError",
    "StorageValidationError",
    "StorageQueryError",
    "StorageIntegrityError",
    "StorageConfig",
    "KBArticleResult",
    "PgVectorStore",
    "create_connection_pool",
    "check_connection",
    "initialize_schema",
    "set_tenant_session_context",
    "reset_tenant_session_context",
    "tenant_session_context",
    "validate_storage_uuid_v4",
    "DEFAULT_POSTGRES_HOST",
    "DEFAULT_POSTGRES_PORT",
    "DEFAULT_POSTGRES_DB",
    "DEFAULT_POSTGRES_USER",
    "DEFAULT_POSTGRES_PASSWORD",
    "DEFAULT_MIN_CONNECTIONS",
    "DEFAULT_MAX_CONNECTIONS",
    "DEFAULT_TIMEOUT_SECONDS",
]
