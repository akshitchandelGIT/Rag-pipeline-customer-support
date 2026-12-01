"""Exception hierarchy for RAG storage and pgvector subsystem.

Milestone M6 deliverable grounded in:
- docs/specs/SPEC-06-database-pgvector-integration.md
- docs/plans/06-database-pgvector-implementation-plan.md
"""


class StorageError(Exception):
    """Base exception for all storage subsystem errors."""


class StorageConfigError(StorageError):
    """Raised when configuration parameters or DSNs are invalid."""


class StorageConnectionError(StorageError):
    """Raised when database connection cannot be established or health check fails."""


class StorageValidationError(StorageError):
    """Raised when input parameters, UUIDs, or tiers fail schema validation."""


class StorageQueryError(StorageError):
    """Raised when SQL execution fails or yields unexpected database exceptions."""


class StorageIntegrityError(StorageError):
    """Raised when database constraints (FK, PK, check) are violated."""
