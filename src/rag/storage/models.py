"""Data models and configuration dataclasses for storage and pgvector subsystem.

Milestone M6 deliverable grounded in:
- docs/specs/SPEC-06-database-pgvector-integration.md
- docs/plans/06-database-pgvector-implementation-plan.md
- Shared Team Contract v3.0 Locked (docs/CONTRACTS.md §5)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Optional, Tuple

from src.rag.chunking.models import VALID_ACCESS_LEVELS
from src.rag.storage.exceptions import StorageConfigError, StorageValidationError

# -----------------------------------------------------------------------------
# Constants & Defaults
# -----------------------------------------------------------------------------

DEFAULT_POSTGRES_HOST = "localhost"
DEFAULT_POSTGRES_PORT = 5434
DEFAULT_POSTGRES_DB = "rag_storage_db"
DEFAULT_POSTGRES_USER = "postgres"
DEFAULT_POSTGRES_PASSWORD = "postgres"
DEFAULT_MIN_CONNECTIONS = 1
DEFAULT_MAX_CONNECTIONS = 10
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_RRF_K = 60
DEFAULT_RRF_DENSE_WEIGHT = 1.0
DEFAULT_RRF_LEXICAL_WEIGHT = 1.0


# -----------------------------------------------------------------------------
# Configuration Dataclass
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class StorageConfig:
    """Immutable configuration container for PostgreSQL + pgvector connection.

    Attributes:
        host: Database server hostname or IP address.
        port: Database server port (default 5434 avoids collisions with host 5432 and backend 5433).
        database: Target database name.
        user: Authentication username.
        password: Authentication password.
        min_connections: Minimum connections maintained in pool.
        max_connections: Maximum connections allowable in pool.
        connection_timeout_seconds: Timeout for acquiring connection from pool.
        database_url: Optional complete DSN overriding individual parameters.
    """

    host: str = DEFAULT_POSTGRES_HOST
    port: int = DEFAULT_POSTGRES_PORT
    database: str = DEFAULT_POSTGRES_DB
    user: str = DEFAULT_POSTGRES_USER
    password: str = DEFAULT_POSTGRES_PASSWORD
    min_connections: int = DEFAULT_MIN_CONNECTIONS
    max_connections: int = DEFAULT_MAX_CONNECTIONS
    connection_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    database_url: Optional[str] = None

    def __post_init__(self) -> None:
        if self.database_url is not None:
            if not isinstance(self.database_url, str) or not self.database_url.strip():
                raise StorageConfigError("database_url must be a non-empty string when provided")
            return

        if not isinstance(self.host, str) or not self.host.strip():
            raise StorageConfigError("host must be a non-empty string")
        if not isinstance(self.port, int) or isinstance(self.port, bool) or self.port < 1 or self.port > 65535:
            raise StorageConfigError(f"port must be an integer between 1 and 65535, got {self.port}")
        if not isinstance(self.database, str) or not self.database.strip():
            raise StorageConfigError("database must be a non-empty string")
        if not isinstance(self.user, str) or not self.user.strip():
            raise StorageConfigError("user must be a non-empty string")
        if not isinstance(self.password, str):
            raise StorageConfigError("password must be a string")
        if not isinstance(self.min_connections, int) or isinstance(self.min_connections, bool) or self.min_connections < 1:
            raise StorageConfigError(
                f"min_connections must be an integer >= 1, got {self.min_connections}"
            )
        if (
            not isinstance(self.max_connections, int)
            or isinstance(self.max_connections, bool)
            or self.max_connections < self.min_connections
        ):
            raise StorageConfigError(
                f"max_connections ({self.max_connections}) must be >= min_connections ({self.min_connections})"
            )
        if (
            not isinstance(self.connection_timeout_seconds, (int, float))
            or isinstance(self.connection_timeout_seconds, bool)
            or self.connection_timeout_seconds <= 0.0
            or not math.isfinite(self.connection_timeout_seconds)
        ):
            raise StorageConfigError(
                f"connection_timeout_seconds must be a positive finite float, got {self.connection_timeout_seconds}"
            )

    @property
    def dsn(self) -> str:
        """Construct canonical PostgreSQL connection DSN string."""
        if self.database_url is not None and self.database_url.strip():
            return self.database_url.strip()
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"

    @classmethod
    def from_env(cls) -> StorageConfig:
        """Factory creating StorageConfig from environment variables with sensible defaults."""
        url = os.environ.get("RAG_DATABASE_URL")
        if url and url.strip():
            return cls(database_url=url.strip())

        raw_port = os.environ.get("RAG_POSTGRES_PORT", str(DEFAULT_POSTGRES_PORT))
        try:
            port = int(raw_port)
        except ValueError as exc:
            raise StorageConfigError(f"Invalid RAG_POSTGRES_PORT '{raw_port}': must be integer") from exc

        raw_min_conn = os.environ.get("RAG_POSTGRES_MIN_CONNECTIONS", str(DEFAULT_MIN_CONNECTIONS))
        try:
            min_conn = int(raw_min_conn)
        except ValueError as exc:
            raise StorageConfigError(
                f"Invalid RAG_POSTGRES_MIN_CONNECTIONS '{raw_min_conn}': must be integer"
            ) from exc

        raw_max_conn = os.environ.get("RAG_POSTGRES_MAX_CONNECTIONS", str(DEFAULT_MAX_CONNECTIONS))
        try:
            max_conn = int(raw_max_conn)
        except ValueError as exc:
            raise StorageConfigError(
                f"Invalid RAG_POSTGRES_MAX_CONNECTIONS '{raw_max_conn}': must be integer"
            ) from exc

        raw_timeout = os.environ.get("RAG_POSTGRES_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))
        try:
            timeout = float(raw_timeout)
        except ValueError as exc:
            raise StorageConfigError(
                f"Invalid RAG_POSTGRES_TIMEOUT_SECONDS '{raw_timeout}': must be float"
            ) from exc

        return cls(
            host=os.environ.get("RAG_POSTGRES_HOST", DEFAULT_POSTGRES_HOST),
            port=port,
            database=os.environ.get("RAG_POSTGRES_DB", DEFAULT_POSTGRES_DB),
            user=os.environ.get("RAG_POSTGRES_USER", DEFAULT_POSTGRES_USER),
            password=os.environ.get("RAG_POSTGRES_PASSWORD", DEFAULT_POSTGRES_PASSWORD),
            min_connections=min_conn,
            max_connections=max_conn,
            connection_timeout_seconds=timeout,
        )


# -----------------------------------------------------------------------------
# Query Result Model
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class KBArticleResult:
    """Immutable representation of a knowledge base article search result.

    Adheres strictly to Shared Team Contract v3.0 §5 (retrieve_kb tool contract).

    Attributes:
        document_id: Parent document UUID string.
        chunk_index: 0-based sequential chunk index within the document.
        title: Article or section title.
        content: Text content payload of the chunk.
        access_level: Visibility tier ('public', 'internal_staff', 'admin_only').
        similarity_score: Cosine similarity score [0.0, 1.0].
        chunk_id: Optional primary key UUID string.
    """

    document_id: str
    chunk_index: int
    title: str
    content: str
    access_level: str
    similarity_score: float
    chunk_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise StorageValidationError("document_id must be a non-empty string")
        if not isinstance(self.chunk_index, int) or isinstance(self.chunk_index, bool) or self.chunk_index < 0:
            raise StorageValidationError(f"chunk_index must be an integer >= 0, got {self.chunk_index}")
        if not isinstance(self.title, str):
            raise StorageValidationError("title must be a string")
        if not isinstance(self.content, str):
            raise StorageValidationError("content must be a string")
        if self.access_level not in VALID_ACCESS_LEVELS:
            raise StorageValidationError(
                f"access_level '{self.access_level}' is not in valid set {VALID_ACCESS_LEVELS}"
            )
        if (
            not isinstance(self.similarity_score, (int, float))
            or isinstance(self.similarity_score, bool)
            or not math.isfinite(self.similarity_score)
        ):
            raise StorageValidationError(
                f"similarity_score must be a finite float, got {self.similarity_score}"
            )
        if self.chunk_id is not None and (not isinstance(self.chunk_id, str) or not self.chunk_id.strip()):
            raise StorageValidationError("chunk_id must be a non-empty string when provided")

    def to_contract_dict(self) -> dict:
        """Serialize result to Shared Team Contract v3.0 §5 retrieve_kb format."""
        return {
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "title": self.title,
            "content": self.content,
            "access_level": self.access_level,
            "similarity_score": round(float(self.similarity_score), 4),
        }


@dataclass(frozen=True)
class HybridFusedCandidate:
    """Fused candidate pairing an authoritative KBArticleResult with separate RRF telemetry."""

    article: KBArticleResult
    rrf_score: float
    dense_rank: Optional[int] = None
    lexical_rank: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.article, KBArticleResult):
            raise StorageValidationError(
                f"article must be KBArticleResult, got {type(self.article).__name__}"
            )
        if (
            not isinstance(self.rrf_score, (int, float))
            or isinstance(self.rrf_score, bool)
            or not math.isfinite(self.rrf_score)
            or self.rrf_score < 0.0
        ):
            raise StorageValidationError(
                f"rrf_score must be a non-negative finite float, got {self.rrf_score}"
            )
        object.__setattr__(self, "rrf_score", float(self.rrf_score))
        for field_name in ("dense_rank", "lexical_rank"):
            val = getattr(self, field_name)
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 1):
                raise StorageValidationError(
                    f"{field_name} must be a positive integer >= 1 or None, got {val!r}"
                )
        if self.dense_rank is None and self.lexical_rank is None:
            raise StorageValidationError(
                "HybridFusedCandidate requires at least one of dense_rank or lexical_rank"
            )

    @property
    def document_id(self) -> str:
        return self.article.document_id

    @property
    def chunk_index(self) -> int:
        return self.article.chunk_index

    @property
    def similarity_score(self) -> float:
        """Exact cosine similarity preserved separately from rrf_score."""
        return self.article.similarity_score


@dataclass(frozen=True)
class HybridSearchResult:
    """Hybrid dense + lexical retrieval output with separated Contract §5 articles and RRF metadata."""

    results: Tuple[KBArticleResult, ...]
    fused: Tuple[HybridFusedCandidate, ...]
    dense_candidate_count: int
    lexical_candidate_count: int
    k_rrf: int
    dense_weight: float
    lexical_weight: float
