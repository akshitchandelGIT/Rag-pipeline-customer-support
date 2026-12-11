"""Core storage repository for PostgreSQL + pgvector knowledge base articles.

Milestone M6 Stage 4 deliverable grounded in:
- docs/specs/SPEC-06-database-pgvector-integration.md
- docs/plans/06-database-pgvector-implementation-plan.md
- Shared Team Contract v3.0 Locked (docs/CONTRACTS.md §1 & §5)
- Architectural Decision D-004 (UUID v4 standardization & transactional document replacement)
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Sequence, Tuple
import uuid

import psycopg
from psycopg_pool import ConnectionPool

from src.rag.chunking.models import VALID_ACCESS_LEVELS
from src.rag.embeddings.models import EmbeddedChunk
from src.rag.storage.connection import (
    create_connection_pool,
    initialize_schema,
    set_tenant_session_context,
    validate_storage_uuid_v4,
)
from src.rag.storage.exceptions import (
    StorageConfigError,
    StorageConnectionError,
    StorageIntegrityError,
    StorageQueryError,
    StorageValidationError,
)
from src.rag.storage.models import KBArticleResult, StorageConfig

logger = logging.getLogger(__name__)

# Expected dimensionality of embedding vectors (all-MiniLM-L6-v2)
EXPECTED_EMBEDDING_DIMENSIONS = 384


class PgVectorStore:
    """Manages knowledge base article storage, indexing, and transactional document replacement.

    Encapsulates all PostgreSQL + pgvector database interactions, enforcing:
    1. Pre-flight in-memory validation of chunk batches before any SQL dispatch.
    2. Tenant isolation scoped by verified org_id in all queries and RLS session hooks.
    3. Fail-safe transactional document replacement preventing ghost chunks or data loss.
    4. Direct reuse of M3's RFC 4122 UUID v4 chunk_id as primary key.
    """

    def __init__(
        self,
        config: Optional[StorageConfig] = None,
        pool: Optional[ConnectionPool] = None,
    ) -> None:
        """Initialize PgVectorStore with configuration and optional connection pool.

        Args:
            config: Optional StorageConfig. If omitted, loaded from defaults / env.
            pool: Optional existing ConnectionPool. If omitted, created on demand.
        """
        if config is not None and not isinstance(config, StorageConfig):
            raise StorageConfigError(f"config must be an instance of StorageConfig, got {type(config).__name__}")
        if pool is not None and not isinstance(pool, ConnectionPool):
            raise StorageConfigError(f"pool must be an instance of ConnectionPool, got {type(pool).__name__}")

        self.config: StorageConfig = config or StorageConfig()
        self._pool: Optional[ConnectionPool] = pool
        self._owns_pool: bool = pool is None

    @property
    def pool(self) -> ConnectionPool:
        """Return the active connection pool, initializing lazily if not provided."""
        if self._pool is None:
            self._pool = create_connection_pool(self.config)
        return self._pool

    def close(self) -> None:
        """Close connection pool and release resources if owned by this instance."""
        if self._pool is not None and self._owns_pool:
            try:
                self._pool.close()
            except Exception as exc:
                logger.warning("Error closing connection pool: %s", exc)
            finally:
                self._pool = None

    def __enter__(self) -> PgVectorStore:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Context manager exit closing owned pool."""
        self.close()

    def initialize_schema(self, drop_existing: bool = False) -> None:
        """Idempotently execute DDL extensions, tables, and lookup indexes.

        Args:
            drop_existing: If True, executes DROP TABLE CASCADE before creating.
        """
        initialize_schema(self.config, drop_existing=drop_existing)

    def seed_organizations(self, orgs: Sequence[Tuple[str, str, str]]) -> int:
        """Seed organizations idempotently using ON CONFLICT (id) DO NOTHING.

        Args:
            orgs: Sequence of (org_id, name, slug) tuples.

        Returns:
            Count of organization records processed.

        Raises:
            StorageValidationError: If any org tuple or UUID is invalid.
            StorageConnectionError: If connection cannot be established.
            StorageQueryError: If SQL execution fails.
        """
        if not isinstance(orgs, (list, tuple)):
            raise StorageValidationError("orgs must be a sequence of tuples")

        validated_tuples = []
        for idx, org in enumerate(orgs):
            if not isinstance(org, (list, tuple)) or len(org) != 3:
                raise StorageValidationError(f"Organization at index {idx} must be a 3-tuple (org_id, name, slug)")
            org_id, name, slug = org
            validate_storage_uuid_v4(org_id, field_name=f"orgs[{idx}].org_id")
            if not isinstance(name, str) or not name.strip():
                raise StorageValidationError(f"Organization name at index {idx} must be a non-empty string")
            if not isinstance(slug, str) or not slug.strip():
                raise StorageValidationError(f"Organization slug at index {idx} must be a non-empty string")
            validated_tuples.append((str(org_id), str(name).strip(), str(slug).strip()))

        if not validated_tuples:
            return 0

        insert_sql = """
        INSERT INTO organizations (id, name, slug)
        VALUES (%s, %s, %s)
        ON CONFLICT (id) DO NOTHING;
        """
        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.executemany(insert_sql, validated_tuples)
                        return len(validated_tuples)
        except psycopg.Error as exc:
            raise StorageQueryError(f"Failed to seed organizations: {exc}") from exc

    def _validate_chunk_common(self, chunk: EmbeddedChunk, idx: int, target_org_id: str) -> None:
        """Validate common chunk invariants before database operations."""
        if not isinstance(chunk, EmbeddedChunk):
            raise StorageValidationError(
                f"Element at index {idx} must be an instance of EmbeddedChunk, got {type(chunk).__name__}"
            )
        if chunk.org_id != target_org_id:
            raise StorageValidationError(
                f"Mixed-tenant chunk batch detected at index {idx}: expected org_id '{target_org_id}', got '{chunk.org_id}'"
            )
        validate_storage_uuid_v4(chunk.id, field_name=f"chunks[{idx}].id")
        validate_storage_uuid_v4(chunk.document_id, field_name=f"chunks[{idx}].document_id")

        if chunk.access_level not in VALID_ACCESS_LEVELS:
            raise StorageValidationError(
                f"access_level '{chunk.access_level}' at index {idx} is not in valid set {VALID_ACCESS_LEVELS}"
            )

        if len(chunk.embedding) != EXPECTED_EMBEDDING_DIMENSIONS:
            raise StorageValidationError(
                f"embedding dimension at index {idx} must be {EXPECTED_EMBEDDING_DIMENSIONS}, got {len(chunk.embedding)}"
            )

        for elem_idx, val in enumerate(chunk.embedding):
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise StorageValidationError(
                    f"embedding element at index {idx}[{elem_idx}] must be a finite float, got {val}"
                )

        if not isinstance(chunk.chunk_index, int) or isinstance(chunk.chunk_index, bool) or chunk.chunk_index < 0:
            raise StorageValidationError(
                f"chunk_index at index {idx} must be an integer >= 0, got {chunk.chunk_index}"
            )

        if not isinstance(chunk.title, str):
            raise StorageValidationError(f"title at index {idx} must be a string")

        if not isinstance(chunk.content, str) or not chunk.content.strip():
            raise StorageValidationError(f"content at index {idx} must be a non-empty string")

    def insert_chunks(self, chunks: Sequence[EmbeddedChunk]) -> int:
        """Batch insert embedded chunks with pre-flight tenant homogeneity validation.

        Uses ON CONFLICT (id) DO NOTHING to safely handle re-submissions.

        Args:
            chunks: Sequence of EmbeddedChunk instances.

        Returns:
            Count of chunks processed.

        Raises:
            StorageValidationError: If validation fails in memory (0 DB calls made).
            StorageConnectionError: If database connection cannot be acquired.
            StorageQueryError: If SQL batch execution fails.
        """
        if not isinstance(chunks, (list, tuple)):
            raise StorageValidationError("chunks must be a sequence of EmbeddedChunk instances")

        if not chunks:
            return 0

        if not isinstance(chunks[0], EmbeddedChunk):
            raise StorageValidationError(
                f"Element at index 0 must be an instance of EmbeddedChunk, got {type(chunks[0]).__name__}"
            )

        target_org_id = chunks[0].org_id
        validate_storage_uuid_v4(target_org_id, field_name="chunks[0].org_id")

        # Stage 1: Pre-flight in-memory validation across all chunks
        for idx, chunk in enumerate(chunks):
            self._validate_chunk_common(chunk, idx, target_org_id)

        # Stage 2: Parameterized batch insert
        insert_sql = """
        INSERT INTO knowledge_base_articles (
            id, org_id, document_id, chunk_index, title, content, access_level, embedding, created_at
        ) VALUES (
            %(id)s, %(org_id)s, %(document_id)s, %(chunk_index)s, %(title)s, %(content)s, %(access_level)s, %(embedding)s, NOW()
        )
        ON CONFLICT (id) DO NOTHING;
        """
        param_list = [
            {
                "id": c.id,
                "org_id": c.org_id,
                "document_id": c.document_id,
                "chunk_index": c.chunk_index,
                "title": c.title,
                "content": c.content,
                "access_level": c.access_level,
                "embedding": c.as_list(),
            }
            for c in chunks
        ]

        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(conn, target_org_id)
                    with conn.cursor() as cur:
                        cur.executemany(insert_sql, param_list)
                        return cur.rowcount if cur.rowcount >= 0 else len(chunks)
        except psycopg.Error as exc:
            raise StorageQueryError(f"Failed to batch insert chunks: {exc}") from exc

    def replace_document_chunks(
        self,
        document_id: str,
        org_id: str,
        chunks: Sequence[EmbeddedChunk],
        conn: Optional[psycopg.Connection] = None,
    ) -> int:
        """Atomically replace all chunks for a document scoped by org_id and document_id.

        Fail-Safe 3-Stage Protocol:
        1. Pre-Flight Validation: In-memory validation of document_id, org_id, all chunks,
           sequential index continuity (0..M-1), and ID uniqueness. Fails before any SQL.
        2. Scoped Deletion: Inside a transaction, DELETE where org_id=$1 AND document_id=$2.
        3. Batch Insertion: Ingest new chunks. On error, rollback restores original state.

        Args:
            document_id: Target document UUID v4.
            org_id: Target tenant UUID v4.
            chunks: Sequence of EmbeddedChunk instances to insert (or empty to purge).
            conn: Optional caller-managed open PostgreSQL connection inside an outer
                transaction (e.g., M9 worker single-transaction finalization). When
                omitted (None), acquires a pooled connection and commits atomically.

        Returns:
            Count of newly inserted chunks.

        Raises:
            StorageValidationError: If pre-flight validation fails (zero DB contact).
            StorageConnectionError: If connection fails or supplied conn is closed.
            StorageQueryError: If transaction fails (triggers full rollback).
        """
        # Stage 1: Pre-Flight In-Memory Validation (0 Database Calls)
        validate_storage_uuid_v4(org_id, field_name="org_id")
        validate_storage_uuid_v4(document_id, field_name="document_id")

        if conn is not None:
            if not isinstance(conn, psycopg.Connection):
                raise StorageValidationError(
                    f"conn must be an instance of psycopg.Connection, got {type(conn).__name__}"
                )
            if conn.closed:
                raise StorageConnectionError(
                    "Cannot execute replace_document_chunks on a closed connection"
                )

        if not isinstance(chunks, (list, tuple)):
            raise StorageValidationError("chunks must be a sequence of EmbeddedChunk instances")

        if chunks:
            chunk_ids = []
            chunk_indices = []
            for idx, chunk in enumerate(chunks):
                self._validate_chunk_common(chunk, idx, org_id)
                if chunk.document_id != document_id:
                    raise StorageValidationError(
                        f"Chunk document_id '{chunk.document_id}' at index {idx} does not match target document_id '{document_id}'"
                    )
                chunk_ids.append(chunk.id)
                chunk_indices.append(chunk.chunk_index)

            # Sequential continuity verification: must strictly match [0, 1, ..., M-1]
            sorted_indices = sorted(chunk_indices)
            expected_indices = list(range(len(chunks)))
            if sorted_indices != expected_indices:
                raise StorageValidationError(
                    f"Chunk indices must form contiguous sequence 0..{len(chunks)-1}, got {sorted_indices}"
                )

            # Chunk ID uniqueness verification within batch
            if len(set(chunk_ids)) != len(chunks):
                raise StorageValidationError("Duplicate chunk IDs detected in batch")

        # Stage 2 & 3: Atomic Scoped Deletion and Batch Insertion inside Transaction
        delete_sql = """
        DELETE FROM knowledge_base_articles
        WHERE org_id = %(org_id)s
          AND document_id = %(document_id)s;
        """
        insert_sql = """
        INSERT INTO knowledge_base_articles (
            id, org_id, document_id, chunk_index, title, content, access_level, embedding, created_at
        ) VALUES (
            %(id)s, %(org_id)s, %(document_id)s, %(chunk_index)s, %(title)s, %(content)s, %(access_level)s, %(embedding)s, NOW()
        );
        """
        param_list = [
            {
                "id": c.id,
                "org_id": c.org_id,
                "document_id": c.document_id,
                "chunk_index": c.chunk_index,
                "title": c.title,
                "content": c.content,
                "access_level": c.access_level,
                "embedding": c.as_list(),
            }
            for c in chunks
        ]

        def _execute_replace(active_conn: psycopg.Connection) -> int:
            set_tenant_session_context(active_conn, org_id)
            with active_conn.cursor() as cur:
                # Stage 2: Scoped Deletion
                cur.execute(delete_sql, {"org_id": org_id, "document_id": document_id})

                # Stage 3: Batch Insertion (if non-empty)
                if chunks:
                    cur.executemany(insert_sql, param_list)
            return len(chunks)

        try:
            if conn is not None:
                return _execute_replace(conn)

            with self.pool.connection() as pooled_conn:
                with pooled_conn.transaction():
                    return _execute_replace(pooled_conn)
        except psycopg.Error as exc:
            # Transaction automatically rolls back on exception
            raise StorageQueryError(
                f"Failed to replace document chunks for doc '{document_id}', org '{org_id}': {exc}"
            ) from exc

    def delete_document(self, document_id: str, org_id: str) -> int:
        """Delete all chunks belonging to a document within an organization.

        Args:
            document_id: Target document UUID v4.
            org_id: Target tenant UUID v4.

        Returns:
            Count of deleted chunks.

        Raises:
            StorageValidationError: If document_id or org_id is not a valid UUID v4.
            StorageQueryError: If SQL execution fails.
        """
        validate_storage_uuid_v4(org_id, field_name="org_id")
        validate_storage_uuid_v4(document_id, field_name="document_id")

        delete_sql = """
        DELETE FROM knowledge_base_articles
        WHERE org_id = %(org_id)s
          AND document_id = %(document_id)s;
        """
        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(conn, org_id)
                    with conn.cursor() as cur:
                        cur.execute(delete_sql, {"org_id": org_id, "document_id": document_id})
                        return cur.rowcount
        except psycopg.Error as exc:
            raise StorageQueryError(
                f"Failed to delete document '{document_id}' for org '{org_id}': {exc}"
            ) from exc

    def get_chunk_count(self, org_id: Optional[str] = None) -> int:
        """Return total chunks stored, optionally scoped to a single organization.

        Args:
            org_id: Optional tenant UUID v4 to scope count.

        Returns:
            Total integer count of stored chunks.

        Raises:
            StorageValidationError: If org_id is provided but invalid.
            StorageQueryError: If query execution fails.
        """
        if org_id is not None:
            validate_storage_uuid_v4(org_id, field_name="org_id")
            query = "SELECT count(*) FROM knowledge_base_articles WHERE org_id = %s;"
            params = (org_id,)
        else:
            query = "SELECT count(*) FROM knowledge_base_articles;"
            params = ()

        try:
            with self.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(query, params)
                    row = cur.fetchone()
                    return int(row[0]) if row else 0
        except psycopg.Error as exc:
            raise StorageQueryError(f"Failed to get chunk count: {exc}") from exc

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[KBArticleResult]:
        """Execute pre-filtered exact cosine similarity search scoped by tenant and access tiers.

        Applies org_id and authorized access_level filtering directly in PostgreSQL
        before cosine distance ranking (<=>) and LIMIT.

        Args:
            query_vector: 384-dimensional finite float query embedding.
            org_id: Verified tenant UUID v4.
            authorized_tiers: Non-empty sequence of allowed access tiers.
            limit: Maximum number of results to return (must be > 0).

        Returns:
            List of KBArticleResult ordered by descending similarity_score.

        Raises:
            StorageValidationError: If any input parameter fails pre-flight validation.
            StorageConnectionError: If database connection cannot be acquired.
            StorageQueryError: If SQL execution fails.
        """
        validate_storage_uuid_v4(org_id, field_name="org_id")

        if not isinstance(authorized_tiers, (list, tuple)) or len(authorized_tiers) == 0:
            raise StorageValidationError("authorized_tiers must be a non-empty sequence of valid access levels")

        tiers_list: List[str] = []
        for idx, tier in enumerate(authorized_tiers):
            if not isinstance(tier, str) or tier not in VALID_ACCESS_LEVELS:
                raise StorageValidationError(
                    f"authorized_tiers[{idx}] '{tier}' is not in valid set {VALID_ACCESS_LEVELS}"
                )
            if tier not in tiers_list:
                tiers_list.append(tier)

        if not isinstance(query_vector, (list, tuple)):
            raise StorageValidationError("query_vector must be a sequence of finite floats")

        if len(query_vector) != EXPECTED_EMBEDDING_DIMENSIONS:
            raise StorageValidationError(
                f"query_vector dimension must be {EXPECTED_EMBEDDING_DIMENSIONS}, got {len(query_vector)}"
            )

        vector_list: List[float] = []
        for elem_idx, val in enumerate(query_vector):
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise StorageValidationError(
                    f"query_vector element at index {elem_idx} must be a finite float, got {val}"
                )
            vector_list.append(float(val))

        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise StorageValidationError(f"limit must be a positive integer > 0, got {limit}")

        query_sql = """
        SELECT
            id,
            document_id,
            chunk_index,
            title,
            content,
            access_level,
            1.0 - (embedding <=> %(query_vector)s::vector) AS similarity_score
        FROM knowledge_base_articles
        WHERE org_id = %(org_id)s
          AND access_level = ANY(%(authorized_tiers)s)
        ORDER BY embedding <=> %(query_vector)s::vector ASC
        LIMIT %(limit)s;
        """

        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(conn, org_id)
                    with conn.cursor() as cur:
                        cur.execute(
                            query_sql,
                            {
                                "query_vector": vector_list,
                                "org_id": org_id,
                                "authorized_tiers": tiers_list,
                                "limit": limit,
                            },
                        )
                        rows = cur.fetchall()
        except psycopg.Error as exc:
            raise StorageQueryError(f"Failed to execute similarity search for org '{org_id}': {exc}") from exc

        results: List[KBArticleResult] = []
        for row in rows:
            results.append(
                KBArticleResult(
                    chunk_id=str(row[0]),
                    document_id=str(row[1]),
                    chunk_index=int(row[2]),
                    title=str(row[3]),
                    content=str(row[4]),
                    access_level=str(row[5]),
                    similarity_score=round(float(row[6]), 4),
                )
            )
        return results
