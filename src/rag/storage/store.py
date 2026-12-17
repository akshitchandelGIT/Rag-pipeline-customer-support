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
import re
from typing import Dict, List, Optional, Sequence, Tuple
import uuid

import psycopg
from psycopg_pool import ConnectionPool

from src.rag.chunking.models import VALID_ACCESS_LEVELS
from src.rag.embeddings.models import EmbeddedChunk
from src.rag.storage.connection import (
    create_connection_pool,
    ensure_fts_index,
    initialize_schema,
    set_tenant_session_context,
    validate_canonical_uuid,
    validate_storage_uuid_v4,
)
from src.rag.storage.exceptions import (
    StorageConfigError,
    StorageConnectionError,
    StorageIntegrityError,
    StorageQueryError,
    StorageValidationError,
)
from src.rag.storage.models import (
    DEFAULT_RRF_DENSE_WEIGHT,
    DEFAULT_RRF_K,
    DEFAULT_RRF_LEXICAL_WEIGHT,
    HybridFusedCandidate,
    HybridSearchResult,
    KBArticleResult,
    StorageConfig,
)

logger = logging.getLogger(__name__)

# Expected dimensionality of embedding vectors (all-MiniLM-L6-v2)
EXPECTED_EMBEDDING_DIMENSIONS = 384
MAX_LEXICAL_QUERY_CHARS = 4096

_FTS_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")
_EXPLICIT_WEBSEARCH_SYNTAX = re.compile(r'(?:"|\s-[A-Za-z0-9]|\bOR\b)')

_DENSE_QUERY_SQL = """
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
ORDER BY embedding <=> %(query_vector)s::vector ASC, document_id ASC, chunk_index ASC
LIMIT %(limit)s;
"""

_LEXICAL_QUERY_SQL = """
SELECT
    id,
    document_id,
    chunk_index,
    title,
    content,
    access_level,
    (
        ts_rank(
            to_tsvector('english', coalesce(title, '') || ' ' || content),
            websearch_to_tsquery('english', %(match_query)s)
        )
        + 2.0 * ts_rank(
            to_tsvector('english', coalesce(title, '') || ' ' || content),
            websearch_to_tsquery('english', %(strict_query)s)
        )
    ) AS lexical_score
FROM knowledge_base_articles
WHERE org_id = %(org_id)s
  AND access_level = ANY(%(authorized_tiers)s)
  AND to_tsvector('english', coalesce(title, '') || ' ' || content)
      @@ websearch_to_tsquery('english', %(match_query)s)
ORDER BY lexical_score DESC, document_id ASC, chunk_index ASC
LIMIT %(limit)s;
"""

_LEXICAL_HYBRID_SQL = """
SELECT
    id,
    document_id,
    chunk_index,
    title,
    content,
    access_level,
    1.0 - (embedding <=> %(query_vector)s::vector) AS similarity_score,
    (
        ts_rank(
            to_tsvector('english', coalesce(title, '') || ' ' || content),
            websearch_to_tsquery('english', %(match_query)s)
        )
        + 2.0 * ts_rank(
            to_tsvector('english', coalesce(title, '') || ' ' || content),
            websearch_to_tsquery('english', %(strict_query)s)
        )
    ) AS lexical_score
FROM knowledge_base_articles
WHERE org_id = %(org_id)s
  AND access_level = ANY(%(authorized_tiers)s)
  AND to_tsvector('english', coalesce(title, '') || ' ' || content)
      @@ websearch_to_tsquery('english', %(match_query)s)
ORDER BY lexical_score DESC, document_id ASC, chunk_index ASC
LIMIT %(limit)s;
"""


def _validate_rrf_params(
    k_rrf: int,
    dense_weight: float,
    lexical_weight: float,
) -> Tuple[int, float, float]:
    if isinstance(k_rrf, bool) or not isinstance(k_rrf, int) or k_rrf < 1:
        raise StorageValidationError(f"k_rrf must be an integer >= 1, got {k_rrf!r}")
    for name, val in (("dense_weight", dense_weight), ("lexical_weight", lexical_weight)):
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
            or float(val) < 0.0
        ):
            raise StorageValidationError(f"{name} must be a finite number >= 0.0, got {val!r}")
    dw = float(dense_weight)
    lw = float(lexical_weight)
    if dw + lw <= 0.0:
        raise StorageValidationError("dense_weight + lexical_weight must be > 0.0")
    return k_rrf, dw, lw


def _deduplicate_candidates(
    candidates: Sequence[KBArticleResult],
    source_name: str,
) -> List[KBArticleResult]:
    """Deduplicate ranked candidates by stable (document_id, chunk_index), preserving first rank."""
    if not isinstance(candidates, (list, tuple)):
        raise StorageValidationError(f"{source_name} must be a sequence of KBArticleResult")
    seen: set[Tuple[str, int]] = set()
    unique: List[KBArticleResult] = []
    for idx, item in enumerate(candidates):
        if not isinstance(item, KBArticleResult):
            raise StorageValidationError(
                f"{source_name}[{idx}] must be KBArticleResult, got {type(item).__name__}"
            )
        key = (item.document_id, item.chunk_index)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def reciprocal_rank_fusion(
    dense_results: Sequence[KBArticleResult],
    lexical_results: Sequence[KBArticleResult],
    *,
    k_rrf: int = DEFAULT_RRF_K,
    dense_weight: float = DEFAULT_RRF_DENSE_WEIGHT,
    lexical_weight: float = DEFAULT_RRF_LEXICAL_WEIGHT,
    limit: Optional[int] = None,
) -> List[HybridFusedCandidate]:
    """Deterministically fuse dense and lexical candidate lists via Reciprocal Rank Fusion.

    Deduplicates candidates by stable (document_id, chunk_index) identity, preserves
    the authoritative KBArticleResult (preferring dense cosine similarity_score when
    present in both lists), and breaks ties deterministically by rounded RRF score,
    cosine similarity, best source rank, and (document_id, chunk_index).
    """
    resolved_k, dw, lw = _validate_rrf_params(k_rrf, dense_weight, lexical_weight)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise StorageValidationError(f"limit must be a positive integer > 0 or None, got {limit!r}")

    dedup_dense = _deduplicate_candidates(dense_results, "dense_results")
    dedup_lexical = _deduplicate_candidates(lexical_results, "lexical_results")

    entries: Dict[Tuple[str, int], Dict[str, object]] = {}

    for rank, item in enumerate(dedup_dense, start=1):
        key = (item.document_id, item.chunk_index)
        entries[key] = {
            "article": item,
            "dense_rank": rank,
            "lexical_rank": None,
            "rrf_score": dw / (resolved_k + rank),
        }

    for rank, item in enumerate(dedup_lexical, start=1):
        key = (item.document_id, item.chunk_index)
        lex_contrib = lw / (resolved_k + rank)
        if key in entries:
            entry = entries[key]
            entry["lexical_rank"] = rank
            entry["rrf_score"] = float(entry["rrf_score"]) + lex_contrib  # type: ignore[arg-type]
        else:
            entries[key] = {
                "article": item,
                "dense_rank": None,
                "lexical_rank": rank,
                "rrf_score": lex_contrib,
            }

    fused_list = [
        HybridFusedCandidate(
            article=entry["article"],  # type: ignore[arg-type]
            rrf_score=float(entry["rrf_score"]),  # type: ignore[arg-type]
            dense_rank=entry["dense_rank"],  # type: ignore[arg-type]
            lexical_rank=entry["lexical_rank"],  # type: ignore[arg-type]
        )
        for entry in entries.values()
    ]

    def _sort_key(cand: HybridFusedCandidate) -> Tuple[float, float, int, str, int]:
        best_rank = min(
            cand.dense_rank if cand.dense_rank is not None else 10**9,
            cand.lexical_rank if cand.lexical_rank is not None else 10**9,
        )
        return (
            -round(cand.rrf_score, 12),
            -round(float(cand.similarity_score), 6),
            best_rank,
            cand.document_id,
            cand.chunk_index,
        )

    fused_list.sort(key=_sort_key)
    if limit is not None:
        return fused_list[:limit]
    return fused_list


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
        *,
        allow_non_v4_identifiers: bool = False,
    ) -> None:
        """Initialize PgVectorStore with configuration and optional connection pool.

        Args:
            config: Optional StorageConfig. If omitted, loaded from defaults / env.
            pool: Optional existing ConnectionPool. If omitted, created on demand.
            allow_non_v4_identifiers: When True, accept canonical non-v4 UUIDs for
                org_id and document_id while still enforcing UUID v4 on chunk IDs.
        """
        if config is not None and not isinstance(config, StorageConfig):
            raise StorageConfigError(f"config must be an instance of StorageConfig, got {type(config).__name__}")
        if pool is not None and not isinstance(pool, ConnectionPool):
            raise StorageConfigError(f"pool must be an instance of ConnectionPool, got {type(pool).__name__}")
        if not isinstance(allow_non_v4_identifiers, bool):
            raise StorageConfigError("allow_non_v4_identifiers must be a boolean")

        self.config: StorageConfig = config or StorageConfig()
        self._pool: Optional[ConnectionPool] = pool
        self._owns_pool: bool = pool is None
        self._allow_non_v4_identifiers: bool = allow_non_v4_identifiers

    def _validate_identifier(self, value: str, *, field_name: str) -> None:
        if self._allow_non_v4_identifiers:
            validate_canonical_uuid(value, field_name=field_name)
        else:
            validate_storage_uuid_v4(value, field_name=field_name)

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

    def ensure_fts_index(self) -> None:
        """Idempotently create the PostgreSQL GIN expression index for lexical search."""
        ensure_fts_index(self.config)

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
            self._validate_identifier(org_id, field_name=f"orgs[{idx}].org_id")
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
        self._validate_identifier(chunk.document_id, field_name=f"chunks[{idx}].document_id")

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
        self._validate_identifier(target_org_id, field_name="chunks[0].org_id")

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
                    set_tenant_session_context(
                        conn, target_org_id, allow_non_v4=self._allow_non_v4_identifiers
                    )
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
        self._validate_identifier(org_id, field_name="org_id")
        self._validate_identifier(document_id, field_name="document_id")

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
            set_tenant_session_context(
                active_conn, org_id, allow_non_v4=self._allow_non_v4_identifiers
            )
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
        self._validate_identifier(org_id, field_name="org_id")
        self._validate_identifier(document_id, field_name="document_id")

        delete_sql = """
        DELETE FROM knowledge_base_articles
        WHERE org_id = %(org_id)s
          AND document_id = %(document_id)s;
        """
        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(
                        conn, org_id, allow_non_v4=self._allow_non_v4_identifiers
                    )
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
            self._validate_identifier(org_id, field_name="org_id")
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

    @staticmethod
    def _validate_retrieval_scope(
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int,
        *,
        allow_non_v4: bool = False,
    ) -> List[str]:
        """Validate tenant ID, non-empty authorized access tiers, and positive limit."""
        if allow_non_v4:
            validate_canonical_uuid(org_id, field_name="org_id")
        else:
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

        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise StorageValidationError(f"limit must be a positive integer > 0, got {limit}")

        return tiers_list

    @staticmethod
    def _prepare_lexical_queries(query_text: str) -> Tuple[str, str]:
        """Validate lexical query text and build (strict_query, match_query) for websearch_to_tsquery."""
        if not isinstance(query_text, str):
            raise StorageValidationError(f"query_text must be a string, got {type(query_text).__name__}")
        cleaned = query_text.strip()
        if not cleaned:
            raise StorageValidationError("query_text must be a non-empty, non-whitespace string")
        if len(cleaned) > MAX_LEXICAL_QUERY_CHARS:
            raise StorageValidationError(
                f"query_text exceeds maximum length of {MAX_LEXICAL_QUERY_CHARS} characters"
            )

        if _EXPLICIT_WEBSEARCH_SYNTAX.search(cleaned):
            return cleaned, cleaned

        # Lowercase individual tokens so prose words like 'AND'/'NOT'/'OR' are not treated as boolean ops,
        # then join with uppercase 'OR' so conversational queries do not fail on single missing terms.
        tokens = [tok.lower() for tok in _FTS_TOKEN_PATTERN.findall(cleaned)]
        match_query = " OR ".join(tokens) if tokens else cleaned
        return cleaned, match_query

    @staticmethod
    def _rows_to_kb_results(rows: Sequence[Tuple[object, ...]]) -> List[KBArticleResult]:
        """Convert parameterized SQL result rows into Contract §5 KBArticleResult objects."""
        return [
            KBArticleResult(
                chunk_id=str(row[0]),
                document_id=str(row[1]),
                chunk_index=int(row[2]),
                title=str(row[3]),
                content=str(row[4]),
                access_level=str(row[5]),
                similarity_score=round(float(row[6]), 4),
            )
            for row in rows
        ]

    @staticmethod
    def _validate_query_vector(query_vector: Sequence[float]) -> List[float]:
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
        return vector_list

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
        tiers_list = self._validate_retrieval_scope(
            org_id,
            authorized_tiers,
            limit,
            allow_non_v4=self._allow_non_v4_identifiers,
        )
        vector_list = self._validate_query_vector(query_vector)

        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(
                        conn, org_id, allow_non_v4=self._allow_non_v4_identifiers
                    )
                    with conn.cursor() as cur:
                        cur.execute(
                            _DENSE_QUERY_SQL,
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

        return self._rows_to_kb_results(rows)

    def query_lexical(
        self,
        query_text: str,
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[KBArticleResult]:
        """Execute pre-filtered PostgreSQL FTS lexical search scoped by tenant and access tiers.

        Applies org_id and authorized access_level filtering directly in PostgreSQL
        under RLS before ts_rank scoring and LIMIT, using parameterized websearch_to_tsquery.
        """
        tiers_list = self._validate_retrieval_scope(
            org_id,
            authorized_tiers,
            limit,
            allow_non_v4=self._allow_non_v4_identifiers,
        )
        strict_query, match_query = self._prepare_lexical_queries(query_text)

        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(
                        conn, org_id, allow_non_v4=self._allow_non_v4_identifiers
                    )
                    with conn.cursor() as cur:
                        cur.execute(
                            _LEXICAL_QUERY_SQL,
                            {
                                "strict_query": strict_query,
                                "match_query": match_query,
                                "org_id": org_id,
                                "authorized_tiers": tiers_list,
                                "limit": limit,
                            },
                        )
                        rows = cur.fetchall()
        except psycopg.Error as exc:
            raise StorageQueryError(f"Failed to execute lexical search for org '{org_id}': {exc}") from exc

        return self._rows_to_kb_results(rows)

    def query_hybrid_detailed(
        self,
        query_text: str,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
        *,
        dense_limit: Optional[int] = None,
        lexical_limit: Optional[int] = None,
        k_rrf: int = DEFAULT_RRF_K,
        dense_weight: float = DEFAULT_RRF_DENSE_WEIGHT,
        lexical_weight: float = DEFAULT_RRF_LEXICAL_WEIGHT,
    ) -> HybridSearchResult:
        """Execute tenant- and tier-prefiltered dense + FTS retrieval fused via RRF.

        Both SQL queries independently filter by org_id and authorized_tiers under RLS
        before candidate limits and RRF fusion. Exact cosine similarity_score is preserved
        on every KBArticleResult separately from HybridFusedCandidate.rrf_score.
        """
        tiers_list = self._validate_retrieval_scope(
            org_id,
            authorized_tiers,
            limit,
            allow_non_v4=self._allow_non_v4_identifiers,
        )
        vector_list = self._validate_query_vector(query_vector)
        strict_query, match_query = self._prepare_lexical_queries(query_text)
        resolved_k, dw, lw = _validate_rrf_params(k_rrf, dense_weight, lexical_weight)

        resolved_dense_limit = limit if dense_limit is None else dense_limit
        resolved_lexical_limit = limit if lexical_limit is None else lexical_limit
        for name, val in (
            ("dense_limit", resolved_dense_limit),
            ("lexical_limit", resolved_lexical_limit),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise StorageValidationError(f"{name} must be a positive integer > 0, got {val!r}")

        try:
            with self.pool.connection() as conn:
                with conn.transaction():
                    set_tenant_session_context(
                        conn, org_id, allow_non_v4=self._allow_non_v4_identifiers
                    )
                    with conn.cursor() as cur:
                        cur.execute(
                            _DENSE_QUERY_SQL,
                            {
                                "query_vector": vector_list,
                                "org_id": org_id,
                                "authorized_tiers": tiers_list,
                                "limit": resolved_dense_limit,
                            },
                        )
                        dense_rows = cur.fetchall()

                        cur.execute(
                            _LEXICAL_HYBRID_SQL,
                            {
                                "query_vector": vector_list,
                                "strict_query": strict_query,
                                "match_query": match_query,
                                "org_id": org_id,
                                "authorized_tiers": tiers_list,
                                "limit": resolved_lexical_limit,
                            },
                        )
                        lexical_rows = cur.fetchall()
        except psycopg.Error as exc:
            raise StorageQueryError(
                f"Failed to execute hybrid RRF search for org '{org_id}': {exc}"
            ) from exc

        dense_results = self._rows_to_kb_results(dense_rows)
        lexical_results = self._rows_to_kb_results([row[:7] for row in lexical_rows])
        fused = tuple(
            reciprocal_rank_fusion(
                dense_results,
                lexical_results,
                k_rrf=resolved_k,
                dense_weight=dw,
                lexical_weight=lw,
                limit=limit,
            )
        )
        return HybridSearchResult(
            results=tuple(item.article for item in fused),
            fused=fused,
            dense_candidate_count=len(dense_results),
            lexical_candidate_count=len(lexical_results),
            k_rrf=resolved_k,
            dense_weight=dw,
            lexical_weight=lw,
        )

    def query_hybrid(
        self,
        query_text: str,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
        *,
        dense_limit: Optional[int] = None,
        lexical_limit: Optional[int] = None,
        k_rrf: int = DEFAULT_RRF_K,
        dense_weight: float = DEFAULT_RRF_DENSE_WEIGHT,
        lexical_weight: float = DEFAULT_RRF_LEXICAL_WEIGHT,
    ) -> List[KBArticleResult]:
        """Execute tenant- and tier-prefiltered hybrid RRF retrieval returning KBArticleResult list."""
        return list(
            self.query_hybrid_detailed(
                query_text=query_text,
                query_vector=query_vector,
                org_id=org_id,
                authorized_tiers=authorized_tiers,
                limit=limit,
                dense_limit=dense_limit,
                lexical_limit=lexical_limit,
                k_rrf=k_rrf,
                dense_weight=dense_weight,
                lexical_weight=lexical_weight,
            ).results
        )
