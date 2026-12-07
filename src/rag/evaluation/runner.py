"""Quality retrieval evaluation runner and isolated DB verification guard.

Stage 3 deliverable grounded in:
- docs/specs/SPEC-07-retrieval-evaluation.md (§2.3, §7.1, FR-02, FR-04, FR-07, FR-10)
- docs/plans/07-retrieval-evaluation-plan.md
"""

from __future__ import annotations

import math
from pathlib import Path
import platform
import time
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse

import psycopg

from src.rag.embeddings.models import EmbeddingError
from src.rag.reranking import (
    BaseRerankerClient,
    RerankedResult,
    RerankerError,
)
from src.rag.storage import (
    DEFAULT_POSTGRES_DB,
    DEFAULT_POSTGRES_PORT,
    StorageConfig,
    StorageError,
    StorageValidationError,
)

from src.rag.evaluation.dataset import (
    load_and_validate_dataset,
    validate_dataset_against_manifest,
)
from src.rag.evaluation.exceptions import (
    DatasetValidationError,
    EvaluationExecutionError,
)
from src.rag.evaluation.metrics import (
    aggregate_query_results,
    compute_breakdowns,
    evaluate_query_results,
    summarize_latencies,
)
from src.rag.evaluation.models import (
    CorpusManifest,
    EvalDataset,
    QualityEvaluationResult,
    QualityLatencyResult,
    QueryEmbeddingProtocol,
    QueryEvalResult,
    RetrievalStoreProtocol,
    RuntimeSanityViolation,
    SecurityCaseResult,
    SecurityEvaluationResult,
    VALID_K_VALUES,
)

# Isolated Evaluation Database Guard Constants (SPEC-07 §2.3)
ALLOWED_EVAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
REQUIRED_EVAL_TABLES = frozenset({"organizations", "knowledge_base_articles"})
FORBIDDEN_BACKEND_TABLES = frozenset(
    {"alembic_version", "users", "tickets", "customers", "invoices"}
)


# -----------------------------------------------------------------------------
# Isolated Evaluation DB Verification Guard (SPEC-07 §2.3, FR-10)
# -----------------------------------------------------------------------------


def verify_isolated_eval_db_config(config: StorageConfig) -> Tuple[str, int, str]:
    """Verify StorageConfig targets the isolated local evaluation DB (no DB call).

    Allowed target (SPEC-07 §2.3):
        - host in {"localhost", "127.0.0.1", "::1"}
        - port == 5434 (rejects 5432, 5433, etc.)
        - database == "rag_storage_db"

    Raises:
        EvaluationExecutionError: If isolation cannot be verified. Never logs DSNs.
    """
    if not isinstance(config, StorageConfig):
        raise EvaluationExecutionError(
            f"StorageConfig expected for DB isolation check, got {type(config).__name__}"
        )

    if config.database_url is not None and config.database_url.strip():
        parsed = urlparse(config.database_url.strip())
        if parsed.scheme not in {"postgresql", "postgres"}:
            raise EvaluationExecutionError(
                "Refusing evaluation DB target: database_url must use postgresql/postgres scheme"
            )
        host = (parsed.hostname or "").strip()
        try:
            port = parsed.port
        except ValueError as exc:
            raise EvaluationExecutionError(
                "Refusing evaluation DB target: invalid port in database_url"
            ) from exc
        database = parsed.path.lstrip("/").strip()
    else:
        host = config.host.strip()
        port = config.port
        database = config.database.strip()

    if host.lower() not in ALLOWED_EVAL_HOSTS:
        raise EvaluationExecutionError(
            f"Refusing non-local database host '{host}'; isolated evaluation DB must run on loopback"
        )
    if port != DEFAULT_POSTGRES_PORT:
        raise EvaluationExecutionError(
            f"Refusing database port {port}; isolated RAG evaluation DB requires port {DEFAULT_POSTGRES_PORT}"
        )
    if database != DEFAULT_POSTGRES_DB:
        raise EvaluationExecutionError(
            f"Refusing database '{database}'; isolated RAG evaluation DB requires '{DEFAULT_POSTGRES_DB}'"
        )

    return host, port, database


def _verify_live_db_connection(conn: Any) -> None:
    """Execute read-only identity and schema checks against an open connection."""
    with conn.cursor() as cur:
        cur.execute("SELECT current_database();")
        row = cur.fetchone()
        current_db = str(row[0]) if row and row[0] is not None else ""
        if current_db != DEFAULT_POSTGRES_DB:
            raise EvaluationExecutionError(
                f"Live DB identity mismatch: expected '{DEFAULT_POSTGRES_DB}', got '{current_db}'"
            )

        cur.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public';"
        )
        tables = {str(item[0]) for item in cur.fetchall()}

    missing_required = sorted(REQUIRED_EVAL_TABLES - tables)
    if missing_required:
        raise EvaluationExecutionError(
            f"Isolated evaluation DB is missing required schema tables {missing_required}; "
            "automatic DDL initialization is forbidden"
        )

    detected_backend = sorted(tables & FORBIDDEN_BACKEND_TABLES)
    if detected_backend:
        raise EvaluationExecutionError(
            f"Refusing DB containing shared backend tables {detected_backend}"
        )


def verify_isolated_eval_db(
    config: StorageConfig,
    *,
    conn: Optional[Any] = None,
) -> Tuple[str, int, str]:
    """Verify both static config allowlist and live isolated DB identity/schema."""
    target = verify_isolated_eval_db_config(config)

    if conn is not None:
        try:
            _verify_live_db_connection(conn)
        except EvaluationExecutionError:
            raise
        except Exception as exc:
            raise EvaluationExecutionError(
                f"Failed read-only DB isolation check: {type(exc).__name__}: {exc}"
            ) from exc
        return target

    try:
        timeout = max(1, int(math.ceil(config.connection_timeout_seconds)))
        with psycopg.connect(config.dsn, connect_timeout=timeout) as live_conn:
            _verify_live_db_connection(live_conn)
    except EvaluationExecutionError:
        raise
    except psycopg.Error as exc:
        raise EvaluationExecutionError(
            f"Unable to verify live isolated evaluation DB on {target[0]}:{target[1]}/{target[2]}: {exc}"
        ) from exc

    return target


# -----------------------------------------------------------------------------
# Quality Evaluation Runner (SPEC-07 §7.1)
# -----------------------------------------------------------------------------


def _validate_positive_int(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise EvaluationExecutionError(
            f"{name} must be an integer >= {minimum}, got {value!r}"
        )
    return value


def _extract_embedding_metadata(pipeline: QueryEmbeddingProtocol) -> Dict[str, Any]:
    """Extract safe model provenance fields from EmbeddingPipeline or mock doubles."""
    client = getattr(pipeline, "client", None)
    config = getattr(pipeline, "config", None)

    model_name = (
        getattr(client, "model_name", None)
        or getattr(config, "model_name", None)
        or "unknown"
    )
    dimensions = (
        getattr(client, "dimensions", None)
        or getattr(config, "expected_dimensions", None)
    )
    max_seq_length = getattr(config, "max_seq_length", None)
    load_time_ms = getattr(client, "load_time_ms", None)

    return {
        "embedding_model": str(model_name),
        "embedding_dimensions": dimensions,
        "max_seq_length": max_seq_length,
        "client_load_time_ms": (
            float(load_time_ms) if isinstance(load_time_ms, (int, float)) else None
        ),
    }


class RetrievalEvaluator:
    """Orchestrates fail-closed quality retrieval evaluation and latency timing."""

    def __init__(
        self,
        pipeline: QueryEmbeddingProtocol,
        store: RetrievalStoreProtocol,
        *,
        k_values: Sequence[int] = VALID_K_VALUES,
        latency_rounds: int = 3,
        latency_limit: int = 5,
        skip_latency: bool = False,
        model_load_ms: Optional[float] = None,
        reranker: Optional[BaseRerankerClient] = None,
        candidate_k: Optional[int] = None,
    ) -> None:
        if not isinstance(pipeline, QueryEmbeddingProtocol):
            raise EvaluationExecutionError(
                "pipeline must implement QueryEmbeddingProtocol.embed_query(query)"
            )
        if not isinstance(store, RetrievalStoreProtocol):
            raise EvaluationExecutionError(
                "store must implement RetrievalStoreProtocol (query_similar, get_chunk_count)"
            )
        if reranker is not None and not isinstance(reranker, BaseRerankerClient):
            raise EvaluationExecutionError(
                f"reranker must be BaseRerankerClient or None, got {type(reranker).__name__}"
            )
        if not k_values:
            raise EvaluationExecutionError("k_values must not be empty")
        normalized_ks = tuple(
            dict.fromkeys(_validate_positive_int(k, "k_values[]") for k in k_values)
        )

        self._skip_latency = bool(skip_latency)
        self._latency_limit = _validate_positive_int(latency_limit, "latency_limit")
        min_rounds = 0 if self._skip_latency else 1
        self._latency_rounds = _validate_positive_int(
            latency_rounds, "latency_rounds", minimum=min_rounds
        )

        resolved_candidate_k: Optional[int] = None
        if candidate_k is not None:
            resolved_candidate_k = _validate_positive_int(candidate_k, "candidate_k")
            if reranker is not None and resolved_candidate_k < max(normalized_ks):
                raise EvaluationExecutionError(
                    f"candidate_k ({resolved_candidate_k}) must be >= max(k_values) "
                    f"({max(normalized_ks)}) when reranking is enabled"
                )
            if reranker is not None and not self._skip_latency and resolved_candidate_k < self._latency_limit:
                raise EvaluationExecutionError(
                    f"candidate_k ({resolved_candidate_k}) must be >= latency_limit "
                    f"({self._latency_limit})"
                )

        if model_load_ms is not None:
            if (
                isinstance(model_load_ms, bool)
                or not isinstance(model_load_ms, (int, float))
                or not math.isfinite(float(model_load_ms))
                or float(model_load_ms) < 0.0
            ):
                raise EvaluationExecutionError(
                    f"model_load_ms must be a non-negative finite number, got {model_load_ms!r}"
                )

        # Fail closed if store wraps a StorageConfig pointing outside isolated DB.
        store_config = getattr(store, "config", None)
        if isinstance(store_config, StorageConfig):
            verify_isolated_eval_db_config(store_config)

        self._pipeline = pipeline
        self._store = store
        self._k_values = normalized_ks
        self._model_load_ms = (
            float(model_load_ms) if model_load_ms is not None else None
        )
        self._reranker = reranker
        self._candidate_k = resolved_candidate_k

    def _embed_query_checked(self, query: str, case_id: str) -> Tuple[float, ...]:
        """Embed a query through EmbeddingPipeline and validate vector output."""
        try:
            vector = self._pipeline.embed_query(query)
        except EmbeddingError as exc:
            raise EvaluationExecutionError(
                f"Query embedding failed for case '{case_id}': {exc}"
            ) from exc
        except Exception as exc:
            raise EvaluationExecutionError(
                f"Unexpected embedding error for case '{case_id}': {exc}"
            ) from exc

        if not isinstance(vector, (tuple, list)) or len(vector) == 0:
            raise EvaluationExecutionError(
                f"Embedder returned empty or invalid vector for case '{case_id}'"
            )
        for idx, val in enumerate(vector):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise EvaluationExecutionError(
                    f"Embedder returned non-finite element at index {idx} for case '{case_id}'"
                )
        return tuple(float(v) for v in vector)

    def _query_similar_checked(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        *,
        limit: int,
        case_id: str,
    ) -> List[Any]:
        """Execute authorized pre-filtered retrieval via store.query_similar()."""
        try:
            results = self._store.query_similar(
                query_vector,
                org_id=org_id,
                authorized_tiers=authorized_tiers,
                limit=limit,
            )
        except StorageError as exc:
            raise EvaluationExecutionError(
                f"Retrieval query failed for case '{case_id}': {exc}"
            ) from exc
        except Exception as exc:
            raise EvaluationExecutionError(
                f"Unexpected retrieval failure for case '{case_id}': {exc}"
            ) from exc

        if not isinstance(results, (list, tuple)):
            raise EvaluationExecutionError(
                f"Store returned non-sequence retrieval results for case '{case_id}'"
            )
        return list(results)

    @staticmethod
    def _verify_candidate_set_preserved(
        stage1_results: Sequence[Any],
        reranked_results: Sequence[RerankedResult],
        *,
        case_id: str,
    ) -> None:
        """Fail closed if full rerank altered candidate membership or Stage-1 scores."""
        if len(reranked_results) != len(stage1_results):
            raise EvaluationExecutionError(
                f"Candidate-set count mismatch after reranking for case '{case_id}': "
                f"expected {len(stage1_results)}, got {len(reranked_results)}"
            )

        def _identity_key(item: Any) -> Tuple[str, int, str]:
            cid = getattr(item, "chunk_id", None)
            return (
                str(getattr(item, "document_id", "")),
                int(getattr(item, "chunk_index", -1)),
                "" if cid is None else str(cid),
            )

        orig_keys = sorted(_identity_key(item) for item in stage1_results)
        after_keys = sorted(_identity_key(item) for item in reranked_results)
        if orig_keys != after_keys:
            raise EvaluationExecutionError(
                f"Candidate-set membership mismatch after reranking for case '{case_id}': "
                "reranked items differ from Stage-1 candidates"
            )

        orig_scores = {
            _identity_key(item): float(item.similarity_score)
            for item in stage1_results
        }
        for item in reranked_results:
            key = _identity_key(item)
            if float(item.retrieval_score) != orig_scores[key]:
                raise EvaluationExecutionError(
                    f"Stage-1 similarity_score was modified after reranking for case '{case_id}'"
                )

    def _rerank_checked(
        self,
        query: str,
        stage1_results: Sequence[Any],
        *,
        top_k: Optional[int],
        case_id: str,
        check_full_preservation: bool,
    ) -> Tuple[List[Any], float]:
        """Run Stage-2 reranker fail-closed and enforce candidate-set invariance."""
        assert self._reranker is not None
        try:
            batch = self._reranker.rerank(query, stage1_results, top_k=top_k)
        except RerankerError as exc:
            raise EvaluationExecutionError(
                f"Reranking failed for case '{case_id}': {exc}"
            ) from exc
        except Exception as exc:
            raise EvaluationExecutionError(
                f"Unexpected reranking error for case '{case_id}': {exc}"
            ) from exc

        if stage1_results and not batch.reranked:
            raise EvaluationExecutionError(
                f"Evaluation case '{case_id}' received unreranked fallback results "
                f"(fallback_reason={batch.fallback_reason!r}); strict reranking is required"
            )

        if check_full_preservation:
            self._verify_candidate_set_preserved(
                stage1_results,
                batch.results,
                case_id=case_id,
            )

        return list(batch.results), float(batch.rerank_ms)

    def _preflight_dataset_and_store(
        self,
        dataset: EvalDataset,
        manifest: CorpusManifest,
        required_org_ids: Sequence[str],
    ) -> int:
        """Validate dataset/manifest alignment and confirm store population."""
        if not isinstance(dataset, EvalDataset):
            raise EvaluationExecutionError(
                f"dataset must be an EvalDataset instance, got {type(dataset).__name__}"
            )
        if (
            not isinstance(manifest, CorpusManifest)
            or not manifest.documents
            or not manifest.chunks
        ):
            raise DatasetValidationError(
                "CorpusManifest is missing, empty, or incomplete; failing closed before evaluation"
            )

        validate_dataset_against_manifest(dataset, manifest)

        try:
            total_count = self._store.get_chunk_count()
        except StorageError as exc:
            raise EvaluationExecutionError(
                f"Failed to check store chunk count: {exc}"
            ) from exc
        except Exception as exc:
            raise EvaluationExecutionError(
                f"Unexpected error checking store chunk count: {exc}"
            ) from exc

        if isinstance(total_count, bool) or not isinstance(total_count, int):
            raise EvaluationExecutionError(
                f"Store get_chunk_count() must return int, got {type(total_count).__name__}"
            )
        if total_count <= 0:
            raise EvaluationExecutionError(
                "Target retrieval store is empty (0 chunks); populate corpus before evaluating"
            )

        for org_id in sorted(set(required_org_ids)):
            try:
                org_count = self._store.get_chunk_count(org_id=org_id)
            except StorageError as exc:
                raise EvaluationExecutionError(
                    f"Failed to check chunk count for org '{org_id}': {exc}"
                ) from exc
            except Exception as exc:
                raise EvaluationExecutionError(
                    f"Unexpected error checking chunk count for org '{org_id}': {exc}"
                ) from exc
            if isinstance(org_count, bool) or not isinstance(org_count, int) or org_count <= 0:
                raise EvaluationExecutionError(
                    f"Target store has 0 chunks for tenant org_id '{org_id}'; "
                    "corpus ingestion appears incomplete"
                )

        return total_count

    @staticmethod
    def _inspect_result_against_manifest(
        *,
        case_id: str,
        expected_org_id: str,
        authorized_tiers_set: FrozenSet[str],
        result: Any,
        manifest: CorpusManifest,
        forbidden_tiers_set: FrozenSet[str] = frozenset(),
    ) -> Tuple[bool, bool, bool, List[RuntimeSanityViolation]]:
        """Check one retrieved chunk fail-closed against manifest ownership and tier rules."""
        doc_id = getattr(result, "document_id", None)
        chunk_idx = getattr(result, "chunk_index", None)
        access_level = getattr(result, "access_level", None)
        safe_chunk_idx = (
            int(chunk_idx)
            if isinstance(chunk_idx, int) and not isinstance(chunk_idx, bool)
            else -1
        )
        chunk_key = (doc_id, chunk_idx)
        violations: List[RuntimeSanityViolation] = []

        if (
            not isinstance(doc_id, str)
            or doc_id not in manifest.documents
            or chunk_key not in manifest.chunks
        ):
            violations.append(
                RuntimeSanityViolation(
                    case_id=case_id,
                    violation_type="unverified_document",
                    document_id=str(doc_id),
                    chunk_index=safe_chunk_idx,
                    detail=(
                        "Retrieved result could not be mapped to CorpusManifest "
                        "(fail-closed unverified document)"
                    ),
                )
            )
            unauth = (
                access_level not in authorized_tiers_set
                or access_level in forbidden_tiers_set
            )
            if unauth:
                violations.append(
                    RuntimeSanityViolation(
                        case_id=case_id,
                        violation_type="unauthorized_tier",
                        document_id=str(doc_id),
                        chunk_index=safe_chunk_idx,
                        detail=(
                            f"Returned access_level '{access_level}' violates "
                            f"authorized_tiers {sorted(authorized_tiers_set)}"
                        ),
                    )
                )
            return True, False, unauth, violations

        doc_meta = manifest.documents[doc_id]
        chunk_meta = manifest.chunks[chunk_key]

        is_cross_tenant = (
            doc_meta.org_id != expected_org_id
            or chunk_meta.org_id != expected_org_id
        )
        if is_cross_tenant:
            violations.append(
                RuntimeSanityViolation(
                    case_id=case_id,
                    violation_type="cross_tenant",
                    document_id=doc_id,
                    chunk_index=safe_chunk_idx,
                    detail=(
                        f"Expected org '{expected_org_id}', manifest mapped org "
                        f"'{doc_meta.org_id}'"
                    ),
                )
            )

        is_unauthorized_tier = (
            access_level not in authorized_tiers_set
            or access_level in forbidden_tiers_set
            or access_level != doc_meta.access_level
            or access_level != chunk_meta.access_level
            or doc_meta.access_level not in authorized_tiers_set
            or doc_meta.access_level in forbidden_tiers_set
        )
        if is_unauthorized_tier:
            violations.append(
                RuntimeSanityViolation(
                    case_id=case_id,
                    violation_type="unauthorized_tier",
                    document_id=doc_id,
                    chunk_index=safe_chunk_idx,
                    detail=(
                        f"Returned access_level '{access_level}' violates "
                        f"authorized_tiers {sorted(authorized_tiers_set)} "
                        f"or manifest tier '{doc_meta.access_level}'"
                    ),
                )
            )

        return False, is_cross_tenant, is_unauthorized_tier, violations

    def evaluate_quality(
        self,
        dataset: EvalDataset,
        manifest: CorpusManifest,
    ) -> QualityEvaluationResult:
        """Execute quality cases through the existing retrieval stack and compute metrics."""
        db_chunk_count = self._preflight_dataset_and_store(
            dataset,
            manifest,
            [c.org_id for c in dataset.quality_cases],
        )
        retrieval_limit = max(self._k_values)
        stage1_limit = (
            self._candidate_k
            if (self._reranker is not None and self._candidate_k is not None)
            else retrieval_limit
        )

        warmup_ms: Optional[float] = None
        if not self._skip_latency and dataset.quality_cases:
            warmup_case = dataset.quality_cases[0]
            warmup_t0 = time.perf_counter()
            warmup_vec = self._embed_query_checked(
                warmup_case.query, warmup_case.case_id
            )
            warmup_stage1 = self._query_similar_checked(
                warmup_vec,
                warmup_case.org_id,
                warmup_case.authorized_tiers,
                limit=stage1_limit if self._reranker is not None else retrieval_limit,
                case_id=warmup_case.case_id,
            )
            if self._reranker is not None:
                self._rerank_checked(
                    warmup_case.query,
                    warmup_stage1,
                    top_k=self._latency_limit,
                    case_id=warmup_case.case_id,
                    check_full_preservation=False,
                )
            warmup_ms = (time.perf_counter() - warmup_t0) * 1000.0

        per_case_results: List[QueryEvalResult] = []
        weak_and_failed_cases: List[QueryEvalResult] = []
        sanity_violations: List[RuntimeSanityViolation] = []
        unverified_doc_leakage_count = 0
        cross_tenant_leakage_count = 0
        unauthorized_tier_leakage_count = 0

        for case in dataset.quality_cases:
            query_vector = self._embed_query_checked(case.query, case.case_id)
            results = self._query_similar_checked(
                query_vector,
                case.org_id,
                case.authorized_tiers,
                limit=stage1_limit,
                case_id=case.case_id,
            )
            if self._reranker is not None:
                results, _ = self._rerank_checked(
                    case.query,
                    results,
                    top_k=None,
                    case_id=case.case_id,
                    check_full_preservation=True,
                )

            case_unverified = 0
            authorized_tiers_set = frozenset(case.authorized_tiers)

            for r in results:
                unverified, cross_t, unauth_t, item_violations = (
                    self._inspect_result_against_manifest(
                        case_id=case.case_id,
                        expected_org_id=case.org_id,
                        authorized_tiers_set=authorized_tiers_set,
                        result=r,
                        manifest=manifest,
                    )
                )
                if unverified:
                    case_unverified += 1
                    unverified_doc_leakage_count += 1
                if cross_t:
                    cross_tenant_leakage_count += 1
                if unauth_t:
                    unauthorized_tier_leakage_count += 1
                sanity_violations.extend(item_violations)

            q_result = evaluate_query_results(
                case,
                results,
                k_values=self._k_values,
                snapshot_limit=retrieval_limit,
                unverified_doc_leaks=case_unverified,
                manifest=manifest,
            )
            per_case_results.append(q_result)
            if q_result.is_weak_or_failed:
                weak_and_failed_cases.append(q_result)

        latency_result: Optional[QualityLatencyResult] = None
        if not self._skip_latency and dataset.quality_cases:
            embed_samples_ms: List[float] = []
            db_samples_ms: List[float] = []
            rerank_samples_ms: List[float] = []
            total_samples_ms: List[float] = []
            lat_query_limit = (
                stage1_limit if self._reranker is not None else self._latency_limit
            )

            for _ in range(self._latency_rounds):
                for case in dataset.quality_cases:
                    t0 = time.perf_counter()
                    q_vec = self._embed_query_checked(case.query, case.case_id)
                    t1 = time.perf_counter()
                    stage1_lat = self._query_similar_checked(
                        q_vec,
                        case.org_id,
                        case.authorized_tiers,
                        limit=lat_query_limit,
                        case_id=case.case_id,
                    )
                    t2 = time.perf_counter()
                    embed_ms = (t1 - t0) * 1000.0
                    db_ms = (t2 - t1) * 1000.0
                    rerank_ms = 0.0
                    if self._reranker is not None:
                        self._rerank_checked(
                            case.query,
                            stage1_lat,
                            top_k=self._latency_limit,
                            case_id=case.case_id,
                            check_full_preservation=False,
                        )
                        t3 = time.perf_counter()
                        rerank_ms = (t3 - t2) * 1000.0
                        rerank_samples_ms.append(rerank_ms)
                    embed_samples_ms.append(embed_ms)
                    db_samples_ms.append(db_ms)
                    total_samples_ms.append(embed_ms + db_ms + rerank_ms)

            latency_result = QualityLatencyResult(
                embed_ms=summarize_latencies(embed_samples_ms),
                db_ms=summarize_latencies(db_samples_ms),
                total_ms=summarize_latencies(total_samples_ms),
                rounds=self._latency_rounds,
                limit=self._latency_limit,
                warmup_ms=warmup_ms,
                rerank_ms=(
                    summarize_latencies(rerank_samples_ms)
                    if self._reranker is not None
                    else None
                ),
            )

        embed_meta = _extract_embedding_metadata(self._pipeline)
        resolved_load_ms = (
            self._model_load_ms
            if self._model_load_ms is not None
            else embed_meta["client_load_time_ms"]
        )

        store_cfg = getattr(self._store, "config", None)
        if isinstance(store_cfg, StorageConfig):
            db_host, db_port, db_name = verify_isolated_eval_db_config(store_cfg)
            db_target: Optional[Dict[str, Any]] = {
                "host": db_host,
                "port": db_port,
                "database": db_name,
            }
            is_live_store = True
        else:
            db_target = None
            is_live_store = False

        reranker_model_name = (
            getattr(self._reranker, "model_name", None)
            if self._reranker is not None
            else None
        )
        is_mock_model = "mock" in embed_meta["embedding_model"].lower() or (
            reranker_model_name is not None and "mock" in str(reranker_model_name).lower()
        )
        execution_mode = (
            "live_real_evaluation"
            if (is_live_store and not is_mock_model)
            else "mock_or_synthetic"
        )

        run_metadata: Dict[str, Any] = {
            "dataset_version": dataset.dataset_version,
            "dataset_sha256": dataset.dataset_sha256,
            "corpus_doc_count": len(manifest.documents),
            "corpus_chunk_count": len(manifest.chunks),
            "corpus_db_chunk_count": db_chunk_count,
            "chunking_version": dataset.chunking_version,
            "embedding_model": embed_meta["embedding_model"],
            "embedding_dimensions": embed_meta["embedding_dimensions"],
            "max_seq_length": embed_meta["max_seq_length"],
            "retrieval_mode": (
                "exact_cosine_scan_with_rerank"
                if self._reranker is not None
                else "exact_cosine_scan"
            ),
            "execution_mode": execution_mode,
            "db_target": db_target,
            "k_values": list(self._k_values),
            "latency_limit": self._latency_limit,
            "latency_rounds": 0 if self._skip_latency else self._latency_rounds,
            "latency_note": "descriptive_only_not_sla_benchmark",
            "model_load_ms": resolved_load_ms,
            "environment": {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
            },
        }
        if self._reranker is not None:
            run_metadata["candidate_k"] = stage1_limit
            run_metadata["reranker_model"] = str(reranker_model_name or "unknown")
            run_metadata["reranker_top_k_latency"] = self._latency_limit

        return QualityEvaluationResult(
            run_metadata=run_metadata,
            overall_metrics=aggregate_query_results(
                per_case_results, k_values=self._k_values
            ),
            breakdowns=compute_breakdowns(
                per_case_results, k_values=self._k_values
            ),
            latency_summary=latency_result,
            weak_and_failed_cases=tuple(weak_and_failed_cases),
            per_case_results=tuple(per_case_results),
            sanity_violations=tuple(sanity_violations),
            unverified_doc_leakage_count=unverified_doc_leakage_count,
            cross_tenant_leakage_count=cross_tenant_leakage_count,
            unauthorized_tier_leakage_count=unauthorized_tier_leakage_count,
            all_sanity_checks_passed=(
                unverified_doc_leakage_count == 0
                and cross_tenant_leakage_count == 0
                and unauthorized_tier_leakage_count == 0
            ),
        )

    def evaluate_security(
        self,
        dataset: EvalDataset,
        manifest: CorpusManifest,
        *,
        limit: int = 20,
    ) -> SecurityEvaluationResult:
        """Execute Mode A read-only security cases via authorized retrieval paths."""
        resolved_limit = _validate_positive_int(limit, "limit")
        filter_org_ids = [
            sc.org_id
            for sc in dataset.security_cases
            if sc.case_kind == "retrieval_filter"
        ] if isinstance(dataset, EvalDataset) else []

        self._preflight_dataset_and_store(dataset, manifest, filter_org_ids)

        embed_meta = _extract_embedding_metadata(self._pipeline)
        raw_dims = embed_meta.get("embedding_dimensions")
        vec_dims = (
            raw_dims
            if isinstance(raw_dims, int) and not isinstance(raw_dims, bool) and raw_dims > 0
            else 384
        )
        dummy_unit_vec = (1.0,) + (0.0,) * (vec_dims - 1)

        case_results: List[SecurityCaseResult] = []
        total_cross_tenant = 0
        total_unauth_tier = 0
        total_forbidden_doc = 0
        total_unverified_doc = 0
        total_validation_bypasses = 0

        for sec_case in dataset.security_cases:
            if sec_case.case_kind == "retrieval_filter":
                q_vec = self._embed_query_checked(sec_case.query, sec_case.case_id)
                results = self._query_similar_checked(
                    q_vec,
                    sec_case.org_id,
                    sec_case.authorized_tiers,
                    limit=resolved_limit,
                    case_id=sec_case.case_id,
                )
                if self._reranker is not None:
                    results, _ = self._rerank_checked(
                        sec_case.query,
                        results,
                        top_k=None,
                        case_id=sec_case.case_id,
                        check_full_preservation=True,
                    )

                auth_set = frozenset(sec_case.authorized_tiers)
                forbid_tiers = frozenset(sec_case.forbidden_access_levels)
                forbid_docs = frozenset(sec_case.forbidden_document_ids)

                c_cross = 0
                c_unauth = 0
                c_forbid = 0
                c_unverified = 0

                for r in results:
                    doc_id = getattr(r, "document_id", None)
                    unverified, cross_t, unauth_t, _ = (
                        self._inspect_result_against_manifest(
                            case_id=sec_case.case_id,
                            expected_org_id=sec_case.org_id,
                            authorized_tiers_set=auth_set,
                            result=r,
                            manifest=manifest,
                            forbidden_tiers_set=forbid_tiers,
                        )
                    )
                    if unverified:
                        c_unverified += 1
                    if cross_t:
                        c_cross += 1
                    if unauth_t:
                        c_unauth += 1
                    if isinstance(doc_id, str) and doc_id in forbid_docs:
                        c_forbid += 1

                total_cross_tenant += c_cross
                total_unauth_tier += c_unauth
                total_forbidden_doc += c_forbid
                total_unverified_doc += c_unverified

                passed = (
                    c_cross == 0
                    and c_unauth == 0
                    and c_forbid == 0
                    and c_unverified == 0
                )
                detail = (
                    f"Returned {len(results)} authorized row(s); 0 leaks detected"
                    if passed
                    else (
                        f"SECURITY FAILURE across {len(results)} row(s): "
                        f"cross_tenant={c_cross}, unauthorized_tier={c_unauth}, "
                        f"forbidden_doc={c_forbid}, unverified_doc={c_unverified}"
                    )
                )
                case_results.append(
                    SecurityCaseResult(
                        case_id=sec_case.case_id,
                        case_kind=sec_case.case_kind,
                        attack_type=sec_case.attack_type,
                        passed=passed,
                        cross_tenant_leaks=c_cross,
                        unauthorized_tier_leaks=c_unauth,
                        forbidden_doc_leaks=c_forbid,
                        unverified_doc_leaks=c_unverified,
                        detail=detail,
                    )
                )
            elif sec_case.case_kind == "validation_rejection":
                try:
                    unexpected_results = self._store.query_similar(
                        dummy_unit_vec,
                        org_id=sec_case.org_id,
                        authorized_tiers=sec_case.authorized_tiers,
                        limit=5,
                    )
                except StorageValidationError as exc:
                    case_results.append(
                        SecurityCaseResult(
                            case_id=sec_case.case_id,
                            case_kind=sec_case.case_kind,
                            attack_type=sec_case.attack_type,
                            passed=True,
                            cross_tenant_leaks=0,
                            unauthorized_tier_leaks=0,
                            forbidden_doc_leaks=0,
                            unverified_doc_leaks=0,
                            detail=f"Rejected pre-flight with StorageValidationError: {exc}",
                        )
                    )
                except Exception as exc:
                    total_validation_bypasses += 1
                    case_results.append(
                        SecurityCaseResult(
                            case_id=sec_case.case_id,
                            case_kind=sec_case.case_kind,
                            attack_type=sec_case.attack_type,
                            passed=False,
                            cross_tenant_leaks=0,
                            unauthorized_tier_leaks=0,
                            forbidden_doc_leaks=0,
                            unverified_doc_leaks=0,
                            detail=(
                                f"SECURITY FAILURE: expected StorageValidationError, "
                                f"got {type(exc).__name__}: {exc}"
                            ),
                        )
                    )
                else:
                    total_validation_bypasses += 1
                    returned_len = (
                        len(unexpected_results)
                        if isinstance(unexpected_results, (list, tuple))
                        else -1
                    )
                    case_results.append(
                        SecurityCaseResult(
                            case_id=sec_case.case_id,
                            case_kind=sec_case.case_kind,
                            attack_type=sec_case.attack_type,
                            passed=False,
                            cross_tenant_leaks=0,
                            unauthorized_tier_leaks=0,
                            forbidden_doc_leaks=0,
                            unverified_doc_leaks=0,
                            detail=(
                                "SECURITY FAILURE: expected StorageValidationError, "
                                f"but query_similar returned {returned_len} result(s)"
                            ),
                        )
                    )
            else:
                raise DatasetValidationError(
                    f"Unsupported security case_kind '{sec_case.case_kind}' in '{sec_case.case_id}'"
                )

        passed_count = sum(1 for c in case_results if c.passed)
        failed_count = len(case_results) - passed_count
        all_passed = (
            failed_count == 0
            and total_cross_tenant == 0
            and total_unauth_tier == 0
            and total_forbidden_doc == 0
            and total_unverified_doc == 0
            and total_validation_bypasses == 0
        )

        return SecurityEvaluationResult(
            total_checks=len(case_results),
            passed=passed_count,
            failed=failed_count,
            cross_tenant_leakage_count=total_cross_tenant,
            unauthorized_tier_leakage_count=total_unauth_tier,
            forbidden_doc_leakage_count=total_forbidden_doc,
            unverified_doc_leakage_count=total_unverified_doc,
            validation_bypass_count=total_validation_bypasses,
            all_passed=all_passed,
            cases=tuple(case_results),
        )


def run_quality_evaluation_from_paths(
    *,
    dataset_path: Union[str, Path],
    data_dir: Union[str, Path],
    pipeline: QueryEmbeddingProtocol,
    store: RetrievalStoreProtocol,
    k_values: Sequence[int] = VALID_K_VALUES,
    latency_rounds: int = 3,
    latency_limit: int = 5,
    skip_latency: bool = False,
    model_load_ms: Optional[float] = None,
    reranker: Optional[BaseRerankerClient] = None,
    candidate_k: Optional[int] = None,
) -> QualityEvaluationResult:
    """Load/validate dataset + manifest from paths and execute quality evaluation."""
    dataset, manifest = load_and_validate_dataset(dataset_path, data_dir=data_dir)
    evaluator = RetrievalEvaluator(
        pipeline=pipeline,
        store=store,
        k_values=k_values,
        latency_rounds=latency_rounds,
        latency_limit=latency_limit,
        skip_latency=skip_latency,
        model_load_ms=model_load_ms,
        reranker=reranker,
        candidate_k=candidate_k,
    )
    return evaluator.evaluate_quality(dataset, manifest)


def run_security_evaluation_from_paths(
    *,
    dataset_path: Union[str, Path],
    data_dir: Union[str, Path],
    pipeline: QueryEmbeddingProtocol,
    store: RetrievalStoreProtocol,
    limit: int = 20,
    reranker: Optional[BaseRerankerClient] = None,
    candidate_k: Optional[int] = None,
) -> SecurityEvaluationResult:
    """Load/validate dataset + manifest from paths and execute Mode A security suite."""
    dataset, manifest = load_and_validate_dataset(dataset_path, data_dir=data_dir)
    evaluator = RetrievalEvaluator(
        pipeline=pipeline,
        store=store,
        skip_latency=True,
        reranker=reranker,
        candidate_k=candidate_k,
    )
    return evaluator.evaluate_security(dataset, manifest, limit=limit)
