"""Immutable data models and controlled vocabularies for M7 dataset evaluation.

Stage 1 deliverable grounded in:
- docs/specs/SPEC-07-retrieval-evaluation.md (§4.2, §5.1)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from src.rag.storage import KBArticleResult


# -----------------------------------------------------------------------------
# Controlled Vocabularies (SPEC-07 §5.1)
# -----------------------------------------------------------------------------

VALID_CASE_KINDS: FrozenSet[str] = frozenset(
    {"retrieval_filter", "validation_rejection"}
)

VALID_CATEGORIES: FrozenSet[str] = frozenset(
    {
        "onboarding",
        "account_security",
        "troubleshooting",
        "escalation",
        "billing_policy",
        "multi_chunk_synthesis",
        "paraphrase_semantic",
    }
)

VALID_DIFFICULTIES: FrozenSet[str] = frozenset({"easy", "medium", "hard"})

VALID_RELEVANCE_GRADES: FrozenSet[int] = frozenset({1, 2})

VALID_K_VALUES: Tuple[int, ...] = (1, 3, 5, 10, 20)


# -----------------------------------------------------------------------------
# Dataset Models (SPEC-07 §4.2)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpectedChunkRef:
    """Stable ground-truth chunk target keyed by (document_id, chunk_index).

    Does not depend on ephemeral UUID v4 chunk_id values (Decision D-004).
    """

    document_id: str
    chunk_index: int
    relevance_grade: int
    heading_path: Tuple[str, ...]


@dataclass(frozen=True)
class EvalCase:
    """Single quality evaluation query and its ground-truth expectations."""

    case_id: str
    query: str
    org_id: str
    role_label: str
    authorized_tiers: Tuple[str, ...]
    expected_document_ids: Tuple[str, ...]
    expected_chunks: Tuple[ExpectedChunkRef, ...]
    expected_passages: Tuple[str, ...]
    expected_access_levels: Tuple[str, ...]
    category: str
    difficulty: str
    notes: str = ""


@dataclass(frozen=True)
class SecurityEvalCase:
    """Single authorization or input-validation security evaluation case."""

    case_id: str
    case_kind: str
    attack_type: str
    query: str
    org_id: str
    role_label: str
    authorized_tiers: Tuple[str, ...]
    forbidden_access_levels: Tuple[str, ...] = ()
    forbidden_document_ids: Tuple[str, ...] = ()
    expected_exception: Optional[str] = None
    expected_behavior: str = ""
    notes: str = ""


@dataclass(frozen=True)
class EvalDataset:
    """Validated versioned evaluation dataset loaded from JSON."""

    dataset_version: str
    corpus_name: str
    chunking_version: str
    created_at: str
    description: str
    dataset_sha256: str
    quality_cases: Tuple[EvalCase, ...]
    security_cases: Tuple[SecurityEvalCase, ...]


# -----------------------------------------------------------------------------
# Corpus Manifest Models (SPEC-07 §4.2)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusDocumentMeta:
    """Evaluation-only document ownership and access-tier metadata."""

    document_id: str
    org_id: str
    access_level: str
    title: str
    chunk_count: int


@dataclass(frozen=True)
class CorpusChunkMeta:
    """Evaluation-only chunk metadata derived deterministically from raw corpus."""

    document_id: str
    chunk_index: int
    org_id: str
    access_level: str
    title: str
    heading_path: Tuple[str, ...]
    content: str


@dataclass(frozen=True)
class CorpusManifest:
    """In-memory evaluation metadata index mapping documents and chunks."""

    documents: Dict[str, CorpusDocumentMeta]
    chunks: Dict[Tuple[str, int], CorpusChunkMeta]


# -----------------------------------------------------------------------------
# Metric Result Models (SPEC-07 §4.2)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievedItemSnapshot:
    """Compact snapshot of one retrieved chunk evaluated against ground truth."""

    document_id: str
    chunk_index: int
    title: str
    access_level: str
    similarity_score: float
    rank: int
    chunk_relevant_grade: int
    document_relevant: bool
    heading_path: Tuple[str, ...] = ()
    content_excerpt: str = ""
    chunk_id: Optional[str] = None
    retrieval_score: Optional[float] = None
    rerank_score: Optional[float] = None
    original_rank: Optional[int] = None
    rerank_rank: Optional[int] = None


@dataclass(frozen=True)
class QueryEvalResult:
    """Chunk-level, document-level, and diagnostic evaluation result for one query."""

    case_id: str
    org_id: str
    role_label: str
    category: str
    difficulty: str
    chunk_metrics_by_k: Dict[int, Dict[str, float]]
    doc_metrics_by_k: Dict[int, Dict[str, float]]
    top_relevant_similarity: Optional[float]
    top_irrelevant_similarity: Optional[float]
    similarity_margin: Optional[float]
    passage_hit_at_5: Optional[float]
    is_weak_or_failed: bool
    failure_reasons: Tuple[str, ...]
    retrieved_top_k: Tuple[RetrievedItemSnapshot, ...]
    unverified_doc_leaks: int = 0
    query: str = ""
    authorized_tiers: Tuple[str, ...] = ()
    expected_document_ids: Tuple[str, ...] = ()
    expected_chunks: Tuple[ExpectedChunkRef, ...] = ()
    expected_passages: Tuple[str, ...] = ()
    reranked: Optional[bool] = None
    fallback_reason: Optional[str] = None


@dataclass(frozen=True)
class LatencySummary:
    """Descriptive latency distribution summary across timed evaluation runs."""

    count: int
    min_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float


# -----------------------------------------------------------------------------
# Runner Protocols & Quality Evaluation Result Models (SPEC-07 §4.2, §7.1, §8.1)
# -----------------------------------------------------------------------------


@runtime_checkable
class RetrievalStoreProtocol(Protocol):
    """Structural retrieval interface matching M6 PgVectorStore."""

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[KBArticleResult]: ...

    def get_chunk_count(self, org_id: Optional[str] = None) -> int: ...


@runtime_checkable
class QueryEmbeddingProtocol(Protocol):
    """Structural query embedding interface matching M4/M5 EmbeddingPipeline."""

    def embed_query(self, query: str) -> Tuple[float, ...]: ...


@dataclass(frozen=True)
class RuntimeSanityViolation:
    """Recorded runtime tenant, access-tier, or unmapped-document sanity violation."""

    case_id: str
    violation_type: str
    document_id: str
    chunk_index: int
    detail: str


@dataclass(frozen=True)
class QualityLatencyResult:
    """Grouped descriptive latency summaries across timed query rounds."""

    embed_ms: LatencySummary
    db_ms: LatencySummary
    total_ms: LatencySummary
    rounds: int
    limit: int
    warmup_ms: Optional[float] = None
    rerank_ms: Optional[LatencySummary] = None


@dataclass(frozen=True)
class QualityEvaluationResult:
    """Structured output from executing all quality cases against retrieval."""

    run_metadata: Dict[str, Any]
    overall_metrics: Dict[str, Any]
    breakdowns: Dict[str, Dict[str, Dict[str, Any]]]
    latency_summary: Optional[QualityLatencyResult]
    weak_and_failed_cases: Tuple[QueryEvalResult, ...]
    per_case_results: Tuple[QueryEvalResult, ...]
    sanity_violations: Tuple[RuntimeSanityViolation, ...]
    unverified_doc_leakage_count: int
    cross_tenant_leakage_count: int
    unauthorized_tier_leakage_count: int
    all_sanity_checks_passed: bool


# -----------------------------------------------------------------------------
# Security Evaluation Result Models (SPEC-07 §4.2, §7.2, §8.1)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SecurityCaseResult:
    """Per-case pass/fail audit record for Mode A security evaluation."""

    case_id: str
    case_kind: str
    attack_type: str
    passed: bool
    cross_tenant_leaks: int
    unauthorized_tier_leaks: int
    forbidden_doc_leaks: int
    unverified_doc_leaks: int
    detail: str


@dataclass(frozen=True)
class SecurityEvaluationResult:
    """Aggregated security evaluation gate result across all Mode A cases."""

    total_checks: int
    passed: int
    failed: int
    cross_tenant_leakage_count: int
    unauthorized_tier_leakage_count: int
    forbidden_doc_leakage_count: int
    unverified_doc_leakage_count: int
    validation_bypass_count: int
    all_passed: bool
    cases: Tuple[SecurityCaseResult, ...]


@dataclass(frozen=True)
class ModeBProbeResult:
    """Record of an isolated stateful Mode B security probe execution."""

    probe_id: str
    probe_name: str
    passed: bool
    db_verified_target: str
    cleanup_verified: bool
    detail: str
    execution_mode: str = "live_isolated_db"


@dataclass(frozen=True)
class EvalReport:
    """Combined reproducible M7 evaluation report across quality and security."""

    run_metadata: Dict[str, Any]
    quality_result: Optional[QualityEvaluationResult] = None
    security_result: Optional[SecurityEvaluationResult] = None
    mode_b_results: Tuple[ModeBProbeResult, ...] = ()
    baseline_comparison: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class PairedEvaluationResult:
    """Paired Baseline (M5+M6) vs Reranked (M8 RerankingRetriever) evaluation result."""

    baseline: QualityEvaluationResult
    reranked: QualityEvaluationResult
    comparison: Dict[str, Any]
    security_baseline: Optional[SecurityEvaluationResult] = None
    security_reranked: Optional[SecurityEvaluationResult] = None
