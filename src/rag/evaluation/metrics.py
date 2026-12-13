"""Pure standard-library IR metrics, deduplication, latency percentiles, and slice aggregation.

Stage 2 deliverable grounded in:
- docs/specs/SPEC-07-retrieval-evaluation.md (§6.1–§6.3, §7.1 rule 4)
- docs/plans/07-retrieval-evaluation-plan.md
"""

from __future__ import annotations

import math
from typing import (
    AbstractSet,
    Any,
    Dict,
    Hashable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    TypeVar,
)

from src.rag.evaluation.models import (
    CorpusManifest,
    EvalCase,
    LatencySummary,
    QueryEvalResult,
    RetrievedItemSnapshot,
    VALID_K_VALUES,
)

T = TypeVar("T", bound=Hashable)

METRIC_NAMES: Tuple[str, ...] = (
    "hit_rate",
    "recall",
    "precision",
    "mrr",
    "ndcg",
)


class RetrievedChunkProtocol(Protocol):
    """Structural interface compatible with M6 KBArticleResult without DB coupling."""

    @property
    def document_id(self) -> str: ...

    @property
    def chunk_index(self) -> int: ...

    @property
    def title(self) -> str: ...

    @property
    def content(self) -> str: ...

    @property
    def access_level(self) -> str: ...

    @property
    def similarity_score(self) -> float: ...


# -----------------------------------------------------------------------------
# Deduplication & Cutoff Helpers (SPEC-07 §6.1)
# -----------------------------------------------------------------------------


def _validate_k(k: int) -> int:
    """Validate positive integer cutoff K (rejecting bool and values < 1)."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"Cutoff K must be an integer >= 1, got {k!r}")
    return k


def deduplicate_preserving_order(items: Sequence[T]) -> Tuple[T, ...]:
    """Return unique items preserving first-seen rank order."""
    seen: Set[T] = set()
    unique: List[T] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return tuple(unique)


def _positive_grade_map(
    relevance_grades: Mapping[T, int],
) -> Dict[T, int]:
    """Filter relevance map to strictly positive grades (rel > 0)."""
    positive: Dict[T, int] = {}
    for key, grade in relevance_grades.items():
        if isinstance(grade, bool) or not isinstance(grade, int):
            raise ValueError(
                f"Relevance grade for {key!r} must be an int, got {type(grade).__name__}"
            )
        if grade < 0:
            raise ValueError(
                f"Relevance grade for {key!r} must be >= 0, got {grade}"
            )
        if grade > 0:
            positive[key] = grade
    return positive


def _prepare_cutoff_keys(retrieved_keys: Sequence[T], k: int) -> Tuple[T, ...]:
    """Slice top-K items first, then deduplicate preserving first-seen rank order."""
    _validate_k(k)
    return deduplicate_preserving_order(retrieved_keys[:k])


# -----------------------------------------------------------------------------
# Core Ranking Metrics at Cutoff K (SPEC-07 §6.2)
# -----------------------------------------------------------------------------


def compute_hit_rate_at_k(
    retrieved_keys: Sequence[T],
    relevant_keys: AbstractSet[T],
    k: int,
) -> float:
    """Compute binary Hit Rate@K (1.0 if at least one relevant item is in R_K)."""
    r_k = _prepare_cutoff_keys(retrieved_keys, k)
    if not relevant_keys or not r_k:
        return 0.0
    return 1.0 if any(key in relevant_keys for key in r_k) else 0.0


def compute_recall_at_k(
    retrieved_keys: Sequence[T],
    relevant_keys: AbstractSet[T],
    k: int,
) -> float:
    """Compute Recall@K = hits(R_K, G) / |G| (0.0 when G is empty)."""
    r_k = _prepare_cutoff_keys(retrieved_keys, k)
    if not relevant_keys or not r_k:
        return 0.0
    hits = sum(1 for key in r_k if key in relevant_keys)
    return hits / len(relevant_keys)


def compute_precision_at_k(
    retrieved_keys: Sequence[T],
    relevant_keys: AbstractSet[T],
    k: int,
) -> float:
    """Compute Precision@K using |R_K| as denominator (0.0 when |R_K| == 0).

    Explicitly divides by len(R_K) rather than K when fewer than K items exist
    after cutoff/deduplication, per SPEC-07 §6.2 rule 3.
    """
    r_k = _prepare_cutoff_keys(retrieved_keys, k)
    if not r_k or not relevant_keys:
        return 0.0
    hits = sum(1 for key in r_k if key in relevant_keys)
    return hits / len(r_k)


def compute_mrr_at_k(
    retrieved_keys: Sequence[T],
    relevant_keys: AbstractSet[T],
    k: int,
) -> float:
    """Compute Reciprocal Rank@K = 1 / first_relevant_rank (0.0 if no hit in R_K)."""
    r_k = _prepare_cutoff_keys(retrieved_keys, k)
    if not r_k or not relevant_keys:
        return 0.0
    for rank_idx, key in enumerate(r_k, start=1):
        if key in relevant_keys:
            return 1.0 / rank_idx
    return 0.0


def compute_ndcg_at_k(
    retrieved_keys: Sequence[T],
    relevance_grades: Mapping[T, int],
    k: int,
) -> float:
    """Compute graded nDCG@K using (2^rel - 1) / log2(rank + 1)."""
    r_k = _prepare_cutoff_keys(retrieved_keys, k)
    positive_grades = _positive_grade_map(relevance_grades)
    if not r_k or not positive_grades:
        return 0.0

    sorted_ideal_grades = sorted(positive_grades.values(), reverse=True)
    ideal_count = min(k, len(sorted_ideal_grades))
    idcg = sum(
        ((2 ** sorted_ideal_grades[idx]) - 1) / math.log2(idx + 2)
        for idx in range(ideal_count)
    )
    if idcg <= 0.0:
        return 0.0

    dcg = 0.0
    for rank_idx, key in enumerate(r_k, start=1):
        rel = positive_grades.get(key, 0)
        if rel > 0:
            dcg += ((2**rel) - 1) / math.log2(rank_idx + 1)

    return dcg / idcg


def compute_ranking_metrics_at_k(
    retrieved_keys: Sequence[T],
    relevance_grades: Mapping[T, int],
    k: int,
) -> Dict[str, float]:
    """Compute all 5 ranking metrics at cutoff K on deduplicated R_K."""
    r_k = _prepare_cutoff_keys(retrieved_keys, k)
    positive_grades = _positive_grade_map(relevance_grades)
    relevant_keys = frozenset(positive_grades.keys())

    if not r_k or not relevant_keys:
        return {name: 0.0 for name in METRIC_NAMES}

    hits = sum(1 for key in r_k if key in relevant_keys)
    first_rank: Optional[int] = None
    dcg = 0.0
    for rank_idx, key in enumerate(r_k, start=1):
        rel = positive_grades.get(key, 0)
        if rel > 0:
            if first_rank is None:
                first_rank = rank_idx
            dcg += ((2**rel) - 1) / math.log2(rank_idx + 1)

    sorted_ideal = sorted(positive_grades.values(), reverse=True)
    idcg = sum(
        ((2 ** sorted_ideal[idx]) - 1) / math.log2(idx + 2)
        for idx in range(min(k, len(sorted_ideal)))
    )

    return {
        "hit_rate": 1.0 if hits > 0 else 0.0,
        "recall": hits / len(relevant_keys),
        "precision": hits / len(r_k),
        "mrr": (1.0 / first_rank) if first_rank is not None else 0.0,
        "ndcg": (dcg / idcg) if idcg > 0.0 else 0.0,
    }


# -----------------------------------------------------------------------------
# Query-Level Evaluation & Diagnostics (SPEC-07 §6.1, §6.2, §7.1)
# -----------------------------------------------------------------------------


def compute_passage_hit_at_5(
    expected_passages: Sequence[str],
    results: Sequence[RetrievedChunkProtocol],
) -> Optional[float]:
    """Compute fraction of expected passage anchors found in concatenated top-5 text."""
    if not expected_passages:
        return None
    top5_text_lower = "\n".join(r.content for r in results[:5]).lower()
    matched = sum(1 for anchor in expected_passages if anchor.lower() in top5_text_lower)
    return matched / len(expected_passages)


def compute_similarity_diagnostics(
    results: Sequence[RetrievedChunkProtocol],
    relevant_chunk_keys: AbstractSet[Tuple[str, int]],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute top relevant score, top irrelevant score, and similarity margin."""
    relevant_scores: List[float] = []
    irrelevant_scores: List[float] = []

    for item in results:
        key = (item.document_id, item.chunk_index)
        if key in relevant_chunk_keys:
            relevant_scores.append(float(item.similarity_score))
        else:
            irrelevant_scores.append(float(item.similarity_score))

    top_rel = max(relevant_scores) if relevant_scores else None
    top_irrel = max(irrelevant_scores) if irrelevant_scores else None
    margin = (
        (top_rel - top_irrel)
        if (top_rel is not None and top_irrel is not None)
        else None
    )
    return top_rel, top_irrel, margin


def _format_content_excerpt(raw_content: str, max_chars: int = 240) -> str:
    """Return compact single-line excerpt suitable for inspection artifacts."""
    collapsed = " ".join(str(raw_content).split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _build_snapshot_item(
    r: RetrievedChunkProtocol,
    *,
    rank: int,
    chunk_grades: Mapping[Tuple[str, int], int],
    doc_grades: Mapping[str, int],
    manifest: Optional[CorpusManifest],
) -> RetrievedItemSnapshot:
    """Build one RetrievedItemSnapshot preserving Stage-1 and Stage-2 telemetry."""
    raw_chunk_id = getattr(r, "chunk_id", None)
    chunk_id = (
        str(raw_chunk_id).strip()
        if isinstance(raw_chunk_id, str) and raw_chunk_id.strip()
        else None
    )
    raw_retrieval_score = getattr(r, "retrieval_score", None)
    retrieval_score = float(
        raw_retrieval_score if raw_retrieval_score is not None else r.similarity_score
    )
    raw_rerank_score = getattr(r, "rerank_score", None)
    rerank_score = (
        float(raw_rerank_score)
        if raw_rerank_score is not None and not isinstance(raw_rerank_score, bool)
        else None
    )
    raw_orig_rank = getattr(r, "original_rank", None)
    original_rank = (
        int(raw_orig_rank)
        if isinstance(raw_orig_rank, int) and not isinstance(raw_orig_rank, bool)
        else rank
    )
    raw_rerank_rank = getattr(r, "rerank_rank", None)
    rerank_rank = (
        int(raw_rerank_rank)
        if isinstance(raw_rerank_rank, int) and not isinstance(raw_rerank_rank, bool)
        else None
    )
    heading_path = (
        manifest.chunks[(r.document_id, r.chunk_index)].heading_path
        if manifest is not None
        and (r.document_id, r.chunk_index) in manifest.chunks
        else ()
    )
    return RetrievedItemSnapshot(
        document_id=r.document_id,
        chunk_index=r.chunk_index,
        title=r.title,
        access_level=r.access_level,
        similarity_score=float(r.similarity_score),
        rank=rank,
        chunk_relevant_grade=chunk_grades.get((r.document_id, r.chunk_index), 0),
        document_relevant=r.document_id in doc_grades,
        heading_path=heading_path,
        content_excerpt=_format_content_excerpt(getattr(r, "content", "")),
        chunk_id=chunk_id,
        retrieval_score=retrieval_score,
        rerank_score=rerank_score,
        original_rank=original_rank,
        rerank_rank=rerank_rank,
    )


def evaluate_query_results(
    case: EvalCase,
    results: Sequence[RetrievedChunkProtocol],
    *,
    k_values: Sequence[int] = VALID_K_VALUES,
    snapshot_limit: int = 5,
    unverified_doc_leaks: int = 0,
    manifest: Optional[CorpusManifest] = None,
    reranked: Optional[bool] = None,
    fallback_reason: Optional[str] = None,
) -> QueryEvalResult:
    """Compute chunk-level, document-level, and diagnostic metrics for one EvalCase."""
    if not k_values:
        raise ValueError("k_values must not be empty")
    normalized_ks = tuple(dict.fromkeys(_validate_k(k) for k in k_values))
    if isinstance(snapshot_limit, bool) or not isinstance(snapshot_limit, int) or snapshot_limit < 0:
        raise ValueError(f"snapshot_limit must be an integer >= 0, got {snapshot_limit!r}")

    max_k = max(normalized_ks)
    eval_window = results[:max_k]

    chunk_grades: Dict[Tuple[str, int], int] = {
        (ref.document_id, ref.chunk_index): ref.relevance_grade
        for ref in case.expected_chunks
    }
    doc_grades: Dict[str, int] = {doc_id: 1 for doc_id in case.expected_document_ids}

    retrieved_chunk_keys = [(r.document_id, r.chunk_index) for r in eval_window]
    retrieved_doc_keys = [r.document_id for r in eval_window]

    chunk_metrics_by_k: Dict[int, Dict[str, float]] = {}
    doc_metrics_by_k: Dict[int, Dict[str, float]] = {}
    for k in normalized_ks:
        chunk_metrics_by_k[k] = compute_ranking_metrics_at_k(
            retrieved_chunk_keys, chunk_grades, k
        )
        doc_metrics_by_k[k] = compute_ranking_metrics_at_k(
            retrieved_doc_keys, doc_grades, k
        )

    top_rel, top_irrel, margin = compute_similarity_diagnostics(
        eval_window, frozenset(chunk_grades.keys())
    )
    passage_hit = compute_passage_hit_at_5(case.expected_passages, results)

    failure_reasons: List[str] = []
    if 5 in chunk_metrics_by_k:
        m5 = chunk_metrics_by_k[5]
        if m5["hit_rate"] == 0.0:
            failure_reasons.append("chunk_hit_rate_at_5_zero")
        if m5["recall"] < 1.0:
            failure_reasons.append("chunk_recall_at_5_below_1.0")
        if m5["mrr"] < 0.5:
            failure_reasons.append("chunk_mrr_at_5_below_0.5")

    snapshots = tuple(
        _build_snapshot_item(
            r,
            rank=idx + 1,
            chunk_grades=chunk_grades,
            doc_grades=doc_grades,
            manifest=manifest,
        )
        for idx, r in enumerate(eval_window[:snapshot_limit])
    )

    return QueryEvalResult(
        case_id=case.case_id,
        org_id=case.org_id,
        role_label=case.role_label,
        category=case.category,
        difficulty=case.difficulty,
        chunk_metrics_by_k=chunk_metrics_by_k,
        doc_metrics_by_k=doc_metrics_by_k,
        top_relevant_similarity=top_rel,
        top_irrelevant_similarity=top_irrel,
        similarity_margin=margin,
        passage_hit_at_5=passage_hit,
        is_weak_or_failed=len(failure_reasons) > 0,
        failure_reasons=tuple(failure_reasons),
        retrieved_top_k=snapshots,
        unverified_doc_leaks=unverified_doc_leaks,
        query=case.query,
        authorized_tiers=case.authorized_tiers,
        expected_document_ids=case.expected_document_ids,
        expected_chunks=case.expected_chunks,
        expected_passages=case.expected_passages,
        reranked=reranked,
        fallback_reason=fallback_reason,
    )


# -----------------------------------------------------------------------------
# Macro-Averaged Aggregation & Slice Breakdowns (SPEC-07 §6.3)
# -----------------------------------------------------------------------------


def _aggregate_granularity(
    query_results: Sequence[QueryEvalResult],
    attr_name: str,
    k_values: Sequence[int],
) -> Dict[int, Dict[str, float]]:
    """Compute unweighted arithmetic mean per cutoff K for chunk or document metrics."""
    n = len(query_results)
    summary: Dict[int, Dict[str, float]] = {}
    for k in k_values:
        if n == 0:
            summary[k] = {name: 0.0 for name in METRIC_NAMES}
            continue
        totals = {name: 0.0 for name in METRIC_NAMES}
        for res in query_results:
            metrics_map = getattr(res, attr_name)[k]
            for name in METRIC_NAMES:
                totals[name] += metrics_map[name]
        summary[k] = {name: totals[name] / n for name in METRIC_NAMES}
    return summary


def aggregate_query_results(
    query_results: Sequence[QueryEvalResult],
    *,
    k_values: Sequence[int] = VALID_K_VALUES,
) -> Dict[str, Any]:
    """Macro-average chunk/document metrics and diagnostics across query_results."""
    if not k_values:
        raise ValueError("k_values must not be empty")
    normalized_ks = tuple(dict.fromkeys(_validate_k(k) for k in k_values))

    margins = [
        res.similarity_margin
        for res in query_results
        if res.similarity_margin is not None
    ]
    passage_hits = [
        res.passage_hit_at_5
        for res in query_results
        if res.passage_hit_at_5 is not None
    ]

    return {
        "query_count": len(query_results),
        "chunk": _aggregate_granularity(
            query_results, "chunk_metrics_by_k", normalized_ks
        ),
        "document": _aggregate_granularity(
            query_results, "doc_metrics_by_k", normalized_ks
        ),
        "mean_similarity_margin": (
            (sum(margins) / len(margins)) if margins else None
        ),
        "similarity_margin_defined_count": len(margins),
        "mean_passage_hit_at_5": (
            (sum(passage_hits) / len(passage_hits)) if passage_hits else None
        ),
    }


def _aggregate_slices(
    query_results: Sequence[QueryEvalResult],
    key_attr: str,
    k_values: Tuple[int, ...],
) -> Dict[str, Dict[str, Any]]:
    """Group query_results deterministically by key_attr and aggregate each slice."""
    grouped: Dict[str, List[QueryEvalResult]] = {}
    for res in query_results:
        slice_key = str(getattr(res, key_attr))
        grouped.setdefault(slice_key, []).append(res)

    return {
        slice_key: aggregate_query_results(grouped[slice_key], k_values=k_values)
        for slice_key in sorted(grouped.keys())
    }


def compute_breakdowns(
    query_results: Sequence[QueryEvalResult],
    *,
    k_values: Sequence[int] = VALID_K_VALUES,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Compute segmented metric breakdowns by category, tenant, difficulty, and role."""
    if not k_values:
        raise ValueError("k_values must not be empty")
    normalized_ks = tuple(dict.fromkeys(_validate_k(k) for k in k_values))

    return {
        "by_category": _aggregate_slices(query_results, "category", normalized_ks),
        "by_tenant": _aggregate_slices(query_results, "org_id", normalized_ks),
        "by_difficulty": _aggregate_slices(query_results, "difficulty", normalized_ks),
        "by_tier_profile": _aggregate_slices(query_results, "role_label", normalized_ks),
    }


# -----------------------------------------------------------------------------
# Deterministic Percentiles & Latency Statistics (SPEC-07 §6.3)
# -----------------------------------------------------------------------------


def compute_percentile(sorted_values: Sequence[float], percentile: float) -> float:
    """Compute linear-interpolated percentile over a non-empty sorted sequence.

    Uses SPEC-07 §6.3 deterministic formula:
        idx = (p / 100) * (n - 1)
        lo = floor(idx), hi = ceil(idx)
        value = S[lo] + (idx - lo) * (S[hi] - S[lo])
    """
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty sequence")
    if isinstance(percentile, bool) or not (0.0 <= float(percentile) <= 100.0):
        raise ValueError(f"Percentile must be in [0, 100], got {percentile!r}")

    n = len(sorted_values)
    idx = (float(percentile) / 100.0) * (n - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_values[lo])
    fraction = idx - lo
    return float(sorted_values[lo]) + fraction * (
        float(sorted_values[hi]) - float(sorted_values[lo])
    )


def summarize_latencies(values_ms: Sequence[float]) -> LatencySummary:
    """Summarize latency observations (in ms) into descriptive statistics."""
    if not values_ms:
        raise ValueError("Cannot summarize empty latency sequence")

    cleaned: List[float] = []
    for val in values_ms:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"Latency sample must be numeric, got {type(val).__name__}"
            )
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"Latency sample must be finite and >= 0, got {val!r}")
        cleaned.append(fval)

    sorted_vals = sorted(cleaned)
    return LatencySummary(
        count=len(sorted_vals),
        min_ms=sorted_vals[0],
        mean_ms=sum(sorted_vals) / len(sorted_vals),
        p50_ms=compute_percentile(sorted_vals, 50.0),
        p95_ms=compute_percentile(sorted_vals, 95.0),
        max_ms=sorted_vals[-1],
    )
