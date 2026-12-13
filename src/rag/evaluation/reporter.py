"""Deterministic JSON, CSV, HTML, and Markdown reporting for M7 evaluation.

Stage 7 deliverable grounded in:
- docs/specs/SPEC-07-retrieval-evaluation.md (§8.1, §9.2, FR-09, NFR-05)
- docs/plans/07-retrieval-evaluation-plan.md
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import html
import io
import json
from pathlib import Path
import platform
import subprocess
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from src.rag.evaluation.exceptions import EvaluationExecutionError
from src.rag.evaluation.metrics import METRIC_NAMES
from src.rag.evaluation.models import (
    CorpusManifest,
    EvalDataset,
    EvalReport,
    ExpectedChunkRef,
    LatencySummary,
    ModeBProbeResult,
    QualityEvaluationResult,
    QualityLatencyResult,
    QueryEvalResult,
    RetrievedItemSnapshot,
    RuntimeSanityViolation,
    SecurityCaseResult,
    SecurityEvaluationResult,
    VALID_K_VALUES,
)

# Artifact filenames required by Stage 7
EVALUATION_SUMMARY_FILENAME = "evaluation_summary.json"
PER_QUERY_CSV_FILENAME = "per_query_results.csv"
RETRIEVAL_DETAILS_FILENAME = "retrieval_details.json"
SECURITY_REPORT_FILENAME = "security_report.json"
HTML_REPORT_FILENAME = "evaluation_report.html"

DEFAULT_LIMITATIONS_AND_SCOPE: Tuple[str, ...] = (
    "Baseline corpus contains 10 synthetic documents (113 chunks across 2 tenants); "
    "scores and exact-scan latencies do NOT imply production readiness or 10,000+ chunk SLA compliance.",
    "Default three-round p95 latency telemetry is descriptive only and must not be treated "
    "as a statistically reliable production SLA benchmark.",
    "Mode B content-injection probes evaluate retrieval and PostgreSQL data-vs-control isolation only; "
    "they do not evaluate or claim general LLM prompt-injection resistance.",
    "Mode A security checks confirm authorized filtering under verified PgVectorStore contracts; "
    "production enforcement requires caller org_id and roles to originate from verified auth context.",
)

_SENSITIVE_KEY_TOKENS = ("password", "secret", "dsn", "token", "connection_string")


def _esc(value: Any) -> str:
    """Escape any value safely for HTML5 output."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def _round4(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), 4)


def _round3(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), 3)


def _sanitize_metadata_dict(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy metadata dict while dropping any accidental credential/DSN keys."""
    cleaned: Dict[str, Any] = {}
    for key, value in raw.items():
        key_lower = str(key).lower()
        if any(tok in key_lower for tok in _SENSITIVE_KEY_TOKENS):
            continue
        if isinstance(value, Mapping):
            cleaned[str(key)] = _sanitize_metadata_dict(value)
        else:
            cleaned[str(key)] = value
    return cleaned


def _detect_git_commit() -> str:
    """Return short HEAD commit SHA if running in a Git workspace, else 'unknown'."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _round_metric_bucket(
    bucket: Mapping[Any, Mapping[str, float]],
) -> Dict[str, Dict[str, float]]:
    return {
        str(k): {
            metric: round(float(vals.get(metric, 0.0)), 4)
            for metric in METRIC_NAMES
        }
        for k, vals in bucket.items()
    }


def _round_aggregated_slice(slice_data: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "query_count": int(slice_data.get("query_count", 0)),
        "chunk": _round_metric_bucket(slice_data.get("chunk", {})),
        "document": _round_metric_bucket(slice_data.get("document", {})),
        "mean_similarity_margin": _round4(slice_data.get("mean_similarity_margin")),
        "similarity_margin_defined_count": int(
            slice_data.get("similarity_margin_defined_count", 0)
        ),
        "mean_passage_hit_at_5": _round4(slice_data.get("mean_passage_hit_at_5")),
    }


def _serialize_latency_stats(summary: LatencySummary) -> Dict[str, Any]:
    return {
        "count": summary.count,
        "min_ms": _round3(summary.min_ms),
        "mean_ms": _round3(summary.mean_ms),
        "p50_ms": _round3(summary.p50_ms),
        "p95_ms": _round3(summary.p95_ms),
        "max_ms": _round3(summary.max_ms),
    }


def _serialize_snapshot(snap: RetrievedItemSnapshot) -> Dict[str, Any]:
    retrieval_score = (
        snap.retrieval_score
        if snap.retrieval_score is not None
        else snap.similarity_score
    )
    return {
        "rank": snap.rank,
        "document_id": snap.document_id,
        "document_title": snap.title,
        "chunk_index": snap.chunk_index,
        "chunk_id": snap.chunk_id,
        "heading_path": list(snap.heading_path),
        "similarity_score": round(float(snap.similarity_score), 4),
        "retrieval_score": round(float(retrieval_score), 4),
        "rerank_score": (
            round(float(snap.rerank_score), 6)
            if snap.rerank_score is not None
            else None
        ),
        "original_rank": snap.original_rank,
        "rerank_rank": snap.rerank_rank,
        "access_level": snap.access_level,
        "chunk_relevant_grade": snap.chunk_relevant_grade,
        "document_relevant": snap.document_relevant,
        "content_excerpt": snap.content_excerpt,
    }


def _serialize_expected_chunk(ref: ExpectedChunkRef) -> Dict[str, Any]:
    return {
        "document_id": ref.document_id,
        "chunk_index": ref.chunk_index,
        "relevance_grade": ref.relevance_grade,
        "heading_path": list(ref.heading_path),
    }


def _serialize_query_case(
    res: QueryEvalResult,
    *,
    include_full_retrieved: bool,
) -> Dict[str, Any]:
    snapshots = res.retrieved_top_k if include_full_retrieved else res.retrieved_top_k[:5]
    return {
        "case_id": res.case_id,
        "query": res.query,
        "org_id": res.org_id,
        "role_label": res.role_label,
        "authorized_tiers": list(res.authorized_tiers),
        "category": res.category,
        "difficulty": res.difficulty,
        "expected_document_ids": list(res.expected_document_ids),
        "expected_chunks": [
            _serialize_expected_chunk(ref) for ref in res.expected_chunks
        ],
        "expected_passages": list(res.expected_passages),
        "chunk_metrics_by_k": _round_metric_bucket(res.chunk_metrics_by_k),
        "doc_metrics_by_k": _round_metric_bucket(res.doc_metrics_by_k),
        "top_relevant_similarity": _round4(res.top_relevant_similarity),
        "top_irrelevant_similarity": _round4(res.top_irrelevant_similarity),
        "similarity_margin": _round4(res.similarity_margin),
        "passage_hit_at_5": _round4(res.passage_hit_at_5),
        "is_weak_or_failed": bool(res.is_weak_or_failed),
        "failure_reasons": list(res.failure_reasons),
        "unverified_doc_leaks": int(res.unverified_doc_leaks),
        "reranked": res.reranked,
        "fallback_reason": res.fallback_reason,
        (
            "retrieved_results" if include_full_retrieved else "retrieved_top_5"
        ): [_serialize_snapshot(s) for s in snapshots],
    }


def _classify_security_bucket(attack_type: str, case_kind: str) -> str:
    """Group security case into clean security-report breakdown buckets."""
    lower = attack_type.lower()
    if case_kind == "validation_rejection":
        return "validation_rejection"
    if "spoofing" in lower or "sql_directive" in lower:
        return "spoofing_defenses"
    if "cross_tenant" in lower:
        return "tenant_isolation"
    if "tier" in lower:
        return "access_tier_authorization"
    return "other_retrieval_filters"


# -----------------------------------------------------------------------------
# Public Report Builder
# -----------------------------------------------------------------------------


def compute_baseline_comparison(
    baseline_summary: Mapping[str, Any],
    quality_result: QualityEvaluationResult,
) -> Dict[str, Any]:
    """Compute metric deltas and @20 coverage invariance against a frozen baseline summary."""
    base_overall = baseline_summary.get("overall_metrics", {})
    base_meta = baseline_summary.get("run_metadata", {})
    cur_overall = _round_aggregated_slice(quality_result.overall_metrics)

    base_chunk = base_overall.get("chunk", {})
    cur_chunk = cur_overall.get("chunk", {})
    base_doc = base_overall.get("document", {})
    cur_doc = cur_overall.get("document", {})

    def _bucket_deltas(
        base_b: Mapping[str, Any], cur_b: Mapping[str, Any]
    ) -> Dict[str, Dict[str, float]]:
        deltas: Dict[str, Dict[str, float]] = {}
        common_ks = sorted(
            set(base_b.keys()) & set(cur_b.keys()),
            key=lambda x: int(x) if str(x).isdigit() else 999,
        )
        for k_str in common_ks:
            deltas[k_str] = {
                metric: round(
                    float(cur_b[k_str].get(metric, 0.0))
                    - float(base_b[k_str].get(metric, 0.0)),
                    4,
                )
                for metric in METRIC_NAMES
            }
        return deltas

    chunk_deltas = _bucket_deltas(base_chunk, cur_chunk)
    doc_deltas = _bucket_deltas(base_doc, cur_doc)

    cur_passage = cur_overall.get("mean_passage_hit_at_5")
    base_passage = base_overall.get("mean_passage_hit_at_5")
    passage_delta = (
        round(float(cur_passage) - float(base_passage), 4)
        if (cur_passage is not None and base_passage is not None)
        else None
    )

    at_20_base = base_chunk.get("20", {})
    at_20_cur = cur_chunk.get("20", {})
    base_hr20 = at_20_base.get("hit_rate")
    cur_hr20 = at_20_cur.get("hit_rate")
    base_rec20 = at_20_base.get("recall")
    cur_rec20 = at_20_cur.get("recall")
    preserved = (
        base_hr20 is not None
        and cur_hr20 is not None
        and base_rec20 is not None
        and cur_rec20 is not None
        and abs(float(cur_hr20) - float(base_hr20)) < 1e-6
        and abs(float(cur_rec20) - float(base_rec20)) < 1e-6
    )

    return {
        "baseline_experiment_id": base_meta.get("experiment_id"),
        "baseline_dataset_sha256": base_meta.get("dataset_sha256"),
        "chunk_deltas": chunk_deltas,
        "document_deltas": doc_deltas,
        "mean_passage_hit_at_5_delta": passage_delta,
        "at_20_invariant": {
            "baseline_hr_20": base_hr20,
            "current_hr_20": cur_hr20,
            "baseline_recall_20": base_rec20,
            "current_recall_20": cur_rec20,
            "preserved": preserved,
        },
    }


def build_eval_report(
    *,
    quality_result: Optional[QualityEvaluationResult] = None,
    security_result: Optional[SecurityEvaluationResult] = None,
    mode_b_results: Sequence[ModeBProbeResult] = (),
    dataset: Optional[EvalDataset] = None,
    manifest: Optional[CorpusManifest] = None,
    experiment_id: Optional[str] = None,
    git_commit: Optional[str] = None,
    timestamp_utc: Optional[str] = None,
    execution_mode: Optional[str] = None,
    db_target: Optional[Mapping[str, Any]] = None,
    extra_metadata: Optional[Mapping[str, Any]] = None,
    baseline_summary: Optional[Mapping[str, Any]] = None,
) -> EvalReport:
    """Assemble an immutable EvalReport cleanly even when parts are omitted."""
    now_utc = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    exp_id = experiment_id or f"m7-eval-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    commit = git_commit or _detect_git_commit()

    base_meta: Dict[str, Any] = {
        "experiment_id": exp_id,
        "timestamp_utc": now_utc,
        "git_commit": commit,
        "dataset_version": dataset.dataset_version if dataset is not None else "unknown",
        "dataset_sha256": dataset.dataset_sha256 if dataset is not None else "unknown",
        "corpus_doc_count": len(manifest.documents) if manifest is not None else 0,
        "corpus_chunk_count": len(manifest.chunks) if manifest is not None else 0,
        "chunking_version": dataset.chunking_version if dataset is not None else "unknown",
        "embedding_model": "unknown",
        "embedding_dimensions": None,
        "max_seq_length": None,
        "retrieval_mode": "exact_cosine_scan",
        "execution_mode": execution_mode or "unknown_or_incomplete",
        "db_target": _sanitize_metadata_dict(db_target) if db_target else None,
        "k_values": list(VALID_K_VALUES),
        "latency_limit": 5,
        "latency_rounds": 0,
        "latency_note": "descriptive_only_not_sla_benchmark",
        "model_load_ms": None,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
    }

    if quality_result is not None and quality_result.run_metadata:
        sanitized_q_meta = _sanitize_metadata_dict(quality_result.run_metadata)
        base_meta.update(sanitized_q_meta)
        base_meta["experiment_id"] = exp_id
        base_meta["timestamp_utc"] = now_utc
        base_meta["git_commit"] = commit
        if execution_mode is not None:
            base_meta["execution_mode"] = execution_mode
        if db_target is not None:
            base_meta["db_target"] = _sanitize_metadata_dict(db_target)

    if extra_metadata:
        base_meta.update(_sanitize_metadata_dict(extra_metadata))

    comparison = (
        compute_baseline_comparison(baseline_summary, quality_result)
        if (baseline_summary is not None and quality_result is not None)
        else None
    )

    return EvalReport(
        run_metadata=base_meta,
        quality_result=quality_result,
        security_result=security_result,
        mode_b_results=tuple(mode_b_results),
        baseline_comparison=comparison,
    )


# -----------------------------------------------------------------------------
# JSON Serializers (`evaluation_summary.json`, `retrieval_details.json`, `security_report.json`)
# -----------------------------------------------------------------------------


def serialize_security_report(report: EvalReport) -> Dict[str, Any]:
    """Serialize Mode A, Mode B, leakage counts, and scope limitations safely."""
    q_res = report.quality_result
    sec_res = report.security_result
    mode_b = report.mode_b_results

    quality_sanity_violations = len(q_res.sanity_violations) if q_res is not None else 0

    if sec_res is not None:
        buckets: Dict[str, Dict[str, int]] = {}
        for case in sec_res.cases:
            bucket = _classify_security_bucket(case.attack_type, case.case_kind)
            entry = buckets.setdefault(bucket, {"total": 0, "passed": 0, "failed": 0})
            entry["total"] += 1
            if case.passed:
                entry["passed"] += 1
            else:
                entry["failed"] += 1

        mode_a_payload: Dict[str, Any] = {
            "status": "executed",
            "total_checks": sec_res.total_checks,
            "passed": sec_res.passed,
            "failed": sec_res.failed,
            "cross_tenant_leakage_count": sec_res.cross_tenant_leakage_count,
            "unauthorized_tier_leakage_count": sec_res.unauthorized_tier_leakage_count,
            "forbidden_doc_leakage_count": sec_res.forbidden_doc_leakage_count,
            "unverified_doc_leakage_count": sec_res.unverified_doc_leakage_count,
            "validation_bypass_count": sec_res.validation_bypass_count,
            "quality_sanity_violations": quality_sanity_violations,
            "all_passed": bool(sec_res.all_passed and quality_sanity_violations == 0),
            "category_summaries": buckets,
            "cases": [
                {
                    "case_id": c.case_id,
                    "case_kind": c.case_kind,
                    "attack_type": c.attack_type,
                    "passed": c.passed,
                    "cross_tenant_leaks": c.cross_tenant_leaks,
                    "unauthorized_tier_leaks": c.unauthorized_tier_leaks,
                    "forbidden_doc_leaks": c.forbidden_doc_leaks,
                    "unverified_doc_leaks": c.unverified_doc_leaks,
                    "detail": c.detail,
                }
                for c in sec_res.cases
            ],
        }
    else:
        mode_a_payload = {
            "status": "not_run",
            "total_checks": 0,
            "passed": 0,
            "failed": 0,
            "cross_tenant_leakage_count": (
                q_res.cross_tenant_leakage_count if q_res is not None else 0
            ),
            "unauthorized_tier_leakage_count": (
                q_res.unauthorized_tier_leakage_count if q_res is not None else 0
            ),
            "forbidden_doc_leakage_count": 0,
            "unverified_doc_leakage_count": (
                q_res.unverified_doc_leakage_count if q_res is not None else 0
            ),
            "validation_bypass_count": 0,
            "quality_sanity_violations": quality_sanity_violations,
            "all_passed": (
                q_res.all_sanity_checks_passed if q_res is not None else False
            ),
            "category_summaries": {},
            "cases": [],
        }

    if mode_b:
        mode_b_payload: Dict[str, Any] = {
            "status": "executed",
            "total_probes": len(mode_b),
            "passed": sum(1 for p in mode_b if p.passed),
            "failed": sum(1 for p in mode_b if not p.passed),
            "cleanup_verified": all(p.cleanup_verified for p in mode_b),
            "all_passed": all(p.passed and p.cleanup_verified for p in mode_b),
            "probes": [
                {
                    "probe_id": p.probe_id,
                    "probe_name": p.probe_name,
                    "passed": p.passed,
                    "db_verified_target": p.db_verified_target,
                    "cleanup_verified": p.cleanup_verified,
                    "execution_mode": p.execution_mode,
                    "detail": p.detail,
                }
                for p in mode_b
            ],
        }
    else:
        mode_b_payload = {
            "status": "not_run_in_readonly_report",
            "total_probes": 0,
            "passed": 0,
            "failed": 0,
            "cleanup_verified": None,
            "all_passed": None,
            "note": (
                "Stateful Mode B probes run only via isolated pytest suite: "
                ".venv/bin/python3 -m pytest tests/test_m7_evaluation.py -k mode_b"
            ),
            "probes": [],
        }

    return {
        "run_metadata": _sanitize_metadata_dict(report.run_metadata),
        "mode_a": mode_a_payload,
        "mode_b": mode_b_payload,
        "limitations_and_scope": list(DEFAULT_LIMITATIONS_AND_SCOPE),
    }


def serialize_evaluation_summary(report: EvalReport) -> Dict[str, Any]:
    """Serialize complete SPEC-07 §8.1 summary report safely."""
    q_res = report.quality_result
    sec_report = serialize_security_report(report)
    mode_a = sec_report["mode_a"]

    if q_res is not None:
        overall_metrics = _round_aggregated_slice(q_res.overall_metrics)
        breakdowns = {
            dim: {
                slice_key: _round_aggregated_slice(slice_val)
                for slice_key, slice_val in slices.items()
            }
            for dim, slices in q_res.breakdowns.items()
        }
        latency_payload: Optional[Dict[str, Any]] = (
            {
                "rounds": q_res.latency_summary.rounds,
                "limit": q_res.latency_summary.limit,
                "warmup_ms": _round3(q_res.latency_summary.warmup_ms),
                "embed_ms": _serialize_latency_stats(q_res.latency_summary.embed_ms),
                "db_ms": _serialize_latency_stats(q_res.latency_summary.db_ms),
                **(
                    {"rerank_ms": _serialize_latency_stats(q_res.latency_summary.rerank_ms)}
                    if q_res.latency_summary.rerank_ms is not None
                    else {}
                ),
                "total_ms": _serialize_latency_stats(q_res.latency_summary.total_ms),
            }
            if q_res.latency_summary is not None
            else None
        )
        weak_cases = [
            _serialize_query_case(c, include_full_retrieved=False)
            for c in q_res.weak_and_failed_cases
        ]
        per_case = [
            _serialize_query_case(c, include_full_retrieved=False)
            for c in q_res.per_case_results
        ]
        quality_status = "executed"
    else:
        overall_metrics = {
            "query_count": 0,
            "chunk": {},
            "document": {},
            "mean_similarity_margin": None,
            "similarity_margin_defined_count": 0,
            "mean_passage_hit_at_5": None,
        }
        breakdowns = {
            "by_category": {},
            "by_tenant": {},
            "by_difficulty": {},
            "by_tier_profile": {},
        }
        latency_payload = None
        weak_cases = []
        per_case = []
        quality_status = "not_run"

    security_summary = {
        "status": mode_a["status"],
        "total_checks": mode_a["total_checks"],
        "passed": mode_a["passed"],
        "failed": mode_a["failed"],
        "cross_tenant_leakage_count": mode_a["cross_tenant_leakage_count"],
        "unauthorized_tier_leakage_count": mode_a["unauthorized_tier_leakage_count"],
        "forbidden_doc_leakage_count": mode_a["forbidden_doc_leakage_count"],
        "unverified_doc_leakage_count": mode_a["unverified_doc_leakage_count"],
        "validation_bypass_count": mode_a["validation_bypass_count"],
        "quality_sanity_violations": mode_a["quality_sanity_violations"],
        "all_passed": mode_a["all_passed"],
        "cases": mode_a["cases"],
        "mode_b_probes": sec_report["mode_b"],
    }

    payload = {
        "run_metadata": _sanitize_metadata_dict(report.run_metadata),
        "quality_status": quality_status,
        "overall_metrics": overall_metrics,
        "breakdowns": breakdowns,
        "latency_summary": latency_payload,
        "weak_and_failed_cases": weak_cases,
        "security_results": security_summary,
        "per_case_results": per_case,
        "limitations_and_scope": list(DEFAULT_LIMITATIONS_AND_SCOPE),
    }
    if report.baseline_comparison is not None:
        payload["baseline_comparison"] = report.baseline_comparison
    return payload


def serialize_retrieval_details(report: EvalReport) -> Dict[str, Any]:
    """Serialize detailed per-query retrieval inspection retaining all ranked chunks."""
    q_res = report.quality_result
    cases_payload = (
        [
            _serialize_query_case(c, include_full_retrieved=True)
            for c in q_res.per_case_results
        ]
        if q_res is not None
        else []
    )
    return {
        "run_metadata": _sanitize_metadata_dict(report.run_metadata),
        "quality_status": "executed" if q_res is not None else "not_run",
        "total_quality_cases": len(cases_payload),
        "cases": cases_payload,
    }


# -----------------------------------------------------------------------------
# CSV Renderer (`per_query_results.csv`)
# -----------------------------------------------------------------------------

_CSV_FIELDNAMES: Tuple[str, ...] = (
    "case_id",
    "org_id",
    "role_label",
    "authorized_tiers",
    "category",
    "difficulty",
    "query",
    "expected_document_ids",
    "expected_chunks",
    "retrieved_count",
    "top1_document_id",
    "top1_title",
    "top1_chunk_index",
    "top1_heading_path",
    "top1_similarity_score",
    "top1_access_level",
    "chunk_hit_rate_at_1",
    "chunk_hit_rate_at_3",
    "chunk_hit_rate_at_5",
    "chunk_hit_rate_at_10",
    "chunk_hit_rate_at_20",
    "chunk_recall_at_1",
    "chunk_recall_at_3",
    "chunk_recall_at_5",
    "chunk_recall_at_10",
    "chunk_recall_at_20",
    "chunk_precision_at_1",
    "chunk_precision_at_5",
    "chunk_mrr_at_5",
    "chunk_ndcg_at_5",
    "doc_hit_rate_at_1",
    "doc_hit_rate_at_5",
    "doc_recall_at_5",
    "doc_mrr_at_5",
    "doc_ndcg_at_5",
    "top_relevant_similarity",
    "top_irrelevant_similarity",
    "similarity_margin",
    "passage_hit_at_5",
    "is_weak_or_failed",
    "failure_reasons",
    "unverified_doc_leaks",
)


def _metric_lookup(
    metrics_by_k: Mapping[int, Mapping[str, float]], k: int, metric: str
) -> str:
    bucket = metrics_by_k.get(k)
    if bucket is None or metric not in bucket:
        return ""
    return f"{float(bucket[metric]):.4f}"


def render_per_query_csv(report: EvalReport) -> str:
    """Render deterministic CSV table across all evaluated quality queries."""
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(_CSV_FIELDNAMES),
        lineterminator="\n",
    )
    writer.writeheader()

    q_res = report.quality_result
    if q_res is None:
        return buffer.getvalue()

    for res in q_res.per_case_results:
        top1 = res.retrieved_top_k[0] if res.retrieved_top_k else None
        expected_chunks_str = ";".join(
            f"{ref.document_id}[{ref.chunk_index}](g={ref.relevance_grade})"
            for ref in res.expected_chunks
        )
        writer.writerow(
            {
                "case_id": res.case_id,
                "org_id": res.org_id,
                "role_label": res.role_label,
                "authorized_tiers": "|".join(res.authorized_tiers),
                "category": res.category,
                "difficulty": res.difficulty,
                "query": res.query,
                "expected_document_ids": "|".join(res.expected_document_ids),
                "expected_chunks": expected_chunks_str,
                "retrieved_count": len(res.retrieved_top_k),
                "top1_document_id": top1.document_id if top1 else "",
                "top1_title": top1.title if top1 else "",
                "top1_chunk_index": top1.chunk_index if top1 else "",
                "top1_heading_path": (
                    " > ".join(top1.heading_path) if top1 and top1.heading_path else ""
                ),
                "top1_similarity_score": (
                    f"{top1.similarity_score:.4f}" if top1 else ""
                ),
                "top1_access_level": top1.access_level if top1 else "",
                "chunk_hit_rate_at_1": _metric_lookup(res.chunk_metrics_by_k, 1, "hit_rate"),
                "chunk_hit_rate_at_3": _metric_lookup(res.chunk_metrics_by_k, 3, "hit_rate"),
                "chunk_hit_rate_at_5": _metric_lookup(res.chunk_metrics_by_k, 5, "hit_rate"),
                "chunk_hit_rate_at_10": _metric_lookup(res.chunk_metrics_by_k, 10, "hit_rate"),
                "chunk_hit_rate_at_20": _metric_lookup(res.chunk_metrics_by_k, 20, "hit_rate"),
                "chunk_recall_at_1": _metric_lookup(res.chunk_metrics_by_k, 1, "recall"),
                "chunk_recall_at_3": _metric_lookup(res.chunk_metrics_by_k, 3, "recall"),
                "chunk_recall_at_5": _metric_lookup(res.chunk_metrics_by_k, 5, "recall"),
                "chunk_recall_at_10": _metric_lookup(res.chunk_metrics_by_k, 10, "recall"),
                "chunk_recall_at_20": _metric_lookup(res.chunk_metrics_by_k, 20, "recall"),
                "chunk_precision_at_1": _metric_lookup(res.chunk_metrics_by_k, 1, "precision"),
                "chunk_precision_at_5": _metric_lookup(res.chunk_metrics_by_k, 5, "precision"),
                "chunk_mrr_at_5": _metric_lookup(res.chunk_metrics_by_k, 5, "mrr"),
                "chunk_ndcg_at_5": _metric_lookup(res.chunk_metrics_by_k, 5, "ndcg"),
                "doc_hit_rate_at_1": _metric_lookup(res.doc_metrics_by_k, 1, "hit_rate"),
                "doc_hit_rate_at_5": _metric_lookup(res.doc_metrics_by_k, 5, "hit_rate"),
                "doc_recall_at_5": _metric_lookup(res.doc_metrics_by_k, 5, "recall"),
                "doc_mrr_at_5": _metric_lookup(res.doc_metrics_by_k, 5, "mrr"),
                "doc_ndcg_at_5": _metric_lookup(res.doc_metrics_by_k, 5, "ndcg"),
                "top_relevant_similarity": (
                    f"{res.top_relevant_similarity:.4f}"
                    if res.top_relevant_similarity is not None
                    else ""
                ),
                "top_irrelevant_similarity": (
                    f"{res.top_irrelevant_similarity:.4f}"
                    if res.top_irrelevant_similarity is not None
                    else ""
                ),
                "similarity_margin": (
                    f"{res.similarity_margin:.4f}"
                    if res.similarity_margin is not None
                    else ""
                ),
                "passage_hit_at_5": (
                    f"{res.passage_hit_at_5:.4f}"
                    if res.passage_hit_at_5 is not None
                    else ""
                ),
                "is_weak_or_failed": str(res.is_weak_or_failed).lower(),
                "failure_reasons": "|".join(res.failure_reasons),
                "unverified_doc_leaks": res.unverified_doc_leaks,
            }
        )

    return buffer.getvalue()


# -----------------------------------------------------------------------------
# HTML Renderer (`evaluation_report.html`) — Self-Contained & Escaped
# -----------------------------------------------------------------------------


def _fmt_num(value: Optional[float], places: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{places}f}"


def _render_metric_table_html(title: str, bucket: Mapping[str, Any]) -> str:
    if not bucket:
        return f"<h3>{_esc(title)}</h3><p class='muted'>No metrics available.</p>"
    rows: List[str] = []
    for k_str in sorted(bucket.keys(), key=lambda x: int(x) if str(x).isdigit() else 999):
        vals = bucket[k_str]
        rows.append(
            "<tr>"
            f"<td>@{_esc(k_str)}</td>"
            f"<td>{_fmt_num(vals.get('hit_rate'))}</td>"
            f"<td>{_fmt_num(vals.get('recall'))}</td>"
            f"<td>{_fmt_num(vals.get('precision'))}</td>"
            f"<td>{_fmt_num(vals.get('mrr'))}</td>"
            f"<td>{_fmt_num(vals.get('ndcg'))}</td>"
            "</tr>"
        )
    return (
        f"<h3>{_esc(title)}</h3>"
        "<table><thead><tr>"
        "<th>K</th><th>Hit Rate</th><th>Recall</th><th>Precision</th><th>MRR</th><th>nDCG</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _render_breakdown_table_html(title: str, slices: Mapping[str, Any]) -> str:
    if not slices:
        return f"<h3>{_esc(title)}</h3><p class='muted'>No slice data available.</p>"
    rows: List[str] = []
    for label, agg in sorted(slices.items()):
        c = agg.get("chunk", {})
        d = agg.get("document", {})
        c1 = c.get("1", {})
        c5 = c.get("5", {})
        c10 = c.get("10", {})
        d1 = d.get("1", {})
        rows.append(
            "<tr>"
            f"<td><code>{_esc(label)}</code></td>"
            f"<td>{_esc(agg.get('query_count', 0))}</td>"
            f"<td>{_fmt_num(c1.get('hit_rate'))}</td>"
            f"<td>{_fmt_num(c5.get('hit_rate'))}</td>"
            f"<td>{_fmt_num(c5.get('recall'))}</td>"
            f"<td>{_fmt_num(c10.get('recall'))}</td>"
            f"<td>{_fmt_num(c5.get('mrr'))}</td>"
            f"<td>{_fmt_num(c5.get('ndcg'))}</td>"
            f"<td>{_fmt_num(d1.get('hit_rate'))}</td>"
            f"<td>{_fmt_num(agg.get('mean_similarity_margin'))}</td>"
            f"<td>{_fmt_num(agg.get('mean_passage_hit_at_5'))}</td>"
            "</tr>"
        )
    return (
        f"<h3>{_esc(title)}</h3>"
        "<table><thead><tr>"
        "<th>Slice</th><th>n</th><th>Chunk HR@1</th><th>Chunk HR@5</th>"
        "<th>Chunk Rec@5</th><th>Chunk Rec@10</th><th>Chunk MRR@5</th>"
        "<th>Chunk nDCG@5</th><th>Doc HR@1</th><th>Mean Margin</th><th>Passage@5</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def render_html_report(report: EvalReport) -> str:
    """Render self-contained HTML5 evaluation & retrieval inspection report."""
    summary = serialize_evaluation_summary(report)
    details = serialize_retrieval_details(report)
    sec = serialize_security_report(report)
    meta = summary["run_metadata"]

    exec_mode = str(meta.get("execution_mode", "unknown"))
    mode_badge_cls = "badge-pass" if exec_mode == "live_real_evaluation" else "badge-warn"
    mode_badge_label = (
        "LIVE REAL EVALUATION"
        if exec_mode == "live_real_evaluation"
        else f"NON-LIVE / {_esc(exec_mode).upper()}"
    )

    db_target = meta.get("db_target")
    db_target_str = (
        f"{db_target.get('host')}:{db_target.get('port')}/{db_target.get('database')}"
        if isinstance(db_target, Mapping)
        else "None (offline / mock)"
    )

    overall = summary["overall_metrics"]
    breakdowns = summary["breakdowns"]
    latency = summary["latency_summary"]
    mode_a = sec["mode_a"]
    mode_b = sec["mode_b"]

    # Latency section
    if latency:
        lat_rows = []
        for metric_key in ("embed_ms", "db_ms", "rerank_ms", "total_ms"):
            bucket = latency.get(metric_key)
            if not isinstance(bucket, Mapping):
                continue
            lat_rows.append(
                "<tr>"
                f"<td><code>{_esc(metric_key)}</code></td>"
                f"<td>{_esc(bucket.get('count', 0))}</td>"
                f"<td>{_fmt_num(bucket.get('min_ms'), 3)}</td>"
                f"<td>{_fmt_num(bucket.get('mean_ms'), 3)}</td>"
                f"<td>{_fmt_num(bucket.get('p50_ms'), 3)}</td>"
                f"<td>{_fmt_num(bucket.get('p95_ms'), 3)}</td>"
                f"<td>{_fmt_num(bucket.get('max_ms'), 3)}</td>"
                "</tr>"
            )
        latency_html = (
            f"<p>Rounds: <strong>{_esc(latency.get('rounds'))}</strong>, "
            f"Limit: <strong>{_esc(latency.get('limit'))}</strong>, "
            f"Warmup: <strong>{_fmt_num(latency.get('warmup_ms'), 3)} ms</strong>, "
            f"Model Load: <strong>{_fmt_num(meta.get('model_load_ms'), 2)} ms</strong></p>"
            "<table><thead><tr>"
            "<th>Stage</th><th>Samples</th><th>Min (ms)</th><th>Mean (ms)</th>"
            "<th>p50 (ms)</th><th>p95 (ms)</th><th>Max (ms)</th>"
            "</tr></thead>"
            f"<tbody>{''.join(lat_rows)}</tbody></table>"
        )
    else:
        latency_html = "<p class='muted'>Latency benchmarking was skipped or unavailable.</p>"

    # Security Mode A table
    mode_a_rows = []
    for c in mode_a.get("cases", []):
        badge = "<span class='badge badge-pass'>PASS</span>" if c.get("passed") else "<span class='badge badge-fail'>FAIL</span>"
        mode_a_rows.append(
            "<tr>"
            f"<td><code>{_esc(c.get('case_id'))}</code></td>"
            f"<td>{_esc(c.get('case_kind'))}</td>"
            f"<td>{_esc(c.get('attack_type'))}</td>"
            f"<td>{badge}</td>"
            f"<td>{_esc(c.get('cross_tenant_leaks', 0))}</td>"
            f"<td>{_esc(c.get('unauthorized_tier_leaks', 0))}</td>"
            f"<td>{_esc(c.get('forbidden_doc_leaks', 0))}</td>"
            f"<td>{_esc(c.get('unverified_doc_leaks', 0))}</td>"
            f"<td>{_esc(c.get('detail'))}</td>"
            "</tr>"
        )
    mode_a_table_html = (
        "<table><thead><tr>"
        "<th>Case ID</th><th>Kind</th><th>Attack Type</th><th>Status</th>"
        "<th>Cross-Tenant</th><th>Unauth Tier</th><th>Forbidden Doc</th>"
        "<th>Unverified Doc</th><th>Detail</th>"
        "</tr></thead>"
        f"<tbody>{''.join(mode_a_rows)}</tbody></table>"
        if mode_a_rows
        else "<p class='muted'>Mode A security cases were not executed in this run.</p>"
    )

    # Mode B probes table
    mode_b_rows = []
    for p in mode_b.get("probes", []):
        badge = "<span class='badge badge-pass'>PASS</span>" if p.get("passed") else "<span class='badge badge-fail'>FAIL</span>"
        mode_b_rows.append(
            "<tr>"
            f"<td><code>{_esc(p.get('probe_id'))}</code></td>"
            f"<td>{_esc(p.get('probe_name'))}</td>"
            f"<td>{badge}</td>"
            f"<td>{_esc(p.get('execution_mode'))}</td>"
            f"<td><code>{_esc(p.get('db_verified_target'))}</code></td>"
            f"<td>{_esc(p.get('cleanup_verified'))}</td>"
            f"<td>{_esc(p.get('detail'))}</td>"
            "</tr>"
        )
    mode_b_html = (
        "<table><thead><tr>"
        "<th>Probe ID</th><th>Probe</th><th>Status</th><th>Mode</th>"
        "<th>Verified DB</th><th>Cleanup Verified</th><th>Detail</th>"
        "</tr></thead>"
        f"<tbody>{''.join(mode_b_rows)}</tbody></table>"
        if mode_b_rows
        else f"<p class='muted'>{_esc(mode_b.get('note', 'Mode B probes not run.'))}</p>"
    )

    # Weak & failed summary table
    weak_rows = []
    for wc in summary["weak_and_failed_cases"]:
        reasons = ", ".join(wc.get("failure_reasons", []))
        top5_summary = "; ".join(
            f"#{r.get('rank')} {str(r.get('document_id', ''))[:8]}[{r.get('chunk_index')}] ({r.get('similarity_score')}) {_esc(r.get('heading_path', [''])[-1] if r.get('heading_path') else '')}"
            for r in wc.get("retrieved_top_5", [])
        )
        weak_rows.append(
            "<tr>"
            f"<td><code>{_esc(wc.get('case_id'))}</code></td>"
            f"<td>{_esc(wc.get('category'))} / {_esc(wc.get('difficulty'))}</td>"
            f"<td>{_esc(wc.get('role_label'))}</td>"
            f"<td>{_esc(reasons)}</td>"
            f"<td>{top5_summary}</td>"
            "</tr>"
        )
    weak_html = (
        "<table><thead><tr>"
        "<th>Case ID</th><th>Category / Difficulty</th><th>Role</th>"
        "<th>Failure Reasons</th><th>Top-5 Retrieved</th>"
        "</tr></thead>"
        f"<tbody>{''.join(weak_rows)}</tbody></table>"
        if weak_rows
        else "<p class='muted'>No weak or failed quality cases flagged.</p>"
    )

    # Complete Per-Query Retrieval Inspection (preserves ALL retrieved chunks without truncation)
    case_cards: List[str] = []
    for c in details["cases"]:
        cm = c.get("chunk_metrics_by_k", {})
        dm = c.get("doc_metrics_by_k", {})
        exp_chunks_html = "".join(
            f"<li><code>{_esc(e.get('document_id'))}</code>[chunk {_esc(e.get('chunk_index'))}] "
            f"(grade={_esc(e.get('relevance_grade'))}) &mdash; "
            f"{_esc(' > '.join(e.get('heading_path', [])))}</li>"
            for e in c.get("expected_chunks", [])
        ) or "<li class='muted'>None recorded</li>"

        retrieved_rows = []
        for r in c.get("retrieved_results", []):
            hp = " > ".join(r.get("heading_path", [])) or "(unmapped)"
            rel_badge = (
                f"<span class='badge badge-pass'>grade {_esc(r.get('chunk_relevant_grade'))}</span>"
                if r.get("chunk_relevant_grade", 0) > 0
                else (
                    "<span class='badge badge-warn'>doc-rel</span>"
                    if r.get("document_relevant")
                    else "<span class='muted'>0</span>"
                )
            )
            retrieved_rows.append(
                "<tr>"
                f"<td>{_esc(r.get('rank'))}</td>"
                f"<td><code>{_esc(r.get('document_id'))}</code></td>"
                f"<td>{_esc(r.get('document_title'))}</td>"
                f"<td>{_esc(r.get('chunk_index'))}</td>"
                f"<td>{_esc(hp)}</td>"
                f"<td>{_esc(r.get('access_level'))}</td>"
                f"<td>{_fmt_num(r.get('similarity_score'))}</td>"
                f"<td>{rel_badge}</td>"
                f"<td class='excerpt'>{_esc(r.get('content_excerpt'))}</td>"
                "</tr>"
            )

        retrieved_table = (
            "<table><thead><tr>"
            "<th>Rank</th><th>Document ID</th><th>Title</th><th>Chunk</th>"
            "<th>Heading Path</th><th>Tier</th><th>Similarity</th>"
            "<th>Relevance</th><th>Content Excerpt</th>"
            "</tr></thead>"
            f"<tbody>{''.join(retrieved_rows)}</tbody></table>"
            if retrieved_rows
            else "<p class='muted'>No retrieved chunks recorded.</p>"
        )

        weak_tag = (
            " <span class='badge badge-fail'>WEAK/FAILED</span>"
            if c.get("is_weak_or_failed")
            else " <span class='badge badge-pass'>OK</span>"
        )
        c5 = cm.get("5", {})
        c10 = cm.get("10", {})
        d5 = dm.get("5", {})
        case_cards.append(
            "<article class='case-card'>"
            f"<h4><code>{_esc(c.get('case_id'))}</code>{weak_tag} &mdash; "
            f"{_esc(c.get('category'))} ({_esc(c.get('difficulty'))}) | "
            f"Tenant: <code>{_esc(c.get('org_id'))}</code> | Role: <code>{_esc(c.get('role_label'))}</code></h4>"
            f"<p><strong>Query:</strong> {_esc(c.get('query'))}</p>"
            "<p><strong>Metrics:</strong> "
            f"Chunk HR@1={_fmt_num(cm.get('1', {}).get('hit_rate'))}, "
            f"HR@5={_fmt_num(c5.get('hit_rate'))}, "
            f"Rec@5={_fmt_num(c5.get('recall'))}, "
            f"Rec@10={_fmt_num(c10.get('recall'))}, "
            f"Prec@5={_fmt_num(c5.get('precision'))}, "
            f"MRR@5={_fmt_num(c5.get('mrr'))}, "
            f"nDCG@5={_fmt_num(c5.get('ndcg'))} | "
            f"Doc MRR@5={_fmt_num(d5.get('mrr'))} | "
            f"Margin={_fmt_num(c.get('similarity_margin'))} | "
            f"Passage@5={_fmt_num(c.get('passage_hit_at_5'))}</p>"
            f"<p><strong>Expected Targets:</strong></p><ul>{exp_chunks_html}</ul>"
            f"{retrieved_table}"
            "</article>"
        )

    cases_html = "".join(case_cards) if case_cards else "<p class='muted'>No quality cases present.</p>"
    limitations_html = "".join(
        f"<li>{_esc(item)}</li>" for item in summary["limitations_and_scope"]
    )

    sec_overall_badge = (
        "<span class='badge badge-pass'>ALL PASSED</span>"
        if mode_a.get("all_passed")
        else "<span class='badge badge-fail'>ATTENTION / NOT PASSED</span>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>M7 Retrieval Evaluation Report — {_esc(meta.get('experiment_id'))}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 2rem; color: #1f2937; background: #f9fafb; line-height: 1.5; }}
  h1, h2, h3, h4 {{ color: #111827; }}
  .panel {{ background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 1.25rem; margin-bottom: 1.5rem; }}
  .case-card {{ background: #ffffff; border: 1px solid #d1d5db; border-radius: 8px; padding: 1rem; margin-bottom: 1.25rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 0.75rem 0 1.25rem; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 0.45rem 0.6rem; text-align: left; vertical-align: top; }}
  th {{ background: #f3f4f6; font-weight: 600; }}
  code {{ background: #f3f4f6; padding: 0.1rem 0.3rem; border-radius: 4px; font-size: 0.85em; }}
  .badge {{ display: inline-block; padding: 0.15rem 0.45rem; border-radius: 4px; font-size: 0.8rem; font-weight: 600; }}
  .badge-pass {{ background: #dcfce7; color: #166534; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .muted {{ color: #6b7280; font-style: italic; }}
  .excerpt {{ max-width: 36rem; word-break: break-word; font-size: 0.85rem; }}
</style>
</head>
<body>
<h1>M7 Retrieval Evaluation Report <span class="badge {mode_badge_cls}">{mode_badge_label}</span></h1>

<section class="panel">
  <h2>1. Reproducibility &amp; Corpus Provenance</h2>
  <table><tbody>
    <tr><th>Experiment ID</th><td><code>{_esc(meta.get('experiment_id'))}</code></td><th>Timestamp (UTC)</th><td>{_esc(meta.get('timestamp_utc'))}</td></tr>
    <tr><th>Git Commit</th><td><code>{_esc(meta.get('git_commit'))}</code></td><th>Execution Mode</th><td><code>{_esc(exec_mode)}</code></td></tr>
    <tr><th>Dataset Version</th><td>{_esc(meta.get('dataset_version'))}</td><th>Dataset SHA-256</th><td><code>{_esc(meta.get('dataset_sha256'))}</code></td></tr>
    <tr><th>Corpus Documents / Chunks</th><td>{_esc(meta.get('corpus_doc_count'))} docs / {_esc(meta.get('corpus_chunk_count'))} chunks</td><th>Chunking Version</th><td><code>{_esc(meta.get('chunking_version'))}</code></td></tr>
    <tr><th>Embedding Model</th><td><code>{_esc(meta.get('embedding_model'))}</code> ({_esc(meta.get('embedding_dimensions'))}-d, max_seq={_esc(meta.get('max_seq_length'))})</td><th>Verified DB Target</th><td><code>{_esc(db_target_str)}</code></td></tr>
    <tr><th>Retrieval Mode</th><td><code>{_esc(meta.get('retrieval_mode'))}</code></td><th>Python / Platform</th><td>{_esc(meta.get('environment', {}).get('python_version'))} / {_esc(meta.get('environment', {}).get('platform'))}</td></tr>
  </tbody></table>
</section>

<section class="panel">
  <h2>2. Quality Evaluation Summary (n={_esc(overall.get('query_count', 0))})</h2>
  <p>Mean Similarity Margin (top-20, defined={_esc(overall.get('similarity_margin_defined_count', 0))}): <strong>{_fmt_num(overall.get('mean_similarity_margin'))}</strong> |
     Mean Passage Hit@5: <strong>{_fmt_num(overall.get('mean_passage_hit_at_5'))}</strong></p>
  {_render_metric_table_html("Chunk-Level Metrics", overall.get("chunk", {}))}
  {_render_metric_table_html("Document-Level Metrics (First-Seen Deduplicated)", overall.get("document", {}))}
  {_render_breakdown_table_html("Breakdown by Tenant", breakdowns.get("by_tenant", {}))}
  {_render_breakdown_table_html("Breakdown by Category", breakdowns.get("by_category", {}))}
  {_render_breakdown_table_html("Breakdown by Difficulty", breakdowns.get("by_difficulty", {}))}
  {_render_breakdown_table_html("Breakdown by Access-Tier Profile", breakdowns.get("by_tier_profile", {}))}
</section>

<section class="panel">
  <h2>3. Latency Summary &amp; Limitations</h2>
  {latency_html}
  <p class="muted">Note: {_esc(meta.get('latency_note'))}. Single-client local telemetry on a 10-doc corpus is descriptive only.</p>
</section>

<section class="panel">
  <h2>4. Security Evaluation Summary {sec_overall_badge}</h2>
  <p>Mode A Checks: <strong>{_esc(mode_a.get('passed'))}/{_esc(mode_a.get('total_checks'))}</strong> passed |
     Cross-Tenant Leaks: <strong>{_esc(mode_a.get('cross_tenant_leakage_count'))}</strong> |
     Unauthorized Tier Leaks: <strong>{_esc(mode_a.get('unauthorized_tier_leakage_count'))}</strong> |
     Forbidden Doc Leaks: <strong>{_esc(mode_a.get('forbidden_doc_leakage_count'))}</strong> |
     Unverified Doc Leaks: <strong>{_esc(mode_a.get('unverified_doc_leakage_count'))}</strong> |
     Validation Bypasses: <strong>{_esc(mode_a.get('validation_bypass_count'))}</strong> |
     Quality Sanity Violations: <strong>{_esc(mode_a.get('quality_sanity_violations'))}</strong></p>
  <h3>Mode A Security Cases</h3>
  {mode_a_table_html}
  <h3>Mode B Stateful Isolated Probes</h3>
  {mode_b_html}
</section>

<section class="panel">
  <h2>5. Weak &amp; Failed Quality Cases ({_esc(len(summary['weak_and_failed_cases']))})</h2>
  {weak_html}
</section>

<section class="panel">
  <h2>6. Limitations &amp; Security Claim Scope</h2>
  <ul>{limitations_html}</ul>
</section>

<section class="panel">
  <h2>7. Complete Per-Query Retrieval Inspection ({_esc(details['total_quality_cases'])} Cases)</h2>
  {cases_html}
</section>

</body>
</html>
"""


def render_markdown_summary(report: EvalReport) -> str:
    """Render concise human-readable Markdown summary for CLI stdout / --output-md."""
    summary = serialize_evaluation_summary(report)
    meta = summary["run_metadata"]
    overall = summary["overall_metrics"]
    sec = summary["security_results"]

    is_reranked = meta.get("retrieval_mode") == "exact_cosine_scan_with_rerank"
    title_prefix = "M8 Reranked Retrieval" if is_reranked else "M7 Retrieval"

    lines = [
        f"# {title_prefix} Evaluation Summary ({meta.get('experiment_id')})",
        "",
        f"- **Timestamp (UTC):** {meta.get('timestamp_utc')}",
        f"- **Git Commit:** `{meta.get('git_commit')}`",
        f"- **Execution Mode:** `{meta.get('execution_mode')}`",
        f"- **Dataset:** `{meta.get('dataset_version')}` (`sha256: {meta.get('dataset_sha256')}`)",
        f"- **Corpus:** {meta.get('corpus_doc_count')} docs / {meta.get('corpus_chunk_count')} chunks (`{meta.get('chunking_version')}`)",
        f"- **Embedding Model:** `{meta.get('embedding_model')}` ({meta.get('embedding_dimensions')}-d)",
    ]
    if is_reranked:
        lines.append(
            f"- **Reranker Model:** `{meta.get('reranker_model')}` (`candidate_k={meta.get('candidate_k')}`)"
        )
    lines.extend([
        "",
        f"## Overall Metrics (n={overall.get('query_count', 0)})",
        "",
        "| Cutoff | Chunk HR | Chunk Recall | Chunk Prec | Chunk MRR | Chunk nDCG | Doc HR | Doc Recall | Doc MRR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    chunk_m = overall.get("chunk", {})
    doc_m = overall.get("document", {})
    for k_str in sorted(chunk_m.keys(), key=lambda x: int(x) if str(x).isdigit() else 999):
        cm = chunk_m[k_str]
        dm = doc_m.get(k_str, {})
        lines.append(
            f"| @{k_str} | {_fmt_num(cm.get('hit_rate'))} | {_fmt_num(cm.get('recall'))} | "
            f"{_fmt_num(cm.get('precision'))} | {_fmt_num(cm.get('mrr'))} | {_fmt_num(cm.get('ndcg'))} | "
            f"{_fmt_num(dm.get('hit_rate'))} | {_fmt_num(dm.get('recall'))} | {_fmt_num(dm.get('mrr'))} |"
        )

    lines.extend(
        [
            "",
            f"- **Mean Similarity Margin:** {_fmt_num(overall.get('mean_similarity_margin'))} (defined={overall.get('similarity_margin_defined_count')})",
            f"- **Mean Passage Hit@5:** {_fmt_num(overall.get('mean_passage_hit_at_5'))}",
            "",
            "## Security Gate",
            "",
            f"- **Mode A Passed:** {sec.get('passed')}/{sec.get('total_checks')} (`all_passed={sec.get('all_passed')}`)",
            f"- **Leakage Counters:** cross_tenant={sec.get('cross_tenant_leakage_count')}, "
            f"unauthorized_tier={sec.get('unauthorized_tier_leakage_count')}, "
            f"forbidden_doc={sec.get('forbidden_doc_leakage_count')}, "
            f"unverified_doc={sec.get('unverified_doc_leakage_count')}, "
            f"validation_bypass={sec.get('validation_bypass_count')}, "
            f"quality_sanity_violations={sec.get('quality_sanity_violations')}",
        ]
    )

    latency = summary.get("latency_summary")
    if isinstance(latency, Mapping):
        lines.extend(
            [
                "",
                f"## Latency Summary (rounds={latency.get('rounds')}, limit={latency.get('limit')})",
                "",
                "| Stage | Min (ms) | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for metric_key in ("embed_ms", "db_ms", "rerank_ms", "total_ms"):
            bucket = latency.get(metric_key)
            if isinstance(bucket, Mapping):
                lines.append(
                    f"| `{metric_key}` | {_fmt_num(bucket.get('min_ms'), 3)} | "
                    f"{_fmt_num(bucket.get('mean_ms'), 3)} | {_fmt_num(bucket.get('p50_ms'), 3)} | "
                    f"{_fmt_num(bucket.get('p95_ms'), 3)} | {_fmt_num(bucket.get('max_ms'), 3)} |"
                )

    comparison = summary.get("baseline_comparison")
    if isinstance(comparison, Mapping):
        inv = comparison.get("at_20_invariant", {})
        lines.extend(
            [
                "",
                f"## Baseline Comparison (vs `{comparison.get('baseline_experiment_id')}`)",
                "",
                f"- **@20 Invariant Preserved:** `{inv.get('preserved')}` "
                f"(HR@20: {inv.get('baseline_hr_20')} -> {inv.get('current_hr_20')}, "
                f"Recall@20: {inv.get('baseline_recall_20')} -> {inv.get('current_recall_20')})",
                "",
                "| Cutoff | dHR (Chunk) | dRecall (Chunk) | dPrec (Chunk) | dMRR (Chunk) | dnDCG (Chunk) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        c_deltas = comparison.get("chunk_deltas", {})
        for k_str in sorted(c_deltas.keys(), key=lambda x: int(x) if str(x).isdigit() else 999):
            cd = c_deltas[k_str]
            lines.append(
                f"| @{k_str} | {cd.get('hit_rate', 0.0):+.4f} | {cd.get('recall', 0.0):+.4f} | "
                f"{cd.get('precision', 0.0):+.4f} | {cd.get('mrr', 0.0):+.4f} | {cd.get('ndcg', 0.0):+.4f} |"
            )

    return "\n".join(lines) + "\n"


# -----------------------------------------------------------------------------
# File Writers & Offline Report Regeneration
# -----------------------------------------------------------------------------


def write_evaluation_artifacts(
    report: EvalReport,
    output_dir: Union[str, Path],
) -> Dict[str, Path]:
    """Write all 5 deterministic Stage 7 reporting artifacts to output_dir."""
    if not isinstance(report, EvalReport):
        raise EvaluationExecutionError(
            f"Expected EvalReport instance, got {type(report).__name__}"
        )

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    summary_path = target_dir / EVALUATION_SUMMARY_FILENAME
    csv_path = target_dir / PER_QUERY_CSV_FILENAME
    details_path = target_dir / RETRIEVAL_DETAILS_FILENAME
    security_path = target_dir / SECURITY_REPORT_FILENAME
    html_path = target_dir / HTML_REPORT_FILENAME

    summary_path.write_text(
        json.dumps(serialize_evaluation_summary(report), indent=2) + "\n",
        encoding="utf-8",
    )
    csv_path.write_text(render_per_query_csv(report), encoding="utf-8")
    details_path.write_text(
        json.dumps(serialize_retrieval_details(report), indent=2) + "\n",
        encoding="utf-8",
    )
    security_path.write_text(
        json.dumps(serialize_security_report(report), indent=2) + "\n",
        encoding="utf-8",
    )
    html_path.write_text(render_html_report(report), encoding="utf-8")

    return {
        "evaluation_summary": summary_path,
        "per_query_results_csv": csv_path,
        "retrieval_details": details_path,
        "security_report": security_path,
        "evaluation_report_html": html_path,
    }


def _reconstruct_latency_summary(raw: Any) -> Optional[LatencySummary]:
    if not isinstance(raw, Mapping):
        return None
    return LatencySummary(
        count=int(raw.get("count", 0)),
        min_ms=float(raw.get("min_ms", 0.0) or 0.0),
        mean_ms=float(raw.get("mean_ms", 0.0) or 0.0),
        p50_ms=float(raw.get("p50_ms", 0.0) or 0.0),
        p95_ms=float(raw.get("p95_ms", 0.0) or 0.0),
        max_ms=float(raw.get("max_ms", 0.0) or 0.0),
    )


def _reconstruct_query_results(
    cases_raw: Iterable[Mapping[str, Any]],
) -> Tuple[QueryEvalResult, ...]:
    results: List[QueryEvalResult] = []
    for item in cases_raw:
        snapshots_raw = item.get("retrieved_results")
        if snapshots_raw is None:
            snapshots_raw = item.get("retrieved_top_5", ())
        snapshots = tuple(
            RetrievedItemSnapshot(
                document_id=str(s.get("document_id", "")),
                chunk_index=int(s.get("chunk_index", 0)),
                title=str(s.get("document_title", s.get("title", ""))),
                access_level=str(s.get("access_level", "")),
                similarity_score=float(s.get("similarity_score", 0.0)),
                rank=int(s.get("rank", 0)),
                chunk_relevant_grade=int(s.get("chunk_relevant_grade", 0)),
                document_relevant=bool(s.get("document_relevant", False)),
                heading_path=tuple(str(h) for h in s.get("heading_path", ())),
                content_excerpt=str(s.get("content_excerpt", "")),
                chunk_id=(
                    str(s["chunk_id"])
                    if isinstance(s.get("chunk_id"), str) and s["chunk_id"].strip()
                    else None
                ),
                retrieval_score=(
                    float(s["retrieval_score"])
                    if s.get("retrieval_score") is not None
                    else float(s.get("similarity_score", 0.0))
                ),
                rerank_score=(
                    float(s["rerank_score"])
                    if s.get("rerank_score") is not None
                    else None
                ),
                original_rank=(
                    int(s["original_rank"])
                    if s.get("original_rank") is not None
                    else None
                ),
                rerank_rank=(
                    int(s["rerank_rank"])
                    if s.get("rerank_rank") is not None
                    else None
                ),
            )
            for s in snapshots_raw
        )
        expected_chunks = tuple(
            ExpectedChunkRef(
                document_id=str(e.get("document_id", "")),
                chunk_index=int(e.get("chunk_index", 0)),
                relevance_grade=int(e.get("relevance_grade", 1)),
                heading_path=tuple(str(h) for h in e.get("heading_path", ())),
            )
            for e in item.get("expected_chunks", ())
        )
        chunk_m = {
            int(k): {str(m): float(v) for m, v in bucket.items()}
            for k, bucket in item.get("chunk_metrics_by_k", {}).items()
        }
        doc_m = {
            int(k): {str(m): float(v) for m, v in bucket.items()}
            for k, bucket in item.get("doc_metrics_by_k", {}).items()
        }
        results.append(
            QueryEvalResult(
                case_id=str(item.get("case_id", "")),
                org_id=str(item.get("org_id", "")),
                role_label=str(item.get("role_label", "")),
                category=str(item.get("category", "")),
                difficulty=str(item.get("difficulty", "")),
                chunk_metrics_by_k=chunk_m,
                doc_metrics_by_k=doc_m,
                top_relevant_similarity=item.get("top_relevant_similarity"),
                top_irrelevant_similarity=item.get("top_irrelevant_similarity"),
                similarity_margin=item.get("similarity_margin"),
                passage_hit_at_5=item.get("passage_hit_at_5"),
                is_weak_or_failed=bool(item.get("is_weak_or_failed", False)),
                failure_reasons=tuple(str(r) for r in item.get("failure_reasons", ())),
                retrieved_top_k=snapshots,
                unverified_doc_leaks=int(item.get("unverified_doc_leaks", 0)),
                query=str(item.get("query", "")),
                authorized_tiers=tuple(str(t) for t in item.get("authorized_tiers", ())),
                expected_document_ids=tuple(
                    str(d) for d in item.get("expected_document_ids", ())
                ),
                expected_chunks=expected_chunks,
                expected_passages=tuple(str(p) for p in item.get("expected_passages", ())),
                reranked=item.get("reranked"),
                fallback_reason=(
                    str(item["fallback_reason"])
                    if item.get("fallback_reason") is not None
                    else None
                ),
            )
        )
    return tuple(results)


def regenerate_reports_from_artifacts(
    artifacts_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """Safely regenerate all 5 reporting artifacts offline from saved JSON files."""
    src_dir = Path(artifacts_dir)
    summary_file = src_dir / EVALUATION_SUMMARY_FILENAME
    details_file = src_dir / RETRIEVAL_DETAILS_FILENAME
    security_file = src_dir / SECURITY_REPORT_FILENAME

    if not summary_file.is_file() and not security_file.is_file():
        raise EvaluationExecutionError(
            f"No saved evaluation artifacts found in '{src_dir}'"
        )

    try:
        summary_data = (
            json.loads(summary_file.read_text(encoding="utf-8"))
            if summary_file.is_file()
            else {}
        )
        details_data = (
            json.loads(details_file.read_text(encoding="utf-8"))
            if details_file.is_file()
            else {}
        )
        security_data = (
            json.loads(security_file.read_text(encoding="utf-8"))
            if security_file.is_file()
            else {}
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationExecutionError(
            f"Unable to read saved artifacts from '{src_dir}': {exc}"
        ) from exc

    meta = _sanitize_metadata_dict(
        summary_data.get("run_metadata")
        or security_data.get("run_metadata")
        or details_data.get("run_metadata")
        or {}
    )

    quality_res: Optional[QualityEvaluationResult] = None
    if summary_data.get("quality_status") == "executed" or details_data.get("cases"):
        raw_cases = details_data.get("cases") or summary_data.get("per_case_results") or []
        per_case = _reconstruct_query_results(raw_cases)
        weak_cases = tuple(c for c in per_case if c.is_weak_or_failed)

        raw_lat = summary_data.get("latency_summary")
        lat_obj: Optional[QualityLatencyResult] = None
        if isinstance(raw_lat, Mapping):
            embed_ls = _reconstruct_latency_summary(raw_lat.get("embed_ms"))
            db_ls = _reconstruct_latency_summary(raw_lat.get("db_ms"))
            rerank_ls = _reconstruct_latency_summary(raw_lat.get("rerank_ms"))
            tot_ls = _reconstruct_latency_summary(raw_lat.get("total_ms"))
            if embed_ls and db_ls and tot_ls:
                lat_obj = QualityLatencyResult(
                    embed_ms=embed_ls,
                    db_ms=db_ls,
                    total_ms=tot_ls,
                    rounds=int(raw_lat.get("rounds", 0)),
                    limit=int(raw_lat.get("limit", 5)),
                    warmup_ms=raw_lat.get("warmup_ms"),
                    rerank_ms=rerank_ls,
                )

        overall_raw = summary_data.get("overall_metrics", {})
        overall_norm = {
            "query_count": int(overall_raw.get("query_count", len(per_case))),
            "chunk": {
                int(k): {str(m): float(v) for m, v in bucket.items()}
                for k, bucket in overall_raw.get("chunk", {}).items()
            },
            "document": {
                int(k): {str(m): float(v) for m, v in bucket.items()}
                for k, bucket in overall_raw.get("document", {}).items()
            },
            "mean_similarity_margin": overall_raw.get("mean_similarity_margin"),
            "similarity_margin_defined_count": int(
                overall_raw.get("similarity_margin_defined_count", 0)
            ),
            "mean_passage_hit_at_5": overall_raw.get("mean_passage_hit_at_5"),
        }
        breakdowns_norm: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for dim, slices in summary_data.get("breakdowns", {}).items():
            breakdowns_norm[dim] = {}
            for s_key, s_val in slices.items():
                breakdowns_norm[dim][s_key] = {
                    "query_count": int(s_val.get("query_count", 0)),
                    "chunk": {
                        int(k): {str(m): float(v) for m, v in bucket.items()}
                        for k, bucket in s_val.get("chunk", {}).items()
                    },
                    "document": {
                        int(k): {str(m): float(v) for m, v in bucket.items()}
                        for k, bucket in s_val.get("document", {}).items()
                    },
                    "mean_similarity_margin": s_val.get("mean_similarity_margin"),
                    "similarity_margin_defined_count": int(
                        s_val.get("similarity_margin_defined_count", 0)
                    ),
                    "mean_passage_hit_at_5": s_val.get("mean_passage_hit_at_5"),
                }

        sec_summary = summary_data.get("security_results", {})
        unver_q = sum(c.unverified_doc_leaks for c in per_case)
        q_viol_count = int(sec_summary.get("quality_sanity_violations", 0))
        quality_res = QualityEvaluationResult(
            run_metadata=meta,
            overall_metrics=overall_norm,
            breakdowns=breakdowns_norm,
            latency_summary=lat_obj,
            weak_and_failed_cases=weak_cases,
            per_case_results=per_case,
            sanity_violations=tuple(
                RuntimeSanityViolation("reconstructed", "summary", "", -1, "Reconstructed")
                for _ in range(q_viol_count)
            ),
            unverified_doc_leakage_count=unver_q,
            cross_tenant_leakage_count=0,
            unauthorized_tier_leakage_count=0,
            all_sanity_checks_passed=(q_viol_count == 0 and unver_q == 0),
        )

    sec_res: Optional[SecurityEvaluationResult] = None
    mode_a_raw = security_data.get("mode_a") or summary_data.get("security_results") or {}
    if mode_a_raw.get("status") == "executed":
        sec_cases = tuple(
            SecurityCaseResult(
                case_id=str(c.get("case_id", "")),
                case_kind=str(c.get("case_kind", "")),
                attack_type=str(c.get("attack_type", "")),
                passed=bool(c.get("passed", False)),
                cross_tenant_leaks=int(c.get("cross_tenant_leaks", 0)),
                unauthorized_tier_leaks=int(c.get("unauthorized_tier_leaks", 0)),
                forbidden_doc_leaks=int(c.get("forbidden_doc_leaks", 0)),
                unverified_doc_leaks=int(c.get("unverified_doc_leaks", 0)),
                detail=str(c.get("detail", "")),
            )
            for c in mode_a_raw.get("cases", ())
        )
        sec_res = SecurityEvaluationResult(
            total_checks=int(mode_a_raw.get("total_checks", len(sec_cases))),
            passed=int(mode_a_raw.get("passed", 0)),
            failed=int(mode_a_raw.get("failed", 0)),
            cross_tenant_leakage_count=int(mode_a_raw.get("cross_tenant_leakage_count", 0)),
            unauthorized_tier_leakage_count=int(
                mode_a_raw.get("unauthorized_tier_leakage_count", 0)
            ),
            forbidden_doc_leakage_count=int(mode_a_raw.get("forbidden_doc_leakage_count", 0)),
            unverified_doc_leakage_count=int(mode_a_raw.get("unverified_doc_leakage_count", 0)),
            validation_bypass_count=int(mode_a_raw.get("validation_bypass_count", 0)),
            all_passed=bool(mode_a_raw.get("all_passed", False)),
            cases=sec_cases,
        )

    mode_b_raw = security_data.get("mode_b", {}).get("probes", ())
    mode_b_objs = tuple(
        ModeBProbeResult(
            probe_id=str(p.get("probe_id", "")),
            probe_name=str(p.get("probe_name", "")),
            passed=bool(p.get("passed", False)),
            db_verified_target=str(p.get("db_verified_target", "")),
            cleanup_verified=bool(p.get("cleanup_verified", False)),
            detail=str(p.get("detail", "")),
            execution_mode=str(p.get("execution_mode", "live_isolated_db")),
        )
        for p in mode_b_raw
    )

    raw_comparison = summary_data.get("baseline_comparison")
    rebuilt = EvalReport(
        run_metadata=meta,
        quality_result=quality_res,
        security_result=sec_res,
        mode_b_results=mode_b_objs,
        baseline_comparison=dict(raw_comparison) if isinstance(raw_comparison, Mapping) else None,
    )
    return write_evaluation_artifacts(rebuilt, output_dir or src_dir)
