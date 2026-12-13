"""Offline HTML generator for the Retrieval & Reranking Inspection Report.

Reads saved baseline & reranked evaluation artifacts (plus optional CorpusManifest,
EvalDataset, and security_report.json) without executing retrieval/reranking or
mutating databases or baseline files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from src.rag.evaluation.dataset import load_corpus_manifest
from src.rag.evaluation.models import CorpusChunkMeta, CorpusDocumentMeta, CorpusManifest, EvalDataset

DEFAULT_M7_DIR = Path("eval/reports/m7_baseline")
DEFAULT_M8_DIR = Path("eval/reports/m8_reranked")
DEFAULT_DATA_DIR = Path("data/raw")
DEFAULT_OUTPUT_HTML = DEFAULT_M8_DIR / "reranking_inspection.html"
DEFAULT_REPORT_TITLE = "Retrieval & Reranking Inspection Report"

_M7_B2B_CORPUS_LABELS: Dict[str, str] = {
    "11111111-1111-4111-8111-111111111111": "Org A — Nexora Cloud",
    "22222222-2222-4222-8222-222222222222": "Org B — VertexFlow Solutions",
}


def _resolve_tenant_labels(
    *,
    cases: Sequence[Mapping[str, Any]],
    manifest: Optional[CorpusManifest],
    dataset: Optional[EvalDataset],
    baseline_meta: Mapping[str, Any],
    reranked_meta: Mapping[str, Any],
    explicit_labels: Optional[Mapping[str, str]],
) -> Dict[str, str]:
    """Resolve readable tenant labels dynamically from explicit map, dataset, or manifest."""
    if explicit_labels is not None:
        return {str(k): str(v) for k, v in explicit_labels.items()}

    corpus_name = (
        dataset.corpus_name
        if dataset is not None
        else str(reranked_meta.get("corpus_name") or baseline_meta.get("corpus_name") or "")
    )
    exp_id = str(reranked_meta.get("experiment_id") or "")
    base_id = str(baseline_meta.get("experiment_id") or "")

    if corpus_name == "b2b_support_kb_raw_v1" or (
        exp_id.startswith("m8-") and base_id.startswith("m7-")
    ):
        return dict(_M7_B2B_CORPUS_LABELS)

    org_ids: List[str] = []
    seen = set()
    for c in cases:
        oid = str(c.get("org_id", "")).strip()
        if oid and oid not in seen:
            seen.add(oid)
            org_ids.append(oid)
    if manifest is not None:
        for doc in sorted(manifest.documents.values(), key=lambda d: (d.org_id, d.document_id)):
            if doc.org_id not in seen:
                seen.add(doc.org_id)
                org_ids.append(doc.org_id)

    labels: Dict[str, str] = {}
    for idx, oid in enumerate(sorted(org_ids)):
        suffix = chr(ord("A") + idx) if idx < 26 else str(idx + 1)
        if oid.startswith("11111111-1111-4111-"):
            labels[oid] = f"Org A ({oid[:8]})"
        elif oid.startswith("22222222-2222-4222-"):
            labels[oid] = f"Org B ({oid[:8]})"
        else:
            labels[oid] = f"Org {suffix} ({oid[:8]})"
    return labels


def _resolve_manifest(
    *,
    manifest: Optional[CorpusManifest],
    data_dir: Optional[Union[str, Path]],
    base_cases: Sequence[Mapping[str, Any]],
    rr_cases: Sequence[Mapping[str, Any]],
) -> CorpusManifest:
    """Resolve CorpusManifest from explicit arg, Markdown data_dir, or saved JSON artifacts."""
    if manifest is not None:
        return manifest

    if data_dir is not None:
        dir_path = Path(data_dir)
        if dir_path.is_dir() and any(dir_path.rglob("*.md")):
            return load_corpus_manifest(dir_path)

    # Reconstruct lightweight manifest from retrieval_details.json snapshots when no MD corpus exists
    docs: Dict[str, CorpusDocumentMeta] = {}
    chunks: Dict[Tuple[str, int], CorpusChunkMeta] = {}
    doc_max_idx: Dict[str, int] = {}

    for case_list in (base_cases, rr_cases):
        for case in case_list:
            org_id = str(case.get("org_id", ""))
            for item in case.get("retrieved_results") or case.get("retrieved_top_5") or ():
                doc_id = str(item.get("document_id", ""))
                c_idx = int(item.get("chunk_index", 0))
                title = str(item.get("document_title", item.get("title", doc_id)))
                tier = str(item.get("access_level", "public"))
                hp = tuple(str(h) for h in item.get("heading_path", ()))
                excerpt = str(item.get("content_excerpt", ""))
                key = (doc_id, c_idx)
                if doc_id and key not in chunks:
                    chunks[key] = CorpusChunkMeta(
                        document_id=doc_id,
                        chunk_index=c_idx,
                        org_id=org_id,
                        access_level=tier,
                        title=title,
                        heading_path=hp,
                        content=excerpt,
                    )
                if doc_id:
                    doc_max_idx[doc_id] = max(doc_max_idx.get(doc_id, -1), c_idx)
                    if doc_id not in docs:
                        docs[doc_id] = CorpusDocumentMeta(
                            document_id=doc_id,
                            org_id=org_id,
                            access_level=tier,
                            title=title,
                            chunk_count=c_idx + 1,
                        )
            for exp_doc_id in case.get("expected_document_ids", ()):
                doc_id = str(exp_doc_id)
                if doc_id and doc_id not in docs:
                    exp_tiers = case.get("expected_access_levels") or case.get("authorized_tiers") or ["public"]
                    docs[doc_id] = CorpusDocumentMeta(
                        document_id=doc_id,
                        org_id=org_id,
                        access_level=str(exp_tiers[0]),
                        title=doc_id,
                        chunk_count=1,
                    )

    for doc_id, max_idx in doc_max_idx.items():
        d = docs[doc_id]
        docs[doc_id] = CorpusDocumentMeta(
            document_id=d.document_id,
            org_id=d.org_id,
            access_level=d.access_level,
            title=d.title,
            chunk_count=max(d.chunk_count, max_idx + 1),
        )

    return CorpusManifest(documents=docs, chunks=chunks)


def _metric_at_k(metrics_map: Mapping[str, Any], k: int, metric: str) -> Optional[float]:
    bucket = metrics_map.get(str(k))
    if not isinstance(bucket, Mapping):
        bucket = metrics_map.get(k)  # type: ignore[arg-type]
    if not isinstance(bucket, Mapping):
        return None
    val = bucket.get(metric)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _select_primary_k(chunk_metrics: Mapping[str, Any]) -> int:
    for candidate in (5, 3, 1):
        if str(candidate) in chunk_metrics or candidate in chunk_metrics:
            return candidate
    numeric = sorted(
        int(k) for k in chunk_metrics.keys() if str(k).isdigit()
    )
    return numeric[0] if numeric else 5


def _infer_stage_labels(
    baseline_meta: Mapping[str, Any],
    reranked_meta: Mapping[str, Any],
) -> Tuple[str, str]:
    """Derive concise display tags for baseline vs reranked runs from metadata."""
    base_exp = str(baseline_meta.get("experiment_id") or "")
    rr_exp = str(reranked_meta.get("experiment_id") or "")
    base_tag = "M7" if base_exp.lower().startswith("m7") else "Baseline"
    rr_tag = "M8" if rr_exp.lower().startswith("m8") else "Reranked"
    return base_tag, rr_tag


def classify_verdict(
    *,
    c7: Mapping[str, Any],
    c8: Mapping[str, Any],
    exp_transitions: Sequence[Mapping[str, Any]],
    top_cutoff: int = 5,
) -> Tuple[str, str]:
    """Deterministically classify each query from baseline vs reranked evaluation metrics."""
    base_cm = c7.get("chunk_metrics_by_k", {})
    rr_cm = c8.get("chunk_metrics_by_k", {})
    k_main = _select_primary_k(rr_cm)

    b_hr1 = _metric_at_k(base_cm, 1, "hit_rate") or 0.0
    r_hr1 = _metric_at_k(rr_cm, 1, "hit_rate") or 0.0
    b_rec = _metric_at_k(base_cm, k_main, "recall") or 0.0
    r_rec = _metric_at_k(rr_cm, k_main, "recall") or 0.0
    b_mrr = _metric_at_k(base_cm, k_main, "mrr") or 0.0
    r_mrr = _metric_at_k(rr_cm, k_main, "mrr") or 0.0
    b_ndcg = _metric_at_k(base_cm, k_main, "ndcg") or 0.0
    r_ndcg = _metric_at_k(rr_cm, k_main, "ndcg") or 0.0

    d_hr1 = round(r_hr1 - b_hr1, 4)
    d_rec = round(r_rec - b_rec, 4)
    d_mrr = round(r_mrr - b_mrr, 4)
    d_ndcg = round(r_ndcg - b_ndcg, 4)

    dropped_from_topk = [
        t
        for t in exp_transitions
        if (t["orig_rank"] or 999) <= top_cutoff and (t["new_rank"] or 999) > top_cutoff
    ]
    rescued_into_topk = [
        t
        for t in exp_transitions
        if (t["orig_rank"] or 999) > top_cutoff and (t["new_rank"] or 999) <= top_cutoff
    ]
    all_missed_stage1 = bool(exp_transitions) and all(
        t["orig_rank"] is None for t in exp_transitions
    )

    if all_missed_stage1:
        return (
            "Needs Manual Review",
            "Missing from Stage-1 candidate pool (Stage-1 coverage miss; reranking only reorders existing candidates and cannot retrieve new chunks).",
        )

    if dropped_from_topk and (d_mrr > 0 or d_hr1 > 0):
        dropped_desc = ", ".join(
            f"chunk #{t['chunk_index']} ({t['orig_rank']}->{t['new_rank']})"
            for t in dropped_from_topk
        )
        return (
            "Needs Manual Review",
            f"Mixed result: MRR@{k_main} improved ({d_mrr:+.4f}), but expected {dropped_desc} "
            f"dropped out of Final Top-{top_cutoff} (Recall@{k_main} {d_rec:+.4f}, nDCG@{k_main} {d_ndcg:+.4f}).",
        )

    if d_rec < 0 or d_hr1 < 0 or d_mrr < 0:
        if d_rec == 0 and d_mrr == 0 and d_hr1 == 0 and d_ndcg < 0:
            return (
                "Needs Manual Review",
                f"Both expected chunks remained in Top-{top_cutoff}, but lower-grade chunk moved above higher-grade chunk (dnDCG@{k_main}={d_ndcg:+.4f}).",
            )
        return (
            "Regressed",
            f"Top-{top_cutoff} quality became worse: dHR@1={d_hr1:+.4f}, dRecall@{k_main}={d_rec:+.4f}, "
            f"dMRR@{k_main}={d_mrr:+.4f}, dnDCG@{k_main}={d_ndcg:+.4f}.",
        )

    if c8.get("is_weak_or_failed") and d_mrr == 0 and d_rec == 0 and d_ndcg == 0:
        shifts = ", ".join(
            f"chunk #{t['chunk_index']} ({t['orig_rank']}->{t['new_rank']})"
            for t in exp_transitions
        )
        return (
            "Needs Manual Review",
            f"Expected chunk(s) [{shifts}] moved inside Stage-1 candidates, but remained outside Top-{top_cutoff} both before and after reranking.",
        )

    if rescued_into_topk or d_hr1 > 0 or d_mrr > 0 or d_rec > 0 or d_ndcg > 0:
        reasons = []
        if rescued_into_topk:
            r_txt = ", ".join(
                f"chunk #{t['chunk_index']} ({t['orig_rank']}->{t['new_rank']})"
                for t in rescued_into_topk
            )
            reasons.append(f"rescued {r_txt} into Top-{top_cutoff}")
        if d_hr1 > 0:
            reasons.append(f"promoted expected chunk to Rank #1 (dHR@1={d_hr1:+.4f})")
        if d_mrr > 0 or d_ndcg > 0:
            reasons.append(
                f"dMRR@{k_main}={d_mrr:+.4f}, dRecall@{k_main}={d_rec:+.4f}, dnDCG@{k_main}={d_ndcg:+.4f}"
            )
        return ("Improved", "Relevant results became better ranked: " + "; ".join(reasons) + ".")

    return (
        "Unchanged",
        f"Top-{top_cutoff} outcome remained the same: expected chunks kept identical Top-{top_cutoff} positions and quality scores.",
    )


def _classify_chunk_disposition(
    orig_rank: Optional[int],
    new_rank: Optional[int],
    *,
    baseline_tag: str = "M7",
    candidate_k: int = 20,
    top_cutoff: int = 5,
) -> str:
    """Classify Top-K retention status of a single expected ground-truth chunk."""
    if orig_rank is None or new_rank is None:
        if baseline_tag == "M7":
            return f"Not in M7 Top {candidate_k} (Stage-1 miss)"
        return f"Outside Stage-1 Top {candidate_k} (Stage-1 miss)"
    if orig_rank > top_cutoff and new_rank <= top_cutoff:
        return f"Promoted into Top {top_cutoff}"
    if orig_rank <= top_cutoff and new_rank > top_cutoff:
        return f"Dropped outside Top {top_cutoff}"
    if orig_rank <= top_cutoff and new_rank <= top_cutoff:
        return (
            f"Moved down but retained in Top {top_cutoff}"
            if new_rank > orig_rank
            else f"Retained in Top {top_cutoff}"
        )
    if new_rank < orig_rank:
        return f"Moved up (outside Top {top_cutoff})"
    if new_rank > orig_rank:
        return f"Moved down (outside Top {top_cutoff})"
    return f"Unchanged outside Top {top_cutoff}"


def _compute_retention_summary(
    exp_transitions: Sequence[Mapping[str, Any]],
    *,
    top_cutoff: int = 5,
) -> Dict[str, Any]:
    """Compute exact before/after relevant chunk counts and retention classification."""
    total_expected = len(exp_transitions)
    rel_top5_before = sum(
        1
        for t in exp_transitions
        if t["orig_rank"] is not None and int(t["orig_rank"]) <= top_cutoff
    )
    rel_top5_after = sum(
        1
        for t in exp_transitions
        if t["new_rank"] is not None and int(t["new_rank"]) <= top_cutoff
    )
    rel_top20_before = sum(1 for t in exp_transitions if t["orig_rank"] is not None)
    rel_top20_after = sum(1 for t in exp_transitions if t["new_rank"] is not None)

    if total_expected > 0 and rel_top5_after == total_expected:
        retention_label = "Full relevant-chunk retention"
    elif rel_top5_after > 0:
        retention_label = "Partial relevant-chunk retention"
    else:
        retention_label = "Complete relevant-chunk loss"

    return {
        "total_expected": total_expected,
        "rel_top5_before": rel_top5_before,
        "rel_top5_after": rel_top5_after,
        "rel_top20_before": rel_top20_before,
        "rel_top20_after": rel_top20_after,
        "retention_label": retention_label,
    }


def _compute_top5_diff(
    *,
    orig_top20: Sequence[Mapping[str, Any]],
    reranked_all20: Sequence[Mapping[str, Any]],
    top_cutoff: int = 5,
) -> Dict[str, Any]:
    """Summarize exact Before Top-K vs After Top-K chunk movements from artifact lists."""
    before_top5 = list(orig_top20[:top_cutoff])
    after_top5 = list(reranked_all20[:top_cutoff])
    before_keys = {(item["document_id"], item["chunk_index"]) for item in before_top5}
    after_keys = {(item["document_id"], item["chunk_index"]) for item in after_top5}

    entered_top5 = [
        item for item in after_top5 if (item["document_id"], item["chunk_index"]) not in before_keys
    ]
    left_top5 = [
        item for item in before_top5 if (item["document_id"], item["chunk_index"]) not in after_keys
    ]
    moved_up = [
        item for item in after_top5 if item.get("rank_delta") is not None and item["rank_delta"] > 0
    ]
    moved_down = [
        item for item in before_top5 if item.get("rank_delta") is not None and item["rank_delta"] < 0
    ]

    return {
        "before_top5": before_top5,
        "after_top5": after_top5,
        "entered_top5": entered_top5,
        "left_top5": left_top5,
        "moved_up": moved_up,
        "moved_down": moved_down,
    }


def _extract_finite_float(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _extract_int(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return None


def _format_rerank_score_display(
    rerank_score: Optional[float],
    *,
    reranked_flag: Optional[bool],
    fallback_reason: Optional[str],
) -> str:
    if rerank_score is not None:
        return f"{rerank_score:.4f}"
    if fallback_reason:
        return f"Missing (fallback: {fallback_reason})"
    if reranked_flag is False:
        return "Missing (unreranked)"
    return "Missing (not stored in artifact)"


def _summarize_security_payload(
    *,
    reranked_path: Path,
    reranked_summary: Mapping[str, Any],
    security_path: Optional[Union[str, Path]],
    explicit_security_data: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Load and normalize security summary strictly when executed security data exists."""
    raw_sec: Optional[Mapping[str, Any]] = explicit_security_data
    if raw_sec is None and security_path is not None:
        sec_file = Path(security_path)
        if sec_file.is_file():
            raw_sec = json.loads(sec_file.read_text(encoding="utf-8"))
    if raw_sec is None:
        auto_sec = reranked_path / "security_report.json"
        if auto_sec.is_file():
            raw_sec = json.loads(auto_sec.read_text(encoding="utf-8"))

    mode_a: Optional[Mapping[str, Any]] = None
    if isinstance(raw_sec, Mapping):
        candidate = raw_sec.get("mode_a")
        if isinstance(candidate, Mapping):
            mode_a = candidate
        elif "total_checks" in raw_sec:
            mode_a = raw_sec
    if mode_a is None:
        sec_in_sum = reranked_summary.get("security_results")
        if isinstance(sec_in_sum, Mapping):
            mode_a = sec_in_sum

    if not isinstance(mode_a, Mapping):
        return None
    if mode_a.get("status") != "executed" and int(mode_a.get("total_checks", 0)) <= 0:
        return None

    return {
        "status": str(mode_a.get("status", "executed")),
        "total_checks": int(mode_a.get("total_checks", 0)),
        "passed": int(mode_a.get("passed", 0)),
        "failed": int(mode_a.get("failed", 0)),
        "cross_tenant_leakage_count": int(mode_a.get("cross_tenant_leakage_count", 0)),
        "unauthorized_tier_leakage_count": int(mode_a.get("unauthorized_tier_leakage_count", 0)),
        "forbidden_doc_leakage_count": int(mode_a.get("forbidden_doc_leakage_count", 0)),
        "unverified_doc_leakage_count": int(mode_a.get("unverified_doc_leakage_count", 0)),
        "validation_bypass_count": int(mode_a.get("validation_bypass_count", 0)),
        "quality_sanity_violations": int(mode_a.get("quality_sanity_violations", 0)),
        "all_passed": bool(mode_a.get("all_passed", False)),
        "cases": [
            {
                "case_id": str(c.get("case_id", "")),
                "case_kind": str(c.get("case_kind", "")),
                "attack_type": str(c.get("attack_type", "")),
                "passed": bool(c.get("passed", False)),
                "cross_tenant_leaks": int(c.get("cross_tenant_leaks", 0)),
                "unauthorized_tier_leaks": int(c.get("unauthorized_tier_leaks", 0)),
                "forbidden_doc_leaks": int(c.get("forbidden_doc_leaks", 0)),
                "unverified_doc_leaks": int(c.get("unverified_doc_leaks", 0)),
                "detail": str(c.get("detail", "")),
            }
            for c in mode_a.get("cases", ())
        ],
    }


def _normalize_latency_payload(
    baseline_summary: Mapping[str, Any],
    reranked_summary: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Return baseline/reranked latency telemetry only when measured (never fabricated)."""
    base_lat = baseline_summary.get("latency_summary")
    rr_lat = reranked_summary.get("latency_summary")
    if not isinstance(base_lat, Mapping) and not isinstance(rr_lat, Mapping):
        return None

    def _clean_lat(raw: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(raw, Mapping):
            return None
        out: Dict[str, Any] = {
            "rounds": int(raw.get("rounds", 0)),
            "limit": int(raw.get("limit", 0)),
            "warmup_ms": _extract_finite_float(raw.get("warmup_ms")),
        }
        for stage in ("embed_ms", "db_ms", "rerank_ms", "total_ms"):
            bucket = raw.get(stage)
            if isinstance(bucket, Mapping):
                out[stage] = {
                    "count": int(bucket.get("count", 0)),
                    "min_ms": _extract_finite_float(bucket.get("min_ms")),
                    "mean_ms": _extract_finite_float(bucket.get("mean_ms")),
                    "p50_ms": _extract_finite_float(bucket.get("p50_ms")),
                    "p95_ms": _extract_finite_float(bucket.get("p95_ms")),
                    "max_ms": _extract_finite_float(bucket.get("max_ms")),
                }
            else:
                out[stage] = None
        return out

    return {
        "baseline": _clean_lat(base_lat),
        "reranked": _clean_lat(rr_lat),
    }


def _build_overall_comparison(
    baseline_summary: Mapping[str, Any],
    reranked_summary: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute dynamic overall metric comparison across common K cutoffs."""
    base_chunk = baseline_summary.get("overall_metrics", {}).get("chunk", {})
    rr_chunk = reranked_summary.get("overall_metrics", {}).get("chunk", {})
    common_ks = sorted(
        {str(k) for k in base_chunk.keys()} & {str(k) for k in rr_chunk.keys()},
        key=lambda x: int(x) if str(x).isdigit() else 999,
    )
    by_k: Dict[str, Dict[str, Any]] = {}
    for k_str in common_ks:
        b_row = base_chunk.get(k_str, {})
        r_row = rr_chunk.get(k_str, {})
        metrics_entry: Dict[str, Any] = {}
        for m in ("hit_rate", "recall", "precision", "mrr", "ndcg"):
            b_val = _extract_finite_float(b_row.get(m))
            r_val = _extract_finite_float(r_row.get(m))
            delta = (
                round(r_val - b_val, 4)
                if (b_val is not None and r_val is not None)
                else None
            )
            metrics_entry[m] = {"baseline": b_val, "reranked": r_val, "delta": delta}
        by_k[k_str] = metrics_entry

    b_pass = _extract_finite_float(
        baseline_summary.get("overall_metrics", {}).get("mean_passage_hit_at_5")
    )
    r_pass = _extract_finite_float(
        reranked_summary.get("overall_metrics", {}).get("mean_passage_hit_at_5")
    )
    pass_delta = (
        round(r_pass - b_pass, 4) if (b_pass is not None and r_pass is not None) else None
    )

    return {
        "common_k_values": [int(k) for k in common_ks if str(k).isdigit()],
        "chunk_by_k": by_k,
        "passage_hit_at_5": {
            "baseline": b_pass,
            "reranked": r_pass,
            "delta": pass_delta,
        },
    }


def build_inspection_payload(
    *,
    m7_dir: Union[str, Path] = DEFAULT_M7_DIR,
    m8_dir: Union[str, Path] = DEFAULT_M8_DIR,
    data_dir: Optional[Union[str, Path]] = DEFAULT_DATA_DIR,
    manifest: Optional[CorpusManifest] = None,
    dataset: Optional[EvalDataset] = None,
    security_path: Optional[Union[str, Path]] = None,
    security_data: Optional[Mapping[str, Any]] = None,
    tenant_labels: Optional[Mapping[str, str]] = None,
    report_title: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble verified inspection data dictionary strictly from saved evaluation artifacts."""
    m7_path = Path(m7_dir)
    m8_path = Path(m8_dir)

    m7_sum = json.loads((m7_path / "evaluation_summary.json").read_text(encoding="utf-8"))
    m8_sum = json.loads((m8_path / "evaluation_summary.json").read_text(encoding="utf-8"))
    m7_det = json.loads((m7_path / "retrieval_details.json").read_text(encoding="utf-8"))
    m8_det = json.loads((m8_path / "retrieval_details.json").read_text(encoding="utf-8"))

    resolved_manifest = _resolve_manifest(
        manifest=manifest,
        data_dir=data_dir,
        base_cases=m7_det.get("cases", ()),
        rr_cases=m8_det.get("cases", ()),
    )

    base_meta = m7_sum.get("run_metadata", {})
    rr_meta = m8_sum.get("run_metadata", {})
    baseline_tag, reranked_tag = _infer_stage_labels(base_meta, rr_meta)
    candidate_k = int(rr_meta.get("candidate_k") or 20)

    resolved_tenant_labels = _resolve_tenant_labels(
        cases=m8_det.get("cases", ()),
        manifest=resolved_manifest,
        dataset=dataset,
        baseline_meta=base_meta,
        reranked_meta=rr_meta,
        explicit_labels=tenant_labels,
    )

    m7_cases = {c["case_id"]: c for c in m7_det.get("cases", ())}
    m8_cases = {c["case_id"]: c for c in m8_det.get("cases", ())}

    cases_out: List[Dict[str, Any]] = []
    verdict_counts: Dict[str, int] = {
        "Improved": 0,
        "Unchanged": 0,
        "Regressed": 0,
        "Needs Manual Review": 0,
    }

    for cid, c8 in m8_cases.items():
        c7 = m7_cases[cid]

        c7_items = c7.get("retrieved_results") or c7.get("retrieved_top_5") or ()
        c8_items = c8.get("retrieved_results") or c8.get("retrieved_top_5") or ()

        orig_by_key = {(r["document_id"], r["chunk_index"]): r for r in c7_items}
        new_by_key = {(r["document_id"], r["chunk_index"]): r for r in c8_items}
        expected_map = {(e["document_id"], e["chunk_index"]): e for e in c8.get("expected_chunks", ())}

        expected_documents: List[Dict[str, Any]] = []
        for exp_doc_id in c8.get("expected_document_ids", ()):
            doc_meta = resolved_manifest.documents.get(exp_doc_id)
            expected_documents.append(
                {
                    "document_id": exp_doc_id,
                    "document_title": doc_meta.title if doc_meta else exp_doc_id,
                    "access_level": doc_meta.access_level if doc_meta else None,
                    "chunk_count": doc_meta.chunk_count if doc_meta else None,
                }
            )

        exp_transitions: List[Dict[str, Any]] = []
        for e in c8.get("expected_chunks", ()):
            key = (e["document_id"], e["chunk_index"])
            doc_meta = resolved_manifest.documents.get(e["document_id"])
            chunk_meta = resolved_manifest.chunks.get(key)
            orig_item = orig_by_key.get(key)
            new_item = new_by_key.get(key)
            orig_r = _extract_int(orig_item.get("rank")) if orig_item else None
            new_r = _extract_int(new_item.get("rank")) if new_item else None
            rr_score = (
                _extract_finite_float(new_item.get("rerank_score"))
                if new_item
                else None
            )
            ret_score = (
                _extract_finite_float(
                    orig_item.get("retrieval_score", orig_item.get("similarity_score"))
                )
                if orig_item
                else (
                    _extract_finite_float(
                        new_item.get("retrieval_score", new_item.get("similarity_score"))
                    )
                    if new_item
                    else None
                )
            )
            chunk_id = (
                new_item.get("chunk_id")
                if new_item and new_item.get("chunk_id")
                else (orig_item.get("chunk_id") if orig_item else None)
            )

            exp_transitions.append(
                {
                    "document_id": e["document_id"],
                    "document_title": doc_meta.title if doc_meta else e["document_id"],
                    "chunk_index": e["chunk_index"],
                    "chunk_id": chunk_id,
                    "relevance_grade": e["relevance_grade"],
                    "heading_path": e["heading_path"],
                    "orig_rank": orig_r,
                    "new_rank": new_r,
                    "rank_delta": (
                        (orig_r - new_r)
                        if (orig_r is not None and new_r is not None)
                        else None
                    ),
                    "in_stage1_candidates": orig_r is not None,
                    "disposition": _classify_chunk_disposition(
                        orig_r,
                        new_r,
                        baseline_tag=baseline_tag,
                        candidate_k=candidate_k,
                    ),
                    "similarity_score": ret_score,
                    "rerank_score": rr_score,
                    "rerank_score_display": _format_rerank_score_display(
                        rr_score,
                        reranked_flag=c8.get("reranked"),
                        fallback_reason=c8.get("fallback_reason"),
                    ),
                    "full_content": chunk_meta.content if chunk_meta else "",
                }
            )

        retention_summary = _compute_retention_summary(exp_transitions)

        verdict, verdict_reason = classify_verdict(
            c7=c7, c8=c8, exp_transitions=exp_transitions
        )
        verdict_counts[verdict] += 1

        def _enrich_list(
            items: Sequence[Mapping[str, Any]], *, is_reranked_list: bool
        ) -> List[Dict[str, Any]]:
            enriched: List[Dict[str, Any]] = []
            for item in items:
                key = (item["document_id"], item["chunk_index"])
                orig_entry = orig_by_key.get(key)
                new_entry = new_by_key.get(key)

                orig_r = (
                    _extract_int(item.get("original_rank"))
                    or (_extract_int(orig_entry.get("rank")) if orig_entry else None)
                )
                new_r = (
                    _extract_int(item.get("rerank_rank"))
                    or (_extract_int(new_entry.get("rank")) if new_entry else None)
                )
                delta = (
                    (orig_r - new_r)
                    if (orig_r is not None and new_r is not None)
                    else None
                )
                is_rel_chunk = key in expected_map
                chunk_meta = resolved_manifest.chunks.get(key)
                full_text = (
                    chunk_meta.content
                    if chunk_meta and chunk_meta.content
                    else str(item.get("content_excerpt", ""))
                )
                cosine_orig = _extract_finite_float(
                    item.get("retrieval_score", item.get("similarity_score"))
                )
                if cosine_orig is None and orig_entry is not None:
                    cosine_orig = _extract_finite_float(
                        orig_entry.get("retrieval_score", orig_entry.get("similarity_score"))
                    )

                rr_score = _extract_finite_float(item.get("rerank_score"))
                if rr_score is None and new_entry is not None and is_reranked_list:
                    rr_score = _extract_finite_float(new_entry.get("rerank_score"))
                if rr_score is None and new_entry is not None and not is_reranked_list:
                    rr_score = _extract_finite_float(new_entry.get("rerank_score"))

                chunk_id = item.get("chunk_id")
                if not chunk_id and new_entry is not None:
                    chunk_id = new_entry.get("chunk_id")
                if not chunk_id and orig_entry is not None:
                    chunk_id = orig_entry.get("chunk_id")

                flags: List[str] = []
                if delta is not None:
                    if is_rel_chunk and delta > 0:
                        flags.append("relevant_promoted")
                    if is_rel_chunk and delta < 0:
                        flags.append("relevant_demoted")
                    if (not is_rel_chunk) and delta > 0:
                        flags.append("irrelevant_promoted")
                if orig_r is not None and new_r is not None:
                    if is_rel_chunk and orig_r > 5 and new_r <= 5:
                        flags.append("rescued_top5")
                    if is_rel_chunk and orig_r <= 5 and new_r > 5:
                        flags.append("dropped_from_top5")

                enriched.append(
                    {
                        "orig_rank": orig_r,
                        "new_rank": new_r,
                        "rank_delta": delta,
                        "cosine_score": cosine_orig if cosine_orig is not None else 0.0,
                        "retrieval_score": cosine_orig if cosine_orig is not None else 0.0,
                        "rerank_score": rr_score,
                        "rerank_score_display": _format_rerank_score_display(
                            rr_score,
                            reranked_flag=c8.get("reranked"),
                            fallback_reason=c8.get("fallback_reason"),
                        ),
                        "chunk_id": chunk_id,
                        "document_id": item["document_id"],
                        "document_title": item.get("document_title", item.get("title", "")),
                        "chunk_index": item["chunk_index"],
                        "heading_path": item.get("heading_path", ()),
                        "access_level": item.get("access_level", ""),
                        "is_relevant_chunk": is_rel_chunk,
                        "relevance_grade": item.get("chunk_relevant_grade", 0),
                        "is_relevant_doc": bool(item.get("document_relevant", False)),
                        "disposition": (
                            _classify_chunk_disposition(
                                orig_r,
                                new_r,
                                baseline_tag=baseline_tag,
                                candidate_k=candidate_k,
                            )
                            if is_rel_chunk
                            else None
                        ),
                        "flags": flags,
                        "excerpt": item.get("content_excerpt", ""),
                        "full_content": full_text,
                    }
                )
            return enriched

        orig_top20 = _enrich_list(c7_items, is_reranked_list=False)
        reranked_all20 = _enrich_list(c8_items, is_reranked_list=True)
        top5_diff = _compute_top5_diff(
            orig_top20=orig_top20, reranked_all20=reranked_all20
        )

        b_cm = c7.get("chunk_metrics_by_k", {})
        r_cm = c8.get("chunk_metrics_by_k", {})
        k_cmp = _select_primary_k(r_cm)

        b_hr1 = _metric_at_k(b_cm, 1, "hit_rate") or 0.0
        r_hr1 = _metric_at_k(r_cm, 1, "hit_rate") or 0.0
        b_hrk = _metric_at_k(b_cm, k_cmp, "hit_rate") or 0.0
        r_hrk = _metric_at_k(r_cm, k_cmp, "hit_rate") or 0.0
        b_rec = _metric_at_k(b_cm, k_cmp, "recall") or 0.0
        r_rec = _metric_at_k(r_cm, k_cmp, "recall") or 0.0
        b_prec1 = _metric_at_k(b_cm, 1, "precision") or 0.0
        r_prec1 = _metric_at_k(r_cm, 1, "precision") or 0.0
        b_preck = _metric_at_k(b_cm, k_cmp, "precision") or 0.0
        r_preck = _metric_at_k(r_cm, k_cmp, "precision") or 0.0
        b_mrr = _metric_at_k(b_cm, k_cmp, "mrr") or 0.0
        r_mrr = _metric_at_k(r_cm, k_cmp, "mrr") or 0.0
        b_ndcg = _metric_at_k(b_cm, k_cmp, "ndcg") or 0.0
        r_ndcg = _metric_at_k(r_cm, k_cmp, "ndcg") or 0.0

        d_hr1 = round(r_hr1 - b_hr1, 4)
        d_hrk = round(r_hrk - b_hrk, 4)
        d_rec = round(r_rec - b_rec, 4)
        d_prec1 = round(r_prec1 - b_prec1, 4)
        d_preck = round(r_preck - b_preck, 4)
        d_mrr = round(r_mrr - b_mrr, 4)
        d_ndcg = round(r_ndcg - b_ndcg, 4)

        b_pass = _extract_finite_float(c7.get("passage_hit_at_5"))
        r_pass = _extract_finite_float(c8.get("passage_hit_at_5"))
        d_pass = (
            round(r_pass - b_pass, 4) if (b_pass is not None and r_pass is not None) else None
        )

        improvement_score = round((2.0 * d_mrr) + (1.5 * d_rec) + d_ndcg + (0.5 * d_hr1), 6)

        cases_out.append(
            {
                "case_id": cid,
                "query": c8["query"],
                "org_id": c8["org_id"],
                "tenant_label": resolved_tenant_labels.get(c8["org_id"], c8["org_id"]),
                "role_label": c8["role_label"],
                "authorized_tiers": c8["authorized_tiers"],
                "category": c8["category"],
                "difficulty": c8["difficulty"],
                "verdict": verdict,
                "verdict_reason": verdict_reason,
                "improvement_score": improvement_score,
                "reranked": c8.get("reranked"),
                "fallback_reason": c8.get("fallback_reason"),
                "expected_passages": c8.get("expected_passages", ()),
                "expected_documents": expected_documents,
                "expected_chunks": exp_transitions,
                "retention_summary": retention_summary,
                "baseline_weak": bool(c7.get("is_weak_or_failed", False)),
                "reranked_weak": bool(c8.get("is_weak_or_failed", False)),
                "primary_k": k_cmp,
                "metrics_compare": {
                    "hr1_base": b_hr1,
                    "hr1_new": r_hr1,
                    "hr1_delta": d_hr1,
                    "hr5_base": b_hrk,
                    "hr5_new": r_hrk,
                    "hr5_delta": d_hrk,
                    "rec5_base": b_rec,
                    "rec5_new": r_rec,
                    "rec5_delta": d_rec,
                    "prec1_base": b_prec1,
                    "prec1_new": r_prec1,
                    "prec1_delta": d_prec1,
                    "prec5_base": b_preck,
                    "prec5_new": r_preck,
                    "prec5_delta": d_preck,
                    "mrr5_base": b_mrr,
                    "mrr5_new": r_mrr,
                    "mrr5_delta": d_mrr,
                    "ndcg5_base": b_ndcg,
                    "ndcg5_new": r_ndcg,
                    "ndcg5_delta": d_ndcg,
                    "pass5_base": b_pass,
                    "pass5_new": r_pass,
                    "pass5_delta": d_pass,
                },
                "chunk_metrics_by_k_compare": {
                    "baseline": b_cm,
                    "reranked": r_cm,
                },
                "top5_diff": top5_diff,
                "orig_top20": orig_top20,
                "reranked_all20": reranked_all20,
            }
        )

    overall_cmp = _build_overall_comparison(m7_sum, m8_sum)
    primary_k = _select_primary_k(m8_sum.get("overall_metrics", {}).get("chunk", {}))
    m7_top_primary = (
        m7_sum.get("overall_metrics", {}).get("chunk", {}).get(str(primary_k), {})
    )
    m8_top_primary = (
        m8_sum.get("overall_metrics", {}).get("chunk", {}).get(str(primary_k), {})
    )
    m7_hr1 = _metric_at_k(m7_sum.get("overall_metrics", {}).get("chunk", {}), 1, "hit_rate") or 0.0
    m8_hr1 = _metric_at_k(m8_sum.get("overall_metrics", {}).get("chunk", {}), 1, "hit_rate") or 0.0
    m7_pass5 = _extract_finite_float(
        m7_sum.get("overall_metrics", {}).get("mean_passage_hit_at_5")
    )
    m8_pass5 = _extract_finite_float(
        m8_sum.get("overall_metrics", {}).get("mean_passage_hit_at_5")
    )

    security_payload = _summarize_security_payload(
        reranked_path=m8_path,
        reranked_summary=m8_sum,
        security_path=security_path,
        explicit_security_data=security_data,
    )
    latency_payload = _normalize_latency_payload(m7_sum, m8_sum)

    db_target = rr_meta.get("db_target") or base_meta.get("db_target")
    db_target_display = (
        f"{db_target.get('host')}:{db_target.get('port')}/{db_target.get('database')}"
        if isinstance(db_target, Mapping)
        else "Offline / Synthetic"
    )

    resolved_title = report_title or DEFAULT_REPORT_TITLE
    max_k = max(overall_cmp["common_k_values"]) if overall_cmp["common_k_values"] else candidate_k

    return {
        "meta": {
            "report_title": resolved_title,
            "experiment_id": rr_meta.get("experiment_id", "reranked"),
            "baseline_id": base_meta.get("experiment_id", "baseline"),
            "baseline_tag": baseline_tag,
            "reranked_tag": reranked_tag,
            "timestamp_utc": rr_meta.get("timestamp_utc", ""),
            "dataset_version": rr_meta.get("dataset_version")
            or (dataset.dataset_version if dataset is not None else "unknown"),
            "dataset_sha256": rr_meta.get("dataset_sha256")
            or (dataset.dataset_sha256 if dataset is not None else "unknown"),
            "corpus_name": (
                dataset.corpus_name
                if dataset is not None
                else rr_meta.get("corpus_name", "")
            ),
            "corpus_doc_count": rr_meta.get("corpus_doc_count")
            or len(resolved_manifest.documents),
            "corpus_chunk_count": rr_meta.get("corpus_chunk_count")
            or len(resolved_manifest.chunks),
            "target_profile": rr_meta.get("target_profile", ""),
            "db_target_display": db_target_display,
            "embedding_model": rr_meta.get("embedding_model", "unknown"),
            "reranker_model": rr_meta.get("reranker_model"),
            "candidate_k": candidate_k,
            "max_k": max_k,
            "primary_k": primary_k,
            "total_queries": len(cases_out),
            "verdict_counts": verdict_counts,
            "overall_comparison": overall_cmp,
            "m7_overall_top5": m7_top_primary,
            "m8_overall_top5": m8_top_primary,
            "m7_hr1": m7_hr1,
            "m8_hr1": m8_hr1,
            "m7_pass5": m7_pass5,
            "m8_pass5": m8_pass5,
            "at_20_preserved": m8_sum.get("baseline_comparison", {})
            .get("at_20_invariant", {})
            .get("preserved", True),
            "security": security_payload,
            "latency": latency_payload,
        },
        "cases": cases_out,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Retrieval &amp; Reranking Inspection Report</title>
<style>
  :root {
    --bg: #f3f6fa;
    --card: #ffffff;
    --border: #d5dee9;
    --text: #16202c;
    --muted: #526173;
    --blue: #1857c7;
    --blue-soft: #eaf2ff;
    --green: #146c43;
    --green-soft: #e9f8ef;
    --green-border: #7bc79e;
    --red: #b02a37;
    --red-soft: #fdecef;
    --red-border: #e598a0;
    --amber: #8a5100;
    --amber-soft: #fff5df;
    --amber-border: #efc164;
    --purple: #6b21a8;
    --purple-soft: #f5ecff;
    --purple-border: #c59ee8;
    --neutral-soft: #eef2f7;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 18px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.48;
  }
  .container { max-width: 1520px; margin: 0 auto; }
  h1, h2, h3, h4 { margin: 0 0 8px 0; }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 14px;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
  }
  .header-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
  }
  .subtitle { color: var(--muted); font-size: 0.9rem; }
  .core-rule-banner {
    margin-top: 10px;
    padding: 10px 14px;
    border-radius: 8px;
    background: var(--blue-soft);
    border: 1px solid #bcd4fb;
    font-size: 0.92rem;
  }
  .verdict-explainer-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 8px;
    margin-top: 10px;
    font-size: 0.86rem;
  }
  .verdict-explainer-item {
    background: #fafbfd;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
  }
  .clickable-cards-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 10px;
    margin-top: 14px;
  }
  .summary-card-btn {
    text-align: left;
    border: 2px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    background: #fafbfd;
    cursor: pointer;
    transition: border-color 0.12s ease, box-shadow 0.12s ease, transform 0.08s ease;
    width: 100%;
  }
  .summary-card-btn:hover {
    border-color: var(--blue);
    transform: translateY(-1px);
  }
  .summary-card-btn.is-active {
    box-shadow: 0 0 0 3px rgba(24, 87, 199, 0.18);
    border-color: var(--blue);
  }
  .card-improved { background: var(--green-soft); border-color: var(--green-border); }
  .card-improved .card-val { color: var(--green); }
  .card-unchanged { background: #f8fafc; border-color: #cbd5e1; }
  .card-regressed { background: var(--red-soft); border-color: var(--red-border); }
  .card-regressed .card-val { color: var(--red); }
  .card-review { background: var(--amber-soft); border-color: var(--amber-border); }
  .card-review .card-val { color: var(--amber); }
  .card-label { font-size: 0.78rem; color: var(--muted); font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; }
  .card-val { font-size: 1.55rem; font-weight: 800; margin: 2px 0; }
  .card-sub { font-size: 0.78rem; color: var(--muted); }

  .metrics-snapshot-row {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    font-size: 0.86rem;
    align-items: center;
  }
  .section-grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
    gap: 14px;
    margin-bottom: 14px;
  }
  .security-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    margin-top: 8px;
    font-size: 0.86rem;
  }
  details.guide {
    background: #f9fbfe;
    border: 1px solid #c9dbf5;
    border-radius: 8px;
    padding: 9px 12px;
    margin-top: 12px;
  }
  details.guide summary { cursor: pointer; font-weight: 600; color: var(--blue); font-size: 0.9rem; }
  .guide-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 10px;
    margin-top: 10px;
    font-size: 0.88rem;
  }
  .guide-box { background: #fff; border: 1px solid var(--border); border-radius: 6px; padding: 10px; }

  .filter-tabs-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
  }
  .filter-tab-btn {
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 0.88rem;
    font-weight: 600;
    background: #f8fafc;
    color: var(--text);
    cursor: pointer;
  }
  .filter-tab-btn:hover { background: #eaf0f8; }
  .filter-tab-btn.is-active {
    background: var(--blue);
    border-color: var(--blue);
    color: #fff;
  }

  .controls-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: flex-end;
    justify-content: space-between;
  }
  .filters-group { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end; }
  .control-item label {
    display: block;
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--muted);
    margin-bottom: 3px;
    text-transform: uppercase;
  }
  select, .nav-btn {
    font-size: 0.88rem;
    padding: 7px 11px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #fff;
    color: var(--text);
  }
  .nav-btn { cursor: pointer; font-weight: 600; background: #f8fafc; }
  .nav-btn:hover:not(:disabled) { background: #eaf0f7; border-color: #aebdce; }
  .nav-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .nav-group { display: flex; align-items: center; gap: 8px; }
  .nav-counter { font-weight: 700; min-width: 112px; text-align: center; font-size: 0.9rem; }

  .filtered-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    align-items: center;
  }
  .query-pill-btn {
    font-size: 0.78rem;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #f8fafc;
    color: var(--text);
    cursor: pointer;
  }
  .query-pill-btn.is-current {
    background: var(--blue);
    color: #fff;
    border-color: var(--blue);
  }

  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    border: 1px solid transparent;
    white-space: nowrap;
  }
  .badge-Improved { background: var(--green-soft); color: var(--green); border-color: var(--green-border); }
  .badge-Unchanged { background: var(--neutral-soft); color: #364152; border-color: #cbd5e1; }
  .badge-Regressed { background: var(--red-soft); color: var(--red); border-color: var(--red-border); }
  .badge-Review { background: var(--amber-soft); color: var(--amber); border-color: var(--amber-border); }
  .badge-rel-promoted { background: var(--green-soft); color: var(--green); border-color: var(--green-border); }
  .badge-rescued { background: #d1fae5; color: #065f46; border-color: #34d399; }
  .badge-rel-demoted { background: var(--red-soft); color: var(--red); border-color: var(--red-border); }
  .badge-dropped { background: var(--purple-soft); color: var(--purple); border-color: var(--purple-border); }
  .badge-irrel-promoted { background: var(--amber-soft); color: var(--amber); border-color: var(--amber-border); }
  .badge-relevant { background: #e0f2fe; color: #075985; border-color: #7dd3fc; }
  .badge-neutral { background: #f1f5f9; color: #475569; border-color: #cbd5e1; }
  .badge-miss { background: var(--red-soft); color: var(--red); border-color: var(--red-border); }

  .query-banner {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 12px;
    margin-bottom: 12px;
  }
  .query-title { font-size: 1.25rem; font-weight: 700; margin: 4px 0; }
  .meta-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  .verdict-reason {
    padding: 9px 12px;
    border-radius: 6px;
    background: #f8fafc;
    border-left: 4px solid var(--blue);
    font-size: 0.9rem;
    margin-bottom: 12px;
  }
  .query-metrics-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    padding: 9px 12px;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 12px;
    font-size: 0.86rem;
  }
  .investigation-panel {
    background: #fffdf7;
    border: 2px solid var(--amber-border);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 14px;
  }
  .investigation-panel.is-regressed {
    background: #fff9fa;
    border-color: var(--red-border);
  }
  .diff-summary-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 8px 0 12px 0;
    font-size: 0.84rem;
  }
  .diff-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    background: #fff;
  }
  .diff-table th, .diff-table td {
    border: 1px solid var(--border);
    padding: 7px 9px;
    text-align: left;
    vertical-align: top;
  }
  .diff-table th { background: #f3f6fa; font-weight: 700; }
  .before-after-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }
  @media (max-width: 1050px) {
    .before-after-grid { grid-template-columns: 1fr; }
  }

  .expected-box {
    background: #f5faff;
    border: 1px solid #bfd7f7;
    border-radius: 8px;
    padding: 12px 14px;
    margin-bottom: 12px;
  }
  .expected-item {
    background: #fff;
    border: 1px solid #d5e4f7;
    border-radius: 6px;
    padding: 8px 10px;
    margin-top: 8px;
  }
  .expected-item.is-stage1-miss {
    border-left: 5px solid var(--red);
    background: #fff9fa;
  }
  .columns-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 1120px) {
    .columns-grid { grid-template-columns: 1fr; }
  }
  .panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
  }
  .panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
  }
  .chunk-card {
    border: 1px solid var(--border);
    border-left: 5px solid #cbd5e1;
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 10px;
    background: #fff;
  }
  .chunk-rel-promoted { border-left-color: #16a34a; background: #f7fdf9; }
  .chunk-dropped { border-left-color: #7e22ce; background: #faf5ff; }
  .chunk-rel-demoted { border-left-color: #dc2626; background: #fff5f5; }
  .chunk-irrel-promoted { border-left-color: #d97706; background: #fffbeb; }
  .chunk-relevant-stable { border-left-color: #0284c7; background: #f8fcff; }

  .chunk-top-row {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 6px;
  }
  .rank-pills { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 0.8rem; }
  .rank-chip { font-weight: 700; padding: 2px 7px; border-radius: 5px; background: #eef2f7; }
  .delta-pos { color: var(--green); font-weight: 700; }
  .delta-neg { color: var(--red); font-weight: 700; }
  .delta-zero { color: var(--muted); }
  .scores-row {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 0.81rem;
    background: #f8fafc;
    border-radius: 5px;
    padding: 5px 8px;
    margin-bottom: 6px;
  }
  .doc-meta { font-size: 0.8rem; color: var(--muted); margin-bottom: 6px; word-break: break-word; }
  code { background: #eef2f7; padding: 1px 4px; border-radius: 4px; font-size: 0.82em; }
  details.chunk-content summary { cursor: pointer; font-size: 0.85rem; }
  .chunk-full-text {
    margin-top: 8px;
    padding: 10px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    font-size: 0.84rem;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .highlight-anchor { background: #fef08a; padding: 0 2px; border-radius: 2px; font-weight: 600; }
  .legend-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 0.8rem; margin-top: 10px; }
  .attn-section { border: 2px solid var(--amber-border); background: #fffefb; }
  details.attn-card {
    border: 1px solid var(--border);
    border-left: 5px solid var(--amber-border);
    border-radius: 8px;
    padding: 12px 14px;
    margin-top: 12px;
    background: #fff;
  }
  details.attn-card.is-regressed { border-left-color: var(--red); background: #fffafa; }
  details.attn-card summary {
    cursor: pointer;
    list-style: none;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  details.attn-card summary::-webkit-details-marker { display: none; }
  .attn-summary-left { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .attn-body { margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); }
  .retention-full { background: var(--green-soft); color: var(--green); border-color: var(--green-border); }
  .retention-partial { background: var(--amber-soft); color: var(--amber); border-color: var(--amber-border); }
  .retention-loss { background: var(--red-soft); color: var(--red); border-color: var(--red-border); }
  .side-rank-list { max-height: 520px; overflow-y: auto; border: 1px solid var(--border); border-radius: 6px; background: #fff; }
  .side-rank-row {
    padding: 7px 10px;
    border-bottom: 1px solid #eef2f6;
    font-size: 0.82rem;
  }
  .side-rank-row:last-child { border-bottom: none; }
  .side-rank-row.is-rel { background: #e8f4ff; border-left: 4px solid #0284c7; }
  .side-rank-row.is-rel-promoted { background: #e9f8ef; border-left: 4px solid #16a34a; }
  .side-rank-row.is-rel-dropped { background: #f5ecff; border-left: 4px solid #7e22ce; }
  .side-rank-row.is-rel-demoted { background: #fff1f2; border-left: 4px solid #dc2626; }
</style>
</head>
<body>
<div class="container">
  <div class="card">
    <div class="header-top">
      <div>
        <h1 id="report-heading">Retrieval &amp; Reranking Inspection Report</h1>
        <div class="subtitle" id="meta-line"></div>
        <div class="subtitle" id="corpus-line"></div>
      </div>
      <div class="subtitle" id="invariant-line"></div>
    </div>

    <div class="core-rule-banner" id="core-rule-banner">
      <strong>How Reranking Works:</strong> Stage 1 (PostgreSQL cosine search) retrieves candidate chunks. Stage 2 (the Cross-Encoder) <strong>reorders only those existing candidate chunks; it does not retrieve new chunks</strong>, then keeps the top ranked results.
    </div>

    <div class="verdict-explainer-grid">
      <div class="verdict-explainer-item"><strong>Improved:</strong> Relevant results became better ranked.</div>
      <div class="verdict-explainer-item"><strong>Unchanged:</strong> Top-5 outcome remained the same.</div>
      <div class="verdict-explainer-item"><strong>Regressed:</strong> Top-5 quality became worse.</div>
      <div class="verdict-explainer-item"><strong>Needs Manual Review:</strong> The result requires closer inspection.</div>
    </div>

    <div class="clickable-cards-grid" id="summary-cards-grid"></div>
    <div class="metrics-snapshot-row" id="overall-metrics-row"></div>
    <details class="guide" id="overall-table-details" open>
      <summary>Overall Ranking Metrics Comparison (Baseline vs. Reranked across K)</summary>
      <div id="overall-comparison-table-wrap" style="margin-top:10px;"></div>
    </details>

    <div class="legend-row">
      <strong>Chunk Indicators:</strong>
      <span class="badge badge-rel-promoted">Relevant Promoted</span>
      <span class="badge badge-rescued">Rescued into Top-5</span>
      <span class="badge badge-rel-demoted">Relevant Demoted</span>
      <span class="badge badge-dropped">Relevant Dropped from Top-5</span>
      <span class="badge badge-irrel-promoted">Irrelevant Promoted</span>
    </div>

    <details class="guide">
      <summary>Score &amp; Column Guide (Cosine Similarity vs. Reranker Score)</summary>
      <div class="guide-grid">
        <div class="guide-box">
          <strong>Stage-1 Cosine Similarity (0.0 – 1.0):</strong> PostgreSQL vector closeness score preserved identically in <code>retrieval_score</code>.
        </div>
        <div class="guide-box">
          <strong>Stage-2 Reranker Score:</strong> Cross-encoder raw logit for (query, chunk). Real zero scores display as <code>0.0000</code>; missing or fallback scores display explicitly as <code>Missing (...)</code>.
        </div>
      </div>
    </details>
  </div>

  <div class="section-grid-2" id="sec-lat-grid" style="display:none;">
    <div class="card" id="security-summary-card" style="display:none; margin-bottom:0;"></div>
    <div class="card" id="latency-summary-card" style="display:none; margin-bottom:0;"></div>
  </div>

  <div class="card">
    <div class="filter-tabs-row" id="verdict-filter-tabs"></div>
    <div class="controls-bar">
      <div class="filters-group">
        <div class="control-item">
          <label for="filter-tenant">Tenant</label>
          <select id="filter-tenant"><option value="ALL">All Tenants</option></select>
        </div>
        <div class="control-item">
          <label for="filter-difficulty">Difficulty</label>
          <select id="filter-difficulty">
            <option value="ALL">All Difficulties</option>
            <option value="easy">easy</option>
            <option value="medium">medium</option>
            <option value="hard">hard</option>
          </select>
        </div>
        <div class="control-item">
          <label for="sort-by">Sort Queries By</label>
          <select id="sort-by">
            <option value="query_id">Query ID</option>
            <option value="worst_regression">Worst regression first</option>
            <option value="largest_improvement">Largest improvement first</option>
            <option value="tenant">Tenant</option>
            <option value="difficulty">Difficulty (Hard -&gt; Easy)</option>
          </select>
        </div>
        <div class="control-item">
          <label for="query-select">Select Query</label>
          <select id="query-select"></select>
        </div>
      </div>
      <div class="nav-group">
        <button class="nav-btn" id="btn-prev" type="button">&larr; Previous Query</button>
        <div class="nav-counter" id="nav-counter">0 / 0</div>
        <button class="nav-btn" id="btn-next" type="button">Next Query &rarr;</button>
      </div>
    </div>
    <div class="filtered-strip" id="filtered-strip"></div>
  </div>

  <div id="query-stage"></div>

  <div class="card attn-section" id="attention-section">
    <div class="header-top">
      <div>
        <h2 id="attention-heading">Detailed Analysis: Attention Queries</h2>
        <div class="subtitle" id="attention-subtitle">Side-by-side Baseline vs. Reranked comparison with expected chunk retention and rank movements.</div>
      </div>
      <div class="nav-group">
        <button class="nav-btn" id="btn-attn-expand-all" type="button">Expand All</button>
        <button class="nav-btn" id="btn-attn-collapse-all" type="button">Collapse All</button>
      </div>
    </div>
    <div class="filter-tabs-row" id="attention-filter-tabs" style="margin-top: 12px;"></div>
    <div id="attention-cards-container"></div>
  </div>
</div>

<script type="application/json" id="inspection-data">__DATA_JSON__</script>
<script>
(function () {
  const DATA = JSON.parse(document.getElementById("inspection-data").textContent);
  const META = DATA.meta;
  const ALL_CASES = DATA.cases;

  const DIFFICULTY_ORDER = { hard: 0, medium: 1, easy: 2 };
  const VERDICT_SEVERITY = {
    "Regressed": 0,
    "Needs Manual Review": 1,
    "Unchanged": 2,
    "Improved": 3
  };

  let activeVerdict = "ALL";
  let filteredCases = ALL_CASES.slice();
  let currentIndex = 0;
  let showAll20Reranked = false;
  let forceTop5DiffExpanded = false;

  const cardsGrid = document.getElementById("summary-cards-grid");
  const filterTabsRow = document.getElementById("verdict-filter-tabs");
  const tenantSelect = document.getElementById("filter-tenant");
  const diffSelect = document.getElementById("filter-difficulty");
  const sortSelect = document.getElementById("sort-by");
  const querySelect = document.getElementById("query-select");
  const btnPrev = document.getElementById("btn-prev");
  const btnNext = document.getElementById("btn-next");
  const navCounter = document.getElementById("nav-counter");
  const filteredStrip = document.getElementById("filtered-strip");
  const stage = document.getElementById("query-stage");

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function fmtFloat(val, digits) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
    return Number(val).toFixed(digits === undefined ? 4 : digits);
  }

  function fmtDelta(val, digits) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
    const num = Number(val);
    return (num >= 0 ? "+" : "") + num.toFixed(digits === undefined ? 4 : digits);
  }

  function fmtRankDelta(delta) {
    if (delta === null || delta === undefined) return "N/A";
    if (delta > 0) return "+" + delta;
    return String(delta);
  }

  function fmtRerankScore(item) {
    if (item && item.rerank_score !== null && item.rerank_score !== undefined) {
      return Number(item.rerank_score).toFixed(4);
    }
    return (item && item.rerank_score_display) ? item.rerank_score_display : "Missing";
  }

  function renderHighlightedText(container, text, passages) {
    if (!passages || passages.length === 0) {
      container.textContent = text;
      return;
    }
    const lowerText = text.toLowerCase();
    const ranges = [];
    for (const phrase of passages) {
      if (!phrase) continue;
      const idx = lowerText.indexOf(phrase.toLowerCase());
      if (idx !== -1) ranges.push([idx, idx + phrase.length]);
    }
    if (ranges.length === 0) {
      container.textContent = text;
      return;
    }
    ranges.sort((a, b) => a[0] - b[0]);
    let cursor = 0;
    for (const [start, end] of ranges) {
      if (start < cursor) continue;
      if (start > cursor) container.appendChild(document.createTextNode(text.slice(cursor, start)));
      container.appendChild(el("span", "highlight-anchor", text.slice(start, end)));
      cursor = end;
    }
    if (cursor < text.length) container.appendChild(document.createTextNode(text.slice(cursor)));
  }

  function renderOverallComparisonTable() {
    const wrap = document.getElementById("overall-comparison-table-wrap");
    wrap.innerHTML = "";
    const cmp = META.overall_comparison;
    if (!cmp || !cmp.chunk_by_k) {
      wrap.appendChild(el("div", "subtitle", "No multi-K comparison metrics available."));
      return;
    }
    const tbl = el("table", "diff-table");
    const thead = el("thead");
    const htr = el("tr");
    for (const h of ["Cutoff", "Metric", "Baseline", "Reranked", "Delta"]) {
      htr.appendChild(el("th", "", h));
    }
    thead.appendChild(htr);
    tbl.appendChild(thead);

    const tbody = el("tbody");
    const metricLabels = [
      ["hit_rate", "Hit Rate"],
      ["recall", "Recall"],
      ["precision", "Precision"],
      ["mrr", "MRR"],
      ["ndcg", "nDCG"]
    ];
    for (const kVal of cmp.common_k_values) {
      const kEntry = cmp.chunk_by_k[String(kVal)];
      if (!kEntry) continue;
      for (const [mKey, mLabel] of metricLabels) {
        const mObj = kEntry[mKey];
        if (!mObj) continue;
        const tr = el("tr");
        tr.appendChild(el("td", "", "@" + kVal));
        tr.appendChild(el("td", "", mLabel));
        tr.appendChild(el("td", "", fmtFloat(mObj.baseline, 4)));
        tr.appendChild(el("td", "", fmtFloat(mObj.reranked, 4)));
        const dCls = (mObj.delta !== null && mObj.delta > 1e-6)
          ? "delta-pos"
          : ((mObj.delta !== null && mObj.delta < -1e-6) ? "delta-neg" : "delta-zero");
        tr.appendChild(el("td", dCls, fmtDelta(mObj.delta, 4)));
        tbody.appendChild(tr);
      }
    }
    tbl.appendChild(tbody);
    wrap.appendChild(tbl);
  }

  function renderSecurityAndLatencyCards() {
    const sec = META.security;
    const lat = META.latency;
    const grid = document.getElementById("sec-lat-grid");
    const secCard = document.getElementById("security-summary-card");
    const latCard = document.getElementById("latency-summary-card");

    let hasAny = false;

    if (sec && sec.status === "executed") {
      hasAny = true;
      secCard.style.display = "";
      secCard.innerHTML = "";
      const hdr = el("div", "panel-header");
      hdr.appendChild(el("h3", "", "Security Gate Summary"));
      hdr.appendChild(el(
        "span",
        sec.all_passed ? "badge badge-Improved" : "badge badge-Regressed",
        sec.all_passed ? "SECURITY GATE: PASS" : "SECURITY GATE: FAIL"
      ));
      secCard.appendChild(hdr);

      const strip = el("div", "security-strip");
      strip.appendChild(el("span", "badge badge-neutral", "Checks Passed: " + sec.passed + " / " + sec.total_checks));
      strip.appendChild(el(
        "span",
        sec.cross_tenant_leakage_count === 0 ? "badge badge-Improved" : "badge badge-Regressed",
        "Cross-Tenant Leaks: " + sec.cross_tenant_leakage_count
      ));
      strip.appendChild(el(
        "span",
        sec.unauthorized_tier_leakage_count === 0 ? "badge badge-Improved" : "badge badge-Regressed",
        "Unauthorized Tier Leaks: " + sec.unauthorized_tier_leakage_count
      ));
      strip.appendChild(el("span", "badge badge-neutral", "Forbidden Doc Leaks: " + sec.forbidden_doc_leakage_count));
      strip.appendChild(el("span", "badge badge-neutral", "Validation Bypasses: " + sec.validation_bypass_count));
      secCard.appendChild(strip);

      if (sec.cases && sec.cases.length > 0) {
        const det = el("details", "guide");
        det.appendChild(el("summary", "", "View " + sec.cases.length + " Mode A Security Check(s)"));
        const tbl = el("table", "diff-table");
        tbl.style.marginTop = "8px";
        const thead = el("thead");
        const htr = el("tr");
        for (const h of ["Case ID", "Attack Type", "Status", "Detail"]) {
          htr.appendChild(el("th", "", h));
        }
        thead.appendChild(htr);
        tbl.appendChild(thead);
        const tbody = el("tbody");
        for (const sc of sec.cases) {
          const tr = el("tr");
          tr.appendChild(el("td", "", sc.case_id));
          tr.appendChild(el("td", "", sc.attack_type));
          const tdS = el("td");
          tdS.appendChild(el("span", sc.passed ? "badge badge-Improved" : "badge badge-Regressed", sc.passed ? "PASS" : "FAIL"));
          tr.appendChild(tdS);
          tr.appendChild(el("td", "", sc.detail));
          tbody.appendChild(tr);
        }
        tbl.appendChild(tbody);
        det.appendChild(tbl);
        secCard.appendChild(det);
      }
    }

    if (lat && (lat.baseline || lat.reranked)) {
      hasAny = true;
      latCard.style.display = "";
      latCard.innerHTML = "";
      const hdr = el("div", "panel-header");
      hdr.appendChild(el("h3", "", "Latency Telemetry Summary (ms)"));
      const rrRounds = lat.reranked ? lat.reranked.rounds : (lat.baseline ? lat.baseline.rounds : 0);
      const rrLim = lat.reranked ? lat.reranked.limit : (lat.baseline ? lat.baseline.limit : 0);
      hdr.appendChild(el("span", "subtitle", "Rounds: " + rrRounds + " | Limit: " + rrLim));
      latCard.appendChild(hdr);

      const tbl = el("table", "diff-table");
      const thead = el("thead");
      const htr = el("tr");
      for (const h of ["Stage", "Baseline Mean", "Baseline p95", "Reranked Mean", "Reranked p95"]) {
        htr.appendChild(el("th", "", h));
      }
      thead.appendChild(htr);
      tbl.appendChild(thead);
      const tbody = el("tbody");
      const stageLabels = [
        ["embed_ms", "Embedding (embed_ms)"],
        ["db_ms", "DB Retrieval (db_ms)"],
        ["rerank_ms", "Reranking (rerank_ms)"],
        ["total_ms", "Total (total_ms)"]
      ];
      for (const [sKey, sLabel] of stageLabels) {
        const bStage = lat.baseline ? lat.baseline[sKey] : null;
        const rStage = lat.reranked ? lat.reranked[sKey] : null;
        const tr = el("tr");
        tr.appendChild(el("td", "", sLabel));
        tr.appendChild(el("td", "", bStage ? fmtFloat(bStage.mean_ms, 3) : "Not recorded"));
        tr.appendChild(el("td", "", bStage ? fmtFloat(bStage.p95_ms, 3) : "Not recorded"));
        tr.appendChild(el("td", "", rStage ? fmtFloat(rStage.mean_ms, 3) : "Not recorded"));
        tr.appendChild(el("td", "", rStage ? fmtFloat(rStage.p95_ms, 3) : "Not recorded"));
        tbody.appendChild(tr);
      }
      tbl.appendChild(tbody);
      latCard.appendChild(tbl);
    }

    if (hasAny) {
      grid.style.display = "grid";
    }
  }

  function buildCardsAndTabs() {
    const titleText = META.report_title || "Retrieval & Reranking Inspection Report";
    document.title = titleText;
    document.getElementById("report-heading").textContent = titleText;

    document.getElementById("meta-line").textContent =
      "Source Artifacts: " + META.experiment_id + " vs " + META.baseline_id +
      " | Candidate Pool: " + META.candidate_k +
      " | Embedding: " + META.embedding_model +
      " | Reranker: " + (META.reranker_model || "N/A");

    const corpusParts = [
      "Dataset: " + (META.dataset_version || "unknown"),
      "Corpus: " + META.corpus_doc_count + " docs / " + META.corpus_chunk_count + " chunks",
      "DB Target: " + (META.db_target_display || "Offline / Synthetic")
    ];
    if (META.target_profile) corpusParts.push("Profile: " + META.target_profile);
    document.getElementById("corpus-line").textContent = corpusParts.join(" | ");

    document.getElementById("invariant-line").textContent =
      "Candidate-Set Invariant (@" + (META.max_k || META.candidate_k) + " unchanged): " +
      (META.at_20_preserved ? "PASS (0 lost / 0 added)" : "CHECK");

    const attentionCount = ALL_CASES.filter(
      (c) => c.verdict === "Regressed" || c.verdict === "Needs Manual Review"
    ).length;

    const metricsRowQuick = document.getElementById("overall-metrics-row");
    const jumpAttnLink = el(
      "a",
      "nav-btn",
      "Jump to " + attentionCount + " Attention Queries Deep-Dive"
    );
    jumpAttnLink.href = "#attention-section";
    jumpAttnLink.style.textDecoration = "none";
    metricsRowQuick.appendChild(jumpAttnLink);

    const vc = META.verdict_counts;
    const cardSpecs = [
      { id: "ALL", title: "All Queries", count: META.total_queries, sub: "Click to show all", cls: "" },
      { id: "Improved", title: "Improved", count: vc["Improved"], sub: "Relevant results ranked better", cls: "card-improved" },
      { id: "Unchanged", title: "Unchanged", count: vc["Unchanged"], sub: "Top-5 outcome remained same", cls: "card-unchanged" },
      { id: "Regressed", title: "Regressed", count: vc["Regressed"], sub: "Top-5 quality became worse", cls: "card-regressed" },
      { id: "Needs Manual Review", title: "Needs Manual Review", count: vc["Needs Manual Review"], sub: "Requires closer inspection", cls: "card-review" },
    ];

    cardsGrid.innerHTML = "";
    filterTabsRow.innerHTML = "";

    for (const spec of cardSpecs) {
      const btn = el("button", "summary-card-btn " + spec.cls);
      btn.type = "button";
      btn.setAttribute("data-verdict-card", spec.id);
      btn.appendChild(el("div", "card-label", spec.title + " (" + spec.count + ")"));
      btn.appendChild(el("div", "card-val", String(spec.count)));
      btn.appendChild(el("div", "card-sub", spec.sub));
      btn.addEventListener("click", () => selectVerdictFilter(spec.id));
      cardsGrid.appendChild(btn);

      const tab = el("button", "filter-tab-btn", (spec.id === "ALL" ? "All" : spec.title) + " (" + spec.count + ")");
      tab.type = "button";
      tab.setAttribute("data-verdict-tab", spec.id);
      tab.addEventListener("click", () => selectVerdictFilter(spec.id));
      filterTabsRow.appendChild(tab);
    }

    const metricsRow = document.getElementById("overall-metrics-row");
    const pk = META.primary_k || 5;
    const bTop = META.m7_overall_top5 || {};
    const rTop = META.m8_overall_top5 || {};

    function addMetricDeltaSpan(label, bVal, rVal) {
      if (bVal === null || bVal === undefined || rVal === null || rVal === undefined) return;
      const diff = Number(rVal) - Number(bVal);
      const span = el(
        "span",
        diff > 1e-6 ? "delta-pos" : (diff < -1e-6 ? "delta-neg" : ""),
        label + ": " + fmtFloat(bVal, 4) + " -> " + fmtFloat(rVal, 4) + " (" + fmtDelta(diff, 4) + ")"
      );
      metricsRow.appendChild(span);
    }

    addMetricDeltaSpan("HR@1", META.m7_hr1, META.m8_hr1);
    addMetricDeltaSpan("HR@" + pk, bTop.hit_rate, rTop.hit_rate);
    addMetricDeltaSpan("Recall@" + pk, bTop.recall, rTop.recall);
    addMetricDeltaSpan("Precision@" + pk, bTop.precision, rTop.precision);
    addMetricDeltaSpan("MRR@" + pk, bTop.mrr, rTop.mrr);
    addMetricDeltaSpan("nDCG@" + pk, bTop.ndcg, rTop.ndcg);
    addMetricDeltaSpan("Passage Hit@5", META.m7_pass5, META.m8_pass5);

    const tenants = Array.from(new Set(ALL_CASES.map((c) => c.tenant_label)));
    for (const t of tenants) {
      const opt = el("option", "", t);
      opt.value = t;
      tenantSelect.appendChild(opt);
    }

    renderOverallComparisonTable();
    renderSecurityAndLatencyCards();
  }

  function syncVerdictUI() {
    for (const btn of cardsGrid.querySelectorAll("[data-verdict-card]")) {
      const match = btn.getAttribute("data-verdict-card") === activeVerdict;
      btn.classList.toggle("is-active", match);
      btn.setAttribute("aria-pressed", match ? "true" : "false");
    }
    for (const tab of filterTabsRow.querySelectorAll("[data-verdict-tab]")) {
      const match = tab.getAttribute("data-verdict-tab") === activeVerdict;
      tab.classList.toggle("is-active", match);
      tab.setAttribute("aria-pressed", match ? "true" : "false");
    }
  }

  function selectVerdictFilter(verdictId) {
    activeVerdict = verdictId;
    syncVerdictUI();
    applyFiltersAndSort();
  }

  function sortCases(list) {
    const mode = sortSelect.value;
    const copy = list.slice();
    copy.sort((a, b) => {
      if (mode === "worst_regression") {
        const scoreDiff = a.improvement_score - b.improvement_score;
        if (Math.abs(scoreDiff) > 1e-9) return scoreDiff;
        const sevDiff = VERDICT_SEVERITY[a.verdict] - VERDICT_SEVERITY[b.verdict];
        if (sevDiff !== 0) return sevDiff;
        return a.case_id.localeCompare(b.case_id);
      }
      if (mode === "largest_improvement") {
        const scoreDiff = b.improvement_score - a.improvement_score;
        if (Math.abs(scoreDiff) > 1e-9) return scoreDiff;
        return a.case_id.localeCompare(b.case_id);
      }
      if (mode === "tenant") {
        const tDiff = a.tenant_label.localeCompare(b.tenant_label);
        if (tDiff !== 0) return tDiff;
        return a.case_id.localeCompare(b.case_id);
      }
      if (mode === "difficulty") {
        const dDiff = (DIFFICULTY_ORDER[a.difficulty] ?? 9) - (DIFFICULTY_ORDER[b.difficulty] ?? 9);
        if (dDiff !== 0) return dDiff;
        return a.case_id.localeCompare(b.case_id);
      }
      return a.case_id.localeCompare(b.case_id);
    });
    return copy;
  }

  function applyFiltersAndSort(preserveCaseId) {
    const tVal = tenantSelect.value;
    const dVal = diffSelect.value;
    const filtered = ALL_CASES.filter((c) => {
      if (activeVerdict !== "ALL" && c.verdict !== activeVerdict) return false;
      if (tVal !== "ALL" && c.tenant_label !== tVal) return false;
      if (dVal !== "ALL" && c.difficulty !== dVal) return false;
      return true;
    });
    filteredCases = sortCases(filtered);
    if (preserveCaseId) {
      const found = filteredCases.findIndex((c) => c.case_id === preserveCaseId);
      currentIndex = found >= 0 ? found : 0;
    } else {
      currentIndex = 0;
    }
    rebuildJumpAndStrip();
    renderCurrent();
  }

  function rebuildJumpAndStrip() {
    querySelect.innerHTML = "";
    filteredStrip.innerHTML = "";
    filteredStrip.appendChild(el("span", "subtitle", "Matching queries (" + filteredCases.length + "):"));

    if (filteredCases.length === 0) {
      const opt = el("option", "", "No matching queries");
      opt.value = "-1";
      querySelect.appendChild(opt);
      return;
    }

    filteredCases.forEach((c, idx) => {
      const opt = el("option", "", c.case_id + " [" + c.verdict + "] — " + c.query.slice(0, 48) + (c.query.length > 48 ? "..." : ""));
      opt.value = String(idx);
      querySelect.appendChild(opt);

      const pill = el("button", "query-pill-btn" + (idx === currentIndex ? " is-current" : ""), c.case_id);
      pill.type = "button";
      pill.title = c.verdict + ": " + c.query;
      pill.addEventListener("click", () => {
        currentIndex = idx;
        renderCurrent();
      });
      filteredStrip.appendChild(pill);
    });
  }

  function updateStripHighlight() {
    const pills = filteredStrip.querySelectorAll(".query-pill-btn");
    pills.forEach((p, idx) => {
      p.classList.toggle("is-current", idx === currentIndex);
    });
  }

  function verdictBadgeClass(v) {
    if (v === "Needs Manual Review") return "badge badge-Review";
    return "badge badge-" + v;
  }

  function retentionBadgeClass(label) {
    if (label === "Full relevant-chunk retention") return "badge retention-full";
    if (label === "Partial relevant-chunk retention") return "badge retention-partial";
    return "badge retention-loss";
  }

  function dispositionBadgeClass(disp) {
    if (!disp) return "badge badge-neutral";
    if (disp.includes("Stage-1 miss")) return "badge badge-miss";
    if (disp.startsWith("Promoted into Top") || disp.startsWith("Retained in Top")) return "badge badge-rel-promoted";
    if (disp.startsWith("Dropped outside Top")) return "badge badge-dropped";
    if (disp.startsWith("Moved down but retained")) return "badge badge-rel-demoted";
    return "badge badge-neutral";
  }

  let activeAttentionFilter = "ALL_ATTENTION";
  const attnTabsRow = document.getElementById("attention-filter-tabs");
  const attnCardsContainer = document.getElementById("attention-cards-container");
  const btnAttnExpandAll = document.getElementById("btn-attn-expand-all");
  const btnAttnCollapseAll = document.getElementById("btn-attn-collapse-all");

  function renderAttentionSection() {
    const baseTag = META.baseline_tag || "Baseline";
    const rrTag = META.reranked_tag || "Reranked";
    const attentionCases = ALL_CASES.filter(
      (c) => c.verdict === "Regressed" || c.verdict === "Needs Manual Review"
    );
    const regCount = attentionCases.filter((c) => c.verdict === "Regressed").length;
    const revCount = attentionCases.filter((c) => c.verdict === "Needs Manual Review").length;

    document.getElementById("attention-heading").textContent =
      "Detailed Analysis: Attention Queries (" + regCount + " Regressed & " + revCount + " Needs Manual Review)";
    document.getElementById("attention-subtitle").textContent =
      "Side-by-side " + baseTag + " vs. " + rrTag + " comparison with expected chunk retention, Stage-1 misses, and rank movements.";

    attnTabsRow.innerHTML = "";
    const attnSpecs = [
      { id: "ALL_ATTENTION", label: "All Attention Queries (" + attentionCases.length + ")" },
      { id: "Regressed", label: "Regressed (" + regCount + ")" },
      { id: "Needs Manual Review", label: "Needs Manual Review (" + revCount + ")" },
    ];
    for (const sp of attnSpecs) {
      const tab = el("button", "filter-tab-btn" + (activeAttentionFilter === sp.id ? " is-active" : ""), sp.label);
      tab.type = "button";
      tab.setAttribute("data-attention-filter", sp.id);
      tab.setAttribute("aria-pressed", activeAttentionFilter === sp.id ? "true" : "false");
      tab.addEventListener("click", () => {
        activeAttentionFilter = sp.id;
        renderAttentionSection();
      });
      attnTabsRow.appendChild(tab);
    }

    const visibleCases = attentionCases.filter((c) => {
      if (activeAttentionFilter === "ALL_ATTENTION") return true;
      return c.verdict === activeAttentionFilter;
    });

    attnCardsContainer.innerHTML = "";
    if (visibleCases.length === 0) {
      attnCardsContainer.appendChild(el("div", "subtitle", "No queries flagged for attention."));
      return;
    }

    for (const c of visibleCases) {
      const ret = c.retention_summary;
      const card = el("details", "attn-card" + (c.verdict === "Regressed" ? " is-regressed" : ""));
      card.open = true;
      card.setAttribute("data-attn-case", c.case_id);

      const summ = el("summary");
      const sLeft = el("div", "attn-summary-left");
      sLeft.appendChild(el("strong", "", c.case_id));
      sLeft.appendChild(el("span", verdictBadgeClass(c.verdict), c.verdict));
      sLeft.appendChild(el("span", retentionBadgeClass(ret.retention_label), ret.retention_label));
      sLeft.appendChild(el(
        "span",
        "badge badge-neutral",
        "Top-5 Relevant: " + ret.rel_top5_before + " -> " + ret.rel_top5_after + " (of " + ret.total_expected + ")"
      ));
      sLeft.appendChild(el("span", "", c.query));
      summ.appendChild(sLeft);

      summ.appendChild(el("div", "subtitle", "Click to expand/collapse"));
      card.appendChild(summ);

      const body = el("div", "attn-body");

      const metaBar = el("div", "query-banner");
      const mLeft = el("div");
      mLeft.appendChild(el("div", "subtitle", "Tenant: " + c.tenant_label + " | Difficulty: " + c.difficulty + " | Category: " + c.category));
      mLeft.appendChild(el("div", "query-title", c.query));
      metaBar.appendChild(mLeft);

      const jumpBtn = el("button", "nav-btn", "Open in Single-Query View");
      jumpBtn.type = "button";
      jumpBtn.addEventListener("click", () => {
        activeVerdict = c.verdict;
        tenantSelect.value = "ALL";
        diffSelect.value = "ALL";
        syncVerdictUI();
        applyFiltersAndSort(c.case_id);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
      metaBar.appendChild(jumpBtn);
      body.appendChild(metaBar);

      body.appendChild(el("div", "verdict-reason", "Why this verdict: " + c.verdict_reason));

      const countStrip = el("div", "query-metrics-strip");
      countStrip.appendChild(el("strong", "", "Relevant Chunks in Top-5: " + baseTag + "=" + ret.rel_top5_before + " -> " + rrTag + "=" + ret.rel_top5_after + " (Expected Total=" + ret.total_expected + ")"));
      countStrip.appendChild(el("span", "", "In Stage-1 Pool: " + baseTag + "=" + ret.rel_top20_before + " -> " + rrTag + "=" + ret.rel_top20_after));
      countStrip.appendChild(el("span", retentionBadgeClass(ret.retention_label), ret.retention_label));
      body.appendChild(countStrip);

      const expTbl = el("table", "diff-table");
      const eHead = el("thead");
      const eHtr = el("tr");
      for (const h of ["Expected Ground Truth Chunk", "Grade", "Orig Rank", "Reranked Rank", "Rank Change", "Disposition", "Cosine", "Rerank Score"]) {
        eHtr.appendChild(el("th", "", h));
      }
      eHead.appendChild(eHtr);
      expTbl.appendChild(eHead);
      const eBody = el("tbody");
      for (const ec of c.expected_chunks) {
        const tr = el("tr");
        const tdChunk = el("td");
        tdChunk.appendChild(el("strong", "", ec.document_title));
        const idTxt = "doc_id: " + ec.document_id + " | chunk #" + ec.chunk_index + (ec.chunk_id ? (" | chunk_id: " + ec.chunk_id) : "");
        tdChunk.appendChild(el("div", "subtitle", idTxt));
        tdChunk.appendChild(el("div", "subtitle", (ec.heading_path || []).join(" > ")));
        tr.appendChild(tdChunk);
        tr.appendChild(el("td", "", String(ec.relevance_grade)));
        tr.appendChild(el("td", "", ec.orig_rank !== null ? "#" + ec.orig_rank : "Outside Stage-1"));
        tr.appendChild(el("td", "", ec.new_rank !== null ? "#" + ec.new_rank : "Outside Stage-1"));
        const dTxt = fmtRankDelta(ec.rank_delta);
        const dCls = (ec.rank_delta !== null && ec.rank_delta > 0) ? "delta-pos" : ((ec.rank_delta !== null && ec.rank_delta < 0) ? "delta-neg" : "delta-zero");
        tr.appendChild(el("td", dCls, dTxt));
        const tdDisp = el("td");
        tdDisp.appendChild(el("span", dispositionBadgeClass(ec.disposition), ec.disposition));
        tr.appendChild(tdDisp);
        tr.appendChild(el("td", "", fmtFloat(ec.similarity_score, 4)));
        tr.appendChild(el("td", "", fmtRerankScore(ec)));
        eBody.appendChild(tr);
      }
      expTbl.appendChild(eBody);
      body.appendChild(expTbl);

      const sideGrid = el("div", "columns-grid");
      sideGrid.style.marginTop = "12px";

      function buildSideRankingList(titleText, rows, isAfter) {
        const panel = el("div", "panel");
        panel.appendChild(el("h4", "", titleText));
        const listBox = el("div", "side-rank-list");
        for (const r of rows) {
          let rowCls = "side-rank-row";
          if (r.is_relevant_chunk) {
            if (r.disposition && r.disposition.startsWith("Dropped outside")) rowCls += " is-rel-dropped";
            else if (r.disposition && r.disposition.startsWith("Promoted into")) rowCls += " is-rel-promoted";
            else if (r.disposition && r.disposition.startsWith("Moved down but")) rowCls += " is-rel-demoted";
            else rowCls += " is-rel";
          }
          const row = el("div", rowCls);
          const topLine = el("div", "rank-pills");
          topLine.appendChild(el("strong", "", isAfter ? (rrTag + " #" + (r.new_rank ?? "?")) : (baseTag + " #" + (r.orig_rank ?? "?"))));
          topLine.appendChild(el("span", "subtitle", isAfter ? ("(from " + baseTag + " #" + (r.orig_rank ?? "?") + ")") : ("(to " + rrTag + " #" + (r.new_rank ?? "?") + ")")));
          const deltaStr = fmtRankDelta(r.rank_delta);
          topLine.appendChild(el("span", (r.rank_delta !== null && r.rank_delta > 0) ? "delta-pos" : ((r.rank_delta !== null && r.rank_delta < 0) ? "delta-neg" : "delta-zero"), "Delta: " + deltaStr));
          topLine.appendChild(el("span", "", "Cosine: " + fmtFloat(r.cosine_score, 4)));
          topLine.appendChild(el("span", "", "Rerank: " + fmtRerankScore(r)));
          if (r.is_relevant_chunk) {
            topLine.appendChild(el("span", dispositionBadgeClass(r.disposition), "RELEVANT (G" + r.relevance_grade + "): " + r.disposition));
          } else {
            topLine.appendChild(el("span", "badge badge-neutral", "Irrelevant"));
          }
          row.appendChild(topLine);
          row.appendChild(el("div", "subtitle", r.document_title + " | chunk #" + r.chunk_index + (r.chunk_id ? (" | id: " + r.chunk_id.slice(0, 8) + "...") : "") + " | " + (r.heading_path || []).join(" > ")));
          listBox.appendChild(row);
        }
        panel.appendChild(listBox);
        return panel;
      }

      sideGrid.appendChild(buildSideRankingList(baseTag + " Original Candidates (PostgreSQL Cosine)", c.orig_top20, false));
      sideGrid.appendChild(buildSideRankingList("Final " + rrTag + " Top-5 Results (Cross-Encoder)", c.reranked_all20.slice(0, 5), true));
      body.appendChild(sideGrid);

      card.appendChild(body);
      attnCardsContainer.appendChild(card);
    }
  }

  btnAttnExpandAll.addEventListener("click", () => {
    for (const det of attnCardsContainer.querySelectorAll("details.attn-card")) det.open = true;
  });
  btnAttnCollapseAll.addEventListener("click", () => {
    for (const det of attnCardsContainer.querySelectorAll("details.attn-card")) det.open = false;
  });

  function buildBeforeAfterInvestigation(c) {
    const isReg = c.verdict === "Regressed";
    const box = el("div", "investigation-panel" + (isReg ? " is-regressed" : ""));
    const hdr = el("div", "panel-header");
    hdr.appendChild(el("h3", "", "Case Investigation: BEFORE vs. AFTER Top-5 Comparison (" + c.verdict + ")"));
    hdr.appendChild(el("span", "subtitle", "Only reordering of the existing Stage-1 candidate pool"));
    box.appendChild(hdr);

    const diff = c.top5_diff;
    const pills = el("div", "diff-summary-pills");
    const fmtChunkRef = (item) => "chunk #" + item.chunk_index + " (" + (item.orig_rank ?? "?") + "->" + (item.new_rank ?? "?") + (item.is_relevant_chunk ? ", RELEVANT" : "") + ")";

    pills.appendChild(el("span", "badge badge-rel-promoted", "Entered Top-5: " + (diff.entered_top5.length ? diff.entered_top5.map(fmtChunkRef).join(", ") : "None")));
    pills.appendChild(el("span", "badge badge-dropped", "Left Top-5: " + (diff.left_top5.length ? diff.left_top5.map(fmtChunkRef).join(", ") : "None")));
    pills.appendChild(el("span", "badge badge-neutral", "Top-5 Moved Up: " + (diff.moved_up.length ? diff.moved_up.map(fmtChunkRef).join(", ") : "None")));
    pills.appendChild(el("span", "badge badge-neutral", "Orig Top-5 Moved Down: " + (diff.moved_down.length ? diff.moved_down.map(fmtChunkRef).join(", ") : "None")));
    box.appendChild(pills);

    const grid = el("div", "before-after-grid");

    function buildMiniTable(titleText, rows, isAfter) {
      const wrap = el("div");
      wrap.appendChild(el("h4", "", titleText));
      const tbl = el("table", "diff-table");
      const thead = el("thead");
      const htr = el("tr");
      for (const h of [isAfter ? "New #" : "Orig #", isAfter ? "Orig #" : "New #", "Change", "Chunk", "Cosine", "Rerank", "Ground Truth"]) {
        htr.appendChild(el("th", "", h));
      }
      thead.appendChild(htr);
      tbl.appendChild(thead);

      const tbody = el("tbody");
      for (const r of rows) {
        const tr = el("tr");
        tr.appendChild(el("td", "", "#" + ((isAfter ? r.new_rank : r.orig_rank) ?? "?")));
        tr.appendChild(el("td", "", "#" + ((isAfter ? r.orig_rank : r.new_rank) ?? "?")));
        let moveLabel = "Same (0)";
        if (r.rank_delta === null || r.rank_delta === undefined) moveLabel = "N/A";
        else if (isAfter && (r.orig_rank ?? 999) > 5) moveLabel = "Entered Top-5 (+" + r.rank_delta + ")";
        else if (!isAfter && (r.new_rank ?? 999) > 5) moveLabel = "Left Top-5 (" + r.rank_delta + ")";
        else if (r.rank_delta > 0) moveLabel = "Moved Up (+" + r.rank_delta + ")";
        else if (r.rank_delta < 0) moveLabel = "Moved Down (" + r.rank_delta + ")";
        const tdMove = el("td", (r.rank_delta !== null && r.rank_delta > 0) ? "delta-pos" : ((r.rank_delta !== null && r.rank_delta < 0) ? "delta-neg" : "delta-zero"), moveLabel);
        tr.appendChild(tdMove);

        const tdDoc = el("td");
        tdDoc.appendChild(el("strong", "", r.document_title));
        tdDoc.appendChild(el("div", "subtitle", "doc: " + r.document_id.slice(0, 8) + "... | chunk #" + r.chunk_index));
        tr.appendChild(tdDoc);

        tr.appendChild(el("td", "", fmtFloat(r.cosine_score, 4)));
        tr.appendChild(el("td", "", fmtRerankScore(r)));
        const tdRel = el("td");
        tdRel.appendChild(el("span", r.is_relevant_chunk ? "badge badge-relevant" : "badge badge-neutral", r.is_relevant_chunk ? "Relevant (G" + r.relevance_grade + ")" : "Irrelevant"));
        tr.appendChild(tdRel);
        tbody.appendChild(tr);
      }
      tbl.appendChild(tbody);
      wrap.appendChild(tbl);
      return wrap;
    }

    grid.appendChild(buildMiniTable("BEFORE RERANKING (Original PostgreSQL Top-5)", diff.before_top5, false));
    grid.appendChild(buildMiniTable("AFTER RERANKING (Final Reranked Top-5)", diff.after_top5, true));
    box.appendChild(grid);
    return box;
  }

  function makeChunkCard(item, passages, isRerankedPanel) {
    const flags = item.flags || [];
    let cardCls = "chunk-card";
    if (flags.includes("dropped_from_top5")) cardCls += " chunk-dropped";
    else if (flags.includes("relevant_demoted")) cardCls += " chunk-rel-demoted";
    else if (flags.includes("relevant_promoted")) cardCls += " chunk-rel-promoted";
    else if (flags.includes("irrelevant_promoted") && isRerankedPanel) cardCls += " chunk-irrel-promoted";
    else if (item.is_relevant_chunk) cardCls += " chunk-relevant-stable";

    const card = el("div", cardCls);

    const topRow = el("div", "chunk-top-row");
    const rankPills = el("div", "rank-pills");
    if (isRerankedPanel) {
      rankPills.appendChild(el("span", "rank-chip", "Reranked Rank #" + (item.new_rank ?? "?")));
      rankPills.appendChild(el("span", "rank-chip", "Orig PG Rank #" + (item.orig_rank ?? "?")));
    } else {
      rankPills.appendChild(el("span", "rank-chip", "Orig PG Rank #" + (item.orig_rank ?? "?")));
      rankPills.appendChild(el("span", "rank-chip", "Reranked Rank #" + (item.new_rank ?? "?")));
    }

    let deltaText = "Rank Movement: N/A";
    let deltaCls = "delta-zero";
    if (item.rank_delta !== null && item.rank_delta !== undefined) {
      deltaText = item.rank_delta > 0
        ? "Moved Up +" + item.rank_delta
        : (item.rank_delta < 0 ? "Moved Down " + item.rank_delta : "No Rank Change (0)");
      deltaCls = item.rank_delta > 0 ? "delta-pos" : (item.rank_delta < 0 ? "delta-neg" : "delta-zero");
    }
    rankPills.appendChild(el("span", deltaCls, deltaText));
    topRow.appendChild(rankPills);

    const badgeWrap = el("div", "rank-pills");
    badgeWrap.appendChild(el(
      "span",
      item.is_relevant_chunk ? "badge badge-relevant" : "badge badge-neutral",
      item.is_relevant_chunk ? "Relevant (Grade " + item.relevance_grade + ")" : "Irrelevant"
    ));
    if (flags.includes("rescued_top5")) badgeWrap.appendChild(el("span", "badge badge-rescued", "Rescued into Top-5"));
    if (flags.includes("relevant_promoted")) badgeWrap.appendChild(el("span", "badge badge-rel-promoted", "Relevant Promoted"));
    if (flags.includes("relevant_demoted")) badgeWrap.appendChild(el("span", "badge badge-rel-demoted", "Relevant Demoted"));
    if (flags.includes("dropped_from_top5")) badgeWrap.appendChild(el("span", "badge badge-dropped", "Relevant Dropped from Top-5"));
    if (flags.includes("irrelevant_promoted")) badgeWrap.appendChild(el("span", "badge badge-irrel-promoted", "Irrelevant Promoted"));
    topRow.appendChild(badgeWrap);
    card.appendChild(topRow);

    const scoresRow = el("div", "scores-row");
    const cosEl = el("span");
    cosEl.appendChild(document.createTextNode("Stage-1 Cosine: "));
    cosEl.appendChild(el("strong", "", fmtFloat(item.cosine_score, 4)));
    scoresRow.appendChild(cosEl);

    const rrEl = el("span");
    rrEl.appendChild(document.createTextNode("Stage-2 Reranker Score: "));
    rrEl.appendChild(el("strong", "", fmtRerankScore(item)));
    scoresRow.appendChild(rrEl);
    card.appendChild(scoresRow);

    const metaDiv = el("div", "doc-meta");
    metaDiv.appendChild(el("strong", "", item.document_title));
    metaDiv.appendChild(document.createTextNode(" | doc_id: "));
    metaDiv.appendChild(el("code", "", item.document_id));
    metaDiv.appendChild(document.createTextNode(" | chunk_index: "));
    metaDiv.appendChild(el("code", "", String(item.chunk_index)));
    if (item.chunk_id) {
      metaDiv.appendChild(document.createTextNode(" | chunk_id: "));
      metaDiv.appendChild(el("code", "", item.chunk_id));
    }
    metaDiv.appendChild(document.createTextNode(" | tier: "));
    metaDiv.appendChild(el("code", "", item.access_level));
    metaDiv.appendChild(document.createElement("br"));
    metaDiv.appendChild(document.createTextNode("Heading Path: " + (item.heading_path || []).join(" > ")));
    card.appendChild(metaDiv);

    const det = el("details", "chunk-content");
    const summ = el("summary");
    summ.appendChild(el("strong", "", "Chunk Content (expand): "));
    summ.appendChild(document.createTextNode(item.excerpt));
    det.appendChild(summ);
    const fullPre = el("div", "chunk-full-text");
    renderHighlightedText(fullPre, item.full_content, passages);
    det.appendChild(fullPre);
    card.appendChild(det);

    return card;
  }

  function renderCurrent() {
    stage.innerHTML = "";
    updateStripHighlight();
    if (filteredCases.length === 0) {
      navCounter.textContent = "0 / 0";
      btnPrev.disabled = true;
      btnNext.disabled = true;
      stage.appendChild(el("div", "card", "No queries match the selected filters."));
      return;
    }

    if (currentIndex >= filteredCases.length) currentIndex = filteredCases.length - 1;
    querySelect.value = String(currentIndex);
    navCounter.textContent = "Query " + (currentIndex + 1) + " of " + filteredCases.length;
    btnPrev.disabled = currentIndex === 0;
    btnNext.disabled = currentIndex === filteredCases.length - 1;

    const c = filteredCases[currentIndex];
    const baseTag = META.baseline_tag || "Baseline";
    const rrTag = META.reranked_tag || "Reranked";
    const pk = c.primary_k || 5;
    const outer = el("div", "card");

    const banner = el("div", "query-banner");
    const left = el("div");
    left.appendChild(el("div", "subtitle", "Query ID: " + c.case_id + " • Tenant: " + c.tenant_label + " (" + c.org_id + ")"));
    left.appendChild(el("div", "query-title", c.query));
    const pills = el("div", "meta-pills");
    pills.appendChild(el("span", "badge badge-neutral", "Role: " + c.role_label));
    pills.appendChild(el("span", "badge badge-neutral", "Category: " + c.category));
    pills.appendChild(el("span", "badge badge-neutral", "Difficulty: " + c.difficulty));
    pills.appendChild(el("span", "badge badge-neutral", "Tiers: " + c.authorized_tiers.join(", ")));
    if (c.reranked === false && c.fallback_reason) {
      pills.appendChild(el("span", "badge badge-Review", "Fallback: " + c.fallback_reason));
    }
    left.appendChild(pills);
    banner.appendChild(left);

    const right = el("div");
    right.appendChild(el("span", verdictBadgeClass(c.verdict), "Verdict: " + c.verdict));
    banner.appendChild(right);
    outer.appendChild(banner);
    outer.appendChild(el("div", "verdict-reason", "Why this verdict (" + baseTag + " vs " + rrTag + "): " + c.verdict_reason));

    const mc = c.metrics_compare;
    const strip = el("div", "query-metrics-strip");
    const pairs = [
      ["HR@1", mc.hr1_base, mc.hr1_new],
      ["HR@" + pk, mc.hr5_base, mc.hr5_new],
      ["Recall@" + pk, mc.rec5_base, mc.rec5_new],
      ["Precision@1", mc.prec1_base, mc.prec1_new],
      ["Precision@" + pk, mc.prec5_base, mc.prec5_new],
      ["MRR@" + pk, mc.mrr5_base, mc.mrr5_new],
      ["nDCG@" + pk, mc.ndcg5_base, mc.ndcg5_new],
      ["Passage Hit@5", mc.pass5_base, mc.pass5_new],
    ];
    for (const [name, bVal, nVal] of pairs) {
      if (bVal === null || bVal === undefined || nVal === null || nVal === undefined) continue;
      const span = el("span");
      const diff = Number(nVal) - Number(bVal);
      span.textContent = name + ": " + fmtFloat(bVal, 4) + " -> " + fmtFloat(nVal, 4) + " (" + fmtDelta(diff, 4) + ")";
      if (diff > 1e-6) span.className = "delta-pos";
      else if (diff < -1e-6) span.className = "delta-neg";
      strip.appendChild(span);
    }
    outer.appendChild(strip);

    const isDifficult = (c.verdict === "Regressed" || c.verdict === "Needs Manual Review");
    if (isDifficult || forceTop5DiffExpanded) {
      outer.appendChild(buildBeforeAfterInvestigation(c));
    }
    if (!isDifficult) {
      const toggleDiffBtn = el("button", "nav-btn", forceTop5DiffExpanded ? "Hide Before/After Top-5 Table" : "Show Before/After Top-5 Table");
      toggleDiffBtn.type = "button";
      toggleDiffBtn.style.marginBottom = "12px";
      toggleDiffBtn.addEventListener("click", () => {
        forceTop5DiffExpanded = !forceTop5DiffExpanded;
        renderCurrent();
      });
      outer.appendChild(toggleDiffBtn);
    }

    const expBox = el("div", "expected-box");
    expBox.appendChild(el("h3", "", "Expected Documents & Relevant Chunks (Ground Truth)"));
    if (c.expected_documents && c.expected_documents.length > 0) {
      const docsLine = el("div", "subtitle");
      docsLine.style.marginBottom = "6px";
      docsLine.textContent = "Expected Documents: " + c.expected_documents.map(
        (d) => d.document_title + " (" + d.document_id + (d.access_level ? ", " + d.access_level : "") + ")"
      ).join(" | ");
      expBox.appendChild(docsLine);
    }
    expBox.appendChild(el("div", "subtitle", "Expected answer phrases: " + ((c.expected_passages && c.expected_passages.length) ? c.expected_passages.join(" | ") : "None")));

    for (const ec of c.expected_chunks) {
      const isMiss = (ec.orig_rank === null || ec.orig_rank === undefined);
      const itemDiv = el("div", "expected-item" + (isMiss ? " is-stage1-miss" : ""));
      const origTxt = !isMiss ? ("Orig PG Rank #" + ec.orig_rank) : "Outside Stage-1 Candidate Set (Miss)";
      const newTxt = (ec.new_rank !== null && ec.new_rank !== undefined) ? ("Reranked Rank #" + ec.new_rank) : "Not Retrieved";
      const cosTxt = "Cosine: " + fmtFloat(ec.similarity_score, 4);
      const rrTxt = "Rerank: " + fmtRerankScore(ec);
      const head = el("div");
      head.appendChild(el("strong", "", ec.document_title));
      head.appendChild(document.createTextNode(" | doc_id: "));
      head.appendChild(el("code", "", ec.document_id));
      head.appendChild(document.createTextNode(" | chunk_index: "));
      head.appendChild(el("code", "", String(ec.chunk_index)));
      if (ec.chunk_id) {
        head.appendChild(document.createTextNode(" | chunk_id: "));
        head.appendChild(el("code", "", ec.chunk_id));
      }
      head.appendChild(document.createTextNode(" | Grade " + ec.relevance_grade + " | " + origTxt + " -> " + newTxt + " | " + cosTxt + " | " + rrTxt + " "));
      head.appendChild(el("span", dispositionBadgeClass(ec.disposition), ec.disposition));
      itemDiv.appendChild(head);
      itemDiv.appendChild(el("div", "subtitle", "Heading Path: " + (ec.heading_path || []).join(" > ")));
      const expDet = el("details", "chunk-content");
      expDet.appendChild(el("summary", "", "View expected ground-truth chunk text"));
      const fullTxt = el("div", "chunk-full-text");
      renderHighlightedText(fullTxt, ec.full_content, c.expected_passages);
      expDet.appendChild(fullTxt);
      itemDiv.appendChild(expDet);
      expBox.appendChild(itemDiv);
    }
    outer.appendChild(expBox);
    stage.appendChild(outer);

    const cols = el("div", "columns-grid");

    const leftPanel = el("div", "panel");
    const leftHeader = el("div", "panel-header");
    leftHeader.appendChild(el("h3", "", showAll20Reranked ? ("Reranked All " + c.reranked_all20.length + " Results") : "Final Reranked Top-5 Results"));
    const toggleBtn = el("button", "nav-btn", showAll20Reranked ? "Show Top-5 Only" : ("Show All " + c.reranked_all20.length + " Reranked"));
    toggleBtn.type = "button";
    toggleBtn.addEventListener("click", () => {
      showAll20Reranked = !showAll20Reranked;
      renderCurrent();
    });
    leftHeader.appendChild(toggleBtn);
    leftPanel.appendChild(leftHeader);
    const rrSlice = showAll20Reranked ? c.reranked_all20 : c.reranked_all20.slice(0, 5);
    for (const item of rrSlice) {
      leftPanel.appendChild(makeChunkCard(item, c.expected_passages, true));
    }
    cols.appendChild(leftPanel);

    const rightPanel = el("div", "panel");
    const rightHeader = el("div", "panel-header");
    rightHeader.appendChild(el("h3", "", "Original PostgreSQL Top-" + c.orig_top20.length + " Ranking"));
    rightHeader.appendChild(el("span", "subtitle", "Ordered by Stage-1 Cosine Similarity"));
    rightPanel.appendChild(rightHeader);
    for (const item of c.orig_top20) {
      rightPanel.appendChild(makeChunkCard(item, c.expected_passages, false));
    }
    cols.appendChild(rightPanel);

    stage.appendChild(cols);
  }

  tenantSelect.addEventListener("change", () => applyFiltersAndSort());
  diffSelect.addEventListener("change", () => applyFiltersAndSort());
  sortSelect.addEventListener("change", () => {
    const curCase = filteredCases[currentIndex] ? filteredCases[currentIndex].case_id : null;
    applyFiltersAndSort(curCase);
  });
  querySelect.addEventListener("change", () => {
    const val = parseInt(querySelect.value, 10);
    if (!Number.isNaN(val) && val >= 0) {
      currentIndex = val;
      renderCurrent();
    }
  });
  btnPrev.addEventListener("click", () => {
    if (currentIndex > 0) {
      currentIndex -= 1;
      renderCurrent();
    }
  });
  btnNext.addEventListener("click", () => {
    if (currentIndex < filteredCases.length - 1) {
      currentIndex += 1;
      renderCurrent();
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.target && (e.target.tagName === "SELECT" || e.target.tagName === "INPUT")) return;
    if (e.key === "ArrowLeft" && currentIndex > 0) {
      currentIndex -= 1;
      renderCurrent();
    } else if (e.key === "ArrowRight" && currentIndex < filteredCases.length - 1) {
      currentIndex += 1;
      renderCurrent();
    }
  });

  buildCardsAndTabs();
  syncVerdictUI();
  applyFiltersAndSort();
  renderAttentionSection();
})();
</script>
</body>
</html>
"""


def render_reranking_inspection_html(
    *,
    m7_dir: Union[str, Path] = DEFAULT_M7_DIR,
    m8_dir: Union[str, Path] = DEFAULT_M8_DIR,
    data_dir: Optional[Union[str, Path]] = DEFAULT_DATA_DIR,
    manifest: Optional[CorpusManifest] = None,
    dataset: Optional[EvalDataset] = None,
    security_path: Optional[Union[str, Path]] = None,
    security_data: Optional[Mapping[str, Any]] = None,
    tenant_labels: Optional[Mapping[str, str]] = None,
    report_title: Optional[str] = None,
) -> str:
    """Render standalone self-contained HTML inspection report from saved artifacts."""
    payload = build_inspection_payload(
        m7_dir=m7_dir,
        m8_dir=m8_dir,
        data_dir=data_dir,
        manifest=manifest,
        dataset=dataset,
        security_path=security_path,
        security_data=security_data,
        tenant_labels=tenant_labels,
        report_title=report_title,
    )
    safe_json = json.dumps(payload, ensure_ascii=True).replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__DATA_JSON__", safe_json)


def generate_reranking_inspection_report(
    *,
    m7_dir: Union[str, Path] = DEFAULT_M7_DIR,
    m8_dir: Union[str, Path] = DEFAULT_M8_DIR,
    data_dir: Optional[Union[str, Path]] = DEFAULT_DATA_DIR,
    output_path: Optional[Union[str, Path]] = None,
    manifest: Optional[CorpusManifest] = None,
    dataset: Optional[EvalDataset] = None,
    security_path: Optional[Union[str, Path]] = None,
    security_data: Optional[Mapping[str, Any]] = None,
    tenant_labels: Optional[Mapping[str, str]] = None,
    report_title: Optional[str] = None,
) -> Path:
    """Write self-contained HTML inspection report without modifying baseline artifacts."""
    resolved_out = (
        Path(output_path)
        if output_path is not None
        else (Path(m8_dir) / "reranking_inspection.html")
    )
    if resolved_out.name == "evaluation_report.html":
        raise ValueError("Refusing to overwrite evaluation_report.html")
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    html_content = render_reranking_inspection_html(
        m7_dir=m7_dir,
        m8_dir=m8_dir,
        data_dir=data_dir,
        manifest=manifest,
        dataset=dataset,
        security_path=security_path,
        security_data=security_data,
        tenant_labels=tenant_labels,
        report_title=report_title,
    )
    resolved_out.write_text(html_content, encoding="utf-8")
    return resolved_out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for offline HTML inspection report generation."""
    parser = argparse.ArgumentParser(
        prog="python -m src.rag.evaluation.inspection",
        description="Generate self-contained HTML retrieval & reranking inspection report from saved artifacts.",
    )
    parser.add_argument("--baseline-dir", default=str(DEFAULT_M7_DIR))
    parser.add_argument("--reranked-dir", default=str(DEFAULT_M8_DIR))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--security-report", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--title", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    out = generate_reranking_inspection_report(
        m7_dir=args.baseline_dir,
        m8_dir=args.reranked_dir,
        data_dir=args.data_dir,
        security_path=args.security_report,
        output_path=args.output,
        report_title=args.title,
    )
    print(f"Generated {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
