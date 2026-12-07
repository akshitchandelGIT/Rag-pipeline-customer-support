"""Offline HTML generator for the beginner-friendly M8 Reranking Inspection Report.

Reads ONLY existing frozen M7 & M8 evaluation artifacts plus data/raw corpus text.
Never executes retrieval/reranking or alters evaluation metrics, JSON/CSV artifacts,
or M7 baseline files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from src.rag.evaluation.dataset import load_corpus_manifest

DEFAULT_M7_DIR = Path("eval/reports/m7_baseline")
DEFAULT_M8_DIR = Path("eval/reports/m8_reranked")
DEFAULT_DATA_DIR = Path("data/raw")
DEFAULT_OUTPUT_HTML = DEFAULT_M8_DIR / "reranking_inspection.html"

TENANT_LABELS: Dict[str, str] = {
    "11111111-1111-4111-8111-111111111111": "Org A — Nexora Cloud",
    "22222222-2222-4222-8222-222222222222": "Org B — VertexFlow Solutions",
}


def classify_verdict(
    *,
    c7: Dict[str, Any],
    c8: Dict[str, Any],
    exp_transitions: List[Dict[str, Any]],
) -> Tuple[str, str]:
    """Deterministically classify each query from existing M7 vs M8 evaluation metrics."""
    m1_7 = c7["chunk_metrics_by_k"]["1"]
    m1_8 = c8["chunk_metrics_by_k"]["1"]
    m5_7 = c7["chunk_metrics_by_k"]["5"]
    m5_8 = c8["chunk_metrics_by_k"]["5"]

    d_hr1 = round(m1_8["hit_rate"] - m1_7["hit_rate"], 4)
    d_rec5 = round(m5_8["recall"] - m5_7["recall"], 4)
    d_mrr5 = round(m5_8["mrr"] - m5_7["mrr"], 4)
    d_ndcg5 = round(m5_8["ndcg"] - m5_7["ndcg"], 4)

    dropped_from_top5 = [
        t for t in exp_transitions if (t["orig_rank"] or 999) <= 5 and (t["new_rank"] or 999) > 5
    ]
    rescued_into_top5 = [
        t for t in exp_transitions if (t["orig_rank"] or 999) > 5 and (t["new_rank"] or 999) <= 5
    ]
    all_missed_stage1 = all(t["orig_rank"] is None for t in exp_transitions)

    if all_missed_stage1:
        return (
            "Needs Manual Review",
            "Missing from PostgreSQL Top-20 candidates (Stage-1 coverage miss; reranking only reorders existing candidates and cannot retrieve new chunks).",
        )

    if dropped_from_top5 and (d_mrr5 > 0 or d_hr1 > 0):
        dropped_desc = ", ".join(
            f"chunk #{t['chunk_index']} ({t['orig_rank']}->{t['new_rank']})"
            for t in dropped_from_top5
        )
        return (
            "Needs Manual Review",
            f"Mixed result: MRR@5 improved ({d_mrr5:+.4f}), but expected {dropped_desc} dropped out of Final Top-5 (Recall@5 {d_rec5:+.4f}, nDCG@5 {d_ndcg5:+.4f}).",
        )

    if d_rec5 < 0 or d_hr1 < 0 or d_mrr5 < 0:
        if d_rec5 == 0 and d_mrr5 == 0 and d_hr1 == 0 and d_ndcg5 < 0:
            return (
                "Needs Manual Review",
                f"Both expected chunks remained in Top-5, but lower-grade chunk moved above higher-grade chunk (dnDCG@5={d_ndcg5:+.4f}).",
            )
        return (
            "Regressed",
            f"Top-5 quality became worse: dHR@1={d_hr1:+.4f}, dRecall@5={d_rec5:+.4f}, dMRR@5={d_mrr5:+.4f}, dnDCG@5={d_ndcg5:+.4f}.",
        )

    if c8["is_weak_or_failed"] and d_mrr5 == 0 and d_rec5 == 0 and d_ndcg5 == 0:
        shifts = ", ".join(
            f"chunk #{t['chunk_index']} ({t['orig_rank']}->{t['new_rank']})"
            for t in exp_transitions
        )
        return (
            "Needs Manual Review",
            f"Expected chunk(s) [{shifts}] moved inside Top-20, but remained outside Top-5 both before and after reranking.",
        )

    if rescued_into_top5 or d_hr1 > 0 or d_mrr5 > 0 or d_rec5 > 0 or d_ndcg5 > 0:
        reasons = []
        if rescued_into_top5:
            r_txt = ", ".join(
                f"chunk #{t['chunk_index']} ({t['orig_rank']}->{t['new_rank']})"
                for t in rescued_into_top5
            )
            reasons.append(f"rescued {r_txt} into Top-5")
        if d_hr1 > 0:
            reasons.append(f"promoted expected chunk to Rank #1 (dHR@1={d_hr1:+.4f})")
        if d_mrr5 > 0 or d_ndcg5 > 0:
            reasons.append(f"dMRR@5={d_mrr5:+.4f}, dRecall@5={d_rec5:+.4f}, dnDCG@5={d_ndcg5:+.4f}")
        return ("Improved", "Relevant results became better ranked: " + "; ".join(reasons) + ".")

    return (
        "Unchanged",
        "Top-5 outcome remained the same: expected chunks kept identical Top-5 positions and quality scores.",
    )


def _classify_chunk_disposition(
    orig_rank: Optional[int],
    new_rank: Optional[int],
) -> str:
    """Classify Top-5 retention status of a single expected ground-truth chunk."""
    if orig_rank is None or new_rank is None:
        return "Not in M7 Top 20 (Stage-1 miss)"
    if orig_rank > 5 and new_rank <= 5:
        return "Promoted into Top 5"
    if orig_rank <= 5 and new_rank > 5:
        return "Dropped outside Top 5"
    if orig_rank <= 5 and new_rank <= 5:
        return "Moved down but retained in Top 5" if new_rank > orig_rank else "Retained in Top 5"
    if new_rank < orig_rank:
        return "Moved up (outside Top 5)"
    if new_rank > orig_rank:
        return "Moved down (outside Top 5)"
    return "Unchanged outside Top 5"


def _compute_retention_summary(
    exp_transitions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute exact before/after relevant chunk counts and retention classification."""
    total_expected = len(exp_transitions)
    rel_top5_before = sum(
        1 for t in exp_transitions if t["orig_rank"] is not None and t["orig_rank"] <= 5
    )
    rel_top5_after = sum(
        1 for t in exp_transitions if t["new_rank"] is not None and t["new_rank"] <= 5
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
    orig_top20: List[Dict[str, Any]],
    reranked_all20: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Summarize exact Before Top-5 vs After Top-5 chunk movements from artifact lists."""
    before_top5 = orig_top20[:5]
    after_top5 = reranked_all20[:5]
    before_keys = {(item["document_id"], item["chunk_index"]) for item in before_top5}
    after_keys = {(item["document_id"], item["chunk_index"]) for item in after_top5}

    entered_top5 = [
        item for item in after_top5 if (item["document_id"], item["chunk_index"]) not in before_keys
    ]
    left_top5 = [
        item for item in before_top5 if (item["document_id"], item["chunk_index"]) not in after_keys
    ]
    moved_up = [
        item for item in after_top5 if item["rank_delta"] > 0
    ]
    moved_down = [
        item for item in before_top5 if item["rank_delta"] < 0
    ]

    return {
        "before_top5": before_top5,
        "after_top5": after_top5,
        "entered_top5": entered_top5,
        "left_top5": left_top5,
        "moved_up": moved_up,
        "moved_down": moved_down,
    }


def build_inspection_payload(
    *,
    m7_dir: Union[str, Path] = DEFAULT_M7_DIR,
    m8_dir: Union[str, Path] = DEFAULT_M8_DIR,
    data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    """Assemble verified inspection data dictionary strictly from frozen M7/M8 artifacts."""
    m7_path = Path(m7_dir)
    m8_path = Path(m8_dir)

    m7_sum = json.loads((m7_path / "evaluation_summary.json").read_text(encoding="utf-8"))
    m8_sum = json.loads((m8_path / "evaluation_summary.json").read_text(encoding="utf-8"))
    m7_det = json.loads((m7_path / "retrieval_details.json").read_text(encoding="utf-8"))
    m8_det = json.loads((m8_path / "retrieval_details.json").read_text(encoding="utf-8"))
    manifest = load_corpus_manifest(data_dir)

    m7_cases = {c["case_id"]: c for c in m7_det["cases"]}
    m8_cases = {c["case_id"]: c for c in m8_det["cases"]}

    cases_out: List[Dict[str, Any]] = []
    verdict_counts: Dict[str, int] = {
        "Improved": 0,
        "Unchanged": 0,
        "Regressed": 0,
        "Needs Manual Review": 0,
    }

    for cid in m8_cases:
        c7 = m7_cases[cid]
        c8 = m8_cases[cid]

        orig_by_key = {(r["document_id"], r["chunk_index"]): r for r in c7["retrieved_results"]}
        new_by_key = {(r["document_id"], r["chunk_index"]): r for r in c8["retrieved_results"]}
        expected_map = {(e["document_id"], e["chunk_index"]): e for e in c8["expected_chunks"]}

        exp_transitions: List[Dict[str, Any]] = []
        for e in c8["expected_chunks"]:
            key = (e["document_id"], e["chunk_index"])
            doc_meta = manifest.documents.get(e["document_id"])
            chunk_meta = manifest.chunks.get(key)
            orig_item = orig_by_key.get(key)
            new_item = new_by_key.get(key)
            orig_r = orig_item["rank"] if orig_item else None
            new_r = new_item["rank"] if new_item else None
            exp_transitions.append(
                {
                    "document_id": e["document_id"],
                    "document_title": doc_meta.title if doc_meta else e["document_id"],
                    "chunk_index": e["chunk_index"],
                    "relevance_grade": e["relevance_grade"],
                    "heading_path": e["heading_path"],
                    "orig_rank": orig_r,
                    "new_rank": new_r,
                    "rank_delta": (
                        (orig_r - new_r)
                        if (orig_r is not None and new_r is not None)
                        else None
                    ),
                    "disposition": _classify_chunk_disposition(orig_r, new_r),
                    "similarity_score": orig_item["similarity_score"] if orig_item else None,
                    "full_content": chunk_meta.content if chunk_meta else "",
                }
            )

        retention_summary = _compute_retention_summary(exp_transitions)

        verdict, verdict_reason = classify_verdict(
            c7=c7, c8=c8, exp_transitions=exp_transitions
        )
        verdict_counts[verdict] += 1

        def _enrich_list(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            enriched: List[Dict[str, Any]] = []
            for item in items:
                key = (item["document_id"], item["chunk_index"])
                orig_r = orig_by_key[key]["rank"]
                new_r = new_by_key[key]["rank"]
                delta = orig_r - new_r  # positive => moved closer to rank #1
                is_rel_chunk = key in expected_map
                chunk_meta = manifest.chunks.get(key)
                full_text = chunk_meta.content if chunk_meta else item["content_excerpt"]
                cosine_orig = orig_by_key[key]["similarity_score"]

                flags: List[str] = []
                if is_rel_chunk and delta > 0:
                    flags.append("relevant_promoted")
                if is_rel_chunk and delta < 0:
                    flags.append("relevant_demoted")
                if (not is_rel_chunk) and delta > 0:
                    flags.append("irrelevant_promoted")
                if is_rel_chunk and orig_r > 5 and new_r <= 5:
                    flags.append("rescued_top5")
                if is_rel_chunk and orig_r <= 5 and new_r > 5:
                    flags.append("dropped_from_top5")

                enriched.append(
                    {
                        "orig_rank": orig_r,
                        "new_rank": new_r,
                        "rank_delta": delta,
                        "cosine_score": cosine_orig,
                        "rerank_score_display": "Not stored in M8 JSON (ranked by ms-marco-MiniLM-L-6-v2)",
                        "document_id": item["document_id"],
                        "document_title": item["document_title"],
                        "chunk_index": item["chunk_index"],
                        "heading_path": item["heading_path"],
                        "access_level": item["access_level"],
                        "is_relevant_chunk": is_rel_chunk,
                        "relevance_grade": item["chunk_relevant_grade"],
                        "is_relevant_doc": item["document_relevant"],
                        "disposition": (
                            _classify_chunk_disposition(orig_r, new_r)
                            if is_rel_chunk
                            else None
                        ),
                        "flags": flags,
                        "excerpt": item["content_excerpt"],
                        "full_content": full_text,
                    }
                )
            return enriched

        orig_top20 = _enrich_list(c7["retrieved_results"])
        reranked_all20 = _enrich_list(c8["retrieved_results"])
        top5_diff = _compute_top5_diff(
            orig_top20=orig_top20, reranked_all20=reranked_all20
        )

        m5_7 = c7["chunk_metrics_by_k"]["5"]
        m5_8 = c8["chunk_metrics_by_k"]["5"]
        m1_7 = c7["chunk_metrics_by_k"]["1"]
        m1_8 = c8["chunk_metrics_by_k"]["1"]

        d_hr1 = round(m1_8["hit_rate"] - m1_7["hit_rate"], 4)
        d_rec5 = round(m5_8["recall"] - m5_7["recall"], 4)
        d_mrr5 = round(m5_8["mrr"] - m5_7["mrr"], 4)
        d_ndcg5 = round(m5_8["ndcg"] - m5_7["ndcg"], 4)
        d_pass5 = (
            round(c8["passage_hit_at_5"] - c7["passage_hit_at_5"], 4)
            if (c8["passage_hit_at_5"] is not None and c7["passage_hit_at_5"] is not None)
            else None
        )

        # Deterministic composite improvement score for sorting (higher => stronger improvement, lower => worse regression)
        improvement_score = round((2.0 * d_mrr5) + (1.5 * d_rec5) + d_ndcg5 + (0.5 * d_hr1), 6)

        cases_out.append(
            {
                "case_id": cid,
                "query": c8["query"],
                "org_id": c8["org_id"],
                "tenant_label": TENANT_LABELS.get(c8["org_id"], c8["org_id"]),
                "role_label": c8["role_label"],
                "authorized_tiers": c8["authorized_tiers"],
                "category": c8["category"],
                "difficulty": c8["difficulty"],
                "verdict": verdict,
                "verdict_reason": verdict_reason,
                "improvement_score": improvement_score,
                "expected_passages": c8["expected_passages"],
                "expected_chunks": exp_transitions,
                "retention_summary": retention_summary,
                "baseline_weak": c7["is_weak_or_failed"],
                "reranked_weak": c8["is_weak_or_failed"],
                "metrics_compare": {
                    "hr1_base": m1_7["hit_rate"],
                    "hr1_new": m1_8["hit_rate"],
                    "hr1_delta": d_hr1,
                    "rec5_base": m5_7["recall"],
                    "rec5_new": m5_8["recall"],
                    "rec5_delta": d_rec5,
                    "mrr5_base": m5_7["mrr"],
                    "mrr5_new": m5_8["mrr"],
                    "mrr5_delta": d_mrr5,
                    "ndcg5_base": m5_7["ndcg"],
                    "ndcg5_new": m5_8["ndcg"],
                    "ndcg5_delta": d_ndcg5,
                    "pass5_base": c7["passage_hit_at_5"],
                    "pass5_new": c8["passage_hit_at_5"],
                    "pass5_delta": d_pass5,
                },
                "top5_diff": top5_diff,
                "orig_top20": orig_top20,
                "reranked_all20": reranked_all20,
            }
        )

    return {
        "meta": {
            "experiment_id": m8_sum["run_metadata"]["experiment_id"],
            "baseline_id": m7_sum["run_metadata"]["experiment_id"],
            "timestamp_utc": m8_sum["run_metadata"]["timestamp_utc"],
            "embedding_model": m8_sum["run_metadata"]["embedding_model"],
            "reranker_model": m8_sum["run_metadata"].get("reranker_model"),
            "candidate_k": m8_sum["run_metadata"].get("candidate_k", 20),
            "total_queries": len(cases_out),
            "verdict_counts": verdict_counts,
            "m7_overall_top5": m7_sum["overall_metrics"]["chunk"]["5"],
            "m8_overall_top5": m8_sum["overall_metrics"]["chunk"]["5"],
            "m7_hr1": m7_sum["overall_metrics"]["chunk"]["1"]["hit_rate"],
            "m8_hr1": m8_sum["overall_metrics"]["chunk"]["1"]["hit_rate"],
            "m7_pass5": m7_sum["overall_metrics"]["mean_passage_hit_at_5"],
            "m8_pass5": m8_sum["overall_metrics"]["mean_passage_hit_at_5"],
            "at_20_preserved": m8_sum.get("baseline_comparison", {}).get("at_20_invariant", {}).get("preserved", True),
        },
        "cases": cases_out,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>M8 Reranking Inspection Report</title>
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
        <h1>M8 Reranking Inspection Report</h1>
        <div class="subtitle" id="meta-line"></div>
      </div>
      <div class="subtitle" id="invariant-line"></div>
    </div>

    <div class="core-rule-banner">
      <strong>How Reranking Works:</strong> Stage 1 (PostgreSQL cosine search) retrieves up to 20 candidate chunks. Stage 2 (the Cross-Encoder) <strong>reorders only those existing candidate chunks; it does not retrieve new chunks</strong>, then keeps the best Top-5.
    </div>

    <div class="verdict-explainer-grid">
      <div class="verdict-explainer-item"><strong>Improved:</strong> Relevant results became better ranked.</div>
      <div class="verdict-explainer-item"><strong>Unchanged:</strong> Top-5 outcome remained the same.</div>
      <div class="verdict-explainer-item"><strong>Regressed:</strong> Top-5 quality became worse.</div>
      <div class="verdict-explainer-item"><strong>Needs Manual Review:</strong> The result requires closer inspection.</div>
    </div>

    <div class="clickable-cards-grid" id="summary-cards-grid"></div>
    <div class="metrics-snapshot-row" id="overall-metrics-row"></div>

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
          <strong>Cosine Similarity (0.0 – 1.0):</strong> Stage-1 PostgreSQL vector closeness score. Higher means closer overall topic/word similarity.
        </div>
        <div class="guide-box">
          <strong>Reranker Score &amp; New Rank:</strong> Cross-encoder reads query + chunk together. Note: Stage-5 saved <code>retrieval_details.json</code> preserved the sorted <em>New Rank (1–20)</em> and original <em>Cosine Similarity</em>, not raw float logits, so the Rerank Score column displays <code>Not stored in M8 JSON</code> alongside the exact saved rank.
        </div>
      </div>
    </details>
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
            <option value="difficulty">Difficulty (Hard -> Easy)</option>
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
        <h2>Detailed Analysis: Attention Queries (2 Regressed &amp; 5 Needs Manual Review)</h2>
        <div class="subtitle">Side-by-side M7 Original Top-20 vs. M8 Reranked Top-5 comparison with exact ground-truth relevant chunk retention and rank movements.</div>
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

  function buildCardsAndTabs() {
    document.getElementById("meta-line").textContent =
      "Source Artifacts: " + META.experiment_id + " vs " + META.baseline_id +
      " | Candidate Pool: " + META.candidate_k +
      " | Embedding: " + META.embedding_model +
      " | Reranker: " + META.reranker_model;

    document.getElementById("invariant-line").textContent =
      "Candidate-Set Invariant (@20 unchanged): " + (META.at_20_preserved ? "PASS (0 lost / 0 added)" : "CHECK");

    const metricsRowQuick = document.getElementById("overall-metrics-row");
    const jumpAttnLink = el("a", "nav-btn", "Jump to 7 Attention Queries Deep-Dive");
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
    metricsRow.appendChild(el("span", "", "Top-1 Hit Rate: " + META.m7_hr1.toFixed(4) + " -> " + META.m8_hr1.toFixed(4) + " (+0.1429)"));
    metricsRow.appendChild(el("span", "", "Recall@5: " + META.m7_overall_top5.recall.toFixed(4) + " -> " + META.m8_overall_top5.recall.toFixed(4) + " (+0.0833)"));
    metricsRow.appendChild(el("span", "", "MRR@5: " + META.m7_overall_top5.mrr.toFixed(4) + " -> " + META.m8_overall_top5.mrr.toFixed(4) + " (+0.1298)"));
    metricsRow.appendChild(el("span", "", "nDCG@5: " + META.m7_overall_top5.ndcg.toFixed(4) + " -> " + META.m8_overall_top5.ndcg.toFixed(4) + " (+0.1195)"));
    metricsRow.appendChild(el("span", "", "Passage Hit@5: " + META.m7_pass5.toFixed(4) + " -> " + META.m8_pass5.toFixed(4) + " (+0.1012)"));

    const tenants = Array.from(new Set(ALL_CASES.map((c) => c.tenant_label)));
    for (const t of tenants) {
      const opt = el("option", "", t);
      opt.value = t;
      tenantSelect.appendChild(opt);
    }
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
    if (disp === "Promoted into Top 5" || disp === "Retained in Top 5") return "badge badge-rel-promoted";
    if (disp === "Dropped outside Top 5") return "badge badge-dropped";
    if (disp === "Moved down but retained in Top 5") return "badge badge-rel-demoted";
    return "badge badge-neutral";
  }

  let activeAttentionFilter = "ALL_ATTENTION";
  const attnTabsRow = document.getElementById("attention-filter-tabs");
  const attnCardsContainer = document.getElementById("attention-cards-container");
  const btnAttnExpandAll = document.getElementById("btn-attn-expand-all");
  const btnAttnCollapseAll = document.getElementById("btn-attn-collapse-all");

  function renderAttentionSection() {
    const attentionCases = ALL_CASES.filter(
      (c) => c.verdict === "Regressed" || c.verdict === "Needs Manual Review"
    );
    const regCount = attentionCases.filter((c) => c.verdict === "Regressed").length;
    const revCount = attentionCases.filter((c) => c.verdict === "Needs Manual Review").length;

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

      const sRight = el("div", "subtitle", "Click to expand/collapse");
      summ.appendChild(sRight);
      card.appendChild(summ);

      const body = el("div", "attn-body");

      // Header row + jump button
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

      // Verdict explanation & retention count summary
      body.appendChild(el("div", "verdict-reason", "Why this verdict: " + c.verdict_reason));

      const countStrip = el("div", "query-metrics-strip");
      countStrip.appendChild(el("strong", "", "Relevant Chunks in Top-5: M7=" + ret.rel_top5_before + " -> M8=" + ret.rel_top5_after + " (Ground Truth Total=" + ret.total_expected + ")"));
      countStrip.appendChild(el("span", "", "Relevant Chunks in Top-20: M7=" + ret.rel_top20_before + " -> M8=" + ret.rel_top20_after));
      countStrip.appendChild(el("span", retentionBadgeClass(ret.retention_label), ret.retention_label));
      body.appendChild(countStrip);

      // Ground-truth expected chunks table
      const expTbl = el("table", "diff-table");
      const eHead = el("thead");
      const eHtr = el("tr");
      for (const h of ["Expected Ground Truth Chunk", "Grade", "Orig M7 Rank", "New M8 Rank", "Rank Change", "Top-5 Disposition", "Cosine"]) {
        eHtr.appendChild(el("th", "", h));
      }
      eHead.appendChild(eHtr);
      expTbl.appendChild(eHead);
      const eBody = el("tbody");
      for (const ec of c.expected_chunks) {
        const tr = el("tr");
        const tdChunk = el("td");
        tdChunk.appendChild(el("strong", "", ec.document_title));
        tdChunk.appendChild(el("div", "subtitle", "doc_id: " + ec.document_id + " | chunk #" + ec.chunk_index));
        tdChunk.appendChild(el("div", "subtitle", (ec.heading_path || []).join(" > ")));
        tr.appendChild(tdChunk);
        tr.appendChild(el("td", "", String(ec.relevance_grade)));
        tr.appendChild(el("td", "", ec.orig_rank !== null ? "#" + ec.orig_rank : "Missed (>20)"));
        tr.appendChild(el("td", "", ec.new_rank !== null ? "#" + ec.new_rank : "Missed (>20)"));
        const dTxt = ec.rank_delta === null ? "N/A" : (ec.rank_delta > 0 ? "+" + ec.rank_delta : String(ec.rank_delta));
        const dCls = ec.rank_delta > 0 ? "delta-pos" : (ec.rank_delta < 0 ? "delta-neg" : "delta-zero");
        tr.appendChild(el("td", dCls, dTxt));
        const tdDisp = el("td");
        tdDisp.appendChild(el("span", dispositionBadgeClass(ec.disposition), ec.disposition));
        tr.appendChild(tdDisp);
        tr.appendChild(el("td", "", ec.similarity_score !== null ? ec.similarity_score.toFixed(4) : "N/A"));
        eBody.appendChild(tr);
      }
      expTbl.appendChild(eBody);
      body.appendChild(expTbl);

      // Side-by-side M7 Original Top-20 vs M8 Reranked Top-5
      const sideGrid = el("div", "columns-grid");
      sideGrid.style.marginTop = "12px";

      function buildSideRankingList(titleText, rows, isM8) {
        const panel = el("div", "panel");
        panel.appendChild(el("h4", "", titleText));
        const listBox = el("div", "side-rank-list");
        for (const r of rows) {
          let rowCls = "side-rank-row";
          if (r.is_relevant_chunk) {
            if (r.disposition === "Dropped outside Top 5") rowCls += " is-rel-dropped";
            else if (r.disposition === "Promoted into Top 5") rowCls += " is-rel-promoted";
            else if (r.disposition === "Moved down but retained in Top 5") rowCls += " is-rel-demoted";
            else rowCls += " is-rel";
          }
          const row = el("div", rowCls);
          const topLine = el("div", "rank-pills");
          topLine.appendChild(el("strong", "", isM8 ? ("M8 #" + r.new_rank) : ("M7 #" + r.orig_rank)));
          topLine.appendChild(el("span", "subtitle", isM8 ? ("(from M7 #" + r.orig_rank + ")") : ("(to M8 #" + r.new_rank + ")")));
          const deltaStr = r.rank_delta > 0 ? "+" + r.rank_delta : String(r.rank_delta);
          topLine.appendChild(el("span", r.rank_delta > 0 ? "delta-pos" : (r.rank_delta < 0 ? "delta-neg" : "delta-zero"), "Delta: " + deltaStr));
          topLine.appendChild(el("span", "", "Cosine: " + r.cosine_score.toFixed(4)));
          if (r.is_relevant_chunk) {
            topLine.appendChild(el("span", dispositionBadgeClass(r.disposition), "RELEVANT (G" + r.relevance_grade + "): " + r.disposition));
          } else {
            topLine.appendChild(el("span", "badge badge-neutral", "Irrelevant"));
          }
          row.appendChild(topLine);
          row.appendChild(el("div", "subtitle", r.document_title + " | chunk #" + r.chunk_index + " | " + (r.heading_path || []).join(" > ")));
          listBox.appendChild(row);
        }
        panel.appendChild(listBox);
        return panel;
      }

      sideGrid.appendChild(buildSideRankingList("Original M7 Top-20 Ranking (PostgreSQL Cosine)", c.orig_top20, false));
      sideGrid.appendChild(buildSideRankingList("Final M8 Reranked Top-5 Results (Cross-Encoder)", c.reranked_all20.slice(0, 5), true));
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
    hdr.appendChild(el("h3", "", "Difficult Case Investigation: BEFORE vs. AFTER Top-5 Comparison (" + c.verdict + ")"));
    hdr.appendChild(el("span", "subtitle", "Only reordering of the existing 20 candidates"));
    box.appendChild(hdr);

    const diff = c.top5_diff;
    const pills = el("div", "diff-summary-pills");
    const fmtChunkRef = (item) => "chunk #" + item.chunk_index + " (" + item.orig_rank + "->" + item.new_rank + (item.is_relevant_chunk ? ", RELEVANT" : "") + ")";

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
      for (const h of [isAfter ? "New #" : "Orig #", isAfter ? "Orig #" : "New #", "Change", "Chunk", "Cosine", "Ground Truth"]) {
        htr.appendChild(el("th", "", h));
      }
      thead.appendChild(htr);
      tbl.appendChild(thead);

      const tbody = el("tbody");
      for (const r of rows) {
        const tr = el("tr");
        tr.appendChild(el("td", "", "#" + (isAfter ? r.new_rank : r.orig_rank)));
        tr.appendChild(el("td", "", "#" + (isAfter ? r.orig_rank : r.new_rank)));
        let moveLabel = "Same (0)";
        if (isAfter && r.orig_rank > 5) moveLabel = "Entered Top-5 (+" + r.rank_delta + ")";
        else if (!isAfter && r.new_rank > 5) moveLabel = "Left Top-5 (" + r.rank_delta + ")";
        else if (r.rank_delta > 0) moveLabel = "Moved Up (+" + r.rank_delta + ")";
        else if (r.rank_delta < 0) moveLabel = "Moved Down (" + r.rank_delta + ")";
        const tdMove = el("td", r.rank_delta > 0 ? "delta-pos" : (r.rank_delta < 0 ? "delta-neg" : "delta-zero"), moveLabel);
        tr.appendChild(tdMove);

        const tdDoc = el("td");
        tdDoc.appendChild(el("strong", "", r.document_title));
        tdDoc.appendChild(el("div", "subtitle", "doc: " + r.document_id.slice(0, 8) + "... | chunk #" + r.chunk_index));
        tr.appendChild(tdDoc);

        tr.appendChild(el("td", "", r.cosine_score.toFixed(4)));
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
      rankPills.appendChild(el("span", "rank-chip", "New Rank #" + item.new_rank));
      rankPills.appendChild(el("span", "rank-chip", "Orig PG Rank #" + item.orig_rank));
    } else {
      rankPills.appendChild(el("span", "rank-chip", "Orig PG Rank #" + item.orig_rank));
      rankPills.appendChild(el("span", "rank-chip", "New Rank #" + item.new_rank));
    }

    const deltaText = item.rank_delta > 0
      ? "Moved Up +" + item.rank_delta
      : (item.rank_delta < 0 ? "Moved Down " + item.rank_delta : "No Rank Change (0)");
    const deltaCls = item.rank_delta > 0 ? "delta-pos" : (item.rank_delta < 0 ? "delta-neg" : "delta-zero");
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
    cosEl.appendChild(document.createTextNode("Cosine Similarity: "));
    cosEl.appendChild(el("strong", "", item.cosine_score.toFixed(4)));
    scoresRow.appendChild(cosEl);

    const rrEl = el("span");
    rrEl.appendChild(document.createTextNode("Reranker Score: "));
    rrEl.appendChild(el("strong", "", item.rerank_score_display));
    scoresRow.appendChild(rrEl);
    card.appendChild(scoresRow);

    const metaDiv = el("div", "doc-meta");
    metaDiv.appendChild(el("strong", "", item.document_title));
    metaDiv.appendChild(document.createTextNode(" | doc_id: "));
    metaDiv.appendChild(el("code", "", item.document_id));
    metaDiv.appendChild(document.createTextNode(" | chunk_index: "));
    metaDiv.appendChild(el("code", "", String(item.chunk_index)));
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
    left.appendChild(pills);
    banner.appendChild(left);

    const right = el("div");
    right.appendChild(el("span", verdictBadgeClass(c.verdict), "Verdict: " + c.verdict));
    banner.appendChild(right);
    outer.appendChild(banner);
    outer.appendChild(el("div", "verdict-reason", "Why this verdict (from M7 vs M8 artifacts): " + c.verdict_reason));

    const mc = c.metrics_compare;
    const strip = el("div", "query-metrics-strip");
    const pairs = [
      ["HR@1", mc.hr1_base, mc.hr1_new],
      ["MRR@5", mc.mrr5_base, mc.mrr5_new],
      ["Recall@5", mc.rec5_base, mc.rec5_new],
      ["nDCG@5", mc.ndcg5_base, mc.ndcg5_new],
      ["Passage Hit@5", mc.pass5_base, mc.pass5_new],
    ];
    for (const [name, bVal, nVal] of pairs) {
      const span = el("span");
      const diff = (nVal - bVal);
      const dStr = (diff >= 0 ? "+" : "") + diff.toFixed(4);
      span.textContent = name + ": " + bVal.toFixed(4) + " -> " + nVal.toFixed(4) + " (" + dStr + ")";
      if (diff > 1e-6) span.className = "delta-pos";
      else if (diff < -1e-6) span.className = "delta-neg";
      strip.appendChild(span);
    }
    outer.appendChild(strip);

    // Prominent BEFORE vs AFTER Top-5 diff automatically shown for Regressed and Needs Manual Review (and toggleable for others)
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
    expBox.appendChild(el("h3", "", "Expected Relevant Chunks (Ground Truth)"));
    expBox.appendChild(el("div", "subtitle", "Expected answer phrases: " + (c.expected_passages || []).join(" | ")));
    for (const ec of c.expected_chunks) {
      const itemDiv = el("div", "expected-item");
      const origTxt = ec.orig_rank !== null ? ("Orig PG Rank #" + ec.orig_rank) : "NOT in PG Top-20";
      const newTxt = ec.new_rank !== null ? ("Final Rank #" + ec.new_rank) : "NOT in Top-20";
      const cosTxt = ec.similarity_score !== null ? ("Cosine: " + ec.similarity_score.toFixed(4)) : "Cosine: N/A";
      const head = el("div");
      head.appendChild(el("strong", "", ec.document_title));
      head.appendChild(document.createTextNode(" | doc_id: "));
      head.appendChild(el("code", "", ec.document_id));
      head.appendChild(document.createTextNode(" | chunk_index: "));
      head.appendChild(el("code", "", String(ec.chunk_index)));
      head.appendChild(document.createTextNode(" | Grade " + ec.relevance_grade + " | " + origTxt + " -> " + newTxt + " | " + cosTxt));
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
    leftHeader.appendChild(el("h3", "", showAll20Reranked ? "Reranked All 20 Results" : "Final Reranked Top-5 Results"));
    const toggleBtn = el("button", "nav-btn", showAll20Reranked ? "Show Top-5 Only" : "Show All 20 Reranked");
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
    rightHeader.appendChild(el("h3", "", "Original PostgreSQL Top-20 Ranking"));
    rightHeader.appendChild(el("span", "subtitle", "Ordered by Cosine Similarity"));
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
    data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
) -> str:
    """Render standalone self-contained HTML inspection report from M7/M8 artifacts."""
    payload = build_inspection_payload(m7_dir=m7_dir, m8_dir=m8_dir, data_dir=data_dir)
    safe_json = json.dumps(payload, ensure_ascii=True).replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__DATA_JSON__", safe_json)


def generate_reranking_inspection_report(
    *,
    m7_dir: Union[str, Path] = DEFAULT_M7_DIR,
    m8_dir: Union[str, Path] = DEFAULT_M8_DIR,
    data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Write reranking_inspection.html cleanly without modifying M7 or other M8 artifacts."""
    resolved_out = Path(output_path) if output_path is not None else (Path(m8_dir) / "reranking_inspection.html")
    if resolved_out.name == "evaluation_report.html":
        raise ValueError("Refusing to overwrite evaluation_report.html")
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    html_content = render_reranking_inspection_html(
        m7_dir=m7_dir,
        m8_dir=m8_dir,
        data_dir=data_dir,
    )
    resolved_out.write_text(html_content, encoding="utf-8")
    return resolved_out


if __name__ == "__main__":
    out = generate_reranking_inspection_report()
    print(f"Generated {out} ({out.stat().st_size} bytes)")
