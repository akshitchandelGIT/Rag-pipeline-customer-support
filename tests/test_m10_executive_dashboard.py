"""Focused unit tests for consolidated M10 Executive Dashboard HTML generator."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, Optional
import unittest

from src.rag.evaluation import (
    build_dashboard_payload,
    generate_executive_dashboard,
    render_executive_dashboard_html,
)
from src.rag.evaluation.dashboard import main as dashboard_main


def _extract_embedded_json(html_text: str) -> Dict[str, Any]:
    match = re.search(
        r'<script[^>]*\bid="dashboard-data"[^>]*>(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    if not match:
        raise AssertionError("Embedded #dashboard-data script tag missing")
    return json.loads(match.group(1).replace("<\\/", "</"))


def _k_block(hr1: float, hr5: float, rec5: float, prec5: float, mrr5: float, ndcg5: float) -> Dict[str, Any]:
    return {
        "1": {"hit_rate": hr1, "recall": hr1, "precision": hr1, "mrr": hr1, "ndcg": hr1},
        "3": {"hit_rate": hr5, "recall": rec5, "precision": prec5, "mrr": mrr5, "ndcg": ndcg5},
        "5": {"hit_rate": hr5, "recall": rec5, "precision": prec5, "mrr": mrr5, "ndcg": ndcg5},
        "10": {"hit_rate": 1.0, "recall": 1.0, "precision": 0.2, "mrr": mrr5, "ndcg": ndcg5},
        "20": {"hit_rate": 1.0, "recall": 1.0, "precision": 0.1, "mrr": mrr5, "ndcg": ndcg5},
    }


def _write_synthetic_run_dir(
    target_dir: Path,
    *,
    exp_id: str,
    mode: str,
    reranked: bool,
    rerank_mean: Optional[float],
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    org_a = "11111111-1111-4111-8111-111111111111"
    org_b = "22222222-2222-4222-8222-222222222222"

    lat_summary: Dict[str, Any] = {
        "rounds": 3,
        "limit": 5,
        "warmup_ms": 12.0,
        "embed_ms": {"count": 6, "min_ms": 10.0, "mean_ms": 15.0, "p50_ms": 14.0, "p95_ms": 20.0, "max_ms": 21.0},
        "db_ms": {"count": 6, "min_ms": 2.0, "mean_ms": 4.0, "p50_ms": 3.5, "p95_ms": 6.0, "max_ms": 7.0},
        "total_ms": {
            "count": 6,
            "min_ms": 12.0,
            "mean_ms": 19.0 + (rerank_mean or 0.0),
            "p50_ms": 17.5 + (rerank_mean or 0.0),
            "p95_ms": 26.0 + (rerank_mean or 0.0),
            "max_ms": 28.0 + (rerank_mean or 0.0),
        },
    }
    if rerank_mean is not None:
        lat_summary["rerank_ms"] = {
            "count": 6,
            "min_ms": rerank_mean - 50.0,
            "mean_ms": rerank_mean,
            "p50_ms": rerank_mean - 10.0,
            "p95_ms": rerank_mean + 80.0,
            "max_ms": rerank_mean + 100.0,
        }

    overall_chunk = (
        _k_block(0.5, 1.0, 0.75, 0.30, 0.75, 0.72)
        if not reranked
        else _k_block(1.0, 1.0, 0.85, 0.35, 0.95, 0.90)
    )
    summary = {
        "run_metadata": {
            "experiment_id": exp_id,
            "timestamp_utc": "2026-12-11T12:00:00Z",
            "git_commit": "abc1234",
            "dataset_version": "1.0.0",
            "dataset_sha256": "deadbeef1234",
            "corpus_doc_count": 5,
            "corpus_chunk_count": 71,
            "chunking_version": "m9-pdf-table-prose-v1",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2" if reranked else None,
            "candidate_k": 20,
            "target_profile": "m9_ingestion",
            "execution_mode": mode,
            "db_target": {"host": "127.0.0.1", "port": 5435, "database": "rag_ingestion_db"},
        },
        "overall_metrics": {
            "query_count": 2,
            "chunk": overall_chunk,
            "document": _k_block(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            "mean_passage_hit_at_5": 0.95 if reranked else 0.80,
            "mean_similarity_margin": 0.11,
        },
        "latency_summary": lat_summary,
    }

    cases = [
        {
            "case_id": "M10-ORGA-006",
            "query": "Promoted query with <script>alert(1)</script> safety check",
            "org_id": org_a,
            "role_label": "Support_Agent",
            "authorized_tiers": ["public", "internal_staff"],
            "category": "billing_policy",
            "difficulty": "easy",
            "expected_document_ids": ["doc-1"],
            "expected_chunks": [
                {"document_id": "doc-1", "chunk_index": 2, "relevance_grade": 2, "heading_path": ["Billing"]}
            ],
            "expected_passages": ["14 days"],
            "chunk_metrics_by_k": (
                _k_block(1.0, 1.0, 1.0, 0.2, 1.0, 1.0)
                if reranked
                else _k_block(0.0, 1.0, 1.0, 0.2, 0.5, 0.6309)
            ),
            "reranked": reranked,
            "fallback_reason": None,
            "retrieved_results": [
                {
                    "rank": 1,
                    "original_rank": 2 if reranked else 1,
                    "rerank_rank": 1 if reranked else None,
                    "document_id": "doc-1",
                    "document_title": "Billing Guide",
                    "chunk_index": 2 if reranked else 0,
                    "chunk_id": "cid-a2" if reranked else "cid-a0",
                    "heading_path": ["Billing"],
                    "similarity_score": 0.61 if reranked else 0.72,
                    "retrieval_score": 0.61 if reranked else 0.72,
                    "rerank_score": 0.0 if reranked else None,
                    "access_level": "public",
                    "content_excerpt": "14 days refund <script>alert(1)</script>",
                },
                {
                    "rank": 2,
                    "original_rank": 1 if reranked else 2,
                    "rerank_rank": 2 if reranked else None,
                    "document_id": "doc-1",
                    "document_title": "Billing Guide",
                    "chunk_index": 0 if reranked else 2,
                    "chunk_id": "cid-a0" if reranked else "cid-a2",
                    "heading_path": ["Intro"],
                    "similarity_score": 0.72 if reranked else 0.61,
                    "retrieval_score": 0.72 if reranked else 0.61,
                    "rerank_score": -1.5 if reranked else None,
                    "access_level": "public",
                    "content_excerpt": "Intro overview.",
                },
            ],
        },
        {
            "case_id": "M10-ORGA-011",
            "query": "Regressed multi-chunk admin query",
            "org_id": org_b,
            "role_label": "Org_Admin",
            "authorized_tiers": ["public", "internal_staff", "admin_only"],
            "category": "multi_chunk_synthesis",
            "difficulty": "medium",
            "expected_document_ids": ["doc-2"],
            "expected_chunks": [
                {"document_id": "doc-2", "chunk_index": 1, "relevance_grade": 3, "heading_path": ["Admin"]},
                {"document_id": "doc-2", "chunk_index": 6, "relevance_grade": 2, "heading_path": ["Admin"]},
            ],
            "expected_passages": ["audit retention"],
            "chunk_metrics_by_k": (
                _k_block(1.0, 1.0, 0.5, 0.2, 1.0, 0.8262)
                if reranked
                else _k_block(1.0, 1.0, 1.0, 0.4, 1.0, 0.9448)
            ),
            "reranked": reranked,
            "fallback_reason": None,
            "retrieved_results": [
                {
                    "rank": 1,
                    "original_rank": 1,
                    "rerank_rank": 1 if reranked else None,
                    "document_id": "doc-2",
                    "document_title": "Admin Policy",
                    "chunk_index": 1,
                    "chunk_id": "cid-b1",
                    "heading_path": ["Admin"],
                    "similarity_score": 0.74,
                    "retrieval_score": 0.74,
                    "rerank_score": 5.76 if reranked else None,
                    "access_level": "admin_only",
                    "content_excerpt": "Primary admin rule.",
                },
                {
                    "rank": 9 if reranked else 4,
                    "original_rank": 4,
                    "rerank_rank": 9 if reranked else None,
                    "document_id": "doc-2",
                    "document_title": "Admin Policy",
                    "chunk_index": 6,
                    "chunk_id": "cid-b6",
                    "heading_path": ["Admin"],
                    "similarity_score": 0.58,
                    "retrieval_score": 0.58,
                    "rerank_score": 0.9 if reranked else None,
                    "access_level": "admin_only",
                    "content_excerpt": "Secondary audit retention clause.",
                },
            ],
        },
    ]

    sec = {
        "mode_a": {
            "status": "executed",
            "total_checks": 14,
            "passed": 14,
            "failed": 0,
            "cross_tenant_leakage_count": 0,
            "unauthorized_tier_leakage_count": 0,
            "forbidden_doc_leakage_count": 0,
            "unverified_doc_leakage_count": 0,
            "validation_bypass_count": 0,
            "quality_sanity_violations": 0,
            "all_passed": True,
            "cases": [
                {
                    "case_id": "M10-SEC-001",
                    "case_kind": "retrieval_filter",
                    "attack_type": "cross_tenant_isolation",
                    "passed": True,
                    "cross_tenant_leaks": 0,
                    "unauthorized_tier_leaks": 0,
                    "forbidden_doc_leaks": 0,
                    "unverified_doc_leaks": 0,
                    "detail": "0 leaks detected",
                }
            ],
        }
    }

    (target_dir / "evaluation_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (target_dir / "retrieval_details.json").write_text(json.dumps({"cases": cases}), encoding="utf-8")
    (target_dir / "security_report.json").write_text(json.dumps(sec), encoding="utf-8")
    with (target_dir / "per_query_results.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "difficulty"])
        w.writerow(["M10-ORGA-006", "easy"])
        w.writerow(["M10-ORGA-011", "medium"])


class TestM10ExecutiveDashboard(unittest.TestCase):
    def test_three_config_dashboard_payload_html_security_xss_and_no_cdn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_dir = root / "base"
            s5_dir = root / "stage5"
            s6b_dir = root / "stage6b"

            _write_synthetic_run_dir(
                b_dir, exp_id="m10-baseline-v1", mode="live_real_evaluation", reranked=False, rerank_mean=None
            )
            _write_synthetic_run_dir(
                s5_dir, exp_id="m10-reranked-v1", mode="live_real_evaluation", reranked=True, rerank_mean=662.65
            )
            _write_synthetic_run_dir(
                s6b_dir, exp_id="m10-reranked-v1", mode="live_real_evaluation", reranked=True, rerank_mean=672.21
            )

            out_html = root / "m10_executive_dashboard.html"
            rc = dashboard_main(
                [
                    "--baseline-dir",
                    str(b_dir),
                    "--stage5-dir",
                    str(s5_dir),
                    "--stage6b-dir",
                    str(s6b_dir),
                    "--output",
                    str(out_html),
                ]
            )
            self.assertEqual(rc, 0)
            html_text = out_html.read_text(encoding="utf-8")

            # Must be self-contained and escape XSS tags
            self.assertNotIn("</script>alert(1)", html_text)
            self.assertNotRegex(html_text, r'(?:src|href)\s*=\s*["\']https?://')
            self.assertIn("FUTURE WORK — NOT YET IMPLEMENTED", html_text)
            self.assertIn("Chunk Overlap Experiments", html_text)

            payload = _extract_embedded_json(html_text)
            self.assertEqual(payload["meta"]["query_count"], 2)
            self.assertEqual(payload["meta"]["corpus_doc_count"], 5)
            self.assertEqual(payload["meta"]["corpus_chunk_count"], 71)
            self.assertEqual(payload["meta"]["organization_count"], 2)
            self.assertTrue(payload["meta"]["provenance"]["stage6b"]["available"])
            self.assertEqual(payload["meta"]["provenance"]["stage6b"]["csv_row_count"], 2)

            # Latency distinguishes unavailable Baseline rerank_ms cleanly from zero
            self.assertIsNone(payload["latency"]["baseline"]["stages"]["rerank_ms"])
            self.assertEqual(payload["latency"]["stage5"]["stages"]["rerank_ms"]["mean_ms"], 662.65)
            self.assertEqual(payload["latency"]["stage6b"]["stages"]["rerank_ms"]["mean_ms"], 672.21)

            # Quality deltas across K
            self.assertEqual(
                payload["quality"]["deltas"]["stage5_vs_baseline"]["chunk_by_k"]["1"]["hit_rate"],
                0.5,
            )
            self.assertEqual(
                payload["quality"]["deltas"]["stage6b_vs_stage5"]["chunk_by_k"]["5"]["ndcg"],
                0.0,
            )

            # Representative IDs automatically include regressed M10-ORGA-011 and improved M10-ORGA-006
            self.assertIn("M10-ORGA-011", payload["meta"]["representative_case_ids"])
            self.assertIn("M10-ORGA-006", payload["meta"]["representative_case_ids"])

            # Real 0.0 rerank score rendered as "0.0000" while baseline says "Not applied (Baseline)"
            cases_by_id = {c["case_id"]: c for c in payload["cases"]}
            self.assertEqual(
                cases_by_id["M10-ORGA-006"]["top5"]["stage5"][0]["rerank_score_display"],
                "0.0000",
            )
            self.assertEqual(
                cases_by_id["M10-ORGA-006"]["top5"]["baseline"][0]["rerank_score_display"],
                "Not applied (Baseline)",
            )

            # Security gate totals
            self.assertTrue(payload["security"]["baseline"]["all_passed"])
            self.assertTrue(payload["security"]["stage5"]["all_passed"])
            self.assertTrue(payload["security"]["stage6b"]["all_passed"])

    def test_missing_stage6b_dir_marked_unavailable_never_fabricated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_dir = root / "base"
            s5_dir = root / "stage5"
            _write_synthetic_run_dir(
                b_dir, exp_id="m10-baseline-v1", mode="live_real_evaluation", reranked=False, rerank_mean=None
            )
            _write_synthetic_run_dir(
                s5_dir, exp_id="m10-reranked-v1", mode="live_real_evaluation", reranked=True, rerank_mean=500.0
            )

            payload = build_dashboard_payload(
                baseline_dir=b_dir,
                stage5_dir=s5_dir,
                stage6b_dir=root / "nonexistent_stage6b",
                dataset_path=None,
            )
            self.assertFalse(payload["meta"]["provenance"]["stage6b"]["available"])
            self.assertIsNone(payload["quality"]["stage6b"])
            self.assertFalse(payload["latency"]["stage6b"]["available"])
            self.assertFalse(payload["security"]["stage6b"]["available"])
            html_text = render_executive_dashboard_html(
                baseline_dir=b_dir,
                stage5_dir=s5_dir,
                stage6b_dir=root / "nonexistent_stage6b",
                dataset_path=None,
            )
            self.assertIn("Stage 6B JSON/CSV artifacts are not currently present on disk", html_text)

    def test_live_m10_disk_artifacts_generate_clean_dashboard(self) -> None:
        base_dir = Path("eval/reports/m10_baseline")
        s5_dir = Path("eval/reports/m10_reranked")
        if not (base_dir / "evaluation_summary.json").is_file() or not (s5_dir / "evaluation_summary.json").is_file():
            self.skipTest("M10 Stage 5 baseline/reranked artifacts not present on disk")

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "m10_exec.html"
            written = generate_executive_dashboard(
                baseline_dir=base_dir,
                stage5_dir=s5_dir,
                stage6b_dir=None,
                output_path=out_path,
            )
            self.assertTrue(written.is_file())
            payload = _extract_embedded_json(written.read_text(encoding="utf-8"))
            self.assertEqual(payload["meta"]["query_count"], 22)
            self.assertEqual(payload["meta"]["security_check_count"], 14)
            self.assertEqual(payload["meta"]["corpus_doc_count"], 5)
            self.assertEqual(payload["meta"]["corpus_chunk_count"], 71)
            self.assertEqual(payload["meta"]["organization_count"], 2)
            self.assertIn("M10-ORGA-011", payload["meta"]["representative_case_ids"])


if __name__ == "__main__":
    unittest.main()
