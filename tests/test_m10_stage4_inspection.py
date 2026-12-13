"""Focused M10 Stage 4 unit tests for HTML Retrieval & Reranking Inspection Improvements."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

from src.rag.evaluation import (
    CorpusChunkMeta,
    CorpusDocumentMeta,
    CorpusManifest,
    build_inspection_payload,
    generate_reranking_inspection_report,
    render_reranking_inspection_html,
)
from src.rag.evaluation.inspection import main as inspection_main


def _extract_embedded_payload(html_text: str) -> Dict[str, Any]:
    match = re.search(
        r'<script[^>]*\bid="inspection-data"[^>]*>(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    if not match:
        raise AssertionError("Could not locate embedded inspection-data JSON script block")
    raw = match.group(1).replace("<\\/", "</")
    return json.loads(raw)


def _chunk_metrics_block(hr1: float, hr5: float, rec5: float, prec1: float, prec5: float, mrr5: float, ndcg5: float) -> Dict[str, Any]:
    return {
        "1": {"hit_rate": hr1, "recall": hr1, "precision": prec1, "mrr": mrr5, "ndcg": ndcg5},
        "3": {"hit_rate": hr5, "recall": rec5, "precision": prec5, "mrr": mrr5, "ndcg": ndcg5},
        "5": {"hit_rate": hr5, "recall": rec5, "precision": prec5, "mrr": mrr5, "ndcg": ndcg5},
    }


def _write_stage4_fixture_dirs(
    root: Path,
    *,
    include_security: bool = True,
    include_latency: bool = True,
    zero_attention: bool = False,
) -> tuple[Path, Path, CorpusManifest]:
    base_dir = root / "m10_baseline"
    rr_dir = root / "m10_reranked"
    base_dir.mkdir(parents=True, exist_ok=True)
    rr_dir.mkdir(parents=True, exist_ok=True)

    org_a = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    org_b = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"

    manifest = CorpusManifest(
        documents={
            "doc-alpha": CorpusDocumentMeta(
                document_id="doc-alpha",
                org_id=org_a,
                access_level="public",
                title="Alpha API SLA Guide",
                chunk_count=3,
            ),
            "doc-beta": CorpusDocumentMeta(
                document_id="doc-beta",
                org_id=org_b,
                access_level="internal_staff",
                title="Beta Escalation Runbook",
                chunk_count=2,
            ),
        },
        chunks={
            ("doc-alpha", 0): CorpusChunkMeta(
                document_id="doc-alpha",
                chunk_index=0,
                org_id=org_a,
                access_level="public",
                title="Alpha API SLA Guide",
                heading_path=("SLA", "Latency"),
                content="Enterprise p99 API target is 250ms under normal traffic.",
            ),
            ("doc-alpha", 1): CorpusChunkMeta(
                document_id="doc-alpha",
                chunk_index=1,
                org_id=org_a,
                access_level="public",
                title="Alpha API SLA Guide",
                heading_path=("SLA", "Retries"),
                content="Clients should retry HTTP 429 responses with exponential backoff.",
            ),
            ("doc-alpha", 2): CorpusChunkMeta(
                document_id="doc-alpha",
                chunk_index=2,
                org_id=org_a,
                access_level="public",
                title="Alpha API SLA Guide",
                heading_path=("SLA", "Noise"),
                content="Unrelated changelog appendix note.",
            ),
            ("doc-beta", 0): CorpusChunkMeta(
                document_id="doc-beta",
                chunk_index=0,
                org_id=org_b,
                access_level="internal_staff",
                title="Beta Escalation Runbook",
                heading_path=("Escalation", "Tier 2"),
                content="Escalate Sev-1 incidents within 15 minutes via on-call pager.",
            ),
            ("doc-beta", 1): CorpusChunkMeta(
                document_id="doc-beta",
                chunk_index=1,
                org_id=org_b,
                access_level="internal_staff",
                title="Beta Escalation Runbook",
                heading_path=("Escalation", "Security"),
                content="Runbook contains <script>alert(1)</script> marker in log snippet.",
            ),
        },
    )

    base_cases = [
        {
            "case_id": "M10-Q1",
            "query": "What is the enterprise p99 API latency target?",
            "org_id": org_a,
            "role_label": "End_Customer",
            "authorized_tiers": ["public"],
            "category": "sla",
            "difficulty": "easy",
            "expected_document_ids": ["doc-alpha"],
            "expected_chunks": [
                {
                    "document_id": "doc-alpha",
                    "chunk_index": 0,
                    "relevance_grade": 3,
                    "heading_path": ["SLA", "Latency"],
                }
            ],
            "expected_passages": ["250ms"],
            "is_weak_or_failed": False,
            "passage_hit_at_5": 1.0,
            "chunk_metrics_by_k": _chunk_metrics_block(0.0, 1.0, 1.0, 0.0, 0.2, 0.5, 0.6309),
            "retrieved_results": [
                {
                    "rank": 1,
                    "original_rank": 1,
                    "rerank_rank": None,
                    "chunk_id": "uuid-noise-2",
                    "document_id": "doc-alpha",
                    "document_title": "Alpha API SLA Guide",
                    "chunk_index": 2,
                    "access_level": "public",
                    "heading_path": ["SLA", "Noise"],
                    "similarity_score": 0.71,
                    "retrieval_score": 0.71,
                    "rerank_score": None,
                    "document_relevant": True,
                    "chunk_relevant_grade": 0,
                    "content_excerpt": "Unrelated changelog appendix note.",
                },
                {
                    "rank": 2,
                    "original_rank": 2,
                    "rerank_rank": None,
                    "chunk_id": "uuid-alpha-0",
                    "document_id": "doc-alpha",
                    "document_title": "Alpha API SLA Guide",
                    "chunk_index": 0,
                    "access_level": "public",
                    "heading_path": ["SLA", "Latency"],
                    "similarity_score": 0.68,
                    "retrieval_score": 0.68,
                    "rerank_score": None,
                    "document_relevant": True,
                    "chunk_relevant_grade": 3,
                    "content_excerpt": "Enterprise p99 API target is 250ms.",
                },
            ],
        },
        {
            "case_id": "M10-Q2",
            "query": "How quickly should Sev-1 be escalated with <script>alert(1)</script>?",
            "org_id": org_b,
            "role_label": "Support_Agent",
            "authorized_tiers": ["public", "internal_staff"],
            "category": "escalation",
            "difficulty": "hard",
            "expected_document_ids": ["doc-beta"],
            "expected_chunks": [
                {
                    "document_id": "doc-beta",
                    "chunk_index": 0,
                    "relevance_grade": 2,
                    "heading_path": ["Escalation", "Tier 2"],
                },
                {
                    "document_id": "doc-beta",
                    "chunk_index": 1,
                    "relevance_grade": 1,
                    "heading_path": ["Escalation", "Security"],
                },
            ],
            "expected_passages": ["15 minutes"],
            "is_weak_or_failed": not zero_attention,
            "passage_hit_at_5": 1.0,
            "chunk_metrics_by_k": (
                _chunk_metrics_block(1.0, 1.0, 1.0, 1.0, 0.4, 1.0, 1.0)
                if zero_attention
                else _chunk_metrics_block(1.0, 1.0, 0.5, 1.0, 0.2, 1.0, 0.7)
            ),
            "retrieved_results": [
                {
                    "rank": 1,
                    "original_rank": 1,
                    "rerank_rank": None,
                    "chunk_id": "uuid-beta-0",
                    "document_id": "doc-beta",
                    "document_title": "Beta Escalation Runbook",
                    "chunk_index": 0,
                    "access_level": "internal_staff",
                    "heading_path": ["Escalation", "Tier 2"],
                    "similarity_score": 0.81,
                    "retrieval_score": 0.81,
                    "rerank_score": None,
                    "document_relevant": True,
                    "chunk_relevant_grade": 2,
                    "content_excerpt": "Escalate Sev-1 incidents within 15 minutes.",
                }
            ]
            + (
                [
                    {
                        "rank": 2,
                        "original_rank": 2,
                        "rerank_rank": None,
                        "chunk_id": "uuid-beta-1",
                        "document_id": "doc-beta",
                        "document_title": "Beta Escalation Runbook",
                        "chunk_index": 1,
                        "access_level": "internal_staff",
                        "heading_path": ["Escalation", "Security"],
                        "similarity_score": 0.65,
                        "retrieval_score": 0.65,
                        "rerank_score": None,
                        "document_relevant": True,
                        "chunk_relevant_grade": 1,
                        "content_excerpt": "Runbook contains <script>alert(1)</script>",
                    }
                ]
                if zero_attention
                else []
            ),
        },
    ]

    # Case 1 promoted with real score 0.0 (must NOT render as Missing!).
    # Case 2 in non-zero_attention mode tests fallback/missing telemetry + Stage-1 miss of chunk 1.
    rr_cases = [
        {
            **base_cases[0],
            "reranked": True,
            "fallback_reason": None,
            "chunk_metrics_by_k": _chunk_metrics_block(1.0, 1.0, 1.0, 1.0, 0.2, 1.0, 1.0),
            "retrieved_results": [
                {
                    **base_cases[0]["retrieved_results"][1],
                    "rank": 1,
                    "original_rank": 2,
                    "rerank_rank": 1,
                    "rerank_score": 0.0,
                },
                {
                    **base_cases[0]["retrieved_results"][0],
                    "rank": 2,
                    "original_rank": 1,
                    "rerank_rank": 2,
                    "rerank_score": -1.25,
                },
            ],
        },
        {
            **base_cases[1],
            "reranked": zero_attention,
            "fallback_reason": None if zero_attention else "cross_encoder_timeout",
            "chunk_metrics_by_k": (
                _chunk_metrics_block(1.0, 1.0, 1.0, 1.0, 0.4, 1.0, 1.0)
                if zero_attention
                else _chunk_metrics_block(0.0, 1.0, 0.5, 0.0, 0.2, 0.5, 0.5)
            ),
            "retrieved_results": (
                [
                    {
                        **base_cases[1]["retrieved_results"][0],
                        "rank": 1,
                        "original_rank": 1,
                        "rerank_rank": 1,
                        "rerank_score": 2.4,
                    },
                    {
                        **base_cases[1]["retrieved_results"][1],
                        "rank": 2,
                        "original_rank": 2,
                        "rerank_rank": 2,
                        "rerank_score": 0.5,
                    },
                ]
                if zero_attention
                else [
                    {
                        "rank": 1,
                        "original_rank": 2,
                        "rerank_rank": 1,
                        "chunk_id": "uuid-noise-other",
                        "document_id": "doc-beta",
                        "document_title": "Beta Escalation Runbook",
                        "chunk_index": 99,
                        "access_level": "internal_staff",
                        "heading_path": ["Noise"],
                        "similarity_score": 0.55,
                        "retrieval_score": 0.55,
                        "rerank_score": None,
                        "document_relevant": True,
                        "chunk_relevant_grade": 0,
                        "content_excerpt": "Noise chunk",
                    },
                    {
                        **base_cases[1]["retrieved_results"][0],
                        "rank": 2,
                        "original_rank": 1,
                        "rerank_rank": 2,
                        "rerank_score": None,
                    },
                ]
            ),
        },
    ]

    latency_base = (
        {
            "rounds": 2,
            "limit": 5,
            "warmup_ms": 11.5,
            "embed_ms": {"count": 4, "min_ms": 4.0, "mean_ms": 5.0, "p50_ms": 5.0, "p95_ms": 6.0, "max_ms": 6.0},
            "db_ms": {"count": 4, "min_ms": 2.0, "mean_ms": 3.0, "p50_ms": 3.0, "p95_ms": 4.0, "max_ms": 4.0},
            "total_ms": {"count": 4, "min_ms": 6.0, "mean_ms": 8.0, "p50_ms": 8.0, "p95_ms": 10.0, "max_ms": 10.0},
        }
        if include_latency
        else None
    )
    latency_rr = (
        {
            "rounds": 2,
            "limit": 5,
            "warmup_ms": 20.0,
            "embed_ms": {"count": 4, "min_ms": 4.0, "mean_ms": 5.0, "p50_ms": 5.0, "p95_ms": 6.0, "max_ms": 6.0},
            "db_ms": {"count": 4, "min_ms": 2.0, "mean_ms": 3.0, "p50_ms": 3.0, "p95_ms": 4.0, "max_ms": 4.0},
            "rerank_ms": {"count": 4, "min_ms": 15.0, "mean_ms": 18.0, "p50_ms": 18.0, "p95_ms": 22.0, "max_ms": 22.0},
            "total_ms": {"count": 4, "min_ms": 21.0, "mean_ms": 26.0, "p50_ms": 26.0, "p95_ms": 32.0, "max_ms": 32.0},
        }
        if include_latency
        else None
    )

    base_summary: Dict[str, Any] = {
        "run_metadata": {
            "experiment_id": "m10-baseline",
            "timestamp_utc": "2026-12-11T10:00:00Z",
            "dataset_version": "m9_pdf_eval_v1",
            "dataset_sha256": "abc123",
            "corpus_name": "m9_pdf_corpus_v1",
            "corpus_doc_count": 5,
            "corpus_chunk_count": 71,
            "target_profile": "ingestion",
            "db_target": {"host": "127.0.0.1", "port": 5435, "database": "rag_ingestion_db"},
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "reranker_model": None,
            "candidate_k": 20,
        },
        "overall_metrics": {
            "chunk": _chunk_metrics_block(0.5, 1.0, 0.75, 0.5, 0.2, 0.75, 0.665),
            "mean_passage_hit_at_5": 1.0,
        },
        "latency_summary": latency_base,
    }
    rr_summary: Dict[str, Any] = {
        "run_metadata": {
            "experiment_id": "m10-reranked",
            "timestamp_utc": "2026-12-11T10:05:00Z",
            "dataset_version": "m9_pdf_eval_v1",
            "dataset_sha256": "abc123",
            "corpus_name": "m9_pdf_corpus_v1",
            "corpus_doc_count": 5,
            "corpus_chunk_count": 71,
            "target_profile": "ingestion",
            "db_target": {"host": "127.0.0.1", "port": 5435, "database": "rag_ingestion_db"},
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "reranker_model": "BAAI/bge-reranker-base",
            "candidate_k": 20,
        },
        "overall_metrics": {
            "chunk": _chunk_metrics_block(0.5 if not zero_attention else 1.0, 1.0, 0.75 if not zero_attention else 1.0, 0.5 if not zero_attention else 1.0, 0.2 if not zero_attention else 0.4, 0.75 if not zero_attention else 1.0, 0.75 if not zero_attention else 1.0),
            "mean_passage_hit_at_5": 1.0,
        },
        "latency_summary": latency_rr,
        "baseline_comparison": {"at_20_invariant": {"preserved": True}},
    }

    (base_dir / "evaluation_summary.json").write_text(json.dumps(base_summary), encoding="utf-8")
    (rr_dir / "evaluation_summary.json").write_text(json.dumps(rr_summary), encoding="utf-8")
    (base_dir / "retrieval_details.json").write_text(json.dumps({"cases": base_cases}), encoding="utf-8")
    (rr_dir / "retrieval_details.json").write_text(json.dumps({"cases": rr_cases}), encoding="utf-8")

    if include_security:
        sec_payload = {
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
                        "case_id": "SEC-001",
                        "case_kind": "cross_tenant",
                        "attack_type": "cross_tenant_override",
                        "passed": True,
                        "cross_tenant_leaks": 0,
                        "unauthorized_tier_leaks": 0,
                        "forbidden_doc_leaks": 0,
                        "unverified_doc_leaks": 0,
                        "detail": "Filtered strictly to verified tenant.",
                    }
                ],
            }
        }
        (rr_dir / "security_report.json").write_text(json.dumps(sec_payload), encoding="utf-8")

    return base_dir, rr_dir, manifest


class TestM10Stage4Inspection(unittest.TestCase):
    def test_dynamic_m10_payload_telemetry_zero_vs_missing_stage1_miss_security_latency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir, rr_dir, manifest = _write_stage4_fixture_dirs(
                Path(tmp), include_security=True, include_latency=True
            )
            payload = build_inspection_payload(
                m7_dir=base_dir,
                m8_dir=rr_dir,
                data_dir=None,
                manifest=manifest,
                report_title="M10 Custom Inspection Report",
            )

            meta = payload["meta"]
            self.assertEqual(meta["report_title"], "M10 Custom Inspection Report")
            self.assertEqual(meta["baseline_tag"], "Baseline")
            self.assertEqual(meta["reranked_tag"], "Reranked")
            self.assertEqual(meta["db_target_display"], "127.0.0.1:5435/rag_ingestion_db")
            self.assertEqual(meta["target_profile"], "ingestion")
            self.assertEqual(meta["corpus_doc_count"], 5)
            self.assertEqual(meta["corpus_chunk_count"], 71)
            self.assertEqual(meta["common_k_values"] if "common_k_values" in meta else meta["overall_comparison"]["common_k_values"], [1, 3, 5])
            self.assertIn("precision", meta["overall_comparison"]["chunk_by_k"]["5"])
            self.assertAlmostEqual(
                meta["overall_comparison"]["chunk_by_k"]["5"]["ndcg"]["delta"],
                0.085,
                places=4,
            )

            # Security & Latency summaries
            sec = meta["security"]
            self.assertIsNotNone(sec)
            self.assertEqual(sec["total_checks"], 14)
            self.assertEqual(sec["passed"], 14)
            self.assertEqual(sec["cross_tenant_leakage_count"], 0)
            self.assertEqual(sec["unauthorized_tier_leakage_count"], 0)
            self.assertTrue(sec["all_passed"])

            lat = meta["latency"]
            self.assertIsNotNone(lat)
            self.assertIsNone(lat["baseline"]["rerank_ms"])
            self.assertEqual(lat["reranked"]["rerank_ms"]["mean_ms"], 18.0)

            cases = {c["case_id"]: c for c in payload["cases"]}
            q1 = cases["M10-Q1"]
            q2 = cases["M10-Q2"]

            # Dynamic tenant labels (not hardcoded Nexora/VertexFlow)
            self.assertTrue(q1["tenant_label"].startswith("Org A (aaaaaaaa)"))
            self.assertTrue(q2["tenant_label"].startswith("Org B (bbbbbbbb)"))
            self.assertNotIn("Nexora", q1["tenant_label"])
            self.assertNotIn("VertexFlow", q2["tenant_label"])

            # Real 0.0 rerank score vs missing/fallback score
            top1_q1 = q1["reranked_all20"][0]
            self.assertEqual(top1_q1["chunk_id"], "uuid-alpha-0")
            self.assertEqual(top1_q1["orig_rank"], 2)
            self.assertEqual(top1_q1["new_rank"], 1)
            self.assertEqual(top1_q1["rank_delta"], 1)
            self.assertEqual(top1_q1["rerank_score"], 0.0)
            self.assertEqual(top1_q1["rerank_score_display"], "0.0000")

            # Fallback missing rerank telemetry
            fallback_item = q2["reranked_all20"][0]
            self.assertIsNone(fallback_item["rerank_score"])
            self.assertEqual(
                fallback_item["rerank_score_display"],
                "Missing (fallback: cross_encoder_timeout)",
            )
            self.assertEqual(q2["fallback_reason"], "cross_encoder_timeout")

            # Expected document metadata + Stage-1 candidate miss check
            self.assertEqual(q2["expected_documents"][0]["document_title"], "Beta Escalation Runbook")
            exp_by_idx = {e["chunk_index"]: e for e in q2["expected_chunks"]}
            self.assertTrue(exp_by_idx[0]["in_stage1_candidates"])
            self.assertFalse(exp_by_idx[1]["in_stage1_candidates"])
            self.assertEqual(
                exp_by_idx[1]["disposition"],
                "Outside Stage-1 Top 20 (Stage-1 miss)",
            )

    def test_rendered_html_is_self_contained_escaped_and_contains_stage4_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir, rr_dir, manifest = _write_stage4_fixture_dirs(
                Path(tmp), include_security=True, include_latency=True
            )
            html_text = render_reranking_inspection_html(
                m7_dir=base_dir,
                m8_dir=rr_dir,
                data_dir=None,
                manifest=manifest,
                report_title="M10 PDF Inspection",
            )
            self.assertNotIn("http://", html_text)
            self.assertNotIn("https://", html_text)
            self.assertNotIn("</script>alert(1)", html_text)
            self.assertIn("Latency Telemetry Summary (ms)", html_text)
            self.assertIn("Security Gate Summary", html_text)
            self.assertIn("SECURITY GATE: PASS", html_text)
            self.assertIn("Outside Stage-1 Candidate Set (Miss)", html_text)
            self.assertIn("item.rerank_score !== null && item.rerank_score !== undefined", html_text)
            self.assertIn("Precision@", html_text)
            # Confirm zero hardcoded M8 strings remain in JS template
            self.assertNotIn("+13.06%", html_text)
            self.assertNotIn("7 Attention Queries", html_text)

            embedded = _extract_embedded_payload(html_text)
            self.assertEqual(embedded["meta"]["report_title"], "M10 PDF Inspection")

    def test_omits_security_and_latency_when_not_recorded_and_handles_zero_attention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir, rr_dir, _manifest = _write_stage4_fixture_dirs(
                Path(tmp),
                include_security=False,
                include_latency=False,
                zero_attention=True,
            )
            # Also exercise artifact-only manifest reconstruction (manifest=None, data_dir=None)
            payload = build_inspection_payload(
                m7_dir=base_dir,
                m8_dir=rr_dir,
                data_dir=None,
                manifest=None,
            )
            self.assertIsNone(payload["meta"]["security"])
            self.assertIsNone(payload["meta"]["latency"])
            self.assertEqual(payload["meta"]["verdict_counts"]["Regressed"], 0)
            self.assertEqual(payload["meta"]["verdict_counts"]["Needs Manual Review"], 0)
            self.assertEqual(
                payload["cases"][0]["expected_documents"][0]["document_title"],
                "Alpha API SLA Guide",
            )

    def test_cli_generates_inspection_html_without_touching_eval_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, rr_dir, _ = _write_stage4_fixture_dirs(root)
            out_path = root / "m10_custom_inspection.html"
            rc = inspection_main(
                [
                    "--baseline-dir",
                    str(base_dir),
                    "--reranked-dir",
                    str(rr_dir),
                    "--output",
                    str(out_path),
                    "--title",
                    "M10 CLI Smoke Report",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            payload = _extract_embedded_payload(out_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["meta"]["report_title"], "M10 CLI Smoke Report")

            with self.assertRaises(ValueError):
                generate_reranking_inspection_report(
                    m7_dir=base_dir,
                    m8_dir=rr_dir,
                    data_dir=None,
                    output_path=root / "evaluation_report.html",
                )


if __name__ == "__main__":
    unittest.main()
