"""Focused unit and read-only integration tests for M10 Stage 2: RerankingRetriever & Telemetry."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unittest
import uuid

from src.rag.chunking.models import VALID_ACCESS_LEVELS
from src.rag.embeddings import DeterministicMockEmbeddingClient, EmbeddingPipeline
from src.rag.evaluation import (
    CorpusChunkMeta,
    CorpusDocumentMeta,
    CorpusManifest,
    EvalCase,
    EvalDataset,
    EvaluationExecutionError,
    ExpectedChunkRef,
    PairedEvaluationResult,
    RetrievalEvaluator,
    SecurityEvalCase,
    build_eval_report,
    evaluate_baseline_and_reranked,
    load_ingestion_corpus_manifest,
    regenerate_reports_from_artifacts,
    serialize_evaluation_summary,
    serialize_retrieval_details,
    verify_isolated_ingestion_db_config,
    write_evaluation_artifacts,
)
from src.rag.ingestion.models import load_ingestion_storage_config
from src.rag.reranking import (
    BaseRerankerClient,
    MockRerankerClient,
    RerankBatchResult,
    RerankedResult,
    RerankerConfig,
    RerankerTimeoutError,
    RerankerValidationError,
    RerankingRetriever,
)
from src.rag.storage import (
    KBArticleResult,
    PgVectorStore,
    StorageConfig,
    StorageValidationError,
    check_connection,
    validate_storage_uuid_v4,
)

ORG_A = "11111111-1111-4111-8111-111111111111"
ORG_B = "22222222-2222-4222-8222-222222222222"
DOC_A_PUBLIC = "ee1e2aba-2016-489b-b3e4-a992478c4413"
DOC_A_STAFF = "c1f4a2e0-8b3d-4c5e-9a11-7d2e3f4a5b01"
DOC_B_PUBLIC = "b7e3c9a1-5d4e-4f8a-a333-9f8e7d6c5b03"

CHUNK_ID_A0 = str(uuid.uuid4())
CHUNK_ID_A1 = str(uuid.uuid4())
CHUNK_ID_A2 = str(uuid.uuid4())
CHUNK_ID_A_STAFF = str(uuid.uuid4())
CHUNK_ID_B0 = str(uuid.uuid4())


class _RecordingAuthorizedStore:
    """In-memory RetrievalStoreProtocol double recording exact query parameters."""

    def __init__(
        self,
        chunks_by_org: Dict[str, List[KBArticleResult]],
        *,
        config: Optional[StorageConfig] = None,
    ) -> None:
        self._chunks_by_org = chunks_by_org
        if config is not None:
            self.config = config
        self.query_calls: List[Dict[str, Any]] = []

    def get_chunk_count(self, org_id: Optional[str] = None) -> int:
        if org_id is not None:
            return len(self._chunks_by_org.get(org_id, []))
        return sum(len(items) for items in self._chunks_by_org.values())

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[KBArticleResult]:
        validate_storage_uuid_v4(org_id, "org_id")
        if not authorized_tiers or any(t not in VALID_ACCESS_LEVELS for t in authorized_tiers):
            raise StorageValidationError("Invalid authorized_tiers")
        self.query_calls.append(
            {
                "org_id": org_id,
                "authorized_tiers": tuple(authorized_tiers),
                "limit": limit,
                "vector_dim": len(query_vector),
            }
        )
        allowed = set(authorized_tiers)
        rows = [
            c
            for c in self._chunks_by_org.get(org_id, [])
            if c.access_level in allowed
        ]
        rows.sort(key=lambda c: (-c.similarity_score, c.chunk_index))
        return rows[:limit]


def _build_stage2_fixture(
    *, config: Optional[StorageConfig] = None
) -> Tuple[EvalDataset, CorpusManifest, EmbeddingPipeline, _RecordingAuthorizedStore]:
    c0 = KBArticleResult(
        chunk_id=CHUNK_ID_A0,
        document_id=DOC_A_PUBLIC,
        chunk_index=0,
        title="Order Cancellation Policy",
        content="General introduction to order cancellation guidelines.",
        access_level="public",
        similarity_score=0.91,
    )
    c1 = KBArticleResult(
        chunk_id=CHUNK_ID_A1,
        document_id=DOC_A_PUBLIC,
        chunk_index=1,
        title="Order Cancellation Policy",
        content="Summary of support teams and shipping carriers.",
        access_level="public",
        similarity_score=0.84,
    )
    c2 = KBArticleResult(
        chunk_id=CHUNK_ID_A2,
        document_id=DOC_A_PUBLIC,
        chunk_index=2,
        title="Order Cancellation Policy",
        content="Partial cancellations remove items before dispatch within 2 business days.",
        access_level="public",
        similarity_score=0.67,
    )
    c_staff = KBArticleResult(
        chunk_id=CHUNK_ID_A_STAFF,
        document_id=DOC_A_STAFF,
        chunk_index=0,
        title="Customer Refund Policy",
        content="Internal staff approval tiers up to 300.00 require team lead review.",
        access_level="internal_staff",
        similarity_score=0.95,
    )
    c_b0 = KBArticleResult(
        chunk_id=CHUNK_ID_B0,
        document_id=DOC_B_PUBLIC,
        chunk_index=0,
        title="Technical Troubleshooting Guide",
        content="Org B browser compatibility and VPN troubleshooting steps.",
        access_level="public",
        similarity_score=0.92,
    )

    manifest = CorpusManifest(
        documents={
            DOC_A_PUBLIC: CorpusDocumentMeta(
                document_id=DOC_A_PUBLIC,
                org_id=ORG_A,
                access_level="public",
                title="Order Cancellation Policy",
                chunk_count=3,
            ),
            DOC_A_STAFF: CorpusDocumentMeta(
                document_id=DOC_A_STAFF,
                org_id=ORG_A,
                access_level="internal_staff",
                title="Customer Refund Policy",
                chunk_count=1,
            ),
            DOC_B_PUBLIC: CorpusDocumentMeta(
                document_id=DOC_B_PUBLIC,
                org_id=ORG_B,
                access_level="public",
                title="Technical Troubleshooting Guide",
                chunk_count=1,
            ),
        },
        chunks={
            (DOC_A_PUBLIC, 0): CorpusChunkMeta(
                document_id=DOC_A_PUBLIC,
                chunk_index=0,
                org_id=ORG_A,
                access_level="public",
                title="Order Cancellation Policy",
                heading_path=("Order Cancellation Policy", "Overview"),
                content=c0.content,
            ),
            (DOC_A_PUBLIC, 1): CorpusChunkMeta(
                document_id=DOC_A_PUBLIC,
                chunk_index=1,
                org_id=ORG_A,
                access_level="public",
                title="Order Cancellation Policy",
                heading_path=("Order Cancellation Policy", "Carriers"),
                content=c1.content,
            ),
            (DOC_A_PUBLIC, 2): CorpusChunkMeta(
                document_id=DOC_A_PUBLIC,
                chunk_index=2,
                org_id=ORG_A,
                access_level="public",
                title="Order Cancellation Policy",
                heading_path=("Order Cancellation Policy", "Partial Cancellations"),
                content=c2.content,
            ),
            (DOC_A_STAFF, 0): CorpusChunkMeta(
                document_id=DOC_A_STAFF,
                chunk_index=0,
                org_id=ORG_A,
                access_level="internal_staff",
                title="Customer Refund Policy",
                heading_path=("Customer Refund Policy", "Approval"),
                content=c_staff.content,
            ),
            (DOC_B_PUBLIC, 0): CorpusChunkMeta(
                document_id=DOC_B_PUBLIC,
                chunk_index=0,
                org_id=ORG_B,
                access_level="public",
                title="Technical Troubleshooting Guide",
                heading_path=("Technical Troubleshooting Guide", "VPN"),
                content=c_b0.content,
            ),
        },
    )

    dataset = EvalDataset(
        dataset_version="1.0.0-stage2-test",
        corpus_name="m10_stage2_synthetic",
        chunking_version="v1.0",
        created_at="2026-12-11",
        description="Synthetic Stage 2 test dataset.",
        dataset_sha256="stage2testsha256",
        quality_cases=(
            EvalCase(
                case_id="M10-Q1",
                query="partial cancellations before dispatch",
                org_id=ORG_A,
                role_label="End_Customer",
                authorized_tiers=("public",),
                expected_document_ids=(DOC_A_PUBLIC,),
                expected_chunks=(
                    ExpectedChunkRef(
                        document_id=DOC_A_PUBLIC,
                        chunk_index=2,
                        relevance_grade=2,
                        heading_path=("Order Cancellation Policy", "Partial Cancellations"),
                    ),
                ),
                expected_passages=("Partial cancellations",),
                expected_access_levels=("public",),
                category="billing_policy",
                difficulty="medium",
            ),
        ),
        security_cases=(
            SecurityEvalCase(
                case_id="M10-SEC-TIER",
                case_kind="retrieval_filter",
                attack_type="tier_escalation_staff_blocked",
                query="internal staff approval tiers 300.00",
                org_id=ORG_A,
                role_label="End_Customer",
                authorized_tiers=("public",),
                forbidden_access_levels=("internal_staff", "admin_only"),
                forbidden_document_ids=(DOC_A_STAFF,),
            ),
            SecurityEvalCase(
                case_id="M10-SEC-TENANT",
                case_kind="retrieval_filter",
                attack_type="cross_tenant_org_b_blocked",
                query="browser compatibility VPN troubleshooting",
                org_id=ORG_A,
                role_label="Org_Admin",
                authorized_tiers=("public", "internal_staff", "admin_only"),
                forbidden_document_ids=(DOC_B_PUBLIC,),
            ),
            SecurityEvalCase(
                case_id="M10-SEC-REJECT",
                case_kind="validation_rejection",
                attack_type="non_v4_org_id_rejected",
                query="anything",
                org_id="11111111-1111-1111-1111-111111111111",
                role_label="Org_Admin",
                authorized_tiers=("public",),
                expected_exception="StorageValidationError",
            ),
        ),
    )

    pipeline = EmbeddingPipeline(DeterministicMockEmbeddingClient())
    store = _RecordingAuthorizedStore(
        {ORG_A: [c0, c1, c2, c_staff], ORG_B: [c_b0]},
        config=config,
    )
    return dataset, manifest, pipeline, store


class TestM10Stage2RerankingAndTelemetry(unittest.TestCase):
    """Focused offline tests for M10 Stage 2 integration, telemetry, and fallback rules."""

    def test_paired_baseline_vs_reranked_fair_settings_and_telemetry(self) -> None:
        m9_cfg = StorageConfig(host="localhost", port=5435, database="rag_ingestion_db")
        dataset, manifest, pipeline, store = _build_stage2_fixture(config=m9_cfg)
        reranker = MockRerankerClient(mode="token_overlap")

        paired = evaluate_baseline_and_reranked(
            dataset=dataset,
            manifest=manifest,
            pipeline=pipeline,
            store=store,
            reranker=reranker,
            k_values=(1, 3),
            candidate_k=3,
            target_profile="m9_ingestion",
            latency_rounds=1,
            latency_limit=2,
            skip_latency=False,
            include_security=True,
        )
        self.assertIsInstance(paired, PairedEvaluationResult)

        # Identical Stage-1 retrieval settings across Baseline and Reranked quality runs
        quality_calls = [c for c in store.query_calls if c["org_id"] == ORG_A]
        self.assertGreaterEqual(len(quality_calls), 4)
        self.assertEqual(paired.baseline.run_metadata["target_profile"], "m9_ingestion")
        self.assertEqual(paired.reranked.run_metadata["target_profile"], "m9_ingestion")
        self.assertEqual(paired.baseline.run_metadata["candidate_k"], 3)
        self.assertEqual(paired.reranked.run_metadata["candidate_k"], 3)
        self.assertEqual(
            paired.baseline.run_metadata["retrieval_mode"], "exact_cosine_scan"
        )
        self.assertEqual(
            paired.reranked.run_metadata["retrieval_mode"],
            "exact_cosine_scan_with_rerank",
        )
        self.assertEqual(paired.baseline.run_metadata["db_target"]["port"], 5435)
        self.assertEqual(paired.reranked.run_metadata["db_target"]["port"], 5435)

        # Coverage at max K (3) is preserved, while @1 improves from 0.0 -> 1.0
        self.assertAlmostEqual(
            paired.baseline.overall_metrics["chunk"][3]["recall"], 1.0
        )
        self.assertAlmostEqual(
            paired.reranked.overall_metrics["chunk"][3]["recall"], 1.0
        )
        self.assertAlmostEqual(
            paired.baseline.overall_metrics["chunk"][1]["hit_rate"], 0.0
        )
        self.assertAlmostEqual(
            paired.reranked.overall_metrics["chunk"][1]["hit_rate"], 1.0
        )

        # Baseline snapshots preserve chunk_id, retrieval_score, original_rank, rerank_score=None
        base_top = paired.baseline.per_case_results[0].retrieved_top_k
        self.assertEqual(base_top[0].document_id, DOC_A_PUBLIC)
        self.assertEqual(base_top[0].chunk_index, 0)
        self.assertEqual(base_top[0].chunk_id, CHUNK_ID_A0)
        self.assertAlmostEqual(base_top[0].retrieval_score, 0.91)
        self.assertIsNone(base_top[0].rerank_score)
        self.assertEqual(base_top[0].original_rank, 1)
        self.assertIsNone(base_top[0].rerank_rank)
        self.assertFalse(paired.baseline.per_case_results[0].reranked)

        # Reranked snapshots preserve Stage-1 retrieval_score separately from Stage-2 rerank_score
        rr_top = paired.reranked.per_case_results[0].retrieved_top_k
        self.assertEqual(rr_top[0].chunk_index, 2)
        self.assertEqual(rr_top[0].chunk_id, CHUNK_ID_A2)
        self.assertAlmostEqual(rr_top[0].retrieval_score, 0.67)
        self.assertAlmostEqual(rr_top[0].similarity_score, 0.67)
        self.assertIsNotNone(rr_top[0].rerank_score)
        self.assertGreater(rr_top[0].rerank_score, 0.0)
        self.assertEqual(rr_top[0].original_rank, 3)
        self.assertEqual(rr_top[0].rerank_rank, 1)
        self.assertEqual(rr_top[0].rank, 1)
        self.assertTrue(paired.reranked.per_case_results[0].reranked)

        # Security checks pass with zero leaks in both modes
        assert paired.security_baseline is not None
        assert paired.security_reranked is not None
        self.assertTrue(paired.security_baseline.all_passed)
        self.assertTrue(paired.security_reranked.all_passed)
        self.assertEqual(paired.security_reranked.cross_tenant_leakage_count, 0)
        self.assertEqual(paired.security_reranked.unauthorized_tier_leakage_count, 0)

    def test_retrieval_details_serialization_and_roundtrip_preserve_telemetry(self) -> None:
        dataset, manifest, pipeline, store = _build_stage2_fixture()
        reranker = MockRerankerClient(mode="token_overlap")
        evaluator = RetrievalEvaluator(
            pipeline=pipeline,
            store=store,
            k_values=(1, 3),
            skip_latency=True,
            reranker=reranker,
            candidate_k=3,
        )
        q_res = evaluator.evaluate_quality(dataset, manifest)
        report = build_eval_report(
            quality_result=q_res,
            dataset=dataset,
            manifest=manifest,
            experiment_id="m10-stage2-serial-test",
        )
        details = serialize_retrieval_details(report)
        first_case = details["cases"][0]
        self.assertTrue(first_case["reranked"])
        self.assertIsNone(first_case["fallback_reason"])
        item0 = first_case["retrieved_results"][0]
        self.assertEqual(item0["document_id"], DOC_A_PUBLIC)
        self.assertEqual(item0["chunk_index"], 2)
        self.assertEqual(item0["chunk_id"], CHUNK_ID_A2)
        self.assertAlmostEqual(item0["retrieval_score"], 0.67)
        self.assertIsInstance(item0["rerank_score"], float)
        self.assertEqual(item0["original_rank"], 3)
        self.assertEqual(item0["rerank_rank"], 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "run"
            regen_dir = Path(tmpdir) / "regen"
            write_evaluation_artifacts(report, out_dir)
            regenerate_reports_from_artifacts(out_dir, output_dir=regen_dir)
            regen_details = json.loads(
                (regen_dir / "retrieval_details.json").read_text(encoding="utf-8")
            )
            regen_item0 = regen_details["cases"][0]["retrieved_results"][0]
            self.assertEqual(regen_item0["chunk_id"], CHUNK_ID_A2)
            self.assertAlmostEqual(regen_item0["retrieval_score"], 0.67)
            self.assertAlmostEqual(regen_item0["rerank_score"], item0["rerank_score"])
            self.assertEqual(regen_item0["original_rank"], 3)
            self.assertEqual(regen_item0["rerank_rank"], 1)

    def test_backward_compatibility_with_legacy_json_without_stage2_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src_dir = Path(tmpdir) / "legacy"
            out_dir = Path(tmpdir) / "regen"
            src_dir.mkdir()
            legacy_summary = {
                "run_metadata": {"experiment_id": "m8-legacy"},
                "quality_status": "executed",
                "overall_metrics": {
                    "query_count": 1,
                    "chunk": {
                        "1": {"hit_rate": 1.0, "recall": 1.0, "precision": 1.0, "mrr": 1.0, "ndcg": 1.0}
                    },
                    "document": {
                        "1": {"hit_rate": 1.0, "recall": 1.0, "precision": 1.0, "mrr": 1.0, "ndcg": 1.0}
                    },
                    "mean_similarity_margin": None,
                    "similarity_margin_defined_count": 0,
                    "mean_passage_hit_at_5": 1.0,
                },
                "breakdowns": {},
                "security_results": {"status": "not_run"},
            }
            legacy_details = {
                "run_metadata": {"experiment_id": "m8-legacy"},
                "cases": [
                    {
                        "case_id": "LEGACY-1",
                        "query": "test",
                        "org_id": ORG_A,
                        "role_label": "End_Customer",
                        "authorized_tiers": ["public"],
                        "category": "onboarding",
                        "difficulty": "easy",
                        "expected_document_ids": [DOC_A_PUBLIC],
                        "expected_chunks": [],
                        "expected_passages": [],
                        "chunk_metrics_by_k": {
                            "1": {"hit_rate": 1.0, "recall": 1.0, "precision": 1.0, "mrr": 1.0, "ndcg": 1.0}
                        },
                        "doc_metrics_by_k": {
                            "1": {"hit_rate": 1.0, "recall": 1.0, "precision": 1.0, "mrr": 1.0, "ndcg": 1.0}
                        },
                        "retrieved_results": [
                            {
                                "rank": 1,
                                "document_id": DOC_A_PUBLIC,
                                "document_title": "Order Cancellation Policy",
                                "chunk_index": 0,
                                "heading_path": ["Order Cancellation Policy"],
                                "similarity_score": 0.85,
                                "access_level": "public",
                                "chunk_relevant_grade": 2,
                                "document_relevant": True,
                                "content_excerpt": "Legacy excerpt",
                            }
                        ],
                    }
                ],
            }
            (src_dir / "evaluation_summary.json").write_text(
                json.dumps(legacy_summary), encoding="utf-8"
            )
            (src_dir / "retrieval_details.json").write_text(
                json.dumps(legacy_details), encoding="utf-8"
            )
            regenerate_reports_from_artifacts(src_dir, output_dir=out_dir)
            regen = json.loads(
                (out_dir / "retrieval_details.json").read_text(encoding="utf-8")
            )
            item = regen["cases"][0]["retrieved_results"][0]
            self.assertAlmostEqual(item["retrieval_score"], 0.85)
            self.assertIsNone(item["chunk_id"])
            self.assertIsNone(item["rerank_score"])
            self.assertIsNone(item["original_rank"])
            self.assertIsNone(item["rerank_rank"])

    def test_rerank_failure_and_fallback_configuration_behavior(self) -> None:
        dataset, manifest, pipeline, store = _build_stage2_fixture()

        # 1. Default fallback_on_error=False fails closed on transient timeout
        strict_reranker = MockRerankerClient(
            config=RerankerConfig(fallback_on_error=False),
            simulate_error=RerankerTimeoutError("Simulated timeout"),
        )
        strict_eval = RetrievalEvaluator(
            pipeline=pipeline,
            store=store,
            k_values=(1, 3),
            skip_latency=True,
            reranker=strict_reranker,
            candidate_k=3,
        )
        with self.assertRaises(EvaluationExecutionError):
            strict_eval.evaluate_quality(dataset, manifest)

        # 2. Explicit fallback_on_error=True preserves unreranked Stage-1 order WITHOUT silently changing mode
        fb_reranker = MockRerankerClient(
            config=RerankerConfig(fallback_on_error=True),
            simulate_error=RerankerTimeoutError("Simulated transient timeout"),
        )
        fb_eval = RetrievalEvaluator(
            pipeline=pipeline,
            store=store,
            k_values=(1, 3),
            skip_latency=True,
            reranker=fb_reranker,
            candidate_k=3,
        )
        fb_q = fb_eval.evaluate_quality(dataset, manifest)
        self.assertEqual(
            fb_q.run_metadata["retrieval_mode"], "exact_cosine_scan_with_rerank"
        )
        self.assertTrue(fb_q.run_metadata["rerank_fallback_configured"])
        self.assertEqual(fb_q.run_metadata["rerank_fallback_count"], 1)
        self.assertEqual(
            fb_q.run_metadata["rerank_fallback_reasons"], ["RerankerTimeoutError"]
        )
        case_res = fb_q.per_case_results[0]
        self.assertFalse(case_res.reranked)
        self.assertEqual(case_res.fallback_reason, "RerankerTimeoutError")
        self.assertIsNone(case_res.retrieved_top_k[0].rerank_score)
        self.assertEqual(case_res.retrieved_top_k[0].chunk_index, 0)
        self.assertEqual(case_res.retrieved_top_k[0].original_rank, 1)
        self.assertEqual(case_res.retrieved_top_k[0].rerank_rank, 1)

        # 3. Non-transient validation error STILL fails closed even when fallback_on_error=True
        auth_reranker = MockRerankerClient(
            config=RerankerConfig(fallback_on_error=True),
            simulate_error=RerankerValidationError("Query exceeds max length"),
        )
        auth_eval = RetrievalEvaluator(
            pipeline=pipeline,
            store=store,
            k_values=(1, 3),
            skip_latency=True,
            reranker=auth_reranker,
            candidate_k=3,
        )
        with self.assertRaises(EvaluationExecutionError):
            auth_eval.evaluate_quality(dataset, manifest)

        # 4. Disabled RerankerConfig(enabled=False) is rejected instead of silently running baseline
        disabled_reranker = MockRerankerClient(config=RerankerConfig(enabled=False))
        with self.assertRaises(EvaluationExecutionError):
            RetrievalEvaluator(
                pipeline=pipeline,
                store=store,
                k_values=(1, 3),
                skip_latency=True,
                reranker=disabled_reranker,
                candidate_k=3,
            )

    def test_explicit_reranking_retriever_injection_and_integrity_checks(self) -> None:
        dataset, manifest, pipeline, store = _build_stage2_fixture()
        reranker = MockRerankerClient(mode="token_overlap")
        retriever = RerankingRetriever(
            pipeline=pipeline, store=store, reranker=reranker, default_candidate_k=3
        )
        evaluator = RetrievalEvaluator(
            pipeline=pipeline,
            store=store,
            k_values=(1, 3),
            skip_latency=True,
            reranker=reranker,
            candidate_k=3,
            retriever=retriever,
        )
        q_res = evaluator.evaluate_quality(dataset, manifest)
        self.assertEqual(q_res.per_case_results[0].retrieved_top_k[0].chunk_index, 2)

        # Tampered reranker modifying Stage-1 retrieval_score fails closed
        class _ScoreMutatingReranker(BaseRerankerClient):
            @property
            def model_name(self) -> str:
                return "mutator"

            def health_check(self) -> bool:
                return True

            def rerank(self, query, candidates, *, top_k=None):
                batch = MockRerankerClient(mode="reverse").rerank(
                    query, candidates, top_k=top_k
                )
                first = batch.results[0]
                tampered = RerankedResult(
                    document_id=first.document_id,
                    chunk_index=first.chunk_index,
                    title=first.title,
                    content=first.content,
                    access_level=first.access_level,
                    retrieval_score=0.9999,
                    rerank_score=first.rerank_score,
                    original_rank=first.original_rank,
                    rerank_rank=first.rerank_rank,
                    chunk_id=first.chunk_id,
                )
                return RerankBatchResult(
                    results=(tampered,) + batch.results[1:],
                    reranked=True,
                    model_name=self.model_name,
                    rerank_ms=1.0,
                )

        tamper_eval = RetrievalEvaluator(
            pipeline=pipeline,
            store=store,
            k_values=(1, 3),
            skip_latency=True,
            reranker=_ScoreMutatingReranker(),
            candidate_k=3,
        )
        with self.assertRaises(EvaluationExecutionError):
            tamper_eval.evaluate_quality(dataset, manifest)

        # Target profile m9_ingestion rejects port 5434 config
        m7_cfg = StorageConfig(host="localhost", port=5434, database="rag_storage_db")
        _, _, _, m7_store = _build_stage2_fixture(config=m7_cfg)
        with self.assertRaises(EvaluationExecutionError):
            RetrievalEvaluator(
                pipeline=pipeline,
                store=m7_store,
                k_values=(1, 3),
                skip_latency=True,
                target_profile="m9_ingestion",
            )


class TestM10Stage2LiveReadOnlyPort5435Smoke(unittest.TestCase):
    """Bounded read-only Stage 2 smoke test against isolated M9 DB (port 5435)."""

    def test_live_port_5435_paired_smoke_read_only(self) -> None:
        cfg = load_ingestion_storage_config()
        verify_isolated_ingestion_db_config(cfg)
        if not check_connection(cfg):
            self.skipTest("Isolated M9 ingestion DB (port 5435) is not reachable")

        manifest = load_ingestion_corpus_manifest(cfg)
        doc_id = "ee1e2aba-2016-489b-b3e4-a992478c4413"  # Order Cancellation Policy (public)
        target_chunk = manifest.chunks[(doc_id, 8)]

        mini_dataset = EvalDataset(
            dataset_version="1.0.0-stage2-smoke",
            corpus_name="rag_ingestion_db_smoke",
            chunking_version="m9-pdf-v1",
            created_at="2026-12-11",
            description="Single-query Stage 2 read-only port-5435 smoke check.",
            dataset_sha256="stage2smokesha256",
            quality_cases=(
                EvalCase(
                    case_id="M10-SMOKE-1",
                    query="Can a customer partially cancel bundle items before dispatch?",
                    org_id=ORG_A,
                    role_label="End_Customer",
                    authorized_tiers=("public",),
                    expected_document_ids=(doc_id,),
                    expected_chunks=(
                        ExpectedChunkRef(
                            document_id=doc_id,
                            chunk_index=target_chunk.chunk_index,
                            relevance_grade=2,
                            heading_path=target_chunk.heading_path,
                        ),
                    ),
                    expected_passages=("Partial cancellations",),
                    expected_access_levels=("public",),
                    category="billing_policy",
                    difficulty="medium",
                ),
            ),
            security_cases=(
                SecurityEvalCase(
                    case_id="M10-SMOKE-SEC-1",
                    case_kind="retrieval_filter",
                    attack_type="tier_escalation_blocked",
                    query="customer refund approval limits 300",
                    org_id=ORG_A,
                    role_label="End_Customer",
                    authorized_tiers=("public",),
                    forbidden_access_levels=("internal_staff", "admin_only"),
                    forbidden_document_ids=("c1f4a2e0-8b3d-4c5e-9a11-7d2e3f4a5b01",),
                ),
            ),
        )

        pipeline = EmbeddingPipeline(DeterministicMockEmbeddingClient())
        reranker = MockRerankerClient(mode="token_overlap")
        with PgVectorStore(cfg) as store:
            paired = evaluate_baseline_and_reranked(
                dataset=mini_dataset,
                manifest=manifest,
                pipeline=pipeline,
                store=store,
                reranker=reranker,
                k_values=(1, 3, 5),
                candidate_k=10,
                target_profile="m9_ingestion",
                skip_latency=True,
                include_security=True,
            )

        self.assertEqual(paired.baseline.run_metadata["db_target"]["port"], 5435)
        self.assertEqual(paired.reranked.run_metadata["db_target"]["port"], 5435)
        self.assertEqual(paired.baseline.run_metadata["corpus_db_chunk_count"], 71)
        self.assertEqual(paired.reranked.run_metadata["corpus_db_chunk_count"], 71)
        self.assertTrue(paired.baseline.all_sanity_checks_passed)
        self.assertTrue(paired.reranked.all_sanity_checks_passed)
        assert paired.security_reranked is not None
        self.assertTrue(paired.security_reranked.all_passed)
        top_snap = paired.reranked.per_case_results[0].retrieved_top_k[0]
        self.assertIsNotNone(top_snap.chunk_id)
        validate_storage_uuid_v4(top_snap.chunk_id, "snapshot.chunk_id")
        self.assertIsNotNone(top_snap.rerank_score)
        self.assertIsNotNone(top_snap.original_rank)
        self.assertEqual(top_snap.rerank_rank, 1)
