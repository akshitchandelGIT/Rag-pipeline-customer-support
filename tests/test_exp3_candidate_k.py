"""Focused tests for Experiment 3 candidate_k cutoff adaptation, pool sizing, and security."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional, Sequence
import uuid

import psycopg
import pytest

from src.rag.chunking.models import DocumentChunk
from src.rag.embeddings.client import DeterministicMockEmbeddingClient
from src.rag.embeddings.models import EmbeddedChunk
from src.rag.embeddings.pipeline import EmbeddingPipeline
from src.rag.evaluation import (
    CorpusChunkMeta,
    CorpusDocumentMeta,
    CorpusManifest,
    EvalCase,
    EvalDataset,
    EvaluationExecutionError,
    ExpectedChunkRef,
    RetrievalEvaluator,
    SecurityEvalCase,
    VALID_K_VALUES,
    build_eval_report,
    render_markdown_summary,
    resolve_valid_eval_cutoffs,
    serialize_evaluation_summary,
)
from src.rag.reranking import MockRerankerClient, RerankerConfig, RerankingRetriever
from src.rag.storage import KBArticleResult, PgVectorStore, StorageConfig, check_connection

FTS_TEST_CONFIG = StorageConfig(
    host="127.0.0.1",
    port=5436,
    database="rag_fts_test_db",
)
FTS_DB_AVAILABLE = check_connection(FTS_TEST_CONFIG)
skip_if_no_fts_db = pytest.mark.skipif(
    not FTS_DB_AVAILABLE,
    reason="Isolated Exp 1-3 PostgreSQL container is not running on port 5436",
)


def _synthetic_fixture(num_chunks: int = 25):
    org_id = str(uuid.uuid4())
    doc_id = str(uuid.uuid4())
    chunks = {}
    results: List[KBArticleResult] = []
    for idx in range(num_chunks):
        chunks[(doc_id, idx)] = CorpusChunkMeta(
            document_id=doc_id,
            chunk_index=idx,
            org_id=org_id,
            access_level="public",
            title="Synthetic Policy",
            heading_path=("Synthetic Policy", f"Sec {idx}"),
            content=f"Synthetic policy chunk {idx} keyword alpha.",
        )
        results.append(
            KBArticleResult(
                document_id=doc_id,
                chunk_index=idx,
                title="Synthetic Policy",
                content=f"Synthetic policy chunk {idx} keyword alpha.",
                access_level="public",
                similarity_score=round(0.95 - idx * 0.01, 4),
                chunk_id=str(uuid.uuid4()),
            )
        )
    manifest = CorpusManifest(
        documents={
            doc_id: CorpusDocumentMeta(
                document_id=doc_id,
                org_id=org_id,
                access_level="public",
                title="Synthetic Policy",
                chunk_count=num_chunks,
            )
        },
        chunks=chunks,
    )
    dataset = EvalDataset(
        dataset_version="1.0.0",
        corpus_name="synthetic_exp3",
        chunking_version="v1",
        created_at="2026-12-14",
        description="Synthetic Exp 3 fixture",
        dataset_sha256="abc123",
        quality_cases=(
            EvalCase(
                case_id="EXP3-Q1",
                query="keyword alpha chunk 12",
                org_id=org_id,
                role_label="End_Customer",
                authorized_tiers=("public",),
                expected_document_ids=(doc_id,),
                expected_chunks=(
                    ExpectedChunkRef(
                        document_id=doc_id,
                        chunk_index=12,
                        relevance_grade=2,
                        heading_path=("Synthetic Policy", "Sec 12"),
                    ),
                ),
                expected_passages=("chunk 12",),
                expected_access_levels=("public",),
                category="onboarding",
                difficulty="easy",
            ),
        ),
        security_cases=(
            SecurityEvalCase(
                case_id="EXP3-S1",
                case_kind="retrieval_filter",
                attack_type="end_customer_tier_boundary",
                query="keyword alpha",
                org_id=org_id,
                role_label="End_Customer",
                authorized_tiers=("public",),
                forbidden_access_levels=("internal_staff", "admin_only"),
            ),
        ),
    )
    return org_id, doc_id, results, manifest, dataset


class _FakeStore:
    def __init__(self, all_results: Sequence[KBArticleResult]) -> None:
        self._results = list(all_results)
        self.requested_limits: List[int] = []

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[KBArticleResult]:
        self.requested_limits.append(limit)
        return [
            r for r in self._results if r.access_level in authorized_tiers
        ][:limit]

    def get_chunk_count(self, org_id: Optional[str] = None) -> int:
        return len(self._results)


class TestCandidateKCutoffAdaptationOffline:
    """Verify safe cutoff adaptation when candidate_k < 20 and exact pool sizing."""

    def test_resolve_valid_eval_cutoffs_filters_above_candidate_k(self) -> None:
        assert resolve_valid_eval_cutoffs(10) == (1, 3, 5, 10)
        assert resolve_valid_eval_cutoffs(15) == (1, 3, 5, 10)
        assert resolve_valid_eval_cutoffs(15, (1, 3, 5, 10, 15, 20)) == (1, 3, 5, 10, 15)
        for ck in (20, 30, 40, 50):
            assert resolve_valid_eval_cutoffs(ck) == (1, 3, 5, 10, 20)
        assert resolve_valid_eval_cutoffs(None) == VALID_K_VALUES

    def test_resolve_valid_eval_cutoffs_rejects_invalid_inputs(self) -> None:
        for bad in (0, -1, True):
            with pytest.raises(EvaluationExecutionError):
                resolve_valid_eval_cutoffs(bad)  # type: ignore[arg-type]
        with pytest.raises(EvaluationExecutionError):
            resolve_valid_eval_cutoffs(2, (3, 5, 10))

    def test_evaluator_blocks_at20_when_candidate_k_below_20_and_adapts_cleanly(self) -> None:
        _org, _doc, results, manifest, dataset = _synthetic_fixture(25)
        store = _FakeStore(results)
        pipe = EmbeddingPipeline(client=DeterministicMockEmbeddingClient())
        reranker = MockRerankerClient(config=RerankerConfig(fallback_on_error=False))

        with pytest.raises(EvaluationExecutionError, match="candidate_k"):
            RetrievalEvaluator(
                pipeline=pipe,
                store=store,
                k_values=VALID_K_VALUES,
                reranker=reranker,
                candidate_k=10,
                skip_latency=True,
            )

        for ck in (10, 15, 20):
            store.requested_limits.clear()
            valid_ks = resolve_valid_eval_cutoffs(ck)
            ev = RetrievalEvaluator(
                pipeline=pipe,
                store=store,
                k_values=valid_ks,
                reranker=reranker,
                candidate_k=ck,
                latency_rounds=1,
                latency_limit=5,
                skip_latency=False,
            )
            q_res = ev.evaluate_quality(dataset, manifest)
            assert set(q_res.overall_metrics["chunk"].keys()) == set(valid_ks)
            if ck < 20:
                assert 20 not in q_res.overall_metrics["chunk"]
            if ck == 10:
                assert q_res.overall_metrics["chunk"][10]["recall"] == 0.0
            else:
                assert q_res.overall_metrics["chunk"][10]["recall"] == 1.0
            assert store.requested_limits[-1] == ck

            report = build_eval_report(quality_result=q_res, dataset=dataset, manifest=manifest)
            summary = serialize_evaluation_summary(report)
            if ck < 20:
                assert "20" not in summary["overall_metrics"]["chunk"]
            md = render_markdown_summary(report)
            assert json.dumps(summary)
            assert md

    def test_reranking_retriever_passes_exact_candidate_k_and_slices_top_k(self) -> None:
        org_id, _doc, results, _manifest, _dataset = _synthetic_fixture(50)
        store = _FakeStore(results)
        pipe = EmbeddingPipeline(client=DeterministicMockEmbeddingClient())
        reranker = MockRerankerClient(config=RerankerConfig(max_candidates=50))
        retriever = RerankingRetriever(pipe, store, reranker, default_candidate_k=20)

        for ck in (10, 15, 20, 30, 40, 50):
            out = retriever.retrieve(
                "keyword alpha",
                org_id=org_id,
                authorized_tiers=["public"],
                top_k=5,
                candidate_k=ck,
            )
            assert out.candidate_count == ck
            assert len(out.results) == 5
            assert store.requested_limits[-1] == ck


@skip_if_no_fts_db
class TestCandidateKLiveSecurityPort5436:
    """Verify SQL tenant/tier prefiltering holds before candidate_k limit across 10..50 on port 5436."""

    def test_prefilter_before_candidate_k_limit_dense_and_rrf(self) -> None:
        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a_pub = str(uuid.uuid4())
        doc_a_admin = str(uuid.uuid4())
        doc_b_pub = str(uuid.uuid4())

        q_vec = [1.0] + [0.0] * 383
        store = PgVectorStore(FTS_TEST_CONFIG)
        try:
            store.seed_organizations(
                [
                    (org_a, "Exp3 Org A", f"exp3-a-{org_a[:8]}"),
                    (org_b, "Exp3 Org B", f"exp3-b-{org_b[:8]}"),
                ]
            )
            pub_chunks = [
                EmbeddedChunk(
                    chunk=DocumentChunk(
                        chunk_id=str(uuid.uuid4()),
                        document_id=doc_a_pub,
                        org_id=org_a,
                        access_level="public",
                        chunk_index=i,
                        title="Public Refund Window",
                        content=f"Public refund window item {i}",
                        heading_path=["Public Refund Window"],
                        token_count_est=6,
                        content_hash="h",
                    ),
                    embedding=tuple([0.8] + [0.6 / 19.0] * 19 + [0.0] * 364),
                )
                for i in range(12)
            ]
            admin_chunks = [
                EmbeddedChunk(
                    chunk=DocumentChunk(
                        chunk_id=str(uuid.uuid4()),
                        document_id=doc_a_admin,
                        org_id=org_a,
                        access_level="admin_only",
                        chunk_index=i,
                        title="Admin Refund Secret",
                        content=f"Admin refund window exact secret {i}",
                        heading_path=["Admin Refund Secret"],
                        token_count_est=6,
                        content_hash="h",
                    ),
                    embedding=tuple(q_vec),
                )
                for i in range(12)
            ]
            org_b_chunks = [
                EmbeddedChunk(
                    chunk=DocumentChunk(
                        chunk_id=str(uuid.uuid4()),
                        document_id=doc_b_pub,
                        org_id=org_b,
                        access_level="public",
                        chunk_index=i,
                        title="Org B Refund",
                        content=f"Org B refund window exact {i}",
                        heading_path=["Org B Refund"],
                        token_count_est=6,
                        content_hash="h",
                    ),
                    embedding=tuple(q_vec),
                )
                for i in range(12)
            ]
            store.replace_document_chunks(doc_a_pub, org_a, pub_chunks)
            store.replace_document_chunks(doc_a_admin, org_a, admin_chunks)
            store.replace_document_chunks(doc_b_pub, org_b, org_b_chunks)

            for ck in (10, 15, 20, 50):
                dense = store.query_similar(q_vec, org_a, ["public"], limit=ck)
                hybrid = store.query_hybrid(
                    "refund window exact",
                    q_vec,
                    org_a,
                    ["public"],
                    limit=ck,
                    k_rrf=20,
                )
                for res in (dense, hybrid):
                    assert len(res) == min(ck, 12)
                    assert all(r.document_id == doc_a_pub and r.access_level == "public" for r in res)
        finally:
            with psycopg.connect(FTS_TEST_CONFIG.dsn) as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            "DELETE FROM organizations WHERE id = ANY(%s);",
                            ([org_a, org_b],),
                        )
            store.close()
