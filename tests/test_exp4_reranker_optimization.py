"""Focused unit, real-model parity, and port-5436 security tests for Experiment 4 reranker optimization."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence
import unittest
from unittest.mock import patch
import uuid

import pytest
import torch

from src.rag.chunking.models import DocumentChunk, compute_content_hash
from src.rag.embeddings import DeterministicMockEmbeddingClient, EmbeddingPipeline
from src.rag.reranking import (
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_DYNAMIC_QUANTIZATION,
    DEFAULT_RERANKER_LENGTH_BUCKET_BATCHING,
    CrossEncoderRerankerClient,
    RerankerConfig,
    RerankerConfigError,
    RerankingRetriever,
)
from src.rag.storage import PgVectorStore, StorageConfig, check_connection, KBArticleResult

FTS_TEST_CONFIG = StorageConfig(
    host="127.0.0.1",
    port=5436,
    database="rag_fts_test_db",
)
FTS_DB_AVAILABLE = check_connection(FTS_TEST_CONFIG)
skip_if_no_fts_db = pytest.mark.skipif(
    not FTS_DB_AVAILABLE,
    reason="Isolated Exp 1-4 PostgreSQL container is not running on port 5436",
)


def _cand(idx: int, content: str, *, org_id: Optional[str] = None, score: float = 0.8) -> KBArticleResult:
    return KBArticleResult(
        chunk_id=str(uuid.uuid4()),
        document_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"doc-{idx}")),
        chunk_index=idx,
        title=f"Doc {idx}",
        content=content,
        access_level="public",
        similarity_score=round(score - idx * 0.01, 4),
    )


class _LengthInspectingTokenizer:
    """Mock tokenizer verifying fallback path + length-bucketed batch grouping."""

    def __init__(self) -> None:
        self.pair_batches: List[List[str]] = []

    def __call__(
        self,
        text_a: Any,
        text_b: Any = None,
        *,
        add_special_tokens: bool = True,
        truncation: Any = False,
        padding: Any = False,
        max_length: Optional[int] = None,
        return_tensors: Optional[str] = None,
    ) -> Dict[str, Any]:
        del add_special_tokens, truncation, padding, max_length, return_tensors
        if text_b is None:
            if isinstance(text_a, str):
                return {"input_ids": text_a.split()}
            return {"input_ids": [str(x).split() for x in text_a]}
        b_list = list(text_b)
        self.pair_batches.append(b_list)
        return {"pairs": list(zip(text_a, b_list))}


class _LengthInspectingModel:
    def eval(self) -> None:
        return None

    def __call__(self, **encoded: Any) -> Any:
        class _Out:
            def __init__(self, logits: List[List[float]]) -> None:
                self.logits = logits

        # Score by specific marker so expected candidate order is independent of batch order
        logits = []
        for _q, c in encoded["pairs"]:
            if "HIGH_MATCH" in c:
                logits.append([9.5])
            elif "TIE_MARKER" in c:
                logits.append([3.0])
            else:
                logits.append([-2.0])
        return _Out(logits)


class _LengthInspectingCrossEncoder:
    def __init__(self) -> None:
        self.tokenizer = _LengthInspectingTokenizer()
        self.model = _LengthInspectingModel()
        self._target_device = "cpu"


class TestExp4ConfigAndBucketingOffline(unittest.TestCase):
    def test_config_defaults_env_and_cuda_quantization_guard(self) -> None:
        cfg = RerankerConfig()
        self.assertEqual(cfg.batch_size, DEFAULT_RERANKER_BATCH_SIZE)
        self.assertEqual(cfg.length_bucket_batching, DEFAULT_RERANKER_LENGTH_BUCKET_BATCHING)
        self.assertTrue(cfg.length_bucket_batching)
        self.assertEqual(cfg.dynamic_quantization, DEFAULT_RERANKER_DYNAMIC_QUANTIZATION)
        self.assertFalse(cfg.dynamic_quantization)

        with patch.dict(
            os.environ,
            {
                "RAG_RERANKER_LENGTH_BUCKET_BATCHING": "false",
                "RAG_RERANKER_DYNAMIC_QUANTIZATION": "true",
                "RAG_RERANKER_BATCH_SIZE": "8",
            },
            clear=False,
        ):
            env_cfg = RerankerConfig.from_env()
            self.assertFalse(env_cfg.length_bucket_batching)
            self.assertTrue(env_cfg.dynamic_quantization)
            self.assertEqual(env_cfg.batch_size, 8)

        with self.assertRaises(RerankerConfigError):
            RerankerConfig(length_bucket_batching="yes")  # type: ignore[arg-type]
        with self.assertRaises(RerankerConfigError):
            RerankerConfig(dynamic_quantization="no")  # type: ignore[arg-type]
        with self.assertRaises(RerankerConfigError):
            RerankerConfig(device="cuda", dynamic_quantization=True)

    def test_length_bucketing_reduces_batch_spread_and_preserves_order_and_ties(self) -> None:
        ce = _LengthInspectingCrossEncoder()
        client = CrossEncoderRerankerClient(
            RerankerConfig(batch_size=2, length_bucket_batching=True),
            cross_encoder=ce,
        )
        # Interleaved long & short texts:
        # idx 0: long TIE_MARKER (12 words)
        # idx 1: short LOW (2 words)
        # idx 2: long HIGH_MATCH (10 words)
        # idx 3: short TIE_MARKER (2 words)
        cands = [
            _cand(0, "TIE_MARKER " + " ".join(f"w{i}" for i in range(11)), score=0.90),
            _cand(1, "short low", score=0.85),
            _cand(2, "HIGH_MATCH " + " ".join(f"x{i}" for i in range(9)), score=0.70),
            _cand(3, "short TIE_MARKER", score=0.60),
        ]
        batch = client.rerank("find relevant clause", cands, top_k=4)

        # Two length-sorted batches of 2: short first, long second
        self.assertEqual(len(ce.tokenizer.pair_batches), 2)
        self.assertEqual(len(ce.tokenizer.pair_batches[0][0].split()), 2)
        self.assertEqual(len(ce.tokenizer.pair_batches[0][1].split()), 2)
        self.assertGreaterEqual(len(ce.tokenizer.pair_batches[1][0].split()), 10)
        self.assertGreaterEqual(len(ce.tokenizer.pair_batches[1][1].split()), 10)

        # Ranking & tie-break must strictly follow original indices (idx 0 before idx 3!)
        self.assertEqual([r.chunk_index for r in batch.results], [2, 0, 3, 1])
        self.assertEqual([r.original_rank for r in batch.results], [3, 1, 4, 2])
        self.assertEqual([r.rerank_rank for r in batch.results], [1, 2, 3, 4])
        self.assertEqual([r.rerank_score for r in batch.results], [9.5, 3.0, 3.0, -2.0])


class TestExp4RealModelParityAndQuantization(unittest.TestCase):
    def test_pretokenized_batch_matches_hf_pair_encoding_and_fp32_logits_exactly(self) -> None:
        threads_before = torch.get_num_threads()
        client_base = CrossEncoderRerankerClient(
            RerankerConfig(
                local_files_only=True,
                batch_size=32,
                length_bucket_batching=False,
            ),
            local_files_only=True,
        )
        client_opt = CrossEncoderRerankerClient(
            RerankerConfig(
                local_files_only=True,
                batch_size=8,
                length_bucket_batching=True,
            ),
            local_files_only=True,
        )
        client_opt.load_model()
        client_base._cross_encoder = client_opt._cross_encoder
        client_base._ready = True

        try:
            ce = client_opt._cross_encoder
            self.assertIsNotNone(ce)
            assert ce is not None
            tok = ce.tokenizer
            self.assertTrue(CrossEncoderRerankerClient._can_build_pretokenized_batch(tok))

            query = "How many days do customers have for annual subscription refunds?"
            cands = [
                _cand(0, "Annual subscription refunds are available within 14 days of purchase."),
                _cand(1, " ".join(f"filler{i}" for i in range(600)) + " end."),
                _cand(2, "Short refund note."),
                _cand(3, "Unrelated fruit smoothie recipe with yogurt and ice cubes."),
                _cand(4, "Refund policy requires contacting billing support within fourteen days."),
                _cand(5, "Two-factor authentication reset steps for enterprise workspace admins."),
                _cand(6, "API rate limiting uses token buckets at 600 requests per minute."),
                _cand(7, "Billing invoice export supports CSV and PDF formats."),
                _cand(8, "Subscription cancellation stops auto-renewal before the next cycle."),
                _cand(9, "Eligible annual refunds take 5 business days to settle back to card."),
            ]

            # 1. Exact tensor parity between _build_pretokenized_pair_batch and HF tokenizer(...)
            q_ids = tok(query, add_special_tokens=False, truncation=False)["input_ids"]
            c_ids_list = tok([c.content for c in cands], add_special_tokens=False, truncation=False)["input_ids"]
            pre = CrossEncoderRerankerClient._build_pretokenized_pair_batch(
                query_ids=q_ids,
                cand_ids_batch=c_ids_list,
                cls_id=int(tok.cls_token_id),
                sep_id=int(tok.sep_token_id),
                pad_id=int(tok.pad_token_id),
                max_cand_tokens=512 - 3 - len(q_ids),
                include_token_type_ids=True,
            )
            hf = tok(
                [query] * len(cands),
                [c.content for c in cands],
                padding=True,
                truncation="only_second",
                max_length=512,
                return_tensors="pt",
            )
            for key in ("input_ids", "token_type_ids", "attention_mask"):
                self.assertTrue(torch.equal(pre[key], hf[key]), f"Mismatch on {key}")

            # 2. Verify scoring parity & exact top-k preservation, without touching torch threads
            base_res = client_base.rerank(query, cands, top_k=5)
            opt_res = client_opt.rerank(query, cands, top_k=5)
            self.assertEqual(
                [r.chunk_index for r in base_res.results],
                [r.chunk_index for r in opt_res.results],
            )
            for rb, ro in zip(base_res.results, opt_res.results):
                assert rb.rerank_score is not None and ro.rerank_score is not None
                self.assertAlmostEqual(rb.rerank_score, ro.rerank_score, places=4)
            self.assertEqual(torch.get_num_threads(), threads_before)
        finally:
            client_base._ready = False
            client_base._cross_encoder = None
            client_opt.unload_model()

    def test_optional_dynamic_int8_quantization_lifecycle_and_ranking(self) -> None:
        threads_before = torch.get_num_threads()
        q_client = CrossEncoderRerankerClient(
            RerankerConfig(
                local_files_only=True,
                batch_size=8,
                length_bucket_batching=True,
                dynamic_quantization=True,
            ),
            local_files_only=True,
        )
        self.assertFalse(q_client.is_quantized)
        q_client.load_model()
        try:
            self.assertTrue(q_client.is_loaded)
            self.assertTrue(q_client.is_quantized)
            cands = [
                _cand(0, "Banana smoothie recipe with berries and almond milk."),
                _cand(1, "Customers can request an annual subscription refund within 14 days."),
                _cand(2, "Configuring SSO SAML identity providers in tenant security portal."),
            ]
            batch = q_client.rerank("annual subscription refund window", cands, top_k=3)
            self.assertTrue(batch.reranked)
            self.assertEqual(batch.results[0].chunk_index, 1)
            self.assertEqual(torch.get_num_threads(), threads_before)
        finally:
            q_client.unload_model()
            self.assertFalse(q_client.is_quantized)


@skip_if_no_fts_db
class TestExp4LiveSecurityPort5436:
    def test_optimized_reranker_preserves_tenant_and_tier_isolation_port_5436(self) -> None:
        store = PgVectorStore(FTS_TEST_CONFIG)
        pipeline = EmbeddingPipeline(client=DeterministicMockEmbeddingClient())
        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a_pub = str(uuid.uuid4())
        doc_a_adm = str(uuid.uuid4())
        doc_b_pub = str(uuid.uuid4())

        try:
            store.initialize_schema(drop_existing=True)
            store.ensure_fts_index()
            store.seed_organizations([
                (org_a, "Exp4 Org A", f"exp4-org-a-{org_a[:6]}"),
                (org_b, "Exp4 Org B", f"exp4-org-b-{org_b[:6]}"),
            ])

            def _mk_emb(doc_id: str, idx: int, org_id: str, tier: str, title: str, text: str):
                chunk = DocumentChunk(
                    chunk_id=str(uuid.uuid4()),
                    document_id=doc_id,
                    org_id=org_id,
                    access_level=tier,
                    chunk_index=idx,
                    title=title,
                    content=text,
                    heading_path=[title],
                    token_count_est=len(text.split()),
                    content_hash=compute_content_hash(text),
                )
                return pipeline.embed_chunks([chunk])[0]

            store.replace_document_chunks(
                doc_a_pub,
                org_a,
                [_mk_emb(doc_a_pub, 0, org_a, "public", "Alpha Guide", "Alpha workspace export billing invoice.")],
            )
            store.replace_document_chunks(
                doc_a_adm,
                org_a,
                [_mk_emb(doc_a_adm, 0, org_a, "admin_only", "Admin Vault", "Alpha workspace secret signing key rotation.")],
            )
            store.replace_document_chunks(
                doc_b_pub,
                org_b,
                [_mk_emb(doc_b_pub, 0, org_b, "public", "Beta Guide", "Alpha workspace confidential beta roadmap.")],
            )

            class _HybridStore:
                def query_similar(self, query_vector, org_id, authorized_tiers, limit=5):
                    return store.query_hybrid(
                        query_text="alpha workspace signing key",
                        query_vector=query_vector,
                        org_id=org_id,
                        authorized_tiers=authorized_tiers,
                        limit=limit,
                        k_rrf=20,
                    )

            reranker = CrossEncoderRerankerClient(
                RerankerConfig(local_files_only=True, batch_size=8, length_bucket_batching=True),
                local_files_only=True,
            )
            reranker.load_model()
            try:
                retriever = RerankingRetriever(
                    pipeline=pipeline,
                    store=_HybridStore(),
                    reranker=reranker,
                    default_candidate_k=15,
                )
                out = retriever.retrieve(
                    "alpha workspace signing key",
                    org_id=org_a,
                    authorized_tiers=["public"],
                    top_k=5,
                    candidate_k=15,
                )
                doc_ids = {r.document_id for r in out.results}
                assert doc_ids == {doc_a_pub}
                assert doc_a_adm not in doc_ids
                assert doc_b_pub not in doc_ids
            finally:
                reranker.unload_model()
        finally:
            store.close()
