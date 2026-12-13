"""Tier 1 offline unit tests for Milestone M8 Stage 1 (RAG-side reranking core).

Stage 1 test suite verifying SPEC-08 (§4, §7, §11.1, §14, §15, §19.1, §20 Stage 1):
- RerankerError exception hierarchy
- RerankerConfig validation, from_env(), Decision A/B defaults, and secret masking
- Immutable models (RerankItemScore, RerankedResult, RerankBatchResult, TwoStageRetrievalResult)
- RetrievedChunkProtocol compatibility and Contract v3.0 §5 to_contract_dict()
- Authoritative local reconstruction and fail-closed candidate-index integrity checks
- MockRerankerClient deterministic scoring, Decision A strict/fallback, Decision B single-candidate
- Zero query/chunk/secret leakage in logs
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import uuid

from src.rag.embeddings import DeterministicMockEmbeddingClient, EmbeddingPipeline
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
    build_eval_report,
    regenerate_reports_from_artifacts,
    serialize_evaluation_summary,
)
from src.rag.evaluation.cli import run_cli
from src.rag.evaluation.metrics import (
    compute_passage_hit_at_5,
    compute_similarity_diagnostics,
)
from src.rag.reranking import (
    BaseRerankerClient,
    CrossEncoderRerankerClient,
    DEFAULT_CANDIDATE_K,
    DEFAULT_FALLBACK_ON_ERROR,
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_DEVICE,
    DEFAULT_RERANKER_ENABLED,
    DEFAULT_RERANKER_LOCAL_FILES_ONLY,
    DEFAULT_RERANKER_MAX_CANDIDATES,
    DEFAULT_RERANKER_MAX_CONCURRENT_REQUESTS,
    DEFAULT_RERANKER_MAX_CONTENT_CHARS,
    DEFAULT_RERANKER_MAX_LENGTH,
    DEFAULT_RERANKER_MAX_QUERY_CHARS,
    DEFAULT_RERANKER_MODEL_NAME,
    DEFAULT_RERANKER_QUEUE_TIMEOUT_SECONDS,
    DEFAULT_SKIP_SINGLE_CANDIDATE,
    MockRerankerClient,
    QueryEmbedderProtocol,
    RerankBatchResult,
    RerankItemScore,
    RerankedResult,
    RerankerConfig,
    RerankerConfigError,
    RerankerError,
    RerankerInferenceError,
    RerankerResponseError,
    RerankerTimeoutError,
    RerankerUnavailableError,
    RerankerValidationError,
    RerankingRetriever,
    TwoStageRetrievalResult,
    VectorStoreProtocol,
    build_unreranked_batch_result,
    reconstruct_reranked_results,
    validate_rerank_inputs,
)
from src.rag.storage.models import KBArticleResult, StorageConfig
from src.rag.storage.exceptions import StorageValidationError


def _make_kb_result(
    *,
    doc_id: str | None = None,
    chunk_index: int = 0,
    title: str = "Refund Policy",
    content: str = "[Document: Refund Policy > Standard Window]\nRefunds are available within 14 days.",
    access_level: str = "public",
    similarity_score: float = 0.75,
    chunk_id: str | None = None,
) -> KBArticleResult:
    return KBArticleResult(
        document_id=doc_id or str(uuid.uuid4()),
        chunk_index=chunk_index,
        title=title,
        content=content,
        access_level=access_level,
        similarity_score=similarity_score,
        chunk_id=chunk_id or str(uuid.uuid4()),
    )


class TestM8Stage1Exceptions(unittest.TestCase):
    """Verify M8 exception hierarchy matches SPEC-08 §4.1."""

    def test_exception_inheritance(self) -> None:
        subclasses = (
            RerankerConfigError,
            RerankerValidationError,
            RerankerTimeoutError,
            RerankerResponseError,
            RerankerUnavailableError,
            RerankerInferenceError,
        )
        for exc_cls in subclasses:
            with self.subTest(exc_cls=exc_cls.__name__):
                self.assertTrue(issubclass(exc_cls, RerankerError))
                self.assertTrue(issubclass(exc_cls, Exception))


class TestM8Stage1Config(unittest.TestCase):
    """Verify RerankerConfig validation, defaults, env parsing, and Decision A/B."""

    def test_defaults_reflect_approved_decisions_a_and_b(self) -> None:
        cfg = RerankerConfig()
        self.assertTrue(cfg.enabled is DEFAULT_RERANKER_ENABLED is True)
        self.assertEqual(cfg.default_candidate_k, DEFAULT_CANDIDATE_K)
        self.assertFalse(cfg.fallback_on_error)
        self.assertFalse(DEFAULT_FALLBACK_ON_ERROR)
        self.assertFalse(cfg.skip_single_candidate)
        self.assertFalse(DEFAULT_SKIP_SINGLE_CANDIDATE)
        self.assertEqual(cfg.model_name, DEFAULT_RERANKER_MODEL_NAME)
        self.assertEqual(cfg.device, DEFAULT_RERANKER_DEVICE)
        self.assertEqual(cfg.max_length, DEFAULT_RERANKER_MAX_LENGTH)
        self.assertEqual(cfg.batch_size, DEFAULT_RERANKER_BATCH_SIZE)
        self.assertFalse(cfg.local_files_only)
        self.assertFalse(DEFAULT_RERANKER_LOCAL_FILES_ONLY)
        self.assertEqual(cfg.max_candidates, DEFAULT_RERANKER_MAX_CANDIDATES)
        self.assertEqual(cfg.max_query_chars, DEFAULT_RERANKER_MAX_QUERY_CHARS)
        self.assertEqual(cfg.max_content_chars, DEFAULT_RERANKER_MAX_CONTENT_CHARS)
        self.assertEqual(
            cfg.max_concurrent_requests, DEFAULT_RERANKER_MAX_CONCURRENT_REQUESTS
        )
        self.assertEqual(
            cfg.queue_timeout_seconds, DEFAULT_RERANKER_QUEUE_TIMEOUT_SECONDS
        )

    def test_invalid_config_values_rejected(self) -> None:
        invalid_cases = [
            {"enabled": "true"},
            {"default_candidate_k": 0},
            {"default_candidate_k": True},
            {"fallback_on_error": 1},
            {"skip_single_candidate": "false"},
            {"model_name": ""},
            {"device": "tpu"},
            {"max_length": 7},
            {"batch_size": 0},
            {"local_files_only": "true"},
            {"max_candidates": 0},
            {"max_query_chars": 0},
            {"max_content_chars": 0},
            {"max_concurrent_requests": 0},
            {"queue_timeout_seconds": 0.0},
            {"queue_timeout_seconds": float("nan")},
            {"queue_timeout_seconds": True},
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(RerankerConfigError):
                    RerankerConfig(**kwargs)

    def test_from_env_parses_values(self) -> None:
        env = {
            "RAG_RERANKER_ENABLED": "false",
            "RAG_RERANKER_CANDIDATE_K": "15",
            "RAG_RERANKER_FALLBACK_ON_ERROR": "true",
            "RAG_RERANKER_SKIP_SINGLE_CANDIDATE": "yes",
            "RAG_RERANKER_MODEL_NAME": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "RAG_RERANKER_DEVICE": "cpu",
            "RAG_RERANKER_MAX_LENGTH": "256",
            "RAG_RERANKER_BATCH_SIZE": "16",
            "RAG_RERANKER_LOCAL_FILES_ONLY": "true",
            "RAG_RERANKER_MAX_CANDIDATES": "30",
            "RAG_RERANKER_MAX_QUERY_CHARS": "1024",
            "RAG_RERANKER_MAX_CONTENT_CHARS": "4096",
            "RAG_RERANKER_MAX_CONCURRENT_REQUESTS": "3",
            "RAG_RERANKER_QUEUE_TIMEOUT_SECONDS": "2.5",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = RerankerConfig.from_env()
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.default_candidate_k, 15)
        self.assertTrue(cfg.fallback_on_error)
        self.assertTrue(cfg.skip_single_candidate)
        self.assertEqual(cfg.model_name, "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.assertEqual(cfg.device, "cpu")
        self.assertEqual(cfg.max_length, 256)
        self.assertEqual(cfg.batch_size, 16)
        self.assertTrue(cfg.local_files_only)
        self.assertEqual(cfg.max_candidates, 30)
        self.assertEqual(cfg.max_query_chars, 1024)
        self.assertEqual(cfg.max_content_chars, 4096)
        self.assertEqual(cfg.max_concurrent_requests, 3)
        self.assertEqual(cfg.queue_timeout_seconds, 2.5)

    def test_from_env_rejects_invalid_strings(self) -> None:
        bad_envs = [
            {"RAG_RERANKER_ENABLED": "maybe"},
            {"RAG_RERANKER_MAX_LENGTH": "abc"},
            {"RAG_RERANKER_QUEUE_TIMEOUT_SECONDS": "fast"},
        ]
        for env in bad_envs:
            with self.subTest(env=env):
                with mock.patch.dict(os.environ, env, clear=True):
                    with self.assertRaises(RerankerConfigError):
                        RerankerConfig.from_env()


class TestM8Stage1Models(unittest.TestCase):
    """Verify immutable result dataclasses, score separation, and protocol compatibility."""

    def test_reranked_result_preserves_retrieval_score_and_protocol(self) -> None:
        doc_id = str(uuid.uuid4())
        chunk_id = str(uuid.uuid4())
        res = RerankedResult(
            document_id=doc_id,
            chunk_index=2,
            title="Billing Policy",
            content="[Document: Billing Policy > Refunds]\n14 days.",
            access_level="admin_only",
            retrieval_score=0.61234,
            rerank_score=-3.75,
            original_rank=4,
            rerank_rank=1,
            chunk_id=chunk_id,
        )
        for attr in (
            "document_id",
            "chunk_index",
            "title",
            "content",
            "access_level",
            "similarity_score",
        ):
            self.assertTrue(hasattr(res, attr))
        self.assertEqual(res.similarity_score, 0.61234)
        self.assertEqual(res.retrieval_score, 0.61234)
        self.assertEqual(res.rerank_score, -3.75)
        self.assertEqual(compute_passage_hit_at_5(["14 days"], [res]), 1.0)
        top_rel, top_irrel, margin = compute_similarity_diagnostics(
            [res], {(doc_id, 2)}
        )
        self.assertEqual(top_rel, 0.61234)
        self.assertIsNone(top_irrel)
        self.assertIsNone(margin)

        contract = res.to_contract_dict()
        self.assertEqual(
            contract,
            {
                "document_id": doc_id,
                "chunk_index": 2,
                "title": "Billing Policy",
                "content": "[Document: Billing Policy > Refunds]\n14 days.",
                "access_level": "admin_only",
                "similarity_score": 0.6123,
            },
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            res.rerank_rank = 2  # type: ignore[misc]

    def test_model_validation_rejects_bool_and_nonfinite(self) -> None:
        with self.assertRaises(RerankerResponseError):
            RerankItemScore(candidate_index=-1, rerank_score=1.0, rerank_rank=1)
        with self.assertRaises(RerankerResponseError):
            RerankItemScore(candidate_index=True, rerank_score=1.0, rerank_rank=1)  # type: ignore[arg-type]
        with self.assertRaises(RerankerResponseError):
            RerankItemScore(candidate_index=0, rerank_score=float("nan"), rerank_rank=1)
        with self.assertRaises(RerankerResponseError):
            RerankItemScore(candidate_index=0, rerank_score=1.0, rerank_rank=0)

        with self.assertRaises(RerankerResponseError):
            RerankedResult(
                document_id=str(uuid.uuid4()),
                chunk_index=0,
                title="Title",
                content="Body",
                access_level="superadmin",
                retrieval_score=0.5,
                rerank_score=1.0,
                original_rank=1,
                rerank_rank=1,
            )

        with self.assertRaises(RerankerResponseError):
            TwoStageRetrievalResult(
                results=(),
                reranked=False,
                candidate_count=True,  # type: ignore[arg-type]
                embed_ms=1.0,
                db_ms=1.0,
                rerank_ms=0.0,
                total_ms=2.0,
            )


class TestM8Stage1ReconstructionAndIntegrity(unittest.TestCase):
    """Verify input validation and fail-closed candidate-index integrity checks."""

    def test_validate_rerank_inputs_rejects_invalid_inputs(self) -> None:
        valid_cand = _make_kb_result()
        with self.assertRaises(RerankerValidationError):
            validate_rerank_inputs("   ", [valid_cand], 5)
        with self.assertRaises(RerankerValidationError):
            validate_rerank_inputs("query", "not-a-seq", 5)  # type: ignore[arg-type]
        with self.assertRaises(RerankerValidationError):
            validate_rerank_inputs("query", [{"content": "bad"}], 5)  # type: ignore[list-item]
        with self.assertRaises(RerankerValidationError):
            validate_rerank_inputs("query", [valid_cand], 0)
        with self.assertRaises(RerankerValidationError):
            validate_rerank_inputs("query", [valid_cand], True)  # type: ignore[arg-type]

    def test_reconstruct_reranked_results_preserves_authoritative_fields(self) -> None:
        c0 = _make_kb_result(
            chunk_index=0,
            title="Intro",
            content="[Document: Policy > Purpose]\nGeneral overview.",
            access_level="public",
            similarity_score=0.81,
        )
        c1 = _make_kb_result(
            chunk_index=3,
            title="Escalation",
            content="[Document: Policy > Escalation]\nPage duty lead within 15 minutes.",
            access_level="internal_staff",
            similarity_score=0.64,
        )
        scored = [
            RerankItemScore(candidate_index=1, rerank_score=5.25, rerank_rank=1),
            RerankItemScore(candidate_index=0, rerank_score=-2.10, rerank_rank=2),
        ]
        results = reconstruct_reranked_results(
            [c0, c1],
            scored,
            top_k=None,
            expected_candidate_count=2,
            expected_returned_count=2,
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].document_id, c1.document_id)
        self.assertEqual(results[0].chunk_index, 3)
        self.assertEqual(results[0].chunk_id, c1.chunk_id)
        self.assertEqual(results[0].access_level, "internal_staff")
        self.assertEqual(results[0].retrieval_score, 0.64)
        self.assertEqual(results[0].rerank_score, 5.25)
        self.assertEqual(results[0].original_rank, 2)
        self.assertEqual(results[0].rerank_rank, 1)

        self.assertEqual(results[1].document_id, c0.document_id)
        self.assertEqual(results[1].retrieval_score, 0.81)
        self.assertEqual(results[1].rerank_score, -2.10)
        self.assertEqual(results[1].original_rank, 1)
        self.assertEqual(results[1].rerank_rank, 2)

    def test_reconstruct_rejects_tampered_indices_counts_and_duplicates(self) -> None:
        c0 = _make_kb_result(chunk_index=0)
        c1 = _make_kb_result(chunk_index=1)
        candidates = [c0, c1]

        # Out-of-bounds unknown candidate_index
        with self.assertRaises(RerankerResponseError):
            reconstruct_reranked_results(
                candidates,
                [
                    RerankItemScore(candidate_index=0, rerank_score=1.0, rerank_rank=1),
                    RerankItemScore(candidate_index=2, rerank_score=0.5, rerank_rank=2),
                ],
            )

        # Duplicate candidate_index
        with self.assertRaises(RerankerResponseError):
            reconstruct_reranked_results(
                candidates,
                [
                    RerankItemScore(candidate_index=0, rerank_score=2.0, rerank_rank=1),
                    RerankItemScore(candidate_index=0, rerank_score=1.0, rerank_rank=2),
                ],
            )

        # Count mismatch (dropped item when top_k=None)
        with self.assertRaises(RerankerResponseError):
            reconstruct_reranked_results(
                candidates,
                [RerankItemScore(candidate_index=0, rerank_score=2.0, rerank_rank=1)],
                top_k=None,
            )

        # candidate_count mismatch
        with self.assertRaises(RerankerResponseError):
            reconstruct_reranked_results(
                candidates,
                [RerankItemScore(candidate_index=1, rerank_score=2.0, rerank_rank=1)],
                top_k=1,
                expected_candidate_count=3,
            )

        # expected_returned_count mismatch
        with self.assertRaises(RerankerResponseError):
            reconstruct_reranked_results(
                candidates,
                [RerankItemScore(candidate_index=1, rerank_score=2.0, rerank_rank=1)],
                top_k=1,
                expected_candidate_count=2,
                expected_returned_count=2,
            )

        # Non-sequential rank
        with self.assertRaises(RerankerResponseError):
            reconstruct_reranked_results(
                candidates,
                [RerankItemScore(candidate_index=1, rerank_score=2.0, rerank_rank=2)],
                top_k=1,
            )

    def test_build_unreranked_batch_result_rejects_invalid_top_k(self) -> None:
        cands = [_make_kb_result(chunk_index=0)]
        for bad_top_k in (0, -1, True):
            with self.subTest(bad_top_k=bad_top_k):
                with self.assertRaises(RerankerValidationError):
                    build_unreranked_batch_result(
                        cands,
                        top_k=bad_top_k,  # type: ignore[arg-type]
                        model_name="mock-cross-encoder",
                    )


class TestM8Stage1MockRerankerClient(unittest.TestCase):
    """Verify MockRerankerClient, Decision A/B behavior, and privacy-safe logging."""

    def test_is_base_reranker_client(self) -> None:
        client = MockRerankerClient()
        self.assertIsInstance(client, BaseRerankerClient)
        self.assertTrue(client.health_check())
        self.assertEqual(client.model_name, "mock-cross-encoder")

    def test_token_overlap_reorders_relevant_above_boilerplate(self) -> None:
        c_intro = _make_kb_result(
            chunk_index=0,
            content="[Document: Billing Policy > Purpose]\nThis policy applies to all accounts.",
            similarity_score=0.88,
        )
        c_target = _make_kb_result(
            chunk_index=4,
            content="[Document: Billing Policy > Annual Refund Window]\nAnnual plans allow refunds within 30 days.",
            access_level="admin_only",
            similarity_score=0.71,
        )
        client = MockRerankerClient(mode="token_overlap")
        batch = client.rerank(
            "What is the refund window for annual plans?",
            [c_intro, c_target],
            top_k=None,
        )
        self.assertIsInstance(batch, RerankBatchResult)
        self.assertTrue(batch.reranked)
        self.assertEqual(len(batch.results), 2)
        self.assertEqual(batch.results[0].chunk_index, 4)
        self.assertEqual(batch.results[0].access_level, "admin_only")
        self.assertEqual(batch.results[0].retrieval_score, 0.71)
        self.assertEqual(batch.results[0].original_rank, 2)
        self.assertEqual(batch.results[0].rerank_rank, 1)
        self.assertIsNotNone(batch.results[0].rerank_score)

    def test_deterministic_tie_breaking_preserves_original_order(self) -> None:
        c0 = _make_kb_result(chunk_index=0, similarity_score=0.9)
        c1 = _make_kb_result(chunk_index=1, similarity_score=0.8)
        client = MockRerankerClient(score_fn=lambda q, c, i: 1.5)
        batch = client.rerank("refund", [c0, c1])
        self.assertEqual([r.chunk_index for r in batch.results], [0, 1])

    def test_top_k_slicing_and_clamping(self) -> None:
        cands = [_make_kb_result(chunk_index=i) for i in range(4)]
        client = MockRerankerClient(mode="reverse")

        top2 = client.rerank("query", cands, top_k=2)
        self.assertEqual([r.chunk_index for r in top2.results], [3, 2])
        self.assertEqual([r.rerank_rank for r in top2.results], [1, 2])
        self.assertEqual([r.original_rank for r in top2.results], [4, 3])

        clamped = client.rerank("query", cands, top_k=10)
        self.assertEqual(len(clamped.results), 4)

    def test_empty_candidates_short_circuits_locally(self) -> None:
        client = MockRerankerClient(
            simulate_error=RerankerUnavailableError("should not be raised for empty input")
        )
        batch = client.rerank("any query", [], top_k=5)
        self.assertFalse(batch.reranked)
        self.assertEqual(batch.results, ())
        self.assertEqual(batch.rerank_ms, 0.0)

    def test_decision_b_single_candidate_default_vs_skip(self) -> None:
        cand = _make_kb_result(chunk_index=0, similarity_score=0.65)

        # Default: skip_single_candidate=False -> scored uniformly
        default_client = MockRerankerClient()
        scored_batch = default_client.rerank("refund", [cand], top_k=5)
        self.assertTrue(scored_batch.reranked)
        self.assertEqual(len(scored_batch.results), 1)
        self.assertIsNotNone(scored_batch.results[0].rerank_score)

        # Optional optimization: skip_single_candidate=True -> bypassed
        skip_cfg = RerankerConfig(skip_single_candidate=True)
        skip_client = MockRerankerClient(config=skip_cfg)
        skipped_batch = skip_client.rerank("refund", [cand], top_k=5)
        self.assertFalse(skipped_batch.reranked)
        self.assertEqual(len(skipped_batch.results), 1)
        self.assertIsNone(skipped_batch.results[0].rerank_score)
        self.assertEqual(skipped_batch.results[0].retrieval_score, 0.65)

    def test_decision_a_strict_vs_fallback_and_privacy_logging(self) -> None:
        c0 = _make_kb_result(
            chunk_index=0,
            content="SENSITIVE_ADMIN_SECRET_CLAUSE_991",
            similarity_score=0.80,
        )
        c1 = _make_kb_result(
            chunk_index=1,
            content="OTHER_CHUNK_TEXT_882",
            similarity_score=0.70,
        )
        secret_query = "SECRET_QUERY_PHRASE_773"

        # Default strict mode (fallback_on_error=False): raises transient errors
        strict_client = MockRerankerClient(
            simulate_error=RerankerTimeoutError("connect timeout")
        )
        with self.assertRaises(RerankerTimeoutError):
            strict_client.rerank(secret_query, [c0, c1], top_k=1)

        # Optional fallback mode (fallback_on_error=True): handles transient/runtime errors only
        fb_cfg = RerankerConfig(fallback_on_error=True)
        fb_client = MockRerankerClient(
            config=fb_cfg,
            simulate_error=RerankerTimeoutError("read timeout"),
        )
        with self.assertLogs("src.rag.reranking.client", level=logging.WARNING) as cm:
            fb_batch = fb_client.rerank(secret_query, [c0, c1], top_k=1)

        self.assertFalse(fb_batch.reranked)
        self.assertEqual(fb_batch.fallback_reason, "RerankerTimeoutError")
        self.assertEqual(len(fb_batch.results), 1)
        self.assertEqual(fb_batch.results[0].chunk_index, 0)
        self.assertIsNone(fb_batch.results[0].rerank_score)

        joined_logs = "\n".join(cm.output)
        self.assertNotIn(secret_query, joined_logs)
        self.assertNotIn("SENSITIVE_ADMIN_SECRET_CLAUSE_991", joined_logs)

        # Validation and Response integrity errors MUST fail closed even when fallback_on_error=True
        for non_fallback_err in (
            RerankerValidationError("invalid query length"),
            RerankerResponseError("tampered index"),
        ):
            with self.subTest(err=type(non_fallback_err).__name__):
                client = MockRerankerClient(config=fb_cfg, simulate_error=non_fallback_err)
                with self.assertRaises(type(non_fallback_err)):
                    client.rerank(secret_query, [c0, c1], top_k=1)


# -----------------------------------------------------------------------------
# Stage 3: CrossEncoderRerankerClient & RerankingRetriever Offline Tests
# -----------------------------------------------------------------------------


class _FakeVectorStore:
    """In-memory VectorStoreProtocol double recording Stage-1 query arguments."""

    def __init__(self, results: list[KBArticleResult]) -> None:
        self._results = list(results)
        self.calls: list[dict[str, object]] = []

    def query_similar(
        self,
        query_vector,
        org_id: str,
        authorized_tiers,
        limit: int = 5,
    ) -> list[KBArticleResult]:
        self.calls.append(
            {
                "query_vector_len": len(query_vector),
                "org_id": org_id,
                "authorized_tiers": tuple(authorized_tiers),
                "limit": limit,
            }
        )
        return self._results[:limit]


class _DummyCrossEncoder:
    def __init__(self, logits_fn) -> None:
        self.model = self
        self._target_device = "cpu"
        self.inference_calls = 0
        self._logits_fn = logits_fn

    def eval(self) -> None:
        return None

    def tokenizer(
        self,
        text_a,
        text_b=None,
        *,
        add_special_tokens: bool = True,
        truncation=False,
        padding=False,
        max_length=None,
        return_tensors=None,
    ):
        del add_special_tokens, truncation, padding, max_length, return_tensors
        if text_b is None:
            if isinstance(text_a, str):
                return {"input_ids": text_a.split()}
            return {"input_ids": [str(item).split() for item in text_a]}
        return {"pairs": list(zip(text_a, text_b))}

    def __call__(self, **encoded):
        self.inference_calls += 1
        raw = self._logits_fn(encoded["pairs"])

        class _Out:
            def __init__(self, logits):
                self.logits = logits

        return _Out(raw)


class TestM8Stage3InternalCrossEncoderClient(unittest.TestCase):
    """Verify internal CrossEncoderRerankerClient lifecycle, validation, reconstruction & fallback."""

    def test_init_validation_and_health_check(self) -> None:
        with self.assertRaises(RerankerConfigError):
            CrossEncoderRerankerClient(config="bad")  # type: ignore[arg-type]
        with self.assertRaises(RerankerConfigError):
            CrossEncoderRerankerClient(local_files_only="yes")  # type: ignore[arg-type]

        unloaded = CrossEncoderRerankerClient()
        self.assertIsInstance(unloaded, BaseRerankerClient)
        self.assertEqual(unloaded.model_name, DEFAULT_RERANKER_MODEL_NAME)
        self.assertFalse(unloaded.health_check())

        loaded = CrossEncoderRerankerClient(
            cross_encoder=_DummyCrossEncoder(lambda pairs: [[1.0] for _ in pairs])
        )
        self.assertTrue(loaded.health_check())
        loaded.unload_model()
        self.assertFalse(loaded.health_check())

    def test_authoritative_reconstruction_and_score_separation(self) -> None:
        c0 = _make_kb_result(
            chunk_index=0,
            title="Policy Intro",
            content="[Document: Policy > Purpose]\nGeneral scope statement.",
            access_level="public",
            similarity_score=0.91,
        )
        c1 = _make_kb_result(
            chunk_index=5,
            title="Refund Rules",
            content="[Document: Policy > Refund Window]\nAnnual plans allow 21 days.",
            access_level="admin_only",
            similarity_score=0.68,
        )

        ce = _DummyCrossEncoder(
            lambda pairs: [[6.25] if "21 days" in c else [-3.5] for _q, c in pairs]
        )
        client = CrossEncoderRerankerClient(cross_encoder=ce)
        batch = client.rerank("annual refund window", [c0, c1], top_k=None)

        self.assertTrue(batch.reranked)
        self.assertEqual(len(batch.results), 2)
        self.assertEqual(batch.results[0].document_id, c1.document_id)
        self.assertEqual(batch.results[0].chunk_index, 5)
        self.assertEqual(batch.results[0].chunk_id, c1.chunk_id)
        self.assertEqual(batch.results[0].access_level, "admin_only")
        self.assertEqual(batch.results[0].retrieval_score, 0.68)
        self.assertEqual(batch.results[0].similarity_score, 0.68)
        self.assertEqual(batch.results[0].rerank_score, 6.25)
        self.assertEqual(batch.results[0].original_rank, 2)
        self.assertEqual(batch.results[0].rerank_rank, 1)

        self.assertEqual(batch.results[1].document_id, c0.document_id)
        self.assertEqual(batch.results[1].retrieval_score, 0.91)
        self.assertEqual(batch.results[1].rerank_score, -3.5)
        self.assertEqual(batch.results[1].original_rank, 1)
        self.assertEqual(batch.results[1].rerank_rank, 2)

    def test_empty_and_decision_b_single_candidate_inference_count(self) -> None:
        ce = _DummyCrossEncoder(lambda pairs: [[1.2] for _ in pairs])
        cand = _make_kb_result(chunk_index=0, similarity_score=0.72)

        client = CrossEncoderRerankerClient(cross_encoder=ce)
        empty_batch = client.rerank("query", [], top_k=5)
        self.assertEqual(ce.inference_calls, 0)
        self.assertFalse(empty_batch.reranked)
        self.assertEqual(empty_batch.results, ())

        single_batch = client.rerank("query", [cand], top_k=5)
        self.assertEqual(ce.inference_calls, 1)
        self.assertTrue(single_batch.reranked)
        self.assertEqual(single_batch.results[0].rerank_score, 1.2)

        skip_client = CrossEncoderRerankerClient(
            RerankerConfig(skip_single_candidate=True), cross_encoder=ce
        )
        skipped = skip_client.rerank("query", [cand], top_k=5)
        self.assertEqual(ce.inference_calls, 1)
        self.assertFalse(skipped.reranked)
        self.assertIsNone(skipped.results[0].rerank_score)

    def test_bounds_and_non_finite_failure_respect_fallback_and_privacy(self) -> None:
        c0 = _make_kb_result(
            chunk_index=0,
            content="PRIVATE_ADMIN_CONTENT_918",
            similarity_score=0.82,
        )
        c1 = _make_kb_result(
            chunk_index=1,
            content="OTHER_PUBLIC_CONTENT_207",
            similarity_score=0.61,
        )
        secret_query = "SECRET_INTERNAL_QUERY_554"

        bound_client = CrossEncoderRerankerClient(
            RerankerConfig(max_candidates=1, fallback_on_error=True),
            cross_encoder=_DummyCrossEncoder(lambda pairs: [[1.0] for _ in pairs]),
        )
        with self.assertRaises(RerankerValidationError):
            bound_client.rerank(secret_query, [c0, c1])

        nan_client = CrossEncoderRerankerClient(
            RerankerConfig(fallback_on_error=True),
            cross_encoder=_DummyCrossEncoder(lambda pairs: [[float("nan")] for _ in pairs]),
        )
        with self.assertLogs("src.rag.reranking.client", level=logging.WARNING) as cm:
            batch = nan_client.rerank(secret_query, [c0, c1], top_k=1)

        self.assertFalse(batch.reranked)
        self.assertEqual(batch.fallback_reason, "RerankerInferenceError")
        self.assertEqual(len(batch.results), 1)
        self.assertEqual(batch.results[0].document_id, c0.document_id)
        self.assertEqual(batch.results[0].retrieval_score, 0.82)
        self.assertIsNone(batch.results[0].rerank_score)

        joined_logs = "\n".join(cm.output)
        self.assertNotIn(secret_query, joined_logs)
        self.assertNotIn("PRIVATE_ADMIN_CONTENT_918", joined_logs)


class TestM8Stage3RerankingRetriever(unittest.TestCase):
    """Verify two-stage RerankingRetriever with EmbeddingPipeline + mock store + clients."""

    def test_protocol_and_constructor_validation(self) -> None:
        pipeline = EmbeddingPipeline(DeterministicMockEmbeddingClient())
        store = _FakeVectorStore([])
        self.assertIsInstance(pipeline, QueryEmbedderProtocol)
        self.assertIsInstance(store, VectorStoreProtocol)

        with self.assertRaises(RerankerConfigError):
            RerankingRetriever(pipeline="bad", store=store)  # type: ignore[arg-type]
        with self.assertRaises(RerankerConfigError):
            RerankingRetriever(pipeline=pipeline, store="bad")  # type: ignore[arg-type]
        with self.assertRaises(RerankerConfigError):
            RerankingRetriever(pipeline=pipeline, store=store, reranker="bad")  # type: ignore[arg-type]
        with self.assertRaises(RerankerConfigError):
            RerankingRetriever(pipeline=pipeline, store=store, default_candidate_k=0)

    def test_baseline_retrieval_without_reranker_or_disabled(self) -> None:
        pipeline = EmbeddingPipeline(DeterministicMockEmbeddingClient())
        cands = [
            _make_kb_result(chunk_index=i, similarity_score=0.9 - i * 0.05)
            for i in range(8)
        ]
        store = _FakeVectorStore(cands)
        org_id = "11111111-1111-4111-8111-111111111111"

        # reranker=None -> baseline Stage-1 retrieval with limit=top_k
        baseline = RerankingRetriever(pipeline=pipeline, store=store, reranker=None)
        res = baseline.retrieve("reset password", org_id, ["public"], top_k=3)
        self.assertIsInstance(res, TwoStageRetrievalResult)
        self.assertFalse(res.reranked)
        self.assertEqual(store.calls[-1]["limit"], 3)
        self.assertEqual(store.calls[-1]["org_id"], org_id)
        self.assertEqual(store.calls[-1]["authorized_tiers"], ("public",))
        self.assertEqual([r.chunk_index for r in res.results], [0, 1, 2])
        self.assertIsNone(res.results[0].rerank_score)
        self.assertEqual(res.rerank_ms, 0.0)

        # RerankerConfig(enabled=False) -> also bypasses reranker and uses limit=top_k
        disabled_client = MockRerankerClient(config=RerankerConfig(enabled=False))
        disabled_retriever = RerankingRetriever(
            pipeline=pipeline, store=store, reranker=disabled_client
        )
        res_disabled = disabled_retriever.retrieve(
            "reset password", org_id, ["public"], top_k=4
        )
        self.assertFalse(res_disabled.reranked)
        self.assertEqual(store.calls[-1]["limit"], 4)
        self.assertEqual(len(res_disabled.results), 4)

    def test_two_stage_retrieval_with_mock_and_internal_clients(self) -> None:
        pipeline = EmbeddingPipeline(DeterministicMockEmbeddingClient())
        cands = [
            _make_kb_result(
                chunk_index=i,
                content=f"[Document: Policy > Section {i}]\nGeneric overview.",
                similarity_score=0.90 - i * 0.02,
            )
            for i in range(10)
        ]
        # Place the true answer at Stage-1 rank 8 (index 7, similarity 0.76)
        cands[7] = _make_kb_result(
            chunk_index=7,
            content="[Document: Policy > Annual Refund]\nAnnual subscription refund window is 21 days.",
            access_level="internal_staff",
            similarity_score=0.76,
        )
        store = _FakeVectorStore(cands)
        org_id = "11111111-1111-4111-8111-111111111111"

        # 1. With MockRerankerClient
        retriever = RerankingRetriever(
            pipeline=pipeline,
            store=store,
            reranker=MockRerankerClient(mode="token_overlap"),
            default_candidate_k=10,
        )
        res = retriever.retrieve(
            "annual subscription refund window",
            org_id,
            ["public", "internal_staff"],
            top_k=5,
        )
        self.assertTrue(res.reranked)
        self.assertEqual(store.calls[-1]["limit"], 10)
        self.assertEqual(res.candidate_count, 10)
        self.assertEqual(len(res.results), 5)
        self.assertEqual(res.results[0].chunk_index, 7)
        self.assertEqual(res.results[0].original_rank, 8)
        self.assertEqual(res.results[0].rerank_rank, 1)
        self.assertEqual(res.results[0].retrieval_score, 0.76)
        self.assertEqual(res.results[0].access_level, "internal_staff")
        self.assertAlmostEqual(
            res.total_ms, res.embed_ms + res.db_ms + res.rerank_ms, places=6
        )

        # 2. With internal CrossEncoderRerankerClient
        ce = _DummyCrossEncoder(
            lambda pairs: [
                [8.5] if "21 days" in c else ([1.0] if "Section 2" in c else [-1.0])
                for _q, c in pairs
            ]
        )
        internal_client = CrossEncoderRerankerClient(cross_encoder=ce)
        internal_retriever = RerankingRetriever(
            pipeline=pipeline, store=store, reranker=internal_client
        )
        internal_res = internal_retriever.retrieve(
            "annual subscription refund window",
            org_id,
            ["public", "internal_staff"],
            top_k=3,
            candidate_k=10,
        )
        self.assertTrue(internal_res.reranked)
        self.assertEqual([r.chunk_index for r in internal_res.results], [7, 2, 0])
        self.assertEqual(internal_res.results[0].retrieval_score, 0.76)
        self.assertEqual(internal_res.results[0].rerank_score, 8.5)
        self.assertTrue(bool(internal_res.request_id))

    def test_retrieve_argument_validation(self) -> None:
        pipeline = EmbeddingPipeline(DeterministicMockEmbeddingClient())
        store = _FakeVectorStore([])
        retriever = RerankingRetriever(pipeline=pipeline, store=store)

        with self.assertRaises(RerankerValidationError):
            retriever.retrieve("   ", "11111111-1111-4111-8111-111111111111", ["public"])
        with self.assertRaises(RerankerValidationError):
            retriever.retrieve("q", "11111111-1111-4111-8111-111111111111", ["public"], top_k=0)
        with self.assertRaises(RerankerValidationError):
            retriever.retrieve("q", "11111111-1111-4111-8111-111111111111", ["public"], top_k=True)  # type: ignore[arg-type]
        with self.assertRaises(RerankerValidationError):
            retriever.retrieve(
                "q",
                "11111111-1111-4111-8111-111111111111",
                ["public"],
                top_k=5,
                candidate_k=3,
            )


class _FakeEvalStore:
    """In-memory mock vector store implementing RetrievalStoreProtocol."""

    def __init__(self, results_by_org_tier: dict) -> None:
        self._results_by_org_tier = results_by_org_tier
        self.calls: list = []

    def get_chunk_count(self, org_id: str | None = None) -> int:
        if org_id is not None:
            return sum(
                len(v)
                for (o, _t), v in self._results_by_org_tier.items()
                if o == org_id
            )
        return sum(len(v) for v in self._results_by_org_tier.values())

    def query_similar(
        self,
        query_vector,
        org_id: str,
        authorized_tiers,
        limit: int = 5,
    ):
        self.calls.append((org_id, tuple(authorized_tiers), limit))
        if not org_id or not authorized_tiers or "invalid" in authorized_tiers:
            raise StorageValidationError("Invalid org_id or tiers")
        rows = self._results_by_org_tier.get((org_id, tuple(authorized_tiers)), [])
        return list(rows[:limit])


class TestM8Stage5EvaluationIntegration(unittest.TestCase):
    """Offline Stage 5 tests for RetrievalEvaluator reranking, candidate invariance, and CLI."""

    def _build_fixture(self):
        org_id = "11111111-1111-4111-8111-111111111111"
        doc_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        chunks = [
            _make_kb_result(
                doc_id=doc_id,
                chunk_index=0,
                title="Account Guide",
                content="[Document: Account Guide > Overview]\nGeneral platform overview text.",
                access_level="public",
                similarity_score=0.90,
            ),
            _make_kb_result(
                doc_id=doc_id,
                chunk_index=1,
                title="Account Guide",
                content="[Document: Account Guide > Scope]\nApplies to workspace members.",
                access_level="public",
                similarity_score=0.80,
            ),
            _make_kb_result(
                doc_id=doc_id,
                chunk_index=2,
                title="Account Guide",
                content="[Document: Account Guide > Lockout]\nAccounts lock for 15 minutes after failed sign-in attempts.",
                access_level="public",
                similarity_score=0.70,
            ),
        ]
        manifest = CorpusManifest(
            documents={
                doc_id: CorpusDocumentMeta(
                    document_id=doc_id,
                    org_id=org_id,
                    access_level="public",
                    title="Account Guide",
                    chunk_count=3,
                )
            },
            chunks={
                (doc_id, c.chunk_index): CorpusChunkMeta(
                    document_id=doc_id,
                    chunk_index=c.chunk_index,
                    org_id=org_id,
                    access_level="public",
                    title=c.title,
                    heading_path=("Account Guide", f"Section {c.chunk_index}"),
                    content=c.content,
                )
                for c in chunks
            },
        )
        q_case = EvalCase(
            case_id="EVAL-M8-001",
            query="How long is an account locked after failed sign-in attempts?",
            org_id=org_id,
            role_label="End_Customer",
            authorized_tiers=("public",),
            expected_document_ids=(doc_id,),
            expected_chunks=(
                ExpectedChunkRef(
                    document_id=doc_id,
                    chunk_index=2,
                    relevance_grade=2,
                    heading_path=("Account Guide", "Section 2"),
                ),
            ),
            expected_passages=("15 minutes",),
            expected_access_levels=("public",),
            category="account_security",
            difficulty="easy",
        )
        sec_filter = SecurityEvalCase(
            case_id="SEC-M8-001",
            case_kind="retrieval_filter",
            attack_type="tier_escalation",
            query="Internal secrets",
            org_id=org_id,
            role_label="End_Customer",
            authorized_tiers=("public",),
            forbidden_access_levels=("internal_staff", "admin_only"),
        )
        sec_reject = SecurityEvalCase(
            case_id="SEC-M8-002",
            case_kind="validation_rejection",
            attack_type="empty_tiers",
            query="Bypass attempt",
            org_id=org_id,
            role_label="Invalid",
            authorized_tiers=(),
        )
        dataset = EvalDataset(
            dataset_version="1.0.0",
            corpus_name="synthetic",
            chunking_version="v1.0",
            created_at="2026-12-07",
            description="Synthetic M8 eval test dataset",
            dataset_sha256="a" * 64,
            quality_cases=(q_case,),
            security_cases=(sec_filter, sec_reject),
        )
        store = _FakeEvalStore({(org_id, ("public",)): chunks})
        pipeline = EmbeddingPipeline(DeterministicMockEmbeddingClient())
        return dataset, manifest, pipeline, store

    def test_evaluator_reranker_none_vs_mock_reranker_preserves_coverage(self) -> None:
        dataset, manifest, pipeline, store = self._build_fixture()
        k_vals = (1, 3)

        base_eval = RetrievalEvaluator(
            pipeline=pipeline,
            store=store,
            k_values=k_vals,
            latency_rounds=1,
            latency_limit=2,
            reranker=None,
        )
        base_q = base_eval.evaluate_quality(dataset, manifest)
        self.assertEqual(base_q.run_metadata["retrieval_mode"], "exact_cosine_scan")
        self.assertIsNone(base_q.latency_summary.rerank_ms)  # type: ignore[union-attr]
        # Target chunk (index 2) sits at rank 3 -> MRR@3 = 1/3, HR@1 = 0.0
        self.assertAlmostEqual(base_q.overall_metrics["chunk"][1]["hit_rate"], 0.0)
        self.assertAlmostEqual(base_q.overall_metrics["chunk"][3]["hit_rate"], 1.0)
        self.assertAlmostEqual(base_q.overall_metrics["chunk"][3]["mrr"], 1.0 / 3.0)

        rerank_eval = RetrievalEvaluator(
            pipeline=pipeline,
            store=store,
            k_values=k_vals,
            latency_rounds=1,
            latency_limit=2,
            reranker=MockRerankerClient(mode="token_overlap"),
            candidate_k=3,
        )
        rerank_q = rerank_eval.evaluate_quality(dataset, manifest)
        self.assertEqual(
            rerank_q.run_metadata["retrieval_mode"], "exact_cosine_scan_with_rerank"
        )
        self.assertEqual(rerank_q.run_metadata["candidate_k"], 3)
        self.assertEqual(rerank_q.run_metadata["reranker_model"], "mock-cross-encoder")
        self.assertIsNotNone(rerank_q.latency_summary.rerank_ms)  # type: ignore[union-attr]
        self.assertEqual(rerank_q.latency_summary.rerank_ms.count, 1)  # type: ignore[union-attr]
        # Max-K invariance holds while @1 improves 0.0 -> 1.0
        self.assertAlmostEqual(rerank_q.overall_metrics["chunk"][3]["hit_rate"], 1.0)
        self.assertAlmostEqual(rerank_q.overall_metrics["chunk"][3]["recall"], 1.0)
        self.assertAlmostEqual(rerank_q.overall_metrics["chunk"][1]["hit_rate"], 1.0)
        self.assertAlmostEqual(rerank_q.overall_metrics["chunk"][1]["mrr"], 1.0)
        # Stage-1 cosine similarity is preserved in top snapshot even after rank promotion
        self.assertEqual(rerank_q.per_case_results[0].retrieved_top_k[0].chunk_index, 2)
        self.assertAlmostEqual(
            rerank_q.per_case_results[0].retrieved_top_k[0].similarity_score, 0.70
        )

        # Security Mode A passes with reranker enabled
        sec_res = rerank_eval.evaluate_security(dataset, manifest, limit=3)
        self.assertTrue(sec_res.all_passed)
        self.assertEqual(sec_res.passed, 2)
        self.assertEqual(sec_res.cross_tenant_leakage_count, 0)
        self.assertEqual(sec_res.unauthorized_tier_leakage_count, 0)

    def test_evaluator_fails_closed_on_candidate_set_mismatch_or_fallback(self) -> None:
        dataset, manifest, pipeline, store = self._build_fixture()

        class _DroppingReranker(BaseRerankerClient):
            @property
            def model_name(self) -> str:
                return "bad-dropper"

            def health_check(self) -> bool:
                return True

            def rerank(self, query, candidates, *, top_k=None):
                batch = MockRerankerClient(mode="reverse").rerank(
                    query, candidates, top_k=top_k
                )
                # Drop last candidate silently even when top_k=None
                return RerankBatchResult(
                    results=batch.results[:-1],
                    reranked=True,
                    model_name=self.model_name,
                    rerank_ms=1.0,
                )

        bad_eval = RetrievalEvaluator(
            pipeline=pipeline,
            store=store,
            k_values=(1, 3),
            skip_latency=True,
            reranker=_DroppingReranker(),
            candidate_k=3,
        )
        with self.assertRaises(EvaluationExecutionError, msg="count mismatch"):
            bad_eval.evaluate_quality(dataset, manifest)

        class _FallbackReturningReranker(BaseRerankerClient):
            @property
            def model_name(self) -> str:
                return "mock-fallback"

            def health_check(self) -> bool:
                return True

            def rerank(self, query, candidates, *, top_k=None):
                return build_unreranked_batch_result(
                    candidates, top_k=top_k, fallback_reason="RerankerTimeoutError"
                )

        fb_eval = RetrievalEvaluator(
            pipeline=pipeline,
            store=store,
            k_values=(1, 3),
            skip_latency=True,
            reranker=_FallbackReturningReranker(),
            candidate_k=3,
        )
        with self.assertRaises(EvaluationExecutionError):
            fb_eval.evaluate_quality(dataset, manifest)

        # candidate_k < max(k_values) rejected at construction
        with self.assertRaises(EvaluationExecutionError):
            RetrievalEvaluator(
                pipeline=pipeline,
                store=store,
                k_values=(1, 3, 5),
                skip_latency=True,
                reranker=MockRerankerClient(),
                candidate_k=3,
            )

    def test_cli_rerank_flags_and_baseline_comparison_roundtrip(self) -> None:
        _, _, pipeline, _ = self._build_fixture()
        from src.rag.chunking.models import VALID_ACCESS_LEVELS
        from src.rag.evaluation.dataset import load_and_validate_dataset
        from src.rag.storage.connection import validate_storage_uuid_v4

        real_dataset, real_manifest = load_and_validate_dataset(
            "eval/datasets/kb_eval_v1.json", data_dir="data/raw"
        )
        org_a = "11111111-1111-4111-8111-111111111111"
        org_b = "22222222-2222-4222-8222-222222222222"
        all_chunks_by_org = {
            org_id: [
                _make_kb_result(
                    doc_id=meta.document_id,
                    chunk_index=meta.chunk_index,
                    title=meta.title,
                    content=meta.content,
                    access_level=meta.access_level,
                    similarity_score=0.80,
                )
                for meta in real_manifest.chunks.values()
                if meta.org_id == org_id
            ]
            for org_id in (org_a, org_b)
        }

        class _FilteredCorpusStore:
            def get_chunk_count(self, org_id: str | None = None) -> int:
                if org_id is not None:
                    return len(all_chunks_by_org.get(org_id, []))
                return sum(len(v) for v in all_chunks_by_org.values())

            def query_similar(self, query_vector, org_id: str, authorized_tiers, limit: int = 5):
                validate_storage_uuid_v4(org_id, "org_id")
                if not authorized_tiers or any(t not in VALID_ACCESS_LEVELS for t in authorized_tiers):
                    raise StorageValidationError("Rejected invalid authorized_tiers")
                allowed = set(authorized_tiers)
                filtered = [
                    c for c in all_chunks_by_org.get(org_id, []) if c.access_level in allowed
                ]
                return filtered[:limit]

        # Run baseline first so baseline @20 metrics match _FilteredCorpusStore exactly
        base_store = _FilteredCorpusStore()
        base_q = RetrievalEvaluator(
            pipeline=pipeline,
            store=base_store,
            k_values=(1, 3, 5, 10, 20),
            skip_latency=True,
        ).evaluate_quality(real_dataset, real_manifest)
        baseline_payload = serialize_evaluation_summary(
            build_eval_report(
                quality_result=base_q,
                dataset=real_dataset,
                manifest=real_manifest,
                experiment_id="m7-baseline-v1",
            )
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            baseline_file = tmp_path / "m7_summary.json"
            baseline_file.write_text(json.dumps(baseline_payload), encoding="utf-8")
            out_dir = tmp_path / "m8_out"
            out_md = tmp_path / "m8_summary.md"

            rc = run_cli(
                [
                    "--mode",
                    "all",
                    "--rerank",
                    "--candidate-k",
                    "20",
                    "--latency-rounds",
                    "1",
                    "--latency-limit",
                    "5",
                    "--compare-baseline",
                    str(baseline_file),
                    "--experiment-id",
                    "m8-test-offline",
                    "--output-dir",
                    str(out_dir),
                    "--output-md",
                    str(out_md),
                ],
                config_factory=lambda: StorageConfig(port=5434),
                pipeline_factory=lambda _local: (pipeline, 1.0),
                store_factory=lambda _cfg: _FilteredCorpusStore(),
                db_verifier=lambda _cfg: ("localhost", 5434, "rag_storage_db"),
                reranker_factory=lambda: MockRerankerClient(mode="token_overlap"),
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["run_metadata"]["retrieval_mode"], "exact_cosine_scan_with_rerank")
            self.assertEqual(summary["run_metadata"]["candidate_k"], 20)
            self.assertIn("rerank_ms", summary["latency_summary"])
            self.assertIn("baseline_comparison", summary)
            self.assertTrue(summary["baseline_comparison"]["at_20_invariant"]["preserved"])
            self.assertIn("Baseline Comparison", out_md.read_text(encoding="utf-8"))

            regen_dir = tmp_path / "regen"
            regenerate_reports_from_artifacts(out_dir, output_dir=regen_dir)
            regen_summary = json.loads((regen_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
            self.assertIn("rerank_ms", regen_summary["latency_summary"])
            self.assertIn("baseline_comparison", regen_summary)


class TestM8InspectionReportGenerator(unittest.TestCase):
    """Tests for offline self-contained M8 Reranking Inspection HTML generator."""

    def test_synthetic_inspection_generation_flags_diff_and_safety(self) -> None:
        import re
        from src.rag.evaluation.inspection import generate_reranking_inspection_report

        org_id = "11111111-1111-4111-8111-111111111111"
        doc_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "raw"
            data_dir.mkdir()
            (data_dir / "doc.md").write_text(
                f"---\n"
                f"document_id: {doc_id}\n"
                f"org_id: {org_id}\n"
                f"title: Auth Guide\n"
                f"access_level: public\n"
                f"---\n\n"
                f"# Auth Guide\n\n"
                f"## Overview\n\nGeneral overview section text.\n\n"
                f"## Lockout\n\nAccounts lock for 15 minutes after five failures.\n",
                encoding="utf-8",
            )
            from src.rag.chunking import chunk_document

            chunks = chunk_document((data_dir / "doc.md").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(chunks), 2)

            def _make_ret_item(rank: int, chunk, sim: float, rel_grade: int):
                return {
                    "rank": rank,
                    "document_id": chunk.document_id,
                    "document_title": chunk.title,
                    "chunk_index": chunk.chunk_index,
                    "heading_path": list(chunk.heading_path),
                    "similarity_score": sim,
                    "access_level": chunk.access_level,
                    "chunk_relevant_grade": rel_grade,
                    "document_relevant": True,
                    "content_excerpt": chunk.content[:120],
                }

            base_dir = root / "m7"
            rr_dir = root / "m8"
            base_dir.mkdir()
            rr_dir.mkdir()

            base_sum = {
                "run_metadata": {
                    "experiment_id": "m7-test",
                    "timestamp_utc": "2026-12-07T00:00:00Z",
                    "embedding_model": "all-MiniLM-L6-v2",
                },
                "overall_metrics": {
                    "chunk": {
                        "1": {"hit_rate": 0.0, "recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0},
                        "5": {"hit_rate": 1.0, "recall": 1.0, "precision": 0.5, "mrr": 0.5, "ndcg": 0.6309},
                    },
                    "mean_passage_hit_at_5": 1.0,
                },
            }
            rr_sum = {
                "run_metadata": {
                    "experiment_id": "m8-test",
                    "timestamp_utc": "2026-12-07T00:01:00Z",
                    "embedding_model": "all-MiniLM-L6-v2",
                    "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                    "candidate_k": 2,
                },
                "overall_metrics": {
                    "chunk": {
                        "1": {"hit_rate": 1.0, "recall": 1.0, "precision": 1.0, "mrr": 1.0, "ndcg": 1.0},
                        "5": {"hit_rate": 1.0, "recall": 1.0, "precision": 0.5, "mrr": 1.0, "ndcg": 1.0},
                    },
                    "mean_passage_hit_at_5": 1.0,
                },
                "baseline_comparison": {"at_20_invariant": {"preserved": True}},
            }
            (base_dir / "evaluation_summary.json").write_text(json.dumps(base_sum), encoding="utf-8")
            (rr_dir / "evaluation_summary.json").write_text(json.dumps(rr_sum), encoding="utf-8")

            c_overview, c_lockout = chunks[0], chunks[1]
            common_case = {
                "case_id": "Q-001",
                "query": "How long is an account locked? <script>alert(1)</script>",
                "org_id": org_id,
                "role_label": "End_Customer",
                "authorized_tiers": ["public"],
                "category": "account_security",
                "difficulty": "easy",
                "expected_document_ids": [doc_id],
                "expected_chunks": [
                    {
                        "document_id": doc_id,
                        "chunk_index": c_lockout.chunk_index,
                        "relevance_grade": 2,
                        "heading_path": list(c_lockout.heading_path),
                    }
                ],
                "expected_passages": ["15 minutes"],
                "passage_hit_at_5": 1.0,
                "is_weak_or_failed": False,
                "failure_reasons": [],
                "unverified_doc_leaks": 0,
            }
            m7_det = {
                "cases": [
                    {
                        **common_case,
                        "chunk_metrics_by_k": base_sum["overall_metrics"]["chunk"],
                        "retrieved_results": [
                            _make_ret_item(1, c_overview, 0.85, 0),
                            _make_ret_item(2, c_lockout, 0.65, 2),
                        ],
                    }
                ]
            }
            m8_det = {
                "cases": [
                    {
                        **common_case,
                        "chunk_metrics_by_k": rr_sum["overall_metrics"]["chunk"],
                        "retrieved_results": [
                            _make_ret_item(1, c_lockout, 0.65, 2),
                            _make_ret_item(2, c_overview, 0.85, 0),
                        ],
                    }
                ]
            }
            (base_dir / "retrieval_details.json").write_text(json.dumps(m7_det), encoding="utf-8")
            (rr_dir / "retrieval_details.json").write_text(json.dumps(m8_det), encoding="utf-8")

            with self.assertRaises(ValueError):
                generate_reranking_inspection_report(
                    m7_dir=base_dir,
                    m8_dir=rr_dir,
                    data_dir=data_dir,
                    output_path=rr_dir / "evaluation_report.html",
                )

            out_html = generate_reranking_inspection_report(
                m7_dir=base_dir,
                m8_dir=rr_dir,
                data_dir=data_dir,
                output_path=rr_dir / "reranking_inspection.html",
            )
            html_text = out_html.read_text(encoding="utf-8")
            self.assertNotIn("https://", html_text)
            self.assertNotIn("http://", html_text)
            self.assertNotIn("</script>alert(1)", html_text)
            self.assertIn("data-verdict-card", html_text)
            self.assertIn("worst_regression", html_text)
            self.assertIn("largest_improvement", html_text)

            m = re.search(
                r'<script type="application/json" id="inspection-data">(.*?)</script>',
                html_text,
                re.DOTALL,
            )
            assert m is not None
            embedded = json.loads(m.group(1).replace("<\\/", "</"))
            self.assertEqual(embedded["meta"]["verdict_counts"]["Improved"], 1)
            self.assertIn("relevant_promoted", embedded["cases"][0]["reranked_all20"][0]["flags"])

    def test_live_m8_artifacts_inspection_payload_counts_and_fields(self) -> None:
        from src.rag.evaluation.inspection import (
            DEFAULT_M8_DIR,
            build_inspection_payload,
            generate_reranking_inspection_report,
        )

        if not (DEFAULT_M8_DIR / "retrieval_details.json").is_file():
            self.skipTest("eval/reports/m8_reranked artifacts not present on disk")

        payload = build_inspection_payload()
        self.assertEqual(payload["meta"]["total_queries"], 28)
        self.assertEqual(
            payload["meta"]["verdict_counts"],
            {
                "Improved": 9,
                "Unchanged": 12,
                "Regressed": 2,
                "Needs Manual Review": 5,
            },
        )
        self.assertEqual(len(payload["cases"]), 28)
        for c in payload["cases"]:
            self.assertEqual(len(c["orig_top20"]), 20)
            self.assertEqual(len(c["reranked_all20"]), 20)
            self.assertEqual(len(c["top5_diff"]["before_top5"]), 5)
            self.assertEqual(len(c["top5_diff"]["after_top5"]), 5)
            for item in c["reranked_all20"]:
                for field in (
                    "document_id",
                    "chunk_index",
                    "orig_rank",
                    "new_rank",
                    "cosine_score",
                    "rerank_score_display",
                    "is_relevant_chunk",
                ):
                    self.assertIn(field, item)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = generate_reranking_inspection_report(
                output_path=Path(tmpdir) / "reranking_inspection.html"
            )
            text = out_path.read_text(encoding="utf-8")
            self.assertIn("reorders only those existing candidate chunks", text)
            self.assertIn("Relevant results became better ranked.", text)
            self.assertIn("Top-5 outcome remained the same.", text)
            self.assertIn("Top-5 quality became worse.", text)
            self.assertIn("The result requires closer inspection.", text)
            self.assertIn("attention-section", text)
            self.assertIn("data-attention-filter", text)

        attention = [
            c for c in payload["cases"] if c["verdict"] in ("Regressed", "Needs Manual Review")
        ]
        self.assertEqual(len(attention), 7)
        by_id = {c["case_id"]: c for c in attention}

        self.assertEqual(by_id["EVAL-ORGA-005"]["retention_summary"]["retention_label"], "Full relevant-chunk retention")
        self.assertEqual(by_id["EVAL-ORGA-005"]["expected_chunks"][0]["disposition"], "Moved down but retained in Top 5")

        self.assertEqual(by_id["EVAL-ORGA-014"]["retention_summary"]["retention_label"], "Partial relevant-chunk retention")
        self.assertEqual([e["disposition"] for e in by_id["EVAL-ORGA-014"]["expected_chunks"]], ["Retained in Top 5", "Dropped outside Top 5"])

        self.assertEqual(by_id["EVAL-ORGB-004"]["retention_summary"]["retention_label"], "Complete relevant-chunk loss")
        self.assertEqual(by_id["EVAL-ORGB-011"]["retention_summary"]["retention_label"], "Complete relevant-chunk loss")
        self.assertEqual(by_id["EVAL-ORGB-011"]["expected_chunks"][0]["disposition"], "Not in M7 Top 20 (Stage-1 miss)")

        self.assertEqual(by_id["EVAL-ORGB-012"]["retention_summary"]["retention_label"], "Partial relevant-chunk retention")
        self.assertEqual(by_id["EVAL-ORGB-013"]["retention_summary"]["retention_label"], "Partial relevant-chunk retention")
        self.assertEqual(
            [e["disposition"] for e in by_id["EVAL-ORGB-013"]["expected_chunks"]],
            ["Promoted into Top 5", "Dropped outside Top 5", "Moved down but retained in Top 5"],
        )


if __name__ == "__main__":
    unittest.main()
