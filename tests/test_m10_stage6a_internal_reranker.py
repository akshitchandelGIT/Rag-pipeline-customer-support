"""Focused unit and real-model offline tests for M10 Stage 6A internal CrossEncoderRerankerClient."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence
import unittest
from unittest.mock import patch
import uuid

import torch

from src.rag.embeddings import DeterministicMockEmbeddingClient, EmbeddingPipeline
from src.rag.reranking import (
    BaseRerankerClient,
    CrossEncoderRerankerClient,
    RerankBatchResult,
    RerankedResult,
    RerankerConfig,
    RerankerConfigError,
    RerankerInferenceError,
    RerankerTimeoutError,
    RerankerUnavailableError,
    RerankerValidationError,
    RerankingRetriever,
)
from src.rag.storage import KBArticleResult

ORG_A = "11111111-1111-4111-8111-111111111111"
DOC_1 = "ee1e2aba-2016-489b-b3e4-a992478c4413"
CHUNK_1 = str(uuid.uuid4())
CHUNK_2 = str(uuid.uuid4())
CHUNK_3 = str(uuid.uuid4())


class _FakeTensor:
    def __init__(self, data: Any) -> None:
        self._data = data

    def to(self, _device: Any) -> _FakeTensor:
        return self

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def tolist(self) -> Any:
        return self._data


class _FakeTokenizer:
    def __init__(self, *, score_mode: str = "word_count") -> None:
        self.calls: List[Dict[str, Any]] = []
        self._score_mode = score_mode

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
        self.calls.append(
            {
                "text_a": text_a,
                "text_b": text_b,
                "truncation": truncation,
                "padding": padding,
                "max_length": max_length,
                "return_tensors": return_tensors,
            }
        )
        if text_b is None:
            if isinstance(text_a, str):
                return {"input_ids": text_a.split()}
            return {"input_ids": [str(item).split() for item in text_a]}

        # Pair tokenization simulating truncation="only_second"
        q_list = list(text_a)
        c_list = list(text_b)
        encoded_pairs = []
        for q, c in zip(q_list, c_list):
            q_toks = str(q).split()
            c_toks = str(c).split()
            if truncation == "only_second" and max_length is not None:
                budget = max(0, max_length - 3 - len(q_toks))
                c_toks = c_toks[:budget]
            encoded_pairs.append((q_toks, c_toks))
        return {"pairs": encoded_pairs}


class _FakeHFOutput:
    def __init__(self, logits: _FakeTensor) -> None:
        self.logits = logits


class _FakeHFModel:
    def __init__(self, logits_fn: Any) -> None:
        self.eval_calls = 0
        self.forward_calls = 0
        self._logits_fn = logits_fn

    def eval(self) -> None:
        self.eval_calls += 1

    def __call__(self, **encoded: Any) -> _FakeHFOutput:
        self.forward_calls += 1
        pairs = encoded["pairs"]
        return _FakeHFOutput(_FakeTensor(self._logits_fn(pairs)))


class _FakeCrossEncoder:
    def __init__(
        self,
        logits_fn: Any = None,
        *,
        delay_seconds: float = 0.0,
    ) -> None:
        self.tokenizer = _FakeTokenizer()
        if logits_fn is None:
            logits_fn = lambda pairs: [
                [float(sum(1 for t in q if t in c) - 0.5)] for q, c in pairs
            ]

        def _wrapped(pairs: Any) -> Any:
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return logits_fn(pairs)

        self.model = _FakeHFModel(_wrapped)
        self._target_device = "cpu"


class _DummyVectorStore:
    def __init__(self, items: List[KBArticleResult]) -> None:
        self._items = items

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[KBArticleResult]:
        del query_vector, org_id, authorized_tiers
        return self._items[:limit]


def _make_candidates() -> List[KBArticleResult]:
    return [
        KBArticleResult(
            chunk_id=CHUNK_1,
            document_id=DOC_1,
            chunk_index=0,
            title="API Auth Guide",
            content="General overview of service endpoints and headers.",
            access_level="public",
            similarity_score=0.81,
        ),
        KBArticleResult(
            chunk_id=CHUNK_2,
            document_id=DOC_1,
            chunk_index=1,
            title="API Auth Guide",
            content="Rotate API keys safely using Bearer token revocation every 90 days.",
            access_level="public",
            similarity_score=0.72,
        ),
        KBArticleResult(
            chunk_id=CHUNK_3,
            document_id=DOC_1,
            chunk_index=2,
            title="API Auth Guide",
            content="Legacy webhook configuration notes.",
            access_level="public",
            similarity_score=0.65,
        ),
    ]


class TestStage6AConfigAndLifecycle(unittest.TestCase):
    def test_reranker_config_preserves_defaults_and_validates_inference_fields(self) -> None:
        cfg = RerankerConfig()
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.default_candidate_k, 20)
        self.assertFalse(cfg.fallback_on_error)
        self.assertFalse(cfg.skip_single_candidate)
        self.assertEqual(cfg.model_name, "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.assertEqual(cfg.device, "cpu")
        self.assertEqual(cfg.max_length, 512)
        self.assertEqual(cfg.batch_size, 32)
        self.assertFalse(cfg.local_files_only)
        self.assertEqual(cfg.max_candidates, 50)
        self.assertEqual(cfg.max_query_chars, 4096)
        self.assertEqual(cfg.max_content_chars, 16384)
        self.assertEqual(cfg.max_concurrent_requests, 2)
        self.assertEqual(cfg.queue_timeout_seconds, 5.0)

        with patch.dict(
            os.environ,
            {
                "RAG_RERANKER_LOCAL_FILES_ONLY": "true",
                "RAG_RERANKER_BATCH_SIZE": "16",
                "RAG_RERANKER_MAX_CONCURRENT_REQUESTS": "3",
                "RAG_RERANKER_QUEUE_TIMEOUT_SECONDS": "2.5",
            },
            clear=False,
        ):
            env_cfg = RerankerConfig.from_env()
            self.assertTrue(env_cfg.local_files_only)
            self.assertEqual(env_cfg.batch_size, 16)
            self.assertEqual(env_cfg.max_concurrent_requests, 3)
            self.assertEqual(env_cfg.queue_timeout_seconds, 2.5)

        for bad_kwargs in (
            {"model_name": "   "},
            {"device": "tpu"},
            {"max_length": 7},
            {"batch_size": 0},
            {"max_candidates": 0},
            {"max_query_chars": 0},
            {"max_content_chars": 0},
            {"max_concurrent_requests": 0},
            {"queue_timeout_seconds": 0.0},
            {"local_files_only": "yes"},
        ):
            with self.assertRaises(RerankerConfigError):
                RerankerConfig(**bad_kwargs)

    def test_load_model_is_idempotent_thread_safe_uses_identity_and_unloads_cleanly(self) -> None:
        created_instances: List[_FakeCrossEncoder] = []
        created_kwargs: List[Dict[str, Any]] = []

        def _fake_factory(*args: Any, **kwargs: Any) -> _FakeCrossEncoder:
            created_kwargs.append({"args": args, "kwargs": kwargs})
            inst = _FakeCrossEncoder()
            created_instances.append(inst)
            return inst

        cfg = RerankerConfig(local_files_only=True)
        client = CrossEncoderRerankerClient(config=cfg)
        self.assertIsInstance(client, BaseRerankerClient)
        self.assertFalse(client.is_loaded)
        self.assertFalse(client.health_check())

        with patch("src.rag.reranking.client.CrossEncoder", side_effect=_fake_factory):
            barrier = threading.Barrier(4)
            errors: List[Exception] = []

            def _worker() -> None:
                try:
                    barrier.wait()
                    client.load_model()
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=_worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            # Idempotent repeated call
            client.load_model()

        self.assertEqual(len(created_instances), 1)
        self.assertEqual(created_kwargs[0]["args"][0], "cross-encoder/ms-marco-MiniLM-L-6-v2")
        kw = created_kwargs[0]["kwargs"]
        self.assertEqual(kw["max_length"], 512)
        self.assertEqual(kw["device"], "cpu")
        self.assertTrue(kw["local_files_only"])
        self.assertIsInstance(kw["default_activation_function"], torch.nn.Identity)
        self.assertTrue(client.is_loaded)
        self.assertTrue(client.health_check())
        # Eval + warmup ran once on startup
        self.assertGreaterEqual(created_instances[0].model.eval_calls, 1)
        self.assertEqual(created_instances[0].model.forward_calls, 1)

        client.unload_model()
        self.assertFalse(client.is_loaded)
        self.assertFalse(client.health_check())

    def test_load_model_failure_raises_unavailable_and_supports_fallback_only_when_enabled(self) -> None:
        with patch(
            "src.rag.reranking.client.CrossEncoder",
            side_effect=OSError("missing weights"),
        ):
            strict_client = CrossEncoderRerankerClient(
                RerankerConfig(fallback_on_error=False), local_files_only=True
            )
            with self.assertRaises(RerankerUnavailableError):
                strict_client.load_model()
            self.assertFalse(strict_client.is_loaded)

            with self.assertRaises(RerankerUnavailableError):
                strict_client.rerank("rotate api keys", _make_candidates())

            fb_client = CrossEncoderRerankerClient(
                RerankerConfig(fallback_on_error=True), local_files_only=True
            )
            batch = fb_client.rerank("rotate api keys", _make_candidates(), top_k=2)
            self.assertFalse(batch.reranked)
            self.assertEqual(batch.fallback_reason, "RerankerUnavailableError")
            self.assertEqual(len(batch.results), 2)
            self.assertIsNone(batch.results[0].rerank_score)
            self.assertEqual(batch.results[0].chunk_id, CHUNK_1)
            self.assertEqual(batch.results[0].retrieval_score, 0.81)


class TestStage6AScoringTruncationConcurrencyAndTelemetry(unittest.TestCase):
    def test_scoring_preserves_query_truncates_only_second_and_tie_breaks_deterministically(self) -> None:
        # Scores assign identical logits (2.5) to candidate 0 and 2, higher (7.25) to candidate 1.
        score_map = {
            "Overview": 2.5,
            "Bearer": 7.25,
            "Legacy": 2.5,
        }

        def _logits_fn(pairs: Sequence[Any]) -> List[List[float]]:
            out = []
            for _q_toks, c_toks in pairs:
                if "Bearer" in c_toks:
                    out.append([score_map["Bearer"]])
                else:
                    out.append([2.5])
            return out

        fake_ce = _FakeCrossEncoder(_logits_fn)
        cfg = RerankerConfig(max_length=12, batch_size=2)
        client = CrossEncoderRerankerClient(cfg, cross_encoder=fake_ce)
        candidates = _make_candidates()
        # Make candidate 0 long so query(4 tokens) + cand(12 tokens) + 3 > max_length(12)
        long_cand = KBArticleResult(
            chunk_id=CHUNK_1,
            document_id=DOC_1,
            chunk_index=0,
            title="API Auth Guide",
            content="Overview " + " ".join(f"w{i}" for i in range(12)),
            access_level="public",
            similarity_score=0.81,
        )
        short_bearer = KBArticleResult(
            chunk_id=CHUNK_2,
            document_id=DOC_1,
            chunk_index=1,
            title="API Auth Guide",
            content="Bearer key rotation policy.",
            access_level="public",
            similarity_score=0.72,
        )
        all_cands = [long_cand, short_bearer, candidates[2]]

        with self.assertLogs("src.rag.reranking.client", level=logging.WARNING) as cm:
            batch = client.rerank("how to rotate key", all_cands, top_k=3)

        self.assertTrue(batch.reranked)
        self.assertEqual(batch.model_name, "cross-encoder/ms-marco-MiniLM-L-6-v2")
        # Candidate 1 first (7.25), then tie-break 0 before 2 (both 2.5 -> orig index ascending)
        self.assertEqual([r.chunk_id for r in batch.results], [CHUNK_2, CHUNK_1, CHUNK_3])
        self.assertEqual([r.original_rank for r in batch.results], [2, 1, 3])
        self.assertEqual([r.rerank_rank for r in batch.results], [1, 2, 3])
        self.assertEqual([r.retrieval_score for r in batch.results], [0.72, 0.81, 0.65])
        self.assertEqual([r.rerank_score for r in batch.results], [7.25, 2.5, 2.5])

        # Verify batching(batch_size=2 -> 2 forward calls for 3 candidates) and only_second truncation
        self.assertEqual(fake_ce.model.forward_calls, 2)
        pair_calls = [c for c in fake_ce.tokenizer.calls if c["text_b"] is not None]
        self.assertTrue(all(c["truncation"] == "only_second" for c in pair_calls))
        self.assertTrue(all(c["max_length"] == 12 for c in pair_calls))

        # Privacy check: warning mentions truncation without leaking query/passage text
        log_blob = "\n".join(cm.output)
        self.assertIn("exceeded cross-encoder token budget", log_blob)
        self.assertNotIn("how to rotate key", log_blob)
        self.assertNotIn("w11", log_blob)

        # Over-budget query fails closed even when fallback_on_error=True
        over_client = CrossEncoderRerankerClient(
            RerankerConfig(max_length=8, fallback_on_error=True),
            cross_encoder=_FakeCrossEncoder(),
        )
        with self.assertRaises(RerankerValidationError):
            over_client.rerank("one two three four five six", all_cands)

    def test_non_finite_logits_and_inference_crash_respect_fallback_policy(self) -> None:
        nan_ce = _FakeCrossEncoder(lambda pairs: [[float("nan")] for _ in pairs])
        strict_client = CrossEncoderRerankerClient(
            RerankerConfig(fallback_on_error=False), cross_encoder=nan_ce
        )
        with self.assertRaises(RerankerInferenceError):
            strict_client.rerank("rotate key", _make_candidates())

        fb_client = CrossEncoderRerankerClient(
            RerankerConfig(fallback_on_error=True), cross_encoder=nan_ce
        )
        batch = fb_client.rerank("rotate key", _make_candidates(), top_k=2)
        self.assertFalse(batch.reranked)
        self.assertEqual(batch.fallback_reason, "RerankerInferenceError")
        self.assertEqual([r.chunk_id for r in batch.results], [CHUNK_1, CHUNK_2])

    def test_concurrency_bound_timeout_respects_fallback_policy(self) -> None:
        slow_ce = _FakeCrossEncoder(delay_seconds=0.25)
        cands = _make_candidates()[:2]

        strict_client = CrossEncoderRerankerClient(
            RerankerConfig(
                max_concurrent_requests=1,
                queue_timeout_seconds=0.05,
                fallback_on_error=False,
            ),
            cross_encoder=slow_ce,
        )

        # Hold the single semaphore slot in a background call while another call arrives.
        started = threading.Event()
        orig_score = strict_client._score_pairs

        def _hold_slot(*args: Any, **kwargs: Any) -> List[float]:
            started.set()
            return orig_score(*args, **kwargs)

        first_results: List[RerankBatchResult] = []
        second_errors: List[Exception] = []

        def _first() -> None:
            first_results.append(strict_client.rerank("rotate key", cands))

        with patch.object(strict_client, "_score_pairs", side_effect=_hold_slot):
            t1 = threading.Thread(target=_first)
            t1.start()
            self.assertTrue(started.wait(timeout=2.0))
            time.sleep(0.02)
            # Call directly on _score_pairs semaphore path by acquiring semaphore indirectly
            with strict_client._semaphore:
                try:
                    strict_client.rerank("rotate key", cands)
                except Exception as exc:
                    second_errors.append(exc)
            t1.join()

        self.assertEqual(len(first_results), 1)
        self.assertTrue(first_results[0].reranked)
        self.assertEqual(len(second_errors), 1)
        self.assertIsInstance(second_errors[0], RerankerTimeoutError)

        # With fallback_on_error=True, slot timeout gracefully falls back to Stage-1 ordering
        fb_client = CrossEncoderRerankerClient(
            RerankerConfig(
                max_concurrent_requests=1,
                queue_timeout_seconds=0.05,
                fallback_on_error=True,
            ),
            cross_encoder=slow_ce,
        )
        with fb_client._semaphore:
            fb_batch = fb_client.rerank("rotate key", cands, top_k=2)
        self.assertFalse(fb_batch.reranked)
        self.assertEqual(fb_batch.fallback_reason, "RerankerTimeoutError")
        self.assertEqual([r.chunk_id for r in fb_batch.results], [CHUNK_1, CHUNK_2])

    def test_reranking_retriever_invokes_internal_client(self) -> None:
        fake_ce = _FakeCrossEncoder(
            lambda pairs: [[8.5] if "Bearer" in c else [-1.2] for _q, c in pairs]
        )
        reranker = CrossEncoderRerankerClient(RerankerConfig(), cross_encoder=fake_ce)
        pipeline = EmbeddingPipeline(client=DeterministicMockEmbeddingClient())
        store = _DummyVectorStore(_make_candidates())
        retriever = RerankingRetriever(
            pipeline=pipeline,
            store=store,
            reranker=reranker,
            default_candidate_k=20,
        )
        two_stage = retriever.retrieve(
            "Bearer token rotation",
            org_id=ORG_A,
            authorized_tiers=["public"],
            top_k=2,
            candidate_k=3,
        )
        self.assertTrue(two_stage.reranked)
        self.assertEqual(two_stage.candidate_count, 3)
        self.assertEqual(len(two_stage.results), 2)
        self.assertEqual(two_stage.results[0].chunk_id, CHUNK_2)
        self.assertEqual(two_stage.results[0].original_rank, 2)
        self.assertEqual(two_stage.results[0].rerank_rank, 1)
        self.assertEqual(two_stage.results[0].retrieval_score, 0.72)
        self.assertEqual(two_stage.results[0].rerank_score, 8.5)


class TestStage6ARealCachedCrossEncoder(unittest.TestCase):
    def test_real_cached_cross_encoder_lifecycle_semantic_ranking_and_only_second(self) -> None:
        cfg = RerankerConfig(local_files_only=True, max_length=64, batch_size=2)
        client = CrossEncoderRerankerClient(cfg, local_files_only=True)
        self.assertFalse(client.is_loaded)

        client.load_model()
        self.assertTrue(client.is_loaded)
        self.assertTrue(client.health_check())
        # Idempotent reload does not fail or clear readiness
        client.load_model()
        self.assertTrue(client.is_loaded)

        cands = [
            KBArticleResult(
                chunk_id=CHUNK_1,
                document_id=DOC_1,
                chunk_index=0,
                title="Kitchen Sink",
                content="Banana smoothie recipe with frozen strawberries and yogurt.",
                access_level="public",
                similarity_score=0.90,
            ),
            KBArticleResult(
                chunk_id=CHUNK_2,
                document_id=DOC_1,
                chunk_index=1,
                title="Refund Policy",
                content=(
                    "Annual subscription refunds are eligible within 14 days of renewal; "
                    + ("extra billing policy clause " * 25)
                ),
                access_level="public",
                similarity_score=0.55,
            ),
        ]

        with self.assertLogs("src.rag.reranking.client", level=logging.WARNING):
            batch = client.rerank(
                "How many days for an annual subscription refund?",
                cands,
                top_k=2,
            )

        self.assertTrue(batch.reranked)
        self.assertEqual(batch.results[0].chunk_id, CHUNK_2)
        self.assertGreater(batch.results[0].rerank_score, batch.results[1].rerank_score)
        # Raw logits (unbounded by sigmoid): unrelated strawberry smoothie should be negative
        self.assertLess(batch.results[1].rerank_score, 0.0)

        # Unload cleans up weights cleanly
        client.unload_model()
        self.assertFalse(client.is_loaded)
        self.assertFalse(client.health_check())


if __name__ == "__main__":
    unittest.main()
