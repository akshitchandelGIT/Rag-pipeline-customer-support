"""Focused unit tests for M10 Stage 6B caller wiring to CrossEncoderRerankerClient."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
from typing import Any, List, Sequence
import unittest
from unittest.mock import patch
import uuid

from src.rag.chunking.models import VALID_ACCESS_LEVELS
from src.rag.embeddings import DeterministicMockEmbeddingClient, EmbeddingPipeline
from src.rag.evaluation.cli import _build_strict_reranker_client, run_cli
from src.rag.evaluation.dataset import load_and_validate_dataset
from src.rag.reranking import CrossEncoderRerankerClient
from src.rag.storage import KBArticleResult, StorageConfig, StorageValidationError
from src.rag.storage.connection import validate_storage_uuid_v4


class _FakeCrossEncoderObj:
    class _Tokenizer:
        def __call__(self, text_a: Any, text_b: Any = None, **_kw: Any) -> dict:
            if text_b is None:
                if isinstance(text_a, str):
                    return {"input_ids": text_a.split()}
                return {"input_ids": [str(x).split() for x in text_a]}
            return {"pairs": list(zip(text_a, text_b))}

    class _Model:
        def eval(self) -> None:
            return None

        def __call__(self, **encoded: Any) -> Any:
            class _Out:
                def __init__(self, n: int) -> None:
                    self.logits = [[float(n - i)] for i in range(n)]

            return _Out(len(encoded["pairs"]))

    tokenizer = _Tokenizer()
    model = _Model()
    _target_device = "cpu"


class TestStage6BCliCallerWiring(unittest.TestCase):
    def test_build_strict_reranker_client_loads_cross_encoder_once_strictly(self) -> None:
        fake_ce = _FakeCrossEncoderObj()
        with patch("src.rag.reranking.client.CrossEncoder", return_value=fake_ce) as ce_cls:
            client = _build_strict_reranker_client(
                local_files_only=True,
            )
            self.assertIsInstance(client, CrossEncoderRerankerClient)
            self.assertFalse(client.config.fallback_on_error)
            self.assertTrue(client.is_loaded)
            self.assertEqual(ce_cls.call_count, 1)
            client.unload_model()

    def test_cli_uses_internal_reranker_loads_once_and_rejects_obsolete_url_flag(self) -> None:
        _real_ds, real_manifest = load_and_validate_dataset(
            "eval/datasets/kb_eval_v1.json", data_dir="data/raw"
        )
        chunks_by_org = {
            org_id: [
                KBArticleResult(
                    chunk_id=str(uuid.uuid4()),
                    document_id=meta.document_id,
                    chunk_index=meta.chunk_index,
                    title=meta.title,
                    content=meta.content,
                    access_level=meta.access_level,
                    similarity_score=0.80,
                )
                for meta in real_manifest.chunks.values()
                if meta.org_id == org_id
            ]
            for org_id in (
                "11111111-1111-4111-8111-111111111111",
                "22222222-2222-4222-8222-222222222222",
            )
        }

        class _FilteredCorpusStore:
            def get_chunk_count(self, org_id: str | None = None) -> int:
                if org_id is not None:
                    return len(chunks_by_org.get(org_id, []))
                return sum(len(v) for v in chunks_by_org.values())

            def query_similar(
                self,
                query_vector: Sequence[float],
                org_id: str,
                authorized_tiers: Sequence[str],
                limit: int = 5,
            ) -> List[KBArticleResult]:
                del query_vector
                validate_storage_uuid_v4(org_id, "org_id")
                if not authorized_tiers or any(
                    t not in VALID_ACCESS_LEVELS for t in authorized_tiers
                ):
                    raise StorageValidationError("Rejected invalid authorized_tiers")
                allowed = set(authorized_tiers)
                return [
                    c for c in chunks_by_org.get(org_id, []) if c.access_level in allowed
                ][:limit]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            fake_ce = _FakeCrossEncoderObj()

            with patch("src.rag.reranking.client.CrossEncoder", return_value=fake_ce) as ce_cls:
                rc = run_cli(
                    [
                        "--dataset",
                        "eval/datasets/kb_eval_v1.json",
                        "--data-dir",
                        "data/raw",
                        "--mode",
                        "all",
                        "--rerank",
                        "--candidate-k",
                        "20",
                        "--skip-latency",
                        "--output-dir",
                        str(out_dir),
                    ],
                    config_factory=lambda: StorageConfig(
                        host="localhost", port=5434, database="rag_storage_db"
                    ),
                    db_verifier=lambda _cfg: ("localhost", 5434, "rag_storage_db"),
                    pipeline_factory=lambda _local: (
                        EmbeddingPipeline(client=DeterministicMockEmbeddingClient()),
                        1.0,
                    ),
                    store_factory=lambda _cfg: _FilteredCorpusStore(),
                    stdout=stdout_buf,
                    stderr=stderr_buf,
                )

            self.assertEqual(rc, 0, stderr_buf.getvalue())
            # CrossEncoder must be instantiated strictly once across all 28 quality + 15 security cases
            self.assertEqual(ce_cls.call_count, 1)
            summary = json.loads((out_dir / "evaluation_summary.json").read_text())

            # Obsolete --reranker-url flag must fail argument parsing (exit code 2)
            bad_rc = run_cli(
                ["--rerank", "--reranker-url", "http://127.0.0.1:8001"],
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(bad_rc, 2)
            self.assertEqual(
                summary["run_metadata"]["retrieval_mode"],
                "exact_cosine_scan_with_rerank",
            )
            self.assertEqual(
                summary["run_metadata"]["reranker_model"],
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
            )


if __name__ == "__main__":
    unittest.main()
