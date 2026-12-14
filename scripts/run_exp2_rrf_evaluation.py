#!/usr/bin/env python3
"""Experiment 2 Evaluation Runner: Dense vs. FTS vs. RRF Parameter Sweep on Port 5436.

Evaluates isolated copies of M7 (rag_fts_m7_db, 113 chunks) and M10 (rag_fts_m10_db, 71 chunks)
on 127.0.0.1:5436 in PostgreSQL READ ONLY transactions without touching ports 5434 or 5435,
historical datasets/reports, or Experiment 1 artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

import psycopg

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.embeddings import EmbeddingPipeline, SentenceTransformerEmbeddingClient
from src.rag.evaluation import (
    CorpusManifest,
    RetrievalEvaluator,
    VALID_K_VALUES,
    build_corpus_manifest_from_rows,
    build_eval_report,
    load_and_validate_dataset,
    load_corpus_manifest,
    render_markdown_summary,
    write_evaluation_artifacts,
)
from src.rag.storage import PgVectorStore, StorageConfig

EXP2_HOST = "127.0.0.1"
EXP2_PORT = 5436
OUTPUT_ROOT = Path("eval/reports/exp2_rrf")

RRF_SWEEP: Tuple[Tuple[str, int, float, float], ...] = (
    ("rrf_k60_w1_1", 60, 1.0, 1.0),
    ("rrf_k60_w1_05", 60, 1.0, 0.5),
    ("rrf_k20_w1_1", 20, 1.0, 1.0),
    ("rrf_k20_w1_05", 20, 1.0, 0.5),
)


def _build_readonly_5436_config(database: str) -> StorageConfig:
    ro_url = (
        f"postgresql://postgres:postgres@{EXP2_HOST}:{EXP2_PORT}/{database}"
        f"?options={quote('-c default_transaction_read_only=on', safe='')}"
    )
    return StorageConfig(
        host=EXP2_HOST,
        port=EXP2_PORT,
        database=database,
        user="postgres",
        password="postgres",
        min_connections=1,
        max_connections=4,
        connection_timeout_seconds=10.0,
        database_url=ro_url,
    )


def _load_manifest_from_5436(config: StorageConfig) -> CorpusManifest:
    with psycopg.connect(config.dsn) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SHOW transaction_read_only;")
                assert cur.fetchone()[0] == "on"
                cur.execute(
                    "SELECT document_id, org_id, chunk_index, title, content, access_level "
                    "FROM knowledge_base_articles "
                    "ORDER BY org_id ASC, document_id ASC, chunk_index ASC;"
                )
                rows = [
                    {
                        "document_id": str(r[0]),
                        "org_id": str(r[1]),
                        "chunk_index": int(r[2]),
                        "title": str(r[3]),
                        "content": str(r[4]),
                        "access_level": str(r[5]),
                    }
                    for r in cur.fetchall()
                ]
    return build_corpus_manifest_from_rows(rows)


class _DenseStoreAdapter:
    def __init__(self, store: PgVectorStore) -> None:
        self._store = store

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[Any]:
        return self._store.query_similar(
            query_vector,
            org_id=org_id,
            authorized_tiers=authorized_tiers,
            limit=limit,
        )

    def get_chunk_count(self, org_id: Optional[str] = None) -> int:
        return self._store.get_chunk_count(org_id=org_id)


class _RecordingEmbedderAdapter:
    """Forwards real embedding to EmbeddingPipeline while capturing raw query text for hybrid FTS."""

    def __init__(self, pipeline: EmbeddingPipeline) -> None:
        self._pipeline = pipeline
        self.client = pipeline.client
        self.config = pipeline.config
        self.last_query: str = ""

    def embed_query(self, query: str) -> Tuple[float, ...]:
        self.last_query = query
        return self._pipeline.embed_query(query)


class _LexicalPipelineAdapter:
    class _MetaClient:
        model_name = "postgresql-fts-websearch-english"
        dimensions = 384

    def __init__(self) -> None:
        self.client = self._MetaClient()
        self.last_query: str = ""

    def embed_query(self, query: str) -> Tuple[float, ...]:
        self.last_query = query
        return (1.0,) + (0.0,) * 383


class _LexicalStoreAdapter:
    def __init__(self, store: PgVectorStore, pipeline_adapter: _LexicalPipelineAdapter) -> None:
        self._store = store
        self._pipeline = pipeline_adapter

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[Any]:
        q_text = self._pipeline.last_query or "test"
        return self._store.query_lexical(
            q_text,
            org_id=org_id,
            authorized_tiers=authorized_tiers,
            limit=limit,
        )

    def get_chunk_count(self, org_id: Optional[str] = None) -> int:
        return self._store.get_chunk_count(org_id=org_id)


class _HybridStoreAdapter:
    def __init__(
        self,
        store: PgVectorStore,
        embedder: _RecordingEmbedderAdapter,
        *,
        k_rrf: int,
        dense_weight: float,
        lexical_weight: float,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._k_rrf = k_rrf
        self._dense_weight = dense_weight
        self._lexical_weight = lexical_weight

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[Any]:
        q_text = self._embedder.last_query or "test"
        return self._store.query_hybrid(
            query_text=q_text,
            query_vector=query_vector,
            org_id=org_id,
            authorized_tiers=authorized_tiers,
            limit=limit,
            k_rrf=self._k_rrf,
            dense_weight=self._dense_weight,
            lexical_weight=self._lexical_weight,
        )

    def get_chunk_count(self, org_id: Optional[str] = None) -> int:
        return self._store.get_chunk_count(org_id=org_id)


def _compute_coverage_stats(quality_result: Any) -> Dict[str, Any]:
    total_expected = 0
    found_at_5 = 0
    found_at_20 = 0
    queries_with_any_at_20 = 0
    queries_full_at_20 = 0

    for qres in quality_result.per_case_results:
        expected_keys = {(e.document_id, e.chunk_index) for e in qres.expected_chunks}
        total_expected += len(expected_keys)
        ret20 = [(s.document_id, s.chunk_index) for s in qres.retrieved_top_k[:20]]
        ret5 = ret20[:5]
        hits5 = sum(1 for k in expected_keys if k in set(ret5))
        hits20 = sum(1 for k in expected_keys if k in set(ret20))
        found_at_5 += hits5
        found_at_20 += hits20
        if hits20 > 0:
            queries_with_any_at_20 += 1
        if hits20 == len(expected_keys):
            queries_full_at_20 += 1

    return {
        "total_expected_chunks": total_expected,
        "relevant_chunks_found_at_5": found_at_5,
        "relevant_chunks_found_at_20": found_at_20,
        "micro_recall_at_5": round(found_at_5 / total_expected, 4) if total_expected else 0.0,
        "micro_recall_at_20": round(found_at_20 / total_expected, 4) if total_expected else 0.0,
        "queries_with_any_hit_at_20": queries_with_any_at_20,
        "queries_with_full_recall_at_20": queries_full_at_20,
    }


def _summarize_run(q_res: Any, s_res: Any) -> Dict[str, Any]:
    return {
        "chunk_metrics": {
            str(k): {m: round(v, 4) for m, v in vals.items()}
            for k, vals in q_res.overall_metrics["chunk"].items()
        },
        "doc_metrics": {
            str(k): {m: round(v, 4) for m, v in vals.items()}
            for k, vals in q_res.overall_metrics["document"].items()
        },
        "passage_hit_at_5": round(q_res.overall_metrics["mean_passage_hit_at_5"], 4),
        "coverage": _compute_coverage_stats(q_res),
        "db_latency_ms": {
            "mean": round(q_res.latency_summary.db_ms.mean_ms, 3),
            "p50": round(q_res.latency_summary.db_ms.p50_ms, 3),
            "p95": round(q_res.latency_summary.db_ms.p95_ms, 3),
        },
        "embed_latency_ms": {
            "mean": round(q_res.latency_summary.embed_ms.mean_ms, 3),
            "p50": round(q_res.latency_summary.embed_ms.p50_ms, 3),
            "p95": round(q_res.latency_summary.embed_ms.p95_ms, 3),
        },
        "security_passed": f"{s_res.passed}/{s_res.total_checks}",
        "weak_cases": [q.case_id for q in q_res.weak_and_failed_cases],
    }


def _run_corpus_suite(
    *,
    label: str,
    database: str,
    dataset_path: Path,
    embedding_pipeline: EmbeddingPipeline,
    model_load_ms: float,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    cfg = _build_readonly_5436_config(database)
    manifest = load_corpus_manifest(data_dir) if data_dir is not None else _load_manifest_from_5436(cfg)
    dataset, manifest = load_and_validate_dataset(dataset_path, manifest=manifest)
    db_target = {"host": EXP2_HOST, "port": EXP2_PORT, "database": database}

    runs: Dict[str, Any] = {}

    with PgVectorStore(cfg) as store:
        # 1. Dense-only baseline
        dense_eval = RetrievalEvaluator(
            pipeline=embedding_pipeline,
            store=_DenseStoreAdapter(store),  # type: ignore[arg-type]
            k_values=VALID_K_VALUES,
            latency_rounds=3,
            latency_limit=20,
            skip_latency=False,
            model_load_ms=model_load_ms,
        )
        dense_q = dense_eval.evaluate_quality(dataset, manifest)
        dense_s = dense_eval.evaluate_security(dataset, manifest, limit=20)
        assert dense_s.all_passed and dense_q.all_sanity_checks_passed
        runs["dense"] = _summarize_run(dense_q, dense_s)

        # 2. FTS-only baseline
        lex_pipe = _LexicalPipelineAdapter()
        fts_eval = RetrievalEvaluator(
            pipeline=lex_pipe,  # type: ignore[arg-type]
            store=_LexicalStoreAdapter(store, lex_pipe),  # type: ignore[arg-type]
            k_values=VALID_K_VALUES,
            latency_rounds=3,
            latency_limit=20,
            skip_latency=False,
            model_load_ms=0.0,
        )
        fts_q = fts_eval.evaluate_quality(dataset, manifest)
        fts_s = fts_eval.evaluate_security(dataset, manifest, limit=20)
        assert fts_s.all_passed and fts_q.all_sanity_checks_passed
        runs["fts"] = _summarize_run(fts_q, fts_s)

        # 3. RRF parameter sweep
        rec_embed = _RecordingEmbedderAdapter(embedding_pipeline)
        for run_key, k_rrf, dw, lw in RRF_SWEEP:
            rrf_eval = RetrievalEvaluator(
                pipeline=rec_embed,  # type: ignore[arg-type]
                store=_HybridStoreAdapter(
                    store,
                    rec_embed,
                    k_rrf=k_rrf,
                    dense_weight=dw,
                    lexical_weight=lw,
                ),  # type: ignore[arg-type]
                k_values=VALID_K_VALUES,
                latency_rounds=3,
                latency_limit=20,
                skip_latency=False,
                model_load_ms=model_load_ms,
            )
            rrf_q = rrf_eval.evaluate_quality(dataset, manifest)
            rrf_s = rrf_eval.evaluate_security(dataset, manifest, limit=20)
            assert rrf_s.all_passed and rrf_q.all_sanity_checks_passed
            runs[run_key] = _summarize_run(rrf_q, rrf_s)

            out_dir = OUTPUT_ROOT / f"{label}_{run_key}"
            report = build_eval_report(
                quality_result=rrf_q,
                security_result=rrf_s,
                dataset=dataset,
                manifest=manifest,
                experiment_id=f"exp2-{label}-{run_key}",
                db_target=db_target,
                extra_metadata={
                    "k_rrf": k_rrf,
                    "dense_weight": dw,
                    "lexical_weight": lw,
                },
            )
            write_evaluation_artifacts(report, out_dir)
            (out_dir / "evaluation_summary.md").write_text(
                render_markdown_summary(report),
                encoding="utf-8",
            )

    return {
        "corpus": label,
        "database": database,
        "dataset": str(dataset_path),
        "queries": len(dataset.quality_cases),
        "security_checks": len(dataset.security_cases),
        "chunks": len(manifest.chunks),
        "runs": runs,
    }


def main() -> int:
    embed_client = SentenceTransformerEmbeddingClient(local_files_only=True)
    t0 = time.perf_counter()
    embed_client.load_model()
    load_ms = (time.perf_counter() - t0) * 1000.0
    embed_pipeline = EmbeddingPipeline(client=embed_client)

    m7_summary = _run_corpus_suite(
        label="m7",
        database="rag_fts_m7_db",
        dataset_path=Path("eval/datasets/kb_eval_v1.json"),
        embedding_pipeline=embed_pipeline,
        model_load_ms=load_ms,
        data_dir=Path("data/raw"),
    )
    m10_summary = _run_corpus_suite(
        label="m10",
        database="rag_fts_m10_db",
        dataset_path=Path("eval/datasets/m9_pdf_eval_v1.json"),
        embedding_pipeline=embed_pipeline,
        model_load_ms=load_ms,
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_ROOT / "exp2_rrf_comparison_summary.json"
    payload = {"m7": m7_summary, "m10": m10_summary}
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
