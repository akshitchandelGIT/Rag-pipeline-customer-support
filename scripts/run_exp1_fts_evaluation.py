#!/usr/bin/env python3
"""Experiment 1 Evaluation Runner: Dense-Only vs. PostgreSQL FTS-Only on Port 5436.

Evaluates isolated copies of M7 (rag_fts_m7_db, 113 chunks) and M10 (rag_fts_m10_db, 71 chunks)
on 127.0.0.1:5436 in PostgreSQL READ ONLY transactions without touching ports 5434 or 5435
and without overwriting any historical datasets or baseline reports.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

import psycopg

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.embeddings import EmbeddingPipeline, SentenceTransformerEmbeddingClient
from src.rag.evaluation import (
    CorpusManifest,
    EvalDataset,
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

EXP1_HOST = "127.0.0.1"
EXP1_PORT = 5436
OUTPUT_ROOT = Path("eval/reports/exp1_fts")


def _build_readonly_5436_config(database: str) -> StorageConfig:
    ro_url = (
        f"postgresql://postgres:postgres@{EXP1_HOST}:{EXP1_PORT}/{database}"
        f"?options={quote('-c default_transaction_read_only=on', safe='')}"
    )
    return StorageConfig(
        host=EXP1_HOST,
        port=EXP1_PORT,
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
    """Read-only adapter exposing PgVectorStore.query_similar on port 5436 without bypassing DB guards."""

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


class _LexicalPipelineAdapter:
    """Zero-embedding query adapter capturing raw query text for FTS-only evaluation."""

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
    """Read-only adapter routing RetrievalEvaluator calls to PgVectorStore.query_lexical."""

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


def _compute_coverage_stats(quality_result: Any) -> Dict[str, Any]:
    total_expected = 0
    found_at_5 = 0
    found_at_20 = 0
    queries_with_any_at_20 = 0
    queries_full_at_20 = 0
    non_empty_queries = 0

    for qres in quality_result.per_case_results:
        expected_keys = {(e.document_id, e.chunk_index) for e in qres.expected_chunks}
        total_expected += len(expected_keys)
        ret20 = [(s.document_id, s.chunk_index) for s in qres.retrieved_top_k[:20]]
        ret5 = ret20[:5]
        if ret20:
            non_empty_queries += 1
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
        "non_empty_result_queries": non_empty_queries,
        "queries_with_any_hit_at_20": queries_with_any_at_20,
        "queries_with_full_recall_at_20": queries_full_at_20,
    }


def _find_complementary_examples(
    dense_q: Any,
    fts_q: Any,
) -> Dict[str, List[Dict[str, Any]]]:
    fts_by_id = {q.case_id: q for q in fts_q.per_case_results}
    fts_wins: List[Dict[str, Any]] = []
    dense_wins: List[Dict[str, Any]] = []

    for d_case in dense_q.per_case_results:
        f_case = fts_by_id[d_case.case_id]
        expected = [(e.document_id, e.chunk_index) for e in d_case.expected_chunks]
        d_ranks = {
            (s.document_id, s.chunk_index): s.rank
            for s in d_case.retrieved_top_k[:20]
        }
        f_ranks = {
            (s.document_id, s.chunk_index): s.rank
            for s in f_case.retrieved_top_k[:20]
        }

        for doc_id, c_idx in expected:
            dr = d_ranks.get((doc_id, c_idx))
            fr = f_ranks.get((doc_id, c_idx))
            if (dr is None or dr > 5) and (fr is not None and fr <= 5):
                fts_wins.append(
                    {
                        "case_id": d_case.case_id,
                        "query": d_case.query,
                        "document_id": doc_id,
                        "chunk_index": c_idx,
                        "dense_rank_top20": dr,
                        "fts_rank_top20": fr,
                    }
                )
            elif (fr is None or fr > 5) and (dr is not None and dr <= 5):
                dense_wins.append(
                    {
                        "case_id": d_case.case_id,
                        "query": d_case.query,
                        "document_id": doc_id,
                        "chunk_index": c_idx,
                        "dense_rank_top20": dr,
                        "fts_rank_top20": fr,
                    }
                )
    return {"fts_finds_dense_misses_top5": fts_wins, "dense_finds_fts_misses_top5": dense_wins}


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

    with PgVectorStore(cfg) as store:
        # 1. Dense-only evaluation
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
        dense_sec = dense_eval.evaluate_security(dataset, manifest, limit=20)

        # 2. FTS-only evaluation
        lex_pipe = _LexicalPipelineAdapter()
        lex_store = _LexicalStoreAdapter(store, lex_pipe)
        fts_eval = RetrievalEvaluator(
            pipeline=lex_pipe,  # type: ignore[arg-type]
            store=lex_store,  # type: ignore[arg-type]
            k_values=VALID_K_VALUES,
            latency_rounds=3,
            latency_limit=20,
            skip_latency=False,
            model_load_ms=0.0,
        )
        fts_q = fts_eval.evaluate_quality(dataset, manifest)
        fts_sec = fts_eval.evaluate_security(dataset, manifest, limit=20)

    db_target = {"host": EXP1_HOST, "port": EXP1_PORT, "database": database}

    for sub, q_res, s_res, exp_id in (
        (f"{label}_dense", dense_q, dense_sec, f"exp1-{label}-dense"),
        (f"{label}_fts", fts_q, fts_sec, f"exp1-{label}-fts"),
    ):
        out_dir = OUTPUT_ROOT / sub
        report = build_eval_report(
            quality_result=q_res,
            security_result=s_res,
            dataset=dataset,
            manifest=manifest,
            experiment_id=exp_id,
            db_target=db_target,
        )
        write_evaluation_artifacts(report, out_dir)
        (out_dir / "evaluation_summary.md").write_text(
            render_markdown_summary(report),
            encoding="utf-8",
        )

    assert dense_sec.all_passed and fts_sec.all_passed
    assert dense_q.all_sanity_checks_passed and fts_q.all_sanity_checks_passed

    return {
        "corpus": label,
        "database": database,
        "dataset": str(dataset_path),
        "queries": len(dataset.quality_cases),
        "security_checks": len(dataset.security_cases),
        "chunks": len(manifest.chunks),
        "dense": {
            "chunk_metrics": dense_q.overall_metrics["chunk"],
            "doc_metrics": dense_q.overall_metrics["document"],
            "passage_hit_at_5": dense_q.overall_metrics["mean_passage_hit_at_5"],
            "coverage": _compute_coverage_stats(dense_q),
            "db_latency_ms": {
                "mean": round(dense_q.latency_summary.db_ms.mean_ms, 3),
                "p50": round(dense_q.latency_summary.db_ms.p50_ms, 3),
                "p95": round(dense_q.latency_summary.db_ms.p95_ms, 3),
            },
            "embed_latency_ms": {
                "mean": round(dense_q.latency_summary.embed_ms.mean_ms, 3),
                "p50": round(dense_q.latency_summary.embed_ms.p50_ms, 3),
                "p95": round(dense_q.latency_summary.embed_ms.p95_ms, 3),
            },
            "security_passed": f"{dense_sec.passed}/{dense_sec.total_checks}",
        },
        "fts": {
            "chunk_metrics": fts_q.overall_metrics["chunk"],
            "doc_metrics": fts_q.overall_metrics["document"],
            "passage_hit_at_5": fts_q.overall_metrics["mean_passage_hit_at_5"],
            "coverage": _compute_coverage_stats(fts_q),
            "db_latency_ms": {
                "mean": round(fts_q.latency_summary.db_ms.mean_ms, 3),
                "p50": round(fts_q.latency_summary.db_ms.p50_ms, 3),
                "p95": round(fts_q.latency_summary.db_ms.p95_ms, 3),
            },
            "security_passed": f"{fts_sec.passed}/{fts_sec.total_checks}",
        },
        "complementary": _find_complementary_examples(dense_q, fts_q),
    }


def main() -> int:
    import time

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
    comparison_path = OUTPUT_ROOT / "exp1_comparison_summary.json"
    comparison_path.write_text(
        json.dumps({"m7": m7_summary, "m10": m10_summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"m7": m7_summary, "m10": m10_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
