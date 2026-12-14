#!/usr/bin/env python3
"""Experiment 3 Evaluation Runner: candidate_k Sweep (10, 15, 20, 30, 40, 50).

Evaluates Dense-only + CrossEncoderRerankerClient vs. RRF (k_rrf=20, 1:1) +
CrossEncoderRerankerClient across candidate_k in {10, 15, 20, 30, 40, 50} on isolated
port-5436 copies of M7 (113 chunks) and M10 (71 chunks) in PostgreSQL READ ONLY mode.

Preserves ports 5434/5435, frozen datasets, and Exp 1/2/M7/M8/M10 historical reports.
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
    resolve_valid_eval_cutoffs,
    write_evaluation_artifacts,
)
from src.rag.reranking import CrossEncoderRerankerClient, RerankerConfig
from src.rag.storage import PgVectorStore, StorageConfig

EXP3_HOST = "127.0.0.1"
EXP3_PORT = 5436
OUTPUT_ROOT = Path("eval/reports/exp3_candidate_k")
CANDIDATE_K_SWEEP: Tuple[int, ...] = (10, 15, 20, 30, 40, 50)
RRF_K = 20
RRF_DENSE_WEIGHT = 1.0
RRF_LEXICAL_WEIGHT = 1.0


def _build_readonly_5436_config(database: str) -> StorageConfig:
    ro_url = (
        f"postgresql://postgres:postgres@{EXP3_HOST}:{EXP3_PORT}/{database}"
        f"?options={quote('-c default_transaction_read_only=on', safe='')}"
    )
    return StorageConfig(
        host=EXP3_HOST,
        port=EXP3_PORT,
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


class _RecordingEmbedderAdapter:
    def __init__(self, pipeline: EmbeddingPipeline) -> None:
        self._pipeline = pipeline
        self.client = pipeline.client
        self.config = pipeline.config
        self.last_query: str = ""

    def embed_query(self, query: str) -> Tuple[float, ...]:
        self.last_query = query
        return self._pipeline.embed_query(query)


class _RecordingStage1StoreAdapter:
    """Routes Stage-1 queries to Dense or RRF on 5436 while capturing Stage-1 pool keys."""

    def __init__(
        self,
        store: PgVectorStore,
        embedder: _RecordingEmbedderAdapter,
        *,
        mode: str,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._mode = mode
        self.stage1_pools: List[List[Tuple[str, int]]] = []

    def reset_pools(self) -> None:
        self.stage1_pools.clear()

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[Any]:
        if self._mode == "dense":
            rows = self._store.query_similar(
                query_vector,
                org_id=org_id,
                authorized_tiers=authorized_tiers,
                limit=limit,
            )
        else:
            q_text = self._embedder.last_query or "test"
            rows = self._store.query_hybrid(
                query_text=q_text,
                query_vector=query_vector,
                org_id=org_id,
                authorized_tiers=authorized_tiers,
                limit=limit,
                k_rrf=RRF_K,
                dense_weight=RRF_DENSE_WEIGHT,
                lexical_weight=RRF_LEXICAL_WEIGHT,
            )
        self.stage1_pools.append([(r.document_id, r.chunk_index) for r in rows])
        return rows

    def get_chunk_count(self, org_id: Optional[str] = None) -> int:
        return self._store.get_chunk_count(org_id=org_id)


def _compute_stage1_pool_coverage(
    dataset: Any,
    pools: Sequence[Sequence[Tuple[str, int]]],
) -> Dict[str, Any]:
    assert len(pools) == len(dataset.quality_cases)
    total_expected = 0
    found_in_pool = 0
    queries_any = 0
    queries_full = 0
    counts: List[int] = []

    for case, pool in zip(dataset.quality_cases, pools):
        exp = {(e.document_id, e.chunk_index) for e in case.expected_chunks}
        pool_set = set(pool)
        counts.append(len(pool))
        total_expected += len(exp)
        hits = sum(1 for k in exp if k in pool_set)
        found_in_pool += hits
        if hits > 0:
            queries_any += 1
        if hits == len(exp):
            queries_full += 1

    return {
        "total_expected_chunks": total_expected,
        "stage1_relevant_found": found_in_pool,
        "stage1_micro_recall": round(found_in_pool / total_expected, 4) if total_expected else 0.0,
        "stage1_queries_any_hit": queries_any,
        "stage1_queries_full_recall": queries_full,
        "actual_candidate_count_min": min(counts) if counts else 0,
        "actual_candidate_count_mean": round(sum(counts) / len(counts), 2) if counts else 0.0,
        "actual_candidate_count_max": max(counts) if counts else 0,
    }


def _run_corpus_sweep(
    *,
    label: str,
    database: str,
    dataset_path: Path,
    embedding_pipeline: EmbeddingPipeline,
    model_load_ms: float,
    reranker: CrossEncoderRerankerClient,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    cfg = _build_readonly_5436_config(database)
    manifest = load_corpus_manifest(data_dir) if data_dir is not None else _load_manifest_from_5436(cfg)
    dataset, manifest = load_and_validate_dataset(dataset_path, manifest=manifest)
    db_target = {"host": EXP3_HOST, "port": EXP3_PORT, "database": database}
    rec_embed = _RecordingEmbedderAdapter(embedding_pipeline)

    results_by_mode: Dict[str, Dict[str, Any]] = {"dense": {}, "rrf": {}}

    with PgVectorStore(cfg) as store:
        for mode in ("dense", "rrf"):
            adapter = _RecordingStage1StoreAdapter(store, rec_embed, mode=mode)
            for ck in CANDIDATE_K_SWEEP:
                valid_ks = resolve_valid_eval_cutoffs(ck, VALID_K_VALUES)
                ev = RetrievalEvaluator(
                    pipeline=rec_embed,  # type: ignore[arg-type]
                    store=adapter,  # type: ignore[arg-type]
                    k_values=valid_ks,
                    latency_rounds=3,
                    latency_limit=5,
                    skip_latency=False,
                    model_load_ms=model_load_ms,
                    reranker=reranker,
                    candidate_k=ck,
                )

                adapter.reset_pools()
                # Note: evaluate_quality runs 1 warmup call (before quality loop) if not skip_latency,
                # plus len(quality_cases) quality calls, plus latency_rounds * len(quality_cases) calls.
                q_res = ev.evaluate_quality(dataset, manifest)
                n_cases = len(dataset.quality_cases)
                quality_pools = adapter.stage1_pools[1 : 1 + n_cases]
                pool_cov = _compute_stage1_pool_coverage(dataset, quality_pools)

                s_res = ev.evaluate_security(dataset, manifest, limit=ck)
                assert s_res.all_passed and q_res.all_sanity_checks_passed

                out_dir = OUTPUT_ROOT / f"{label}_{mode}_k{ck}"
                report = build_eval_report(
                    quality_result=q_res,
                    security_result=s_res,
                    dataset=dataset,
                    manifest=manifest,
                    experiment_id=f"exp3-{label}-{mode}-k{ck}",
                    db_target=db_target,
                    extra_metadata={
                        "stage1_mode": mode,
                        "candidate_k": ck,
                        "evaluated_cutoffs": list(valid_ks),
                        "stage1_pool_coverage": pool_cov,
                    },
                )
                write_evaluation_artifacts(report, out_dir)
                (out_dir / "evaluation_summary.md").write_text(
                    render_markdown_summary(report),
                    encoding="utf-8",
                )

                lat = q_res.latency_summary
                assert lat is not None and lat.rerank_ms is not None
                results_by_mode[mode][str(ck)] = {
                    "candidate_k": ck,
                    "evaluated_cutoffs": list(valid_ks),
                    "chunk_metrics": {
                        str(k): {m: round(v, 4) for m, v in vals.items()}
                        for k, vals in q_res.overall_metrics["chunk"].items()
                    },
                    "doc_metrics": {
                        str(k): {m: round(v, 4) for m, v in vals.items()}
                        for k, vals in q_res.overall_metrics["document"].items()
                    },
                    "passage_hit_at_5": round(q_res.overall_metrics["mean_passage_hit_at_5"], 4),
                    "stage1_pool_coverage": pool_cov,
                    "latency_ms": {
                        "embed_mean": round(lat.embed_ms.mean_ms, 3),
                        "db_mean": round(lat.db_ms.mean_ms, 3),
                        "rerank_mean": round(lat.rerank_ms.mean_ms, 3),
                        "rerank_p50": round(lat.rerank_ms.p50_ms, 3),
                        "rerank_p95": round(lat.rerank_ms.p95_ms, 3),
                        "total_mean": round(lat.total_ms.mean_ms, 3),
                        "total_p50": round(lat.total_ms.p50_ms, 3),
                        "total_p95": round(lat.total_ms.p95_ms, 3),
                    },
                    "security_passed": f"{s_res.passed}/{s_res.total_checks}",
                    "weak_cases": [q.case_id for q in q_res.weak_and_failed_cases],
                }
                print(
                    f"[{label}][{mode}][k={ck}] "
                    f"HR@1={results_by_mode[mode][str(ck)]['chunk_metrics']['1']['hit_rate']:.4f} "
                    f"Rec@5={results_by_mode[mode][str(ck)]['chunk_metrics']['5']['recall']:.4f} "
                    f"MRR@5={results_by_mode[mode][str(ck)]['chunk_metrics']['5']['mrr']:.4f} "
                    f"nDCG@5={results_by_mode[mode][str(ck)]['chunk_metrics']['5']['ndcg']:.4f} "
                    f"PoolCov={pool_cov['stage1_relevant_found']}/{pool_cov['total_expected_chunks']} "
                    f"rerank_p50={lat.rerank_ms.p50_ms:.1f}ms total_p50={lat.total_ms.p50_ms:.1f}ms",
                    flush=True,
                )

    return {
        "corpus": label,
        "database": database,
        "dataset": str(dataset_path),
        "queries": len(dataset.quality_cases),
        "security_checks": len(dataset.security_cases),
        "chunks": len(manifest.chunks),
        "modes": results_by_mode,
    }


def main() -> int:
    embed_client = SentenceTransformerEmbeddingClient(local_files_only=True)
    t0 = time.perf_counter()
    embed_client.load_model()
    load_ms = (time.perf_counter() - t0) * 1000.0
    embed_pipeline = EmbeddingPipeline(client=embed_client)

    reranker_cfg = RerankerConfig(
        enabled=True,
        default_candidate_k=20,
        fallback_on_error=False,
        skip_single_candidate=False,
        local_files_only=True,
        max_candidates=50,
    )
    reranker = CrossEncoderRerankerClient(reranker_cfg, local_files_only=True)
    reranker.load_model()

    try:
        m7_summary = _run_corpus_sweep(
            label="m7",
            database="rag_fts_m7_db",
            dataset_path=Path("eval/datasets/kb_eval_v1.json"),
            embedding_pipeline=embed_pipeline,
            model_load_ms=load_ms,
            reranker=reranker,
            data_dir=Path("data/raw"),
        )
        m10_summary = _run_corpus_sweep(
            label="m10",
            database="rag_fts_m10_db",
            dataset_path=Path("eval/datasets/m9_pdf_eval_v1.json"),
            embedding_pipeline=embed_pipeline,
            model_load_ms=load_ms,
            reranker=reranker,
        )
    finally:
        reranker.unload_model()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_ROOT / "exp3_candidate_k_summary.json"
    out_path.write_text(
        json.dumps({"m7": m7_summary, "m10": m10_summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
