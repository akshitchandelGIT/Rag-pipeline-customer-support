#!/usr/bin/env python3
"""Experiment 4 Evaluation Runner: CrossEncoderRerankerClient Latency Optimization.

Benchmarks Stage 6C FP32 baseline vs. pre-tokenized + length-bucketed FP32
(batch_size in {32, 16, 8}) and optional dynamic INT8 (batch_size=8) across RRF
(k_rrf=20, 1:1) at primary candidate_k=15 and comparison candidate_k=20 on
isolated port-5436 copies of M7 (113 chunks) and M10 (71 chunks) in READ ONLY mode.

Also measures isolated subprocess CPU thread scaling (1, 2, 4, 8) without
mutating process-global PyTorch threads in production code.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

import psycopg
import torch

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
    render_markdown_summary,
    resolve_valid_eval_cutoffs,
    write_evaluation_artifacts,
)
from src.rag.reranking import CrossEncoderRerankerClient, RerankerConfig
from src.rag.storage import PgVectorStore, StorageConfig

EXP4_HOST = "127.0.0.1"
EXP4_PORT = 5436
OUTPUT_ROOT = Path("eval/reports/exp4_reranker_optimization")
CANDIDATE_KS: Tuple[int, ...] = (15, 20)
RRF_K = 20
RRF_DENSE_WEIGHT = 1.0
RRF_LEXICAL_WEIGHT = 1.0


def _rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024.0, 2)
    return 0.0


def _build_readonly_5436_config(database: str) -> StorageConfig:
    ro_url = (
        f"postgresql://postgres:postgres@{EXP4_HOST}:{EXP4_PORT}/{database}"
        f"?options={quote('-c default_transaction_read_only=on', safe='')}"
    )
    return StorageConfig(
        host=EXP4_HOST,
        port=EXP4_PORT,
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


class _BaselineDuplicateTokReranker(CrossEncoderRerankerClient):
    """Test-only subclass reproducing pre-Exp4 Stage 6C duplicate-tokenization path."""

    @staticmethod
    def _can_build_pretokenized_batch(tokenizer: Any) -> bool:
        del tokenizer
        return False


class _RecordingEmbedderAdapter:
    def __init__(self, pipeline: EmbeddingPipeline) -> None:
        self._pipeline = pipeline
        self.client = pipeline.client
        self.config = pipeline.config
        self.last_query: str = ""

    def embed_query(self, query: str) -> Tuple[float, ...]:
        self.last_query = query
        return self._pipeline.embed_query(query)


class _RRFStage1StoreAdapter:
    """Executes RRF (k_rrf=20, 1:1) on port 5436 and records Stage-1 candidate pools."""

    def __init__(self, store: PgVectorStore, embedder: _RecordingEmbedderAdapter) -> None:
        self._store = store
        self._embedder = embedder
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


def _measure_thread_worker(num_threads: int) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(num_threads)

    emb_client = SentenceTransformerEmbeddingClient(local_files_only=True)
    emb_pipeline = EmbeddingPipeline(client=emb_client)
    cfg = _build_readonly_5436_config("rag_fts_m10_db")
    manifest = _load_manifest_from_5436(cfg)
    ds, _ = load_and_validate_dataset(REPO_ROOT / "eval/datasets/m9_pdf_eval_v1.json", manifest=manifest)
    store = PgVectorStore(cfg)
    pools: List[Tuple[str, List[Any]]] = []
    try:
        for qc in ds.quality_cases:
            qv = emb_pipeline.embed_query(qc.query)
            cands = store.query_hybrid(
                query_text=qc.query,
                query_vector=qv,
                org_id=qc.org_id,
                authorized_tiers=list(qc.authorized_tiers),
                limit=15,
                k_rrf=RRF_K,
                dense_weight=RRF_DENSE_WEIGHT,
                lexical_weight=RRF_LEXICAL_WEIGHT,
            )
            pools.append((qc.query, cands))
    finally:
        store.close()
    emb_client.unload_model()

    client = CrossEncoderRerankerClient(
        RerankerConfig(local_files_only=True, batch_size=8, length_bucket_batching=True),
        local_files_only=True,
    )
    client.load_model()
    try:
        client.rerank(pools[0][0], pools[0][1], top_k=5)
        latencies: List[float] = []
        for _ in range(2):
            for q, cands in pools:
                latencies.append(client.rerank(q, cands, top_k=5).rerank_ms)
        lat_sorted = sorted(latencies)
        n = len(lat_sorted)
        def _p(p: float) -> float:
            rank = (p / 100.0) * (n - 1)
            lo = int(rank)
            hi = min(lo + 1, n - 1)
            return lat_sorted[lo] + (rank - lo) * (lat_sorted[hi] - lat_sorted[lo])
        payload = {
            "threads": torch.get_num_threads(),
            "mean_ms": round(statistics.mean(latencies), 3),
            "p50_ms": round(_p(50.0), 3),
            "p95_ms": round(_p(95.0), 3),
        }
        print("THREAD_RESULT:" + json.dumps(payload))
    finally:
        client.unload_model()


def _build_client(variant: str) -> CrossEncoderRerankerClient:
    if variant == "baseline_fp32_bs32":
        cfg = RerankerConfig(
            local_files_only=True,
            batch_size=32,
            length_bucket_batching=False,
            dynamic_quantization=False,
        )
        client: CrossEncoderRerankerClient = _BaselineDuplicateTokReranker(cfg, local_files_only=True)
    elif variant == "opt_fp32_bs32":
        client = CrossEncoderRerankerClient(
            RerankerConfig(local_files_only=True, batch_size=32, length_bucket_batching=True),
            local_files_only=True,
        )
    elif variant == "opt_fp32_bs16":
        client = CrossEncoderRerankerClient(
            RerankerConfig(local_files_only=True, batch_size=16, length_bucket_batching=True),
            local_files_only=True,
        )
    elif variant == "opt_fp32_bs8":
        client = CrossEncoderRerankerClient(
            RerankerConfig(local_files_only=True, batch_size=8, length_bucket_batching=True),
            local_files_only=True,
        )
    elif variant == "opt_int8_bs8":
        client = CrossEncoderRerankerClient(
            RerankerConfig(
                local_files_only=True,
                batch_size=8,
                length_bucket_batching=True,
                dynamic_quantization=True,
            ),
            local_files_only=True,
        )
    else:
        raise ValueError(f"Unknown variant {variant!r}")
    client.load_model()
    return client


def _compare_logits(
    base_scores: Dict[Tuple[str, int, str], Dict[Tuple[str, int], float]],
    base_top5: Dict[Tuple[str, int, str], List[Tuple[str, int]]],
    cand_scores: Dict[Tuple[str, int, str], Dict[Tuple[str, int], float]],
    cand_top5: Dict[Tuple[str, int, str], List[Tuple[str, int]]],
) -> Dict[str, Any]:
    diffs: List[float] = []
    top1_changes = 0
    top5_changes = 0
    total_queries = 0
    for qkey, b_map in base_scores.items():
        if qkey not in cand_scores:
            continue
        total_queries += 1
        c_map = cand_scores[qkey]
        for chunk_key, b_val in b_map.items():
            diffs.append(abs(c_map[chunk_key] - b_val))
        if base_top5[qkey][0] != cand_top5[qkey][0]:
            top1_changes += 1
        if base_top5[qkey][:5] != cand_top5[qkey][:5]:
            top5_changes += 1
    return {
        "compared_queries": total_queries,
        "mean_abs_logit_diff": round(statistics.mean(diffs), 6) if diffs else 0.0,
        "max_abs_logit_diff": round(max(diffs), 6) if diffs else 0.0,
        "top1_rank_changes": top1_changes,
        "top5_rank_changes": top5_changes,
    }


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--thread-worker":
        _measure_thread_worker(int(sys.argv[2]))
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    emb_client = SentenceTransformerEmbeddingClient(local_files_only=True)
    t_emb = time.perf_counter()
    emb_client.load_model()
    model_load_ms = (time.perf_counter() - t_emb) * 1000.0
    emb_pipeline = EmbeddingPipeline(client=emb_client)
    embedder_adapter = _RecordingEmbedderAdapter(emb_pipeline)

    variants = (
        "baseline_fp32_bs32",
        "opt_fp32_bs32",
        "opt_fp32_bs16",
        "opt_fp32_bs8",
        "opt_int8_bs8",
    )

    corpora_meta = [
        ("m7", "rag_fts_m7_db", Path("eval/datasets/kb_eval_v1.json"), Path("data/raw")),
        ("m10", "rag_fts_m10_db", Path("eval/datasets/m9_pdf_eval_v1.json"), None),
    ]

    summary: Dict[str, Any] = {
        "environment": {
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "qengine": torch.backends.quantized.supported_engines,
        },
        "memory_rss_mb": {},
        "cpu_thread_sweep_m10_k15_bs8": [],
        "corpora": {},
    }

    # Precompute Stage-1 RRF pools & manifests for fairness + fast logit comparison
    stage1_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
    stores: Dict[str, PgVectorStore] = {}
    for label, db, ds_path, data_dir in corpora_meta:
        cfg = _build_readonly_5436_config(db)
        manifest = _load_manifest_from_5436(cfg) if data_dir is None else None
        dataset, corpus_manifest = load_and_validate_dataset(
            ds_path, data_dir=data_dir, manifest=manifest
        )
        store = PgVectorStore(cfg)
        stores[label] = store
        summary["corpora"][label] = {
            "database": db,
            "dataset": str(ds_path),
            "queries": len(dataset.quality_cases),
            "security_checks": len(dataset.security_cases),
            "chunks": store.get_chunk_count(),
            "candidate_k": {str(ck): {} for ck in CANDIDATE_KS},
        }
        stage1_cache[(label, 15)] = {
            "dataset": dataset,
            "manifest": corpus_manifest,
            "db_target": {"host": EXP4_HOST, "port": EXP4_PORT, "database": db},
        }
        stage1_cache[(label, 20)] = {
            "dataset": dataset,
            "manifest": corpus_manifest,
            "db_target": {"host": EXP4_HOST, "port": EXP4_PORT, "database": db},
        }

    baseline_scores: Dict[Tuple[str, int, str], Dict[Tuple[str, int], float]] = {}
    baseline_top5: Dict[Tuple[str, int, str], List[Tuple[str, int]]] = {}
    baseline_pools: Dict[Tuple[str, int], List[List[Tuple[str, int]]]] = {}

    for variant in variants:
        gc.collect()
        rss_before = _rss_mb()
        client = _build_client(variant)
        rss_after = _rss_mb()
        if variant in ("baseline_fp32_bs32", "opt_fp32_bs8", "opt_int8_bs8"):
            summary["memory_rss_mb"][variant] = {
                "rss_before_load_mb": rss_before,
                "rss_after_load_mb": rss_after,
                "delta_mb": round(rss_after - rss_before, 2),
                "is_quantized": client.is_quantized,
            }

        v_scores: Dict[Tuple[str, int, str], Dict[Tuple[str, int], float]] = {}
        v_top5: Dict[Tuple[str, int, str], List[Tuple[str, int]]] = {}

        try:
            for label, db, _ds_path, _data_dir in corpora_meta:
                store = stores[label]
                adapter = _RRFStage1StoreAdapter(store, embedder_adapter)
                for ck in CANDIDATE_KS:
                    cached = stage1_cache[(label, ck)]
                    cutoffs = resolve_valid_eval_cutoffs(ck, VALID_K_VALUES)
                    adapter.reset_pools()
                    evaluator = RetrievalEvaluator(
                        pipeline=embedder_adapter,  # type: ignore[arg-type]
                        store=adapter,  # type: ignore[arg-type]
                        k_values=cutoffs,
                        latency_rounds=3,
                        latency_limit=5,
                        skip_latency=False,
                        model_load_ms=model_load_ms,
                        reranker=client,
                        candidate_k=ck,
                    )
                    q_res = evaluator.evaluate_quality(cached["dataset"], cached["manifest"])
                    q_count = len(cached["dataset"].quality_cases)
                    # Note: skip 1st warmup pool item added by evaluate_quality
                    run_pools = adapter.stage1_pools[1 : 1 + q_count]
                    if variant == "baseline_fp32_bs32":
                        baseline_pools[(label, ck)] = run_pools
                    else:
                        assert run_pools == baseline_pools[(label, ck)], (
                            f"Stage-1 pool mismatch on {label} k={ck} for {variant}"
                        )

                    s_res = evaluator.evaluate_security(
                        cached["dataset"], cached["manifest"], limit=ck
                    )
                    assert s_res.all_passed and q_res.all_sanity_checks_passed

                    # Full candidate pool raw scores for deterministic logit delta measurement
                    for qc in cached["dataset"].quality_cases:
                        qv = emb_pipeline.embed_query(qc.query)
                        raw_pool = store.query_hybrid(
                            query_text=qc.query,
                            query_vector=qv,
                            org_id=qc.org_id,
                            authorized_tiers=list(qc.authorized_tiers),
                            limit=ck,
                            k_rrf=RRF_K,
                            dense_weight=RRF_DENSE_WEIGHT,
                            lexical_weight=RRF_LEXICAL_WEIGHT,
                        )
                        full_batch = client.rerank(qc.query, raw_pool, top_k=len(raw_pool))
                        key = (label, ck, qc.case_id)
                        v_scores[key] = {
                            (it.document_id, it.chunk_index): float(it.rerank_score or 0.0)
                            for it in full_batch.results
                        }
                        v_top5[key] = [
                            (it.document_id, it.chunk_index) for it in full_batch.results[:5]
                        ]

                    run_dir = OUTPUT_ROOT / f"{label}_k{ck}_{variant}"
                    report = build_eval_report(
                        quality_result=q_res,
                        security_result=s_res,
                        dataset=cached["dataset"],
                        manifest=cached["manifest"],
                        experiment_id=f"exp4-{label}-k{ck}-{variant}",
                        db_target=cached["db_target"],
                        extra_metadata={
                            "variant": variant,
                            "candidate_k": ck,
                            "evaluated_cutoffs": list(cutoffs),
                            "batch_size": client.config.batch_size,
                            "length_bucket_batching": client.config.length_bucket_batching,
                            "dynamic_quantization": client.is_quantized,
                        },
                    )
                    write_evaluation_artifacts(report, run_dir)
                    (run_dir / "evaluation_summary.md").write_text(
                        render_markdown_summary(report), encoding="utf-8"
                    )

                    lat = q_res.latency_summary
                    assert lat is not None and lat.rerank_ms is not None
                    cm = {
                        str(k): {m: round(v, 4) for m, v in vals.items()}
                        for k, vals in q_res.overall_metrics["chunk"].items()
                    }
                    passage_hit = round(q_res.overall_metrics["mean_passage_hit_at_5"], 4)
                    entry: Dict[str, Any] = {
                        "variant": variant,
                        "candidate_k": ck,
                        "evaluated_cutoffs": list(cutoffs),
                        "batch_size": client.config.batch_size,
                        "length_bucket_batching": client.config.length_bucket_batching,
                        "dynamic_quantization": client.is_quantized,
                        "chunk_metrics": cm,
                        "passage_hit_at_5": passage_hit,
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
                        "weak_cases": [w.case_id for w in q_res.weak_and_failed_cases],
                    }
                    if variant == "baseline_fp32_bs32":
                        baseline_scores.update(v_scores)
                        baseline_top5.update(v_top5)
                        entry["logit_vs_baseline"] = {
                            "compared_queries": len(cached["dataset"].quality_cases),
                            "mean_abs_logit_diff": 0.0,
                            "max_abs_logit_diff": 0.0,
                            "top1_rank_changes": 0,
                            "top5_rank_changes": 0,
                        }
                    else:
                        sub_b_s = {k: baseline_scores[k] for k in v_scores if k[0] == label and k[1] == ck}
                        sub_b_5 = {k: baseline_top5[k] for k in v_top5 if k[0] == label and k[1] == ck}
                        sub_c_s = {k: v_scores[k] for k in v_scores if k[0] == label and k[1] == ck}
                        sub_c_5 = {k: v_top5[k] for k in v_top5 if k[0] == label and k[1] == ck}
                        entry["logit_vs_baseline"] = _compare_logits(sub_b_s, sub_b_5, sub_c_s, sub_c_5)

                    summary["corpora"][label]["candidate_k"][str(ck)][variant] = entry
                    print(
                        f"[{label} k={ck} {variant}] "
                        f"HR1={cm['1']['hit_rate']:.4f} HR5={cm['5']['hit_rate']:.4f} Rec5={cm['5']['recall']:.4f} "
                        f"MRR5={cm['5']['mrr']:.4f} nDCG5={cm['5']['ndcg']:.4f} Pass5={passage_hit:.4f} | "
                        f"rr(m/p50/p95)={lat.rerank_ms.mean_ms:.2f}/{lat.rerank_ms.p50_ms:.2f}/{lat.rerank_ms.p95_ms:.2f} | "
                        f"tot(m/p50/p95)={lat.total_ms.mean_ms:.2f}/{lat.total_ms.p50_ms:.2f}/{lat.total_ms.p95_ms:.2f} | "
                        f"diff_max={entry['logit_vs_baseline']['max_abs_logit_diff']} "
                        f"top1_chg={entry['logit_vs_baseline']['top1_rank_changes']} "
                        f"top5_chg={entry['logit_vs_baseline']['top5_rank_changes']} "
                        f"sec={entry['security_passed']}",
                        flush=True,
                    )
        finally:
            client.unload_model()

    for store in stores.values():
        store.close()
    emb_client.unload_model()

    # Subprocess CPU thread sweep (M10 k=15 bs=8, no global thread mutation in main proc)
    for nt in (1, 2, 4, 8):
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(nt)
        env["MKL_NUM_THREADS"] = str(nt)
        proc = subprocess.run(
            [sys.executable, __file__, "--thread-worker", str(nt)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("THREAD_RESULT:"):
                tr = json.loads(line[len("THREAD_RESULT:") :])
                summary["cpu_thread_sweep_m10_k15_bs8"].append(tr)
                print("THREAD:", tr)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_ROOT / "exp4_reranker_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Experiment 4 summary to {summary_path}")


if __name__ == "__main__":
    main()
