#!/usr/bin/env python3
"""Experiment 7: Combined End-to-End Validation (Phase A + Phase B Winners vs. M7/M8/M10 Baselines).

Follows the approved 7-experiment roadmap (Exp 7 = Combined End-to-End Validation).
Runs strictly READ ONLY (default_transaction_read_only=on) against existing port-5436 DBs:
  - Original baselines: rag_fts_m7_db (113 chunks), rag_fts_m10_db (71 chunks)
  - Combined Phase B chunking: rag_exp5_m7_db (99 chunks), rag_exp6_w256_ov50_db (51 chunks)

Compares 7 end-to-end pipeline alternatives across both M7 (28q/15 sec) and M10 (22q/14 sec):
  1. orig_dense_s1           - Original chunking + Dense-Only Stage-1 (limit=20)
  2. orig_dense_ce_k20_base  - Original chunking + Dense-Only + Unopt FP32 bs=32 (k=20) [M8/Stage-6C Anchor]
  3. opt_chunks_dense_s1     - Phase B chunking + Dense-Only Stage-1 (limit=20)
  4. opt_chunks_dense_ce_k15 - Phase B chunking + Dense-Only + Opt FP32 bs=8 (k=15) [Dense vs Hybrid control]
  5. combined_rrf_s1         - Phase B chunking + Hybrid RRF (k_rrf=20, 1:1) Stage-1 (limit=20)
  6. combined_rrf_k10_opt    - Phase B chunking + Hybrid RRF (k_rrf=20, 1:1) + Opt FP32 bs=8 (k=10)
  7. combined_rrf_k15_opt    - Phase B chunking + Hybrid RRF (k_rrf=20, 1:1) + Opt FP32 bs=8 (k=15)

Never alters M7 (5434), M9/M10 (5435), or prior Experiment 1-6 artifacts/databases.
Writes all outputs cleanly under eval/reports/exp7_combined_validation/.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.run_exp6_pdf_overlap_evaluation as exp6_mod
from src.rag.embeddings import EmbeddingPipeline, SentenceTransformerEmbeddingClient
from src.rag.evaluation import (
    CorpusManifest,
    EvalDataset,
    RetrievalEvaluator,
    VALID_K_VALUES,
    build_eval_report,
    load_and_validate_dataset,
    load_corpus_manifest,
    render_markdown_summary,
    resolve_valid_eval_cutoffs,
    write_evaluation_artifacts,
)
from src.rag.reranking import CrossEncoderRerankerClient, RerankerConfig
from src.rag.storage import PgVectorStore

EXP7_OUTPUT_ROOT = Path("eval/reports/exp7_combined_validation")
RRF_K = 20
RRF_DENSE_W = 1.0
RRF_LEX_W = 1.0


class _ModeStage1Adapter:
    def __init__(self, store: PgVectorStore, embedder: exp6_mod._RecordingEmbedderAdapter, mode: str) -> None:
        self._store = store
        self._embedder = embedder
        self._mode = mode

    def query_similar(
        self,
        query_vector: Sequence[float],
        org_id: str,
        authorized_tiers: Sequence[str],
        limit: int = 5,
    ) -> List[Any]:
        if self._mode == "dense":
            return self._store.query_similar(
                query_vector,
                org_id=org_id,
                authorized_tiers=authorized_tiers,
                limit=limit,
            )
        q_text = self._embedder.last_query or "test"
        return self._store.query_hybrid(
            query_text=q_text,
            query_vector=query_vector,
            org_id=org_id,
            authorized_tiers=authorized_tiers,
            limit=limit,
            k_rrf=RRF_K,
            dense_weight=RRF_DENSE_W,
            lexical_weight=RRF_LEX_W,
        )

    def get_chunk_count(self, org_id: Optional[str] = None) -> int:
        return self._store.get_chunk_count(org_id=org_id)


def _run_corpus_matrix(
    *,
    corpus_key: str,
    orig_db: str,
    opt_db: str,
    dataset_path: str,
    embed_client: SentenceTransformerEmbeddingClient,
    embed_adapter: exp6_mod._RecordingEmbedderAdapter,
    base_reranker: CrossEncoderRerankerClient,
    opt_reranker: CrossEncoderRerankerClient,
    load_ms: float,
) -> Dict[str, Any]:
    orig_rows, orig_manifest, orig_storage = exp6_mod._load_db_rows_manifest_and_storage(orig_db)
    if corpus_key == "m7":
        orig_manifest = load_corpus_manifest(Path("data/raw"))
    opt_rows, opt_manifest, opt_storage = exp6_mod._load_db_rows_manifest_and_storage(opt_db)
    orig_ds, orig_manifest = load_and_validate_dataset(dataset_path, manifest=orig_manifest)
    opt_ds, align_audit = exp6_mod._realign_dataset(
        dataset=orig_ds, old_manifest=orig_manifest, new_manifest=opt_manifest
    )

    orig_dist = exp6_mod._token_and_overlap_stats(orig_rows, embed_client, configured_overlap=0)
    opt_dist = exp6_mod._token_and_overlap_stats(
        opt_rows, embed_client, configured_overlap=50 if corpus_key == "m10" else 0
    )
    assert orig_dist["over_256_wp"] == 0 and opt_dist["over_256_wp"] == 0

    variants = [
        ("orig_dense_s1", "Orig Chunks + Dense Stage-1 (limit=20)", orig_db, orig_ds, orig_manifest, "dense", None, 20),
        ("orig_dense_ce_k20_base", "Orig Chunks + Dense + Unopt CE (k=20)", orig_db, orig_ds, orig_manifest, "dense", base_reranker, 20),
        ("opt_chunks_dense_s1", "Phase B Chunks + Dense Stage-1 (limit=20)", opt_db, opt_ds, opt_manifest, "dense", None, 20),
        ("opt_chunks_dense_ce_k15", "Phase B Chunks + Dense + Opt CE (k=15)", opt_db, opt_ds, opt_manifest, "dense", opt_reranker, 15),
        ("combined_rrf_s1", "Phase B Chunks + Hybrid RRF Stage-1 (limit=20)", opt_db, opt_ds, opt_manifest, "rrf", None, 20),
        ("combined_rrf_k10_opt", "Combined Hybrid RRF k=10 + Opt CE [Latency Opt]", opt_db, opt_ds, opt_manifest, "rrf", opt_reranker, 10),
        ("combined_rrf_k15_opt", "Combined Hybrid RRF k=15 + Opt CE [Recall Buffer]", opt_db, opt_ds, opt_manifest, "rrf", opt_reranker, 15),
    ]

    runs_out: Dict[str, Any] = {}
    stores: Dict[str, PgVectorStore] = {
        orig_db: PgVectorStore(exp6_mod._ro_5436_config(orig_db)),
        opt_db: PgVectorStore(exp6_mod._ro_5436_config(opt_db)),
    }
    manifests = {orig_db: orig_manifest, opt_db: opt_manifest}
    try:
        for var_key, label, db_name, ds, mf, mode, rr, ck in variants:
            store = stores[db_name]
            adapter = _ModeStage1Adapter(store, embed_adapter, mode)
            valid_ks = resolve_valid_eval_cutoffs(ck, VALID_K_VALUES)
            ev = RetrievalEvaluator(
                pipeline=embed_adapter,  # type: ignore[arg-type]
                store=adapter,  # type: ignore[arg-type]
                k_values=valid_ks,
                latency_rounds=3,
                latency_limit=5 if rr is not None else 20,
                skip_latency=False,
                model_load_ms=load_ms,
                reranker=rr,
                candidate_k=ck if rr is not None else None,
            )
            q_res = ev.evaluate_quality(ds, mf)
            s_res = ev.evaluate_security(ds, mf, limit=ck)
            assert s_res.all_passed and q_res.all_sanity_checks_passed

            out_dir = EXP7_OUTPUT_ROOT / f"{corpus_key}_{var_key}"
            report = build_eval_report(
                quality_result=q_res,
                security_result=s_res,
                dataset=ds,
                manifest=mf,
                experiment_id=f"exp7-{corpus_key}-{var_key}",
                db_target={"host": exp6_mod.EXP6_HOST, "port": exp6_mod.EXP6_PORT, "database": db_name},
                extra_metadata={"corpus": corpus_key, "variant": var_key, "mode": mode, "candidate_k": ck},
            )
            write_evaluation_artifacts(report, out_dir)
            (out_dir / "evaluation_summary.md").write_text(
                render_markdown_summary(report), encoding="utf-8"
            )
            dup = exp6_mod._compute_duplicate_retrieval_metrics(
                out_dir / "retrieval_details.json", mf, embed_client
            )
            lat = q_res.latency_summary
            assert lat is not None
            cm = {
                str(k): {m: round(v, 4) for m, v in vals.items()}
                for k, vals in q_res.overall_metrics["chunk"].items()
            }
            dm = {
                str(k): {m: round(v, 4) for m, v in vals.items()}
                for k, vals in q_res.overall_metrics["document"].items()
            }
            runs_out[var_key] = {
                "label": label,
                "database": db_name,
                "retrieval_mode": mode,
                "candidate_k": ck,
                "evaluated_cutoffs": list(valid_ks),
                "chunk_metrics": cm,
                "doc_metrics": dm,
                "passage_hit_at_5": round(q_res.overall_metrics["mean_passage_hit_at_5"], 4),
                "duplicate_retrieval": dup,
                "weak_cases": [w.case_id for w in q_res.weak_and_failed_cases],
                "security_passed": f"{s_res.passed}/{s_res.total_checks}",
                "latency_ms": {
                    "embed_mean": round(lat.embed_ms.mean_ms, 3),
                    "db_mean": round(lat.db_ms.mean_ms, 3),
                    "rerank_mean": round(lat.rerank_ms.mean_ms, 3) if lat.rerank_ms else None,
                    "rerank_p50": round(lat.rerank_ms.p50_ms, 3) if lat.rerank_ms else None,
                    "rerank_p95": round(lat.rerank_ms.p95_ms, 3) if lat.rerank_ms else None,
                    "total_mean": round(lat.total_ms.mean_ms, 3),
                    "total_p50": round(lat.total_ms.p50_ms, 3),
                    "total_p95": round(lat.total_ms.p95_ms, 3),
                },
            }
            print(
                f"[{corpus_key:3s} {var_key:23s}] HR1={cm['1']['hit_rate']:.4f} HR5={cm['5']['hit_rate']:.4f} "
                f"Rec5={cm['5']['recall']:.4f} Prec5={cm['5']['precision']:.4f} MRR5={cm['5']['mrr']:.4f} "
                f"nDCG5={cm['5']['ndcg']:.4f} Dup5={dup['duplicate_retrieval_rate_at_5']:.4f} "
                f"rr_p50={runs_out[var_key]['latency_ms']['rerank_p50']} tot_p50={runs_out[var_key]['latency_ms']['total_p50']} "
                f"weak={len(runs_out[var_key]['weak_cases'])} sec={runs_out[var_key]['security_passed']}",
                flush=True,
            )

        rep_examples = _extract_representative_examples(
            corpus_key=corpus_key, manifests=manifests, orig_db=orig_db, opt_db=opt_db
        )
    finally:
        for st in stores.values():
            st.close()

    return {
        "corpus": corpus_key,
        "orig_db": orig_db,
        "opt_db": opt_db,
        "queries": len(orig_ds.quality_cases),
        "security_checks": len(orig_ds.security_cases),
        "distributions": {"original": orig_dist, "combined_phase_b": opt_dist},
        "storage": {"original": orig_storage, "combined_phase_b": opt_storage},
        "ground_truth_alignment_count": len(align_audit),
        "runs": runs_out,
        "representative_queries": rep_examples,
    }


def _load_cases_by_id(corpus_key: str, var_key: str) -> Dict[str, Any]:
    path = EXP7_OUTPUT_ROOT / f"{corpus_key}_{var_key}" / "retrieval_details.json"
    return {c["case_id"]: c for c in json.loads(path.read_text(encoding="utf-8"))["cases"]}


def _format_top5_trace(case_obj: Dict[str, Any], manifest: CorpusManifest) -> Dict[str, Any]:
    exp_set = {(e["document_id"], int(e["chunk_index"])): int(e["relevance_grade"]) for e in case_obj["expected_chunks"]}
    m5 = case_obj["chunk_metrics_by_k"]["5"]
    hits = []
    for h in case_obj["retrieved_results"][:5]:
        did = h["document_id"]
        idx = int(h["chunk_index"])
        chunk_txt = manifest.chunks[(did, idx)].content
        hits.append(
            {
                "rank": int(h["rank"]),
                "document_id": did,
                "chunk_index": idx,
                "relevance_grade": exp_set.get((did, idx), 0),
                "retrieval_score": round(float(h.get("retrieval_score") or 0.0), 4),
                "rerank_score": round(float(h["rerank_score"]), 4) if h.get("rerank_score") is not None else None,
                "breadcrumb": exp6_mod._extract_breadcrumb(chunk_txt),
                "snippet": exp6_mod._strip_chunk_header(chunk_txt)[:240],
            }
        )
    return {
        "hr1": round(float(case_obj["chunk_metrics_by_k"]["1"]["hit_rate"]), 4),
        "recall_at_5": round(float(m5["recall"]), 4),
        "mrr_at_5": round(float(m5["mrr"]), 4),
        "ndcg_at_5": round(float(m5["ndcg"]), 4),
        "expected_chunk_count": len(exp_set),
        "top5": hits,
    }


def _extract_representative_examples(
    *,
    corpus_key: str,
    manifests: Dict[str, CorpusManifest],
    orig_db: str,
    opt_db: str,
) -> Dict[str, Any]:
    """Select real queries showing improvements, trade-offs/regressions, and zero-difference ties."""
    base_cases = _load_cases_by_id(corpus_key, "orig_dense_ce_k20_base")
    opt_dense_cases = _load_cases_by_id(corpus_key, "opt_chunks_dense_ce_k15")
    comb_rrf15_cases = _load_cases_by_id(corpus_key, "combined_rrf_k15_opt")

    improved: List[Tuple[float, str]] = []
    regressed: List[Tuple[float, str]] = []
    unchanged: List[Tuple[str]] = []

    for qid in base_cases:
        b_nd = float(base_cases[qid]["chunk_metrics_by_k"]["5"]["ndcg"])
        b_rec = float(base_cases[qid]["chunk_metrics_by_k"]["5"]["recall"])
        c_nd = float(comb_rrf15_cases[qid]["chunk_metrics_by_k"]["5"]["ndcg"])
        c_rec = float(comb_rrf15_cases[qid]["chunk_metrics_by_k"]["5"]["recall"])
        od_nd = float(opt_dense_cases[qid]["chunk_metrics_by_k"]["5"]["ndcg"])
        od_rec = float(opt_dense_cases[qid]["chunk_metrics_by_k"]["5"]["recall"])
        delta = (c_rec - b_rec) * 2.0 + (c_nd - b_nd)
        hyb_delta = (c_rec - od_rec) * 2.0 + (c_nd - od_nd)
        if delta > 0.02 or hyb_delta > 0.02:
            improved.append((delta + hyb_delta, qid))
        elif c_nd - b_nd < -0.02 or c_nd - od_nd < -0.02:
            regressed.append((min(c_nd - b_nd, c_nd - od_nd), qid))
        elif b_nd == 1.0 and c_nd == 1.0 and od_nd == 1.0:
            unchanged.append((qid,))

    improved.sort(reverse=True)
    regressed.sort()
    unchanged.sort()

    selected: List[Tuple[str, str, str]] = []
    for _, qid in improved[:2]:
        selected.append((qid, "improved", "Combined Phase B + Hybrid RRF outperforms baseline / Dense-only"))
    for _, qid in regressed[:2]:
        selected.append((qid, "regressed_or_tradeoff", "Lower nDCG@5 or rank swap within Top-5 vs baseline / Dense-only"))
    for (qid,) in unchanged[:1]:
        selected.append((qid, "unchanged", "Exact 1.0000 nDCG@5 / Recall@5 parity across Dense & Combined RRF (hybrid neutral)"))

    records = []
    for qid, outcome, note in selected:
        records.append(
            {
                "case_id": qid,
                "corpus": corpus_key.upper(),
                "outcome": outcome,
                "note": note,
                "query": base_cases[qid]["query"],
                "orig_dense_ce_k20_base": _format_top5_trace(base_cases[qid], manifests[orig_db]),
                "opt_chunks_dense_ce_k15": _format_top5_trace(opt_dense_cases[qid], manifests[opt_db]),
                "combined_rrf_k15_opt": _format_top5_trace(comb_rrf15_cases[qid], manifests[opt_db]),
            }
        )
    return {
        "counts": {
            "improved": len(improved),
            "regressed_or_tradeoff": len(regressed),
            "exact_perfect_ties": len(unchanged),
        },
        "selected_examples": records,
    }


def main() -> None:
    EXP7_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    embed_client = SentenceTransformerEmbeddingClient(local_files_only=True)
    t0 = time.perf_counter()
    embed_client.load_model()
    load_ms = (time.perf_counter() - t0) * 1000.0
    embed_pipeline = EmbeddingPipeline(client=embed_client)
    embed_adapter = exp6_mod._RecordingEmbedderAdapter(embed_pipeline)

    base_reranker = CrossEncoderRerankerClient(
        RerankerConfig(
            local_files_only=True,
            batch_size=32,
            length_bucket_batching=False,
            dynamic_quantization=False,
        ),
        local_files_only=True,
    )
    opt_reranker = CrossEncoderRerankerClient(
        RerankerConfig(
            local_files_only=True,
            batch_size=8,
            length_bucket_batching=True,
            dynamic_quantization=False,
        ),
        local_files_only=True,
    )
    base_reranker.load_model()
    opt_reranker.load_model()

    try:
        m7_res = _run_corpus_matrix(
            corpus_key="m7",
            orig_db="rag_fts_m7_db",
            opt_db="rag_exp5_m7_db",
            dataset_path="eval/datasets/kb_eval_v1.json",
            embed_client=embed_client,
            embed_adapter=embed_adapter,
            base_reranker=base_reranker,
            opt_reranker=opt_reranker,
            load_ms=load_ms,
        )
        m10_res = _run_corpus_matrix(
            corpus_key="m10",
            orig_db="rag_fts_m10_db",
            opt_db="rag_exp6_w256_ov50_db",
            dataset_path="eval/datasets/m9_pdf_eval_v1.json",
            embed_client=embed_client,
            embed_adapter=embed_adapter,
            base_reranker=base_reranker,
            opt_reranker=opt_reranker,
            load_ms=load_ms,
        )

        # Write reproducible CSV comparison table
        csv_path = EXP7_OUTPUT_ROOT / "comparison_table.csv"
        fieldnames = [
            "corpus", "variant", "label", "database", "mode", "candidate_k",
            "chunks", "mean_wp", "over_256_wp", "text_bytes",
            "hr_at_1", "hr_at_5", "recall_at_5", "precision_at_5", "mrr_at_5", "ndcg_at_5", "passage_hit_at_5",
            "dup_rate_at_5", "rerank_p50_ms", "rerank_p95_ms", "total_p50_ms", "total_p95_ms",
            "weak_count", "security_passed",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for c_key, c_obj in (("M7", m7_res), ("M10", m10_res)):
                for var_key, r in c_obj["runs"].items():
                    use_orig = var_key.startswith("orig_")
                    dist = c_obj["distributions"]["original" if use_orig else "combined_phase_b"]
                    st = c_obj["storage"]["original" if use_orig else "combined_phase_b"]
                    c5 = r["chunk_metrics"]["5"]
                    c1 = r["chunk_metrics"]["1"]
                    lat = r["latency_ms"]
                    writer.writerow({
                        "corpus": c_key,
                        "variant": var_key,
                        "label": r["label"],
                        "database": r["database"],
                        "mode": r["retrieval_mode"],
                        "candidate_k": r["candidate_k"],
                        "chunks": dist["chunk_count"],
                        "mean_wp": dist["mean_wp"],
                        "over_256_wp": dist["over_256_wp"],
                        "text_bytes": st["content_utf8_bytes"],
                        "hr_at_1": c1["hit_rate"],
                        "hr_at_5": c5["hit_rate"],
                        "recall_at_5": c5["recall"],
                        "precision_at_5": c5["precision"],
                        "mrr_at_5": c5["mrr"],
                        "ndcg_at_5": c5["ndcg"],
                        "passage_hit_at_5": r["passage_hit_at_5"],
                        "dup_rate_at_5": r["duplicate_retrieval"]["duplicate_retrieval_rate_at_5"],
                        "rerank_p50_ms": lat["rerank_p50"] if lat["rerank_p50"] is not None else "",
                        "rerank_p95_ms": lat["rerank_p95"] if lat["rerank_p95"] is not None else "",
                        "total_p50_ms": lat["total_p50"],
                        "total_p95_ms": lat["total_p95"],
                        "weak_count": len(r["weak_cases"]),
                        "security_passed": r["security_passed"],
                    })

        samples_payload = {
            "experiment": "Exp 7: Combined End-to-End Validation Representative Queries",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "m7": m7_res["representative_queries"],
            "m10": m10_res["representative_queries"],
        }
        samples_path = EXP7_OUTPUT_ROOT / "exp7_representative_queries.json"
        samples_path.write_text(json.dumps(samples_payload, indent=2), encoding="utf-8")

        summary_payload = {
            "experiment": "Exp 7: Combined End-to-End Validation (Selected Phase A + Phase B Winners vs. M7/M8/M10 Baselines)",
            "roadmap_alignment": "Phase C (Exp 7) from approved 7-experiment optimization plan",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "read_only_dbs": True,
            "corpora": {
                "m7": {k: v for k, v in m7_res.items() if k != "representative_queries"},
                "m10": {k: v for k, v in m10_res.items() if k != "representative_queries"},
            },
            "comparison_csv": str(csv_path),
            "representative_queries_artifact": str(samples_path),
        }
        summary_path = EXP7_OUTPUT_ROOT / "exp7_combined_validation_summary.json"
        summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        print(f"\nSaved {summary_path}, {csv_path}, and {samples_path}.")
    finally:
        opt_reranker.unload_model()
        base_reranker.unload_model()
        embed_client.unload_model()


if __name__ == "__main__":
    main()
