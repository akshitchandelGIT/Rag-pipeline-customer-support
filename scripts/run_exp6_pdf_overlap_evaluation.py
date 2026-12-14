#!/usr/bin/env python3
"""Experiment 6 Evaluation Runner: PDF Chunk Overlap Optimization (0, 50, 80, 100 WP).

Uses Experiment 5 structure-aware v2 PDF parsing as Level 1 (leaving Experiment 5 DB
rag_exp5_m10_db and M7/M9/M10 ports 5434/5435 completely untouched), evaluates strict
<= 256-WP Level-2 overlap configurations in isolated port-5436 databases:
  - exp5_baseline:      rag_exp5_m10_db (read-only baseline, 52 chunks)
  - exp6_w256_ov0:      rag_exp6_w256_ov0_db (level2_window=256, overlap=0 -> 51 chunks, 0 unnecessary splits)
  - exp6_w180_ov0:      rag_exp6_w180_ov0_db (level2_window=180, overlap=0 -> 55 chunks)
  - exp6_w180_ov50:     rag_exp6_w180_ov50_db (level2_window=180, overlap=50 -> 55 chunks)
  - exp6_w180_ov80:     rag_exp6_w180_ov80_db (level2_window=180, overlap=80 -> 56 chunks)
  - exp6_w180_ov100:    rag_exp6_w180_ov100_db (level2_window=180, overlap=100 -> 56 chunks)

Measures chunk counts, WordPiece length distributions, actual overlap tokens, DB/text
storage sizes, Recall@5, MRR@5, nDCG@5, Passage Hit@5, Precision@5, duplicate retrieval
rate, reranking latency, and 14/14 Mode A security isolation across Stage-1 RRF (k=20)
and primary Stage-2 RRF (k=15) + CrossEncoderRerankerClient (opt_fp32_bs8).
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote
import uuid

import psycopg
from psycopg import sql

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.embeddings import EmbeddingPipeline, SentenceTransformerEmbeddingClient
from src.rag.evaluation import (
    CorpusManifest,
    EvalCase,
    EvalDataset,
    ExpectedChunkRef,
    RetrievalEvaluator,
    VALID_K_VALUES,
    build_corpus_manifest_from_rows,
    build_eval_report,
    load_and_validate_dataset,
    render_markdown_summary,
    resolve_valid_eval_cutoffs,
    write_evaluation_artifacts,
)
from src.rag.ingestion import DocumentIngestionPipeline, IngestionConfig
from src.rag.reranking import CrossEncoderRerankerClient, RerankerConfig
from src.rag.storage import PgVectorStore, StorageConfig

EXP6_HOST = "127.0.0.1"
EXP6_PORT = 5436
OUTPUT_ROOT = Path("eval/reports/exp6_pdf_overlap")
RRF_K = 20
RRF_DENSE_WEIGHT = 1.0
RRF_LEXICAL_WEIGHT = 1.0

M10_PDF_SPECS: Tuple[Tuple[str, str, str, str, Path], ...] = (
    (
        "c1f4a2e0-8b3d-4c5e-9a11-7d2e3f4a5b01",
        "11111111-1111-4111-8111-111111111111",
        "internal_staff",
        "Customer Refund Policy",
        Path("data/pdf_samples/customer_refund_policy.pdf"),
    ),
    (
        "a4d9e8b2-1c3f-4a7d-8e22-6c5b4a3d2e02",
        "11111111-1111-4111-8111-111111111111",
        "admin_only",
        "Data Privacy and Customer Information Policy",
        Path("data/pdf_samples/data_privacy_policy.pdf"),
    ),
    (
        "6bc23c9f-0ac4-40cf-a762-ce6da951e413",
        "22222222-2222-4222-8222-222222222222",
        "internal_staff",
        "Employee Leave Policy",
        Path("data/pdf_samples/employee_leave_policy.pdf"),
    ),
    (
        "ee1e2aba-2016-489b-b3e4-a992478c4413",
        "11111111-1111-4111-8111-111111111111",
        "public",
        "Order Cancellation Policy",
        Path("data/pdf_samples/order_cancellation_policy.pdf"),
    ),
    (
        "b7e3c9a1-5d4e-4f8a-a333-9f8e7d6c5b03",
        "22222222-2222-4222-8222-222222222222",
        "public",
        "Technical Troubleshooting Guide",
        Path("data/pdf_samples/technical_troubleshooting_guide.pdf"),
    ),
)

CONFIG_SPECS: Tuple[Tuple[str, str, int, int, str], ...] = (
    ("w256_ov0", "rag_exp6_w256_ov0_db", 256, 0, "Level-2 window=256, overlap=0 WP (no unnecessary splits)"),
    ("w180_ov0", "rag_exp6_w180_ov0_db", 180, 0, "Level-2 window=180, overlap=0 WP"),
    ("w180_ov50", "rag_exp6_w180_ov50_db", 180, 50, "Level-2 window=180, overlap=50 WP"),
    ("w180_ov80", "rag_exp6_w180_ov80_db", 180, 80, "Level-2 window=180, overlap=80 WP"),
    ("w180_ov100", "rag_exp6_w180_ov100_db", 180, 100, "Level-2 window=180, overlap=100 WP"),
)


def _rw_5436_config(database: str) -> StorageConfig:
    return StorageConfig(
        host=EXP6_HOST,
        port=EXP6_PORT,
        database=database,
        user="postgres",
        password="postgres",
        min_connections=1,
        max_connections=4,
        connection_timeout_seconds=10.0,
    )


def _ro_5436_config(database: str) -> StorageConfig:
    ro_url = (
        f"postgresql://postgres:postgres@{EXP6_HOST}:{EXP6_PORT}/{database}"
        f"?options={quote('-c default_transaction_read_only=on', safe='')}"
    )
    return StorageConfig(
        host=EXP6_HOST,
        port=EXP6_PORT,
        database=database,
        user="postgres",
        password="postgres",
        min_connections=1,
        max_connections=4,
        connection_timeout_seconds=10.0,
        database_url=ro_url,
    )


def _ensure_exp6_database(source_db: str, target_db: str) -> List[Tuple[str, str, str]]:
    with psycopg.connect(
        f"postgresql://postgres:postgres@{EXP6_HOST}:{EXP6_PORT}/postgres",
        autocommit=True,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (target_db,))
            if cur.fetchone() is None:
                cur.execute(
                    sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db))
                )
    with psycopg.connect(_rw_5436_config(target_db).dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto;")
            cur.execute(
                "DO $$ BEGIN "
                "IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'app_user') THEN "
                "CREATE ROLE app_user NOLOGIN; END IF; END $$;"
            )

    with psycopg.connect(_ro_5436_config(source_db).dsn) as sconn:
        with sconn.cursor() as cur:
            cur.execute("SELECT id, name, slug FROM organizations ORDER BY id;")
            return [
                (str(r[0]), str(r[1]), str(r[2]))
                for r in cur.fetchall()
                if uuid.UUID(str(r[0])).version == 4
            ]


def _load_db_rows_manifest_and_storage(
    database: str,
) -> Tuple[List[Dict[str, Any]], CorpusManifest, Dict[str, Any]]:
    cfg = _ro_5436_config(database)
    with psycopg.connect(cfg.dsn) as conn:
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
                cur.execute(
                    "SELECT pg_table_size('knowledge_base_articles'), "
                    "pg_indexes_size('knowledge_base_articles'), "
                    "pg_total_relation_size('knowledge_base_articles');"
                )
                tbl_b, idx_b, tot_b = cur.fetchone()
    text_bytes = sum(len(r["content"].encode("utf-8")) for r in rows)
    storage_info = {
        "content_utf8_bytes": text_bytes,
        "pg_table_bytes": int(tbl_b),
        "pg_indexes_bytes": int(idx_b),
        "pg_total_relation_bytes": int(tot_b),
    }
    return rows, build_corpus_manifest_from_rows(rows), storage_info


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _strip_chunk_header(text: str) -> str:
    lines = text.split("\n\n", 1)
    body = lines[1] if len(lines) == 2 and lines[0].startswith("[Document: ") else text
    body = re.sub(r"^\[Continuation:[^\n]+\]\s*", "", body.strip())
    return body.strip()


def _extract_breadcrumb(text: str) -> str:
    lines = text.split("\n\n", 1)
    if lines[0].startswith("[Document: "):
        return lines[0].strip()
    return ""


def _normalized_section_key(text: str) -> str:
    bc = _extract_breadcrumb(text)
    if "| Type: table" in bc:
        return bc.split("|", 1)[0].strip()
    # Normalize trailing (Page X) / (Pages X-Y) so cross-page/split chunks share logical section key
    return re.sub(r"\s*\(Pages?\s+\d+(?:-\d+)?\)\]$", "]", bc)


def _suffix_prefix_wp_overlap(
    prev_body: str, next_body: str, embed_client: SentenceTransformerEmbeddingClient
) -> int:
    prev_words = prev_body.split()
    next_words = next_body.split()
    max_k = min(len(prev_words), len(next_words))
    best_words = ""
    for k in range(max_k, 0, -1):
        if prev_words[-k:] == next_words[:k]:
            best_words = " ".join(next_words[:k])
            break
    if not best_words:
        return 0
    return max(0, embed_client.count_tokens(best_words) - embed_client.count_tokens(""))


def _token_and_overlap_stats(
    rows: Sequence[Dict[str, Any]],
    embed_client: SentenceTransformerEmbeddingClient,
    *,
    configured_overlap: int,
) -> Dict[str, Any]:
    toks = sorted(embed_client.count_tokens(str(r["content"])) for r in rows)
    n = len(toks)

    def _pct(p: float) -> float:
        rank = (p / 100.0) * (n - 1)
        lo = int(rank)
        hi = min(lo + 1, n - 1)
        return round(toks[lo] + (rank - lo) * (toks[hi] - toks[lo]), 1)

    prose_rows = [r for r in rows if "| Type: table" not in r["content"]]
    table_rows = [r for r in rows if "| Type: table" in r["content"]]

    # Identify adjacent chunks belonging to the exact same logical prose section
    by_section: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in prose_rows:
        sec_key = (r["document_id"], _normalized_section_key(r["content"]))
        by_section.setdefault(sec_key, []).append(r)

    split_sections = {k: v for k, v in by_section.items() if len(v) > 1}
    measured_overlaps: List[int] = []
    for group in split_sections.values():
        group.sort(key=lambda item: item["chunk_index"])
        for a, b in zip(group, group[1:]):
            ov = _suffix_prefix_wp_overlap(
                _strip_chunk_header(a["content"]),
                _strip_chunk_header(b["content"]),
                embed_client,
            )
            measured_overlaps.append(ov)

    return {
        "chunk_count": n,
        "prose_chunk_count": len(prose_rows),
        "table_chunk_count": len(table_rows),
        "split_section_count": len(split_sections),
        "split_prose_chunk_count": sum(len(v) for v in split_sections.values()),
        "configured_overlap_wp": configured_overlap,
        "measured_pair_overlaps_wp": measured_overlaps,
        "mean_measured_overlap_wp": round(statistics.mean(measured_overlaps), 1)
        if measured_overlaps
        else 0.0,
        "min_wp": toks[0] if toks else 0,
        "mean_wp": round(statistics.mean(toks), 1) if toks else 0.0,
        "p50_wp": _pct(50.0) if toks else 0.0,
        "p95_wp": _pct(95.0) if toks else 0.0,
        "max_wp": toks[-1] if toks else 0,
        "under_60_wp": sum(1 for t in toks if t < 60),
        "over_256_wp": sum(1 for t in toks if t > 256),
        "total_wp_tokens": sum(toks),
    }


def _word_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _realign_dataset(
    *,
    dataset: EvalDataset,
    old_manifest: CorpusManifest,
    new_manifest: CorpusManifest,
) -> Tuple[EvalDataset, List[Dict[str, Any]]]:
    new_by_doc: Dict[str, List[Any]] = {}
    for meta in new_manifest.chunks.values():
        new_by_doc.setdefault(meta.document_id, []).append(meta)
    for lst in new_by_doc.values():
        lst.sort(key=lambda m: m.chunk_index)

    aligned_cases: List[EvalCase] = []
    alignment_audit: List[Dict[str, Any]] = []

    for qc in dataset.quality_cases:
        norm_passages = [_norm_ws(p) for p in qc.expected_passages if p.strip()]
        matched: Dict[Tuple[str, int], int] = {}

        for exp_ref in qc.expected_chunks:
            old_meta = old_manifest.chunks[(exp_ref.document_id, exp_ref.chunk_index)]
            old_is_table = "Type: table" in old_meta.content or "|---" in old_meta.content
            old_body = _strip_chunk_header(old_meta.content)
            old_words = _word_tokens(old_body)
            candidates = new_by_doc.get(exp_ref.document_id, [])
            own_passages = [np_ for np_ in norm_passages if np_ in _norm_ws(old_meta.content)]

            scored: List[Tuple[int, int, float, Any]] = []
            for cand in candidates:
                cand_is_table = "Type: table" in cand.content or "|---" in cand.content
                c_norm = _norm_ws(cand.content)
                table_match = 1 if (cand_is_table == old_is_table) else 0
                p_hits = sum(1 for np_ in own_passages if np_ in c_norm)
                c_words = _word_tokens(_strip_chunk_header(cand.content))
                overlap = (
                    len(old_words & c_words) / max(1, len(old_words))
                    if old_words
                    else 0.0
                )
                scored.append((table_match, p_hits, overlap, cand))

            scored.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3].chunk_index))
            best_tm, best_p, best_ov, best_cand = scored[0]
            assert best_p > 0 or best_ov >= 0.30, (
                f"Unable to align {qc.case_id} old chunk {exp_ref.document_id}[{exp_ref.chunk_index}]"
            )
            key = (best_cand.document_id, best_cand.chunk_index)
            matched[key] = max(matched.get(key, 0), exp_ref.relevance_grade)

        new_refs = tuple(
            ExpectedChunkRef(
                document_id=doc_id,
                chunk_index=c_idx,
                relevance_grade=grade,
                heading_path=new_manifest.chunks[(doc_id, c_idx)].heading_path,
            )
            for (doc_id, c_idx), grade in sorted(matched.items())
        )
        aligned_cases.append(replace(qc, expected_chunks=new_refs))
        alignment_audit.append(
            {
                "case_id": qc.case_id,
                "old_refs": [(e.document_id, e.chunk_index) for e in qc.expected_chunks],
                "new_refs": [(e.document_id, e.chunk_index) for e in new_refs],
            }
        )

    aligned_ds = EvalDataset(
        dataset_version=dataset.dataset_version,
        corpus_name=f"{dataset.corpus_name}_exp6_aligned",
        chunking_version="exp6-level2-overlap",
        created_at=dataset.created_at,
        description=dataset.description + " (Exp 6 aligned in-memory copy)",
        dataset_sha256=dataset.dataset_sha256,
        quality_cases=tuple(aligned_cases),
        security_cases=dataset.security_cases,
    )
    return aligned_ds, alignment_audit


def _compute_duplicate_retrieval_metrics(
    details_path: Path,
    manifest: CorpusManifest,
    embed_client: SentenceTransformerEmbeddingClient,
) -> Dict[str, Any]:
    """Compute Top-5 same-section duplicate rate and co-retrieved overlap pairs."""
    data = json.loads(details_path.read_text(encoding="utf-8"))
    cases = data["cases"]

    dup_ratios: List[float] = []
    queries_with_sec_dup = 0
    queries_with_overlapping_prose_pair = 0
    total_slots = 0
    total_dup_slots = 0

    for c in cases:
        top5 = c["retrieved_results"][:5]
        seen_sections: set[Tuple[str, str]] = set()
        dup_in_query = 0
        prose_hits_by_sec: Dict[Tuple[str, str], List[Tuple[int, str]]] = {}

        for hit in top5:
            doc_id = hit["document_id"]
            c_idx = int(hit["chunk_index"])
            chunk_text = manifest.chunks[(doc_id, c_idx)].content
            sec_key = (doc_id, _normalized_section_key(chunk_text))
            if sec_key in seen_sections:
                dup_in_query += 1
            else:
                seen_sections.add(sec_key)
            if "| Type: table" not in chunk_text:
                prose_hits_by_sec.setdefault(sec_key, []).append(
                    (c_idx, _strip_chunk_header(chunk_text))
                )

        if dup_in_query > 0:
            queries_with_sec_dup += 1
        has_ov_pair = False
        for items in prose_hits_by_sec.values():
            if len(items) < 2:
                continue
            items.sort(key=lambda x: x[0])
            for (_, t1), (_, t2) in zip(items, items[1:]):
                if _suffix_prefix_wp_overlap(t1, t2, embed_client) >= 10:
                    has_ov_pair = True
                    break
            if has_ov_pair:
                break
        if has_ov_pair:
            queries_with_overlapping_prose_pair += 1

        total_slots += len(top5)
        total_dup_slots += dup_in_query
        dup_ratios.append(dup_in_query / max(1, len(top5)))

    nq = max(1, len(cases))
    return {
        "duplicate_retrieval_rate_at_5": round(total_dup_slots / max(1, total_slots), 4),
        "mean_query_dup_ratio_at_5": round(statistics.mean(dup_ratios), 4),
        "queries_with_same_section_dup_at_5": queries_with_sec_dup,
        "pct_queries_with_same_section_dup_at_5": round(queries_with_sec_dup / nq, 4),
        "queries_with_overlapping_prose_pair_at_5": queries_with_overlapping_prose_pair,
        "total_queries": len(cases),
        "total_top5_slots": total_slots,
        "duplicate_top5_slots": total_dup_slots,
    }


class _RecordingEmbedderAdapter:
    def __init__(self, pipeline: EmbeddingPipeline) -> None:
        self._pipeline = pipeline
        self.client = pipeline.client
        self.config = pipeline.config
        self.last_query: str = ""

    def embed_query(self, query: str) -> Tuple[float, ...]:
        self.last_query = query
        return self._pipeline.embed_query(query)


class _Stage1Adapter:
    def __init__(self, store: PgVectorStore, embedder: _RecordingEmbedderAdapter) -> None:
        self._store = store
        self._embedder = embedder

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
            k_rrf=RRF_K,
            dense_weight=RRF_DENSE_WEIGHT,
            lexical_weight=RRF_LEXICAL_WEIGHT,
        )

    def get_chunk_count(self, org_id: Optional[str] = None) -> int:
        return self._store.get_chunk_count(org_id=org_id)


def _ingest_exp6_m10(
    *,
    database: str,
    window_tokens: int,
    overlap_tokens: int,
    embed_client: SentenceTransformerEmbeddingClient,
    orgs: List[Tuple[str, str, str]],
) -> None:
    store = PgVectorStore(_rw_5436_config(database))
    try:
        store.initialize_schema(drop_existing=True)
        store.ensure_fts_index()
        store.seed_organizations(orgs)
        ing_pipeline = DocumentIngestionPipeline(
            embed_client,
            store,
            config=IngestionConfig(
                structure_aware_v2=True,
                embed_max_tokens=256,
                level2_window_tokens=window_tokens,
                prose_overlap_tokens=overlap_tokens,
            ),
        )
        for doc_id, org_id, tier, title, pdf_path in M10_PDF_SPECS:
            ing_pipeline.ingest(
                pdf_path,
                document_id=doc_id,
                org_id=org_id,
                access_level=tier,
                title=title,
                source=f"pdf_sample:{pdf_path.name}",
            )
    finally:
        store.close()


def _evaluate_db(
    *,
    tag: str,
    database: str,
    dataset: EvalDataset,
    manifest: CorpusManifest,
    embed_adapter: _RecordingEmbedderAdapter,
    reranker: CrossEncoderRerankerClient,
    embed_client: SentenceTransformerEmbeddingClient,
    model_load_ms: float,
) -> Dict[str, Any]:
    cfg = _ro_5436_config(database)
    db_target = {"host": EXP6_HOST, "port": EXP6_PORT, "database": database}
    runs_out: Dict[str, Any] = {}

    run_defs = [
        ("stage1_rrf_k20", None, 20),
        ("rerank_rrf_k15_bs8", reranker, 15),
    ]
    with PgVectorStore(cfg) as store:
        for run_key, rr, ck in run_defs:
            adapter = _Stage1Adapter(store, embed_adapter)
            valid_ks = resolve_valid_eval_cutoffs(ck, VALID_K_VALUES)
            ev = RetrievalEvaluator(
                pipeline=embed_adapter,  # type: ignore[arg-type]
                store=adapter,  # type: ignore[arg-type]
                k_values=valid_ks,
                latency_rounds=3,
                latency_limit=5 if rr is not None else 20,
                skip_latency=False,
                model_load_ms=model_load_ms,
                reranker=rr,
                candidate_k=ck if rr is not None else None,
            )
            q_res = ev.evaluate_quality(dataset, manifest)
            s_res = ev.evaluate_security(dataset, manifest, limit=ck)
            assert s_res.all_passed and q_res.all_sanity_checks_passed

            out_dir = OUTPUT_ROOT / f"{tag}_{run_key}"
            report = build_eval_report(
                quality_result=q_res,
                security_result=s_res,
                dataset=dataset,
                manifest=manifest,
                experiment_id=f"exp6-{tag}-{run_key}",
                db_target=db_target,
                extra_metadata={"tag": tag, "run_key": run_key, "candidate_k": ck},
            )
            write_evaluation_artifacts(report, out_dir)
            (out_dir / "evaluation_summary.md").write_text(
                render_markdown_summary(report), encoding="utf-8"
            )
            dup = _compute_duplicate_retrieval_metrics(
                out_dir / "retrieval_details.json", manifest, embed_client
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
            runs_out[run_key] = {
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
                f"[{tag:10s} {run_key:18s}] Rec5={cm['5']['recall']:.4f} Prec5={cm['5']['precision']:.4f} "
                f"MRR5={cm['5']['mrr']:.4f} nDCG5={cm['5']['ndcg']:.4f} Pass5={runs_out[run_key]['passage_hit_at_5']:.4f} "
                f"Dup5={dup['duplicate_retrieval_rate_at_5']:.4f} ({dup['queries_with_overlapping_prose_pair_at_5']}ov) "
                f"rr_p50={runs_out[run_key]['latency_ms']['rerank_p50']} sec={runs_out[run_key]['security_passed']}",
                flush=True,
            )
    return runs_out


def _build_representative_samples(
    all_rows: Dict[str, List[Dict[str, Any]]],
    embed_client: SentenceTransformerEmbeddingClient,
) -> Dict[str, Any]:
    def _pick(tag: str, doc_id: str, needle: str) -> List[Dict[str, Any]]:
        matches = []
        for r in all_rows[tag]:
            if r["document_id"] == doc_id and needle in r["content"]:
                matches.append(
                    {
                        "chunk_index": r["chunk_index"],
                        "wordpiece_tokens": embed_client.count_tokens(r["content"]),
                        "breadcrumb": _extract_breadcrumb(r["content"]),
                        "content": r["content"],
                    }
                )
        return matches

    refund_doc = "c1f4a2e0-8b3d-4c5e-9a11-7d2e3f4a5b01"
    privacy_doc = "a4d9e8b2-1c3f-4a7d-8e22-6c5b4a3d2e02"
    leave_doc = "6bc23c9f-0ac4-40cf-a762-ce6da951e413"

    samples = [
        {
            "sample_id": "SAMPLE-1-PRIVACY-DATA-ACCESS-CROSS-PAGE",
            "document_title": "Data Privacy and Customer Information Policy",
            "section": "3. Data Access (Pages 1-2)",
            "source_pdf": "data/pdf_samples/data_privacy_policy.pdf",
            "note": "Unsplit section is 183 WP (fits w256 intact; splits under w180 cleanly along WordPiece overlap without cutting unrelated sections or losing Pages 1-2 continuity).",
            "variants": {
                tag: _pick(tag, privacy_doc, "3. Data Access")
                for tag in ("exp5_baseline", "w256_ov0", "w180_ov0", "w180_ov50", "w180_ov80", "w180_ov100")
            },
        },
        {
            "sample_id": "SAMPLE-2-REFUND-APPROVED-TRACE-LIST",
            "document_title": "Customer Refund Policy",
            "section": "7. Refund Approved But Not Received (Page 3)",
            "source_pdf": "data/pdf_samples/customer_refund_policy.pdf",
            "note": "Largest M10 PDF section (255 WP). Fits intact inside w256 (1 chunk vs Exp 5's 235-WP split); under w180, ov=0 & ov=50 emit 2 chunks while ov=80 & ov=100 expand to 3 chunks.",
            "variants": {
                tag: _pick(tag, refund_doc, "7. Refund Approved But Not Received")
                for tag in ("exp5_baseline", "w256_ov0", "w180_ov0", "w180_ov50", "w180_ov80", "w180_ov100")
            },
        },
        {
            "sample_id": "SAMPLE-3-REFUND-ELIGIBILITY-BULLETS",
            "document_title": "Customer Refund Policy",
            "section": "2. Refund Eligibility (Page 1)",
            "source_pdf": "data/pdf_samples/customer_refund_policy.pdf",
            "note": "206 WP bulleted eligibility rules + partial-refund paragraph: stays 1 chunk at w256; at w180, overlap=50/80/100 reconnects partial-refund rules to bullet items.",
            "variants": {
                tag: _pick(tag, refund_doc, "2. Refund Eligibility")
                for tag in ("exp5_baseline", "w256_ov0", "w180_ov0", "w180_ov50", "w180_ov80", "w180_ov100")
            },
        },
        {
            "sample_id": "SAMPLE-4-TABLE-NO-OVERLAP-INVARIANT",
            "document_title": "Employee Leave Policy",
            "section": "4. Leave Requests Table (Page 2)",
            "source_pdf": "data/pdf_samples/employee_leave_policy.pdf",
            "note": "Tables never receive sliding overlap across any configuration and preserve complete rows and repeated column headers.",
            "variants": {
                tag: _pick(tag, leave_doc, "Table 2 (Page 2)")
                for tag in ("exp5_baseline", "w256_ov0", "w180_ov0", "w180_ov50", "w180_ov80", "w180_ov100")
            },
        },
    ]

    return {
        "experiment": "Exp 6: PDF Chunk Overlap Optimization (0, 50, 80, 100 WP)",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sample_count": len(samples),
        "samples": samples,
    }


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    embed_client = SentenceTransformerEmbeddingClient(local_files_only=True)
    t0 = time.perf_counter()
    embed_client.load_model()
    load_ms = (time.perf_counter() - t0) * 1000.0
    embed_pipeline = EmbeddingPipeline(client=embed_client)
    embed_adapter = _RecordingEmbedderAdapter(embed_pipeline)

    reranker = CrossEncoderRerankerClient(
        RerankerConfig(local_files_only=True, batch_size=8, length_bucket_batching=True),
        local_files_only=True,
    )
    reranker.load_model()

    # Load frozen M10 manifest (rag_fts_m10_db) & Exp 5 DB (rag_exp5_m10_db) read-only first
    _, old_m10_manifest, _ = _load_db_rows_manifest_and_storage("rag_fts_m10_db")
    raw_m10_dataset, old_m10_manifest = load_and_validate_dataset(
        "eval/datasets/m9_pdf_eval_v1.json", manifest=old_m10_manifest
    )
    exp5_rows, exp5_manifest, exp5_storage = _load_db_rows_manifest_and_storage("rag_exp5_m10_db")
    orgs = _ensure_exp6_database("rag_exp5_m10_db", CONFIG_SPECS[0][1])

    all_rows: Dict[str, List[Dict[str, Any]]] = {"exp5_baseline": exp5_rows}
    configs_out: Dict[str, Any] = {}

    try:
        # 1. Re-evaluate / record Exp 5 baseline with duplicate-rate & storage telemetry cleanly
        exp5_aligned_ds, exp5_align = _realign_dataset(
            dataset=raw_m10_dataset, old_manifest=old_m10_manifest, new_manifest=exp5_manifest
        )
        exp5_dist = _token_and_overlap_stats(exp5_rows, embed_client, configured_overlap=0)
        exp5_runs = _evaluate_db(
            tag="exp5_baseline",
            database="rag_exp5_m10_db",
            dataset=exp5_aligned_ds,
            manifest=exp5_manifest,
            embed_adapter=embed_adapter,
            reranker=reranker,
            embed_client=embed_client,
            model_load_ms=load_ms,
        )
        configs_out["exp5_baseline"] = {
            "database": "rag_exp5_m10_db",
            "description": "Experiment 5 Structure-Aware v2 Baseline (wp_ceiling=235, overlap=0)",
            "level2_window_tokens": 235,
            "prose_overlap_tokens": 0,
            "token_distribution": exp5_dist,
            "storage": exp5_storage,
            "runs": exp5_runs,
            "ground_truth_alignment_count": len(exp5_align),
        }

        # 2. Build, verify, and evaluate all 5 Experiment 6 configs on isolated port-5436 DBs
        for tag, db_name, win_toks, ov_toks, desc in CONFIG_SPECS:
            _ensure_exp6_database("rag_exp5_m10_db", db_name)
            _ingest_exp6_m10(
                database=db_name,
                window_tokens=win_toks,
                overlap_tokens=ov_toks,
                embed_client=embed_client,
                orgs=orgs,
            )
            rows, manifest, storage = _load_db_rows_manifest_and_storage(db_name)
            all_rows[tag] = rows
            dist = _token_and_overlap_stats(rows, embed_client, configured_overlap=ov_toks)
            assert dist["over_256_wp"] == 0, f"{tag} violated <=256 WP limit!"
            aligned_ds, align_audit = _realign_dataset(
                dataset=raw_m10_dataset, old_manifest=old_m10_manifest, new_manifest=manifest
            )
            runs = _evaluate_db(
                tag=tag,
                database=db_name,
                dataset=aligned_ds,
                manifest=manifest,
                embed_adapter=embed_adapter,
                reranker=reranker,
                embed_client=embed_client,
                model_load_ms=load_ms,
            )
            configs_out[tag] = {
                "database": db_name,
                "description": desc,
                "level2_window_tokens": win_toks,
                "prose_overlap_tokens": ov_toks,
                "token_distribution": dist,
                "storage": storage,
                "runs": runs,
                "ground_truth_alignment_count": len(align_audit),
            }

        samples_payload = _build_representative_samples(all_rows, embed_client)
        samples_path = OUTPUT_ROOT / "exp6_representative_samples.json"
        samples_path.write_text(json.dumps(samples_payload, indent=2), encoding="utf-8")

        summary = {
            "experiment": "Exp 6: PDF Chunk Overlap Optimization (Level-2 WordPiece Overlap 0, 50, 80, 100)",
            "level1_baseline": "Experiment 5 (structure_aware_v2=True, rag_exp5_m10_db untouched)",
            "constraints": {
                "max_wordpiece_tokens": 256,
                "overlap_sweep": [0, 50, 80, 100],
                "rrf": {"k_rrf": RRF_K, "dense_weight": RRF_DENSE_WEIGHT, "lexical_weight": RRF_LEXICAL_WEIGHT},
                "reranker": {"variant": "opt_fp32_bs8", "candidate_k": 15, "batch_size": 8, "length_bucket_batching": True},
            },
            "configurations": configs_out,
            "representative_samples_artifact": str(samples_path),
        }
        summary_path = OUTPUT_ROOT / "exp6_pdf_overlap_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved {summary_path} ({summary_path.stat().st_size} bytes) and {samples_path} ({samples_path.stat().st_size} bytes).")
    finally:
        reranker.unload_model()
        embed_client.unload_model()


if __name__ == "__main__":
    main()
