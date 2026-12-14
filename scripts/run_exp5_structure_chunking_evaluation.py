#!/usr/bin/env python3
"""Experiment 5 Evaluation Runner: Structure-Aware Chunking (Overlap=0, <=256 WP).

Creates isolated databases rag_exp5_m7_db and rag_exp5_m10_db on port 5436 only
(leaving 5434, 5435, and 5436/rag_fts_m7_db & rag_fts_m10_db untouched), ingests
Level-1 structure-aware Markdown & PDF chunks verified <= 256 actual WordPiece tokens,
deterministically re-aligns ground truth via passage/body evidence without altering
frozen datasets, and runs Before vs. After evaluation across:
  - Stage-1 RRF (k_rrf=20, 1:1, limit=20)
  - Stage-2 RRF + CrossEncoderRerankerClient (opt_fp32_bs8) at k=15 and k=20

Writes summary + compact representative chunk samples to eval/reports/exp5_structure_chunking/.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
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

from src.rag.chunking import chunk_document
from src.rag.chunking.models import (
    DocumentChunk,
    compute_content_hash,
    estimate_tokens,
    generate_chunk_id,
)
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
    load_corpus_manifest,
    render_markdown_summary,
    resolve_valid_eval_cutoffs,
    validate_dataset_against_manifest,
    write_evaluation_artifacts,
)
from src.rag.ingestion import (
    DocumentIngestionPipeline,
    IngestionConfig,
    ensure_chunks_within_token_budget,
)
from src.rag.reranking import CrossEncoderRerankerClient, RerankerConfig
from src.rag.storage import PgVectorStore, StorageConfig

EXP5_HOST = "127.0.0.1"
EXP5_PORT = 5436
OUTPUT_ROOT = Path("eval/reports/exp5_structure_chunking")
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


def _rw_5436_config(database: str) -> StorageConfig:
    return StorageConfig(
        host=EXP5_HOST,
        port=EXP5_PORT,
        database=database,
        user="postgres",
        password="postgres",
        min_connections=1,
        max_connections=4,
        connection_timeout_seconds=10.0,
    )


def _ro_5436_config(database: str) -> StorageConfig:
    ro_url = (
        f"postgresql://postgres:postgres@{EXP5_HOST}:{EXP5_PORT}/{database}"
        f"?options={quote('-c default_transaction_read_only=on', safe='')}"
    )
    return StorageConfig(
        host=EXP5_HOST,
        port=EXP5_PORT,
        database=database,
        user="postgres",
        password="postgres",
        min_connections=1,
        max_connections=4,
        connection_timeout_seconds=10.0,
        database_url=ro_url,
    )


def _ensure_exp5_database(source_db: str, target_db: str) -> List[Tuple[str, str, str]]:
    """Create isolated target DB on port 5436 and read seed organizations from source_db."""
    with psycopg.connect(
        f"postgresql://postgres:postgres@{EXP5_HOST}:{EXP5_PORT}/postgres",
        autocommit=True,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (target_db,))
            if cur.fetchone() is None:
                cur.execute(
                    sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db))
                )
    with psycopg.connect(_ro_5436_config(target_db).dsn) as _:
        pass
    with psycopg.connect(_rw_5436_config(target_db).dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto;")
            # Mirror M9 ingestion schema expectation (app_user role exists on container)
            cur.execute(
                "DO $$ BEGIN "
                "IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'app_user') THEN "
                "CREATE ROLE app_user NOLOGIN; END IF; END $$;"
            )

    with psycopg.connect(_ro_5436_config(source_db).dsn) as sconn:
        with sconn.cursor() as cur:
            cur.execute("SELECT id, name, slug FROM organizations ORDER BY id;")
            orgs = [
                (str(r[0]), str(r[1]), str(r[2]))
                for r in cur.fetchall()
                if uuid.UUID(str(r[0])).version == 4
            ]
    return orgs


def _load_db_rows_and_manifest(
    config: StorageConfig,
) -> Tuple[List[Dict[str, Any]], CorpusManifest]:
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
    return rows, build_corpus_manifest_from_rows(rows)


def _token_stats(
    rows: Sequence[Dict[str, Any]], embed_client: SentenceTransformerEmbeddingClient
) -> Dict[str, Any]:
    toks = sorted(embed_client.count_tokens(str(r["content"])) for r in rows)
    n = len(toks)
    def _pct(p: float) -> float:
        rank = (p / 100.0) * (n - 1)
        lo = int(rank)
        hi = min(lo + 1, n - 1)
        return round(toks[lo] + (rank - lo) * (toks[hi] - toks[lo]), 1)

    return {
        "chunk_count": n,
        "min_wp": toks[0] if toks else 0,
        "mean_wp": round(statistics.mean(toks), 1) if toks else 0.0,
        "p50_wp": _pct(50.0) if toks else 0.0,
        "p95_wp": _pct(95.0) if toks else 0.0,
        "max_wp": toks[-1] if toks else 0,
        "under_60_wp": sum(1 for t in toks if t < 60),
        "over_256_wp": sum(1 for t in toks if t > 256),
        "overlap_tokens": 0,
    }


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _strip_chunk_header(text: str) -> str:
    body = text
    lines = body.split("\n\n", 1)
    if len(lines) == 2 and lines[0].startswith("[Document: "):
        body = lines[1]
    body = re.sub(r"^\[Continuation:[^\n]+\]\s*", "", body.strip())
    return body.strip()


def _word_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _realign_dataset(
    *,
    dataset: EvalDataset,
    old_manifest: CorpusManifest,
    new_manifest: CorpusManifest,
) -> Tuple[EvalDataset, List[Dict[str, Any]]]:
    """Deterministically re-align expected chunks via passage & original-chunk evidence."""
    new_by_doc: Dict[str, List[Any]] = {}
    for meta in new_manifest.chunks.values():
        new_by_doc.setdefault(meta.document_id, []).append(meta)
    for lst in new_by_doc.values():
        lst.sort(key=lambda m: m.chunk_index)

    aligned_cases: List[EvalCase] = []
    alignment_audit: List[Dict[str, Any]] = []

    for qc in dataset.quality_cases:
        norm_passages = [_norm_ws(p) for p in qc.expected_passages if p.strip()]
        # Map (doc_id, new_chunk_index) -> grade (strictly 1-to-1 per old ExpectedChunkRef)
        matched: Dict[Tuple[str, int], int] = {}

        for exp_ref in qc.expected_chunks:
            old_meta = old_manifest.chunks[(exp_ref.document_id, exp_ref.chunk_index)]
            old_is_table = "Type: table" in old_meta.content or "|---" in old_meta.content
            old_body = _strip_chunk_header(old_meta.content)
            old_norm = _norm_ws(old_body)
            old_words = _word_tokens(old_body)
            candidates = new_by_doc.get(exp_ref.document_id, [])

            # Which expected_passages actually belonged to THIS specific old chunk?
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
        corpus_name=f"{dataset.corpus_name}_exp5_aligned",
        chunking_version="exp5-structure-aware-v1",
        created_at=dataset.created_at,
        description=dataset.description + " (Exp 5 aligned in-memory copy)",
        dataset_sha256=dataset.dataset_sha256,
        quality_cases=tuple(aligned_cases),
        security_cases=dataset.security_cases,
    )
    return aligned_ds, alignment_audit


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
    def __init__(self, store: PgVectorStore, embedder: _RecordingEmbedderAdapter, mode: str) -> None:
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


def _ingest_exp5_m7(
    embed_client: SentenceTransformerEmbeddingClient,
    embed_pipeline: EmbeddingPipeline,
    orgs: List[Tuple[str, str, str]],
) -> None:
    db = "rag_exp5_m7_db"
    store = PgVectorStore(_rw_5436_config(db))
    try:
        store.initialize_schema(drop_existing=True)
        store.ensure_fts_index()
        store.seed_organizations(orgs)
        for md_path in sorted(Path("data/raw").rglob("*.md")):
            chunks = chunk_document(
                md_path.read_text(encoding="utf-8"),
                ceiling_tokens=235,
                zone2_threshold=235,
                token_counter=embed_client.count_tokens,
                coalesce_small_h3=True,
                small_h3_min_tokens=80,
            )
            chunks = ensure_chunks_within_token_budget(chunks, embed_client, max_tokens=256)
            reindexed = [
                replace(
                    c,
                    chunk_id=generate_chunk_id(),
                    chunk_index=idx,
                    token_count_est=estimate_tokens(c.content),
                    content_hash=compute_content_hash(c.content),
                )
                for idx, c in enumerate(chunks)
            ]
            for c in reindexed:
                assert embed_client.count_tokens(c.content) <= 256
            embedded = embed_pipeline.embed_chunks(reindexed)
            store.replace_document_chunks(
                document_id=reindexed[0].document_id,
                org_id=reindexed[0].org_id,
                chunks=embedded,
            )
    finally:
        store.close()


def _ingest_exp5_m10(
    embed_client: SentenceTransformerEmbeddingClient,
    embed_pipeline: EmbeddingPipeline,
    orgs: List[Tuple[str, str, str]],
) -> None:
    db = "rag_exp5_m10_db"
    store = PgVectorStore(_rw_5436_config(db))
    try:
        store.initialize_schema(drop_existing=True)
        store.ensure_fts_index()
        store.seed_organizations(orgs)
        ing_pipeline = DocumentIngestionPipeline(
            embed_client,
            store,
            config=IngestionConfig(structure_aware_v2=True, embed_max_tokens=256),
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


def _run_eval_suite(
    *,
    tag: str,
    database: str,
    dataset: EvalDataset,
    manifest: CorpusManifest,
    embed_adapter: _RecordingEmbedderAdapter,
    reranker: CrossEncoderRerankerClient,
    model_load_ms: float,
) -> Dict[str, Any]:
    cfg = _ro_5436_config(database)
    db_target = {"host": EXP5_HOST, "port": EXP5_PORT, "database": database}
    runs_out: Dict[str, Any] = {}

    configs = [
        ("stage1_rrf_k20", "rrf", None, 20),
        ("rerank_rrf_k15_bs8", "rrf", reranker, 15),
        ("rerank_rrf_k20_bs8", "rrf", reranker, 20),
    ]

    with PgVectorStore(cfg) as store:
        for run_key, mode, rr, ck in configs:
            adapter = _Stage1Adapter(store, embed_adapter, mode)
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
                experiment_id=f"exp5-{tag}-{run_key}",
                db_target=db_target,
                extra_metadata={"tag": tag, "run_key": run_key, "candidate_k": ck},
            )
            write_evaluation_artifacts(report, out_dir)
            (out_dir / "evaluation_summary.md").write_text(
                render_markdown_summary(report), encoding="utf-8"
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
                f"[{tag} {run_key}] HR1={cm['1']['hit_rate']:.4f} HR5={cm['5']['hit_rate']:.4f} "
                f"Rec5={cm['5']['recall']:.4f} MRR5={cm['5']['mrr']:.4f} nDCG5={cm['5']['ndcg']:.4f} "
                f"Pass5={runs_out[run_key]['passage_hit_at_5']:.4f} weak={len(runs_out[run_key]['weak_cases'])}:{runs_out[run_key]['weak_cases']} "
                f"sec={runs_out[run_key]['security_passed']}",
                flush=True,
            )
    return runs_out


def _curate_representative_samples(
    *,
    m7_old: List[Dict[str, Any]],
    m7_new: List[Dict[str, Any]],
    m10_old: List[Dict[str, Any]],
    m10_new: List[Dict[str, Any]],
    embed_client: SentenceTransformerEmbeddingClient,
) -> List[Dict[str, Any]]:
    def _pack(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for r in rows:
            bc = r["content"].split("\n\n", 1)[0] if "\n\n" in r["content"] else ""
            out.append(
                {
                    "chunk_index": int(r["chunk_index"]),
                    "wordpiece_tokens": embed_client.count_tokens(r["content"]),
                    "breadcrumb": bc,
                    "content": r["content"],
                }
            )
        return out

    # 1. Markdown small H3 sibling coalescing: org_a Password Reset Troubleshooting
    m7_pwd_doc = "9d1e6b47-2a3c-4f8e-b5d0-6c7a1e9f4b28"
    s1_old = [r for r in m7_old if r["document_id"] == m7_pwd_doc and 5 <= r["chunk_index"] <= 8]
    s1_new = [
        r for r in m7_new
        if r["document_id"] == m7_pwd_doc and "Troubleshooting" in r["content"]
    ]

    # 2. Markdown list + lead-in atomicity: VertexFlow Refund Conditions & Exclusions
    m7_ref_doc = "8e3c7b1a-5d9f-4c2e-a6b8-3f1d0e9c5a72"
    s2_old = [r for r in m7_old if r["document_id"] == m7_ref_doc and r["chunk_index"] == 5]
    s2_new = [
        r for r in m7_new
        if r["document_id"] == m7_ref_doc and "Conditions and Exclusions" in r["content"]
    ]

    # 3. PDF cross-page continuity (M10-ORGA-011): Data Privacy Section 3 Pages 1-2
    m10_priv_doc = "a4d9e8b2-1c3f-4a7d-8e22-6c5b4a3d2e02"
    s3_old = [r for r in m10_old if r["document_id"] == m10_priv_doc and r["chunk_index"] in (5, 6)]
    s3_new = [
        r for r in m10_new
        if r["document_id"] == m10_priv_doc and "3. Data Access" in r["content"]
    ]

    # 4. PDF heading-only orphan stub elimination & doc-header folding: Order Cancellation Policy
    m10_ord_doc = "ee1e2aba-2016-489b-b3e4-a992478c4413"
    s4_old = [r for r in m10_old if r["document_id"] == m10_ord_doc and r["chunk_index"] in (0, 1, 2, 6, 7)]
    s4_new = [
        r for r in m10_new
        if r["document_id"] == m10_ord_doc
        and any(k in r["content"] for k in ("1. Overview", "2. Order Status Definitions", "4. Cancellation After Dispatch"))
    ]

    # 5. PDF multi-page / header-preserved table integrity: Customer Refund Policy Table 3 (Page 2-3)
    m10_ref_doc = "c1f4a2e0-8b3d-4c5e-9a11-7d2e3f4a5b01"
    s5_old = [r for r in m10_old if r["document_id"] == m10_ref_doc and r["chunk_index"] in (9, 10, 11, 14)]
    s5_new = [
        r for r in m10_new
        if r["document_id"] == m10_ref_doc
        and any(k in r["content"] for k in ("5.1 Submitting a request", "Table: 5.2 Approval levels", "Table 3 (Page 2)"))
    ]

    return [
        {
            "example_id": "SAMPLE-1-MD-H3-COALESCING",
            "category": "headings_and_short_sections",
            "corpus": "M7 Markdown",
            "document_title": "Password Reset and Account Recovery (Nexora Cloud)",
            "document_id": m7_pwd_doc,
            "source_context": "data/raw/org_a/public/org_a_public_002.md — ## Troubleshooting > 4 small ### H3 subsections (38–61 WP tokens each)",
            "what_changed": "Coalesced adjacent small H3 siblings under the same ## Troubleshooting parent into 2 coherent chunks (60–106 WP) while preserving all ### H3 headings and H2 isolation.",
            "before_chunks": _pack(s1_old),
            "after_chunks": _pack(s1_new),
        },
        {
            "example_id": "SAMPLE-2-MD-LIST-ATOMICITY",
            "category": "paragraphs_and_lists",
            "corpus": "M7 Markdown",
            "document_title": "Refund Eligibility and Approval Policy (VertexFlow)",
            "document_id": m7_ref_doc,
            "source_context": "data/raw/org_b/public/org_b_public_002.md — ## Conditions and Exclusions lead-in ':' + 5 bullet items",
            "what_changed": "Detected contiguous list block atomically and preserved lead-in sentence pairing under WordPiece budget verification (109 WP, <= 256).",
            "before_chunks": _pack(s2_old),
            "after_chunks": _pack(s2_new),
        },
        {
            "example_id": "SAMPLE-3-PDF-CROSS-PAGE-CONTINUITY",
            "category": "pdf_cross_page_continuity",
            "corpus": "M10 PDF",
            "document_title": "Data Privacy and Customer Information Policy",
            "document_id": m10_priv_doc,
            "source_context": "data/pdf_samples/data_privacy_policy.pdf — Section 3. Data Access spanning Page 1 bottom ('...are subject to') to Page 2 top ('disciplinary action...') [Query M10-ORGA-011]",
            "what_changed": "Removed artificial page-break split and healed broken mid-sentence boundary into one 183-WP chunk with clean (Pages 1-2) provenance, eliminating the 28-WP orphan chunk.",
            "before_chunks": _pack(s3_old),
            "after_chunks": _pack(s3_new),
        },
        {
            "example_id": "SAMPLE-4-PDF-ORPHAN-HEADING-AND-META-FOLDING",
            "category": "pdf_headings_and_fragments",
            "corpus": "M10 PDF",
            "document_title": "Order Cancellation Policy",
            "document_id": m10_ord_doc,
            "source_context": "data/pdf_samples/order_cancellation_policy.pdf — Opening Owner/Version header (35 WP), pre-table stub '2. Order Status Definitions' (23 WP), and Page 1→2 orphaned heading '4. Cancellation After Dispatch' (23 WP)",
            "what_changed": "Folded doc metadata into Section 1, omitted empty pre-table heading stub (preserved on table breadcrumb), and kept Section 4 heading attached to its Page 2 body.",
            "before_chunks": _pack(s4_old),
            "after_chunks": _pack(s4_new),
        },
        {
            "example_id": "SAMPLE-5-PDF-TABLES-AND-HIERARCHY",
            "category": "tables_and_hierarchy",
            "corpus": "M10 PDF",
            "document_title": "Customer Refund Policy",
            "document_id": m10_ref_doc,
            "source_context": "data/pdf_samples/customer_refund_policy.pdf — Section 5.1/5.2 approval hierarchy, 5.2 Approval levels table, and stitched Page 2-3 Refund Processing Time table",
            "what_changed": "Preserved hierarchical 5. > 5.1 / 5.2 headings, removed redundant 24-WP pre-table heading stub before tbl-002, and kept complete table rows, column headers, and multi-page (Page 2-3) table integrity <= 256 WP.",
            "before_chunks": _pack(s5_old),
            "after_chunks": _pack(s5_new),
        },
    ]


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    embed_client = SentenceTransformerEmbeddingClient(local_files_only=True)
    t_emb = time.perf_counter()
    embed_client.load_model()
    model_load_ms = (time.perf_counter() - t_emb) * 1000.0
    embed_pipeline = EmbeddingPipeline(client=embed_client)
    embed_adapter = _RecordingEmbedderAdapter(embed_pipeline)

    m7_orgs = _ensure_exp5_database("rag_fts_m7_db", "rag_exp5_m7_db")
    m10_orgs = _ensure_exp5_database("rag_fts_m10_db", "rag_exp5_m10_db")

    _ingest_exp5_m7(embed_client, embed_pipeline, m7_orgs)
    _ingest_exp5_m10(embed_client, embed_pipeline, m10_orgs)

    m7_old_rows, _ = _load_db_rows_and_manifest(_ro_5436_config("rag_fts_m7_db"))
    m7_old_manifest = load_corpus_manifest(Path("data/raw"))
    m7_new_rows, m7_new_manifest = _load_db_rows_and_manifest(_ro_5436_config("rag_exp5_m7_db"))
    m10_old_rows, m10_old_manifest = _load_db_rows_and_manifest(_ro_5436_config("rag_fts_m10_db"))
    m10_new_rows, m10_new_manifest = _load_db_rows_and_manifest(_ro_5436_config("rag_exp5_m10_db"))

    m7_ds_old, _ = load_and_validate_dataset(
        Path("eval/datasets/kb_eval_v1.json"), manifest=m7_old_manifest
    )
    m7_ds_new, m7_align = _realign_dataset(
        dataset=m7_ds_old, old_manifest=m7_old_manifest, new_manifest=m7_new_manifest
    )
    validate_dataset_against_manifest(m7_ds_new, m7_new_manifest)
    m10_ds_old, _ = load_and_validate_dataset(
        Path("eval/datasets/m9_pdf_eval_v1.json"), manifest=m10_old_manifest
    )
    m10_ds_new, m10_align = _realign_dataset(
        dataset=m10_ds_old, old_manifest=m10_old_manifest, new_manifest=m10_new_manifest
    )
    validate_dataset_against_manifest(m10_ds_new, m10_new_manifest)

    reranker = CrossEncoderRerankerClient(
        RerankerConfig(
            local_files_only=True,
            batch_size=8,
            length_bucket_batching=True,
            dynamic_quantization=False,
        ),
        local_files_only=True,
    )
    reranker.load_model()

    try:
        m7_before = _run_eval_suite(
            tag="m7_before",
            database="rag_fts_m7_db",
            dataset=m7_ds_old,
            manifest=m7_old_manifest,
            embed_adapter=embed_adapter,
            reranker=reranker,
            model_load_ms=model_load_ms,
        )
        m7_after = _run_eval_suite(
            tag="m7_after",
            database="rag_exp5_m7_db",
            dataset=m7_ds_new,
            manifest=m7_new_manifest,
            embed_adapter=embed_adapter,
            reranker=reranker,
            model_load_ms=model_load_ms,
        )
        m10_before = _run_eval_suite(
            tag="m10_before",
            database="rag_fts_m10_db",
            dataset=m10_ds_old,
            manifest=m10_old_manifest,
            embed_adapter=embed_adapter,
            reranker=reranker,
            model_load_ms=model_load_ms,
        )
        m10_after = _run_eval_suite(
            tag="m10_after",
            database="rag_exp5_m10_db",
            dataset=m10_ds_new,
            manifest=m10_new_manifest,
            embed_adapter=embed_adapter,
            reranker=reranker,
            model_load_ms=model_load_ms,
        )
    finally:
        reranker.unload_model()

    samples = _curate_representative_samples(
        m7_old=m7_old_rows,
        m7_new=m7_new_rows,
        m10_old=m10_old_rows,
        m10_new=m10_new_rows,
        embed_client=embed_client,
    )
    samples_payload = {
        "experiment": "Exp 5: Structure-Aware Chunking (overlap=0, <=256 WordPiece tokens)",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sample_count": len(samples),
        "samples": samples,
    }
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    samples_path = OUTPUT_ROOT / "exp5_representative_samples.json"
    samples_path.write_text(json.dumps(samples_payload, indent=2) + "\n", encoding="utf-8")

    summary = {
        "experiment": "Exp 5: Structure-Aware Chunking",
        "constraints": {
            "overlap_tokens": 0,
            "max_wordpiece_tokens": 256,
            "rrf": {"k_rrf": RRF_K, "dense_weight": RRF_DENSE_WEIGHT, "lexical_weight": RRF_LEXICAL_WEIGHT},
            "reranker": {"variant": "opt_fp32_bs8", "batch_size": 8, "length_bucket_batching": True, "dynamic_quantization": False},
        },
        "corpora": {
            "m7": {
                "before_db": "rag_fts_m7_db",
                "after_db": "rag_exp5_m7_db",
                "queries": len(m7_ds_new.quality_cases),
                "security_checks": len(m7_ds_new.security_cases),
                "token_distribution_before": _token_stats(m7_old_rows, embed_client),
                "token_distribution_after": _token_stats(m7_new_rows, embed_client),
                "before_metrics": m7_before,
                "after_metrics": m7_after,
                "ground_truth_realignment": m7_align,
            },
            "m10": {
                "before_db": "rag_fts_m10_db",
                "after_db": "rag_exp5_m10_db",
                "queries": len(m10_ds_new.quality_cases),
                "security_checks": len(m10_ds_new.security_cases),
                "token_distribution_before": _token_stats(m10_old_rows, embed_client),
                "token_distribution_after": _token_stats(m10_new_rows, embed_client),
                "before_metrics": m10_before,
                "after_metrics": m10_after,
                "ground_truth_realignment": m10_align,
            },
        },
        "representative_samples_artifact": str(samples_path),
    }
    summary_path = OUTPUT_ROOT / "exp5_structure_chunking_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    embed_client.unload_model()
    print(f"Wrote Exp 5 summary to {summary_path} and samples to {samples_path}")


if __name__ == "__main__":
    main()
