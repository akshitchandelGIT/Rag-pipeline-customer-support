#!/usr/bin/env python3
"""M10 Live Evaluation Runner against isolated M9 ingestion DB (port 5435).

Runs fair paired Baseline (M5 + M6) vs Reranked (M8 RerankingRetriever + internal
CrossEncoderRerankerClient) quality & security evaluations using strict
READ ONLY transactions against 127.0.0.1:5435/rag_ingestion_db.

Never connects to or modifies port 5434 (M7 DB) and never mutates port 5435.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

import psycopg

# Allow running directly as `python scripts/run_m10_evaluation.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.embeddings import EmbeddingPipeline, SentenceTransformerEmbeddingClient
from src.rag.evaluation import (
    EvaluationExecutionError,
    VALID_K_VALUES,
    build_eval_report,
    evaluate_baseline_and_reranked,
    generate_reranking_inspection_report,
    load_and_validate_dataset,
    load_ingestion_corpus_manifest,
    render_markdown_summary,
    serialize_evaluation_summary,
    verify_isolated_ingestion_db,
    verify_isolated_ingestion_db_config,
    write_evaluation_artifacts,
)
from src.rag.ingestion.models import (
    DEFAULT_INGESTION_POSTGRES_DB,
    DEFAULT_INGESTION_POSTGRES_PORT,
)
from src.rag.reranking import CrossEncoderRerankerClient, RerankerConfig
from src.rag.storage import PgVectorStore, StorageConfig

DEFAULT_DATASET_PATH = Path("eval/datasets/m9_pdf_eval_v1.json")
DEFAULT_BASELINE_DIR = Path("eval/reports/m10_baseline")
DEFAULT_RERANKED_DIR = Path("eval/reports/m10_reranked")
EXPECTED_TARGET_PROFILE = "m9_ingestion"
EXPECTED_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def build_readonly_ingestion_storage_config(
    env: Optional[Mapping[str, str]] = None,
) -> StorageConfig:
    """Build and fail-closed verify a READ ONLY StorageConfig for port 5435."""
    source = os.environ if env is None else env
    raw_url = source.get("RAG_INGESTION_DATABASE_URL", "").strip()
    host = source.get("RAG_INGESTION_POSTGRES_HOST", "127.0.0.1").strip() or "127.0.0.1"
    raw_port = source.get(
        "RAG_INGESTION_POSTGRES_PORT", str(DEFAULT_INGESTION_POSTGRES_PORT)
    ).strip()
    database = (
        source.get("RAG_INGESTION_POSTGRES_DB", DEFAULT_INGESTION_POSTGRES_DB).strip()
        or DEFAULT_INGESTION_POSTGRES_DB
    )
    user = source.get("RAG_INGESTION_POSTGRES_USER", "postgres").strip() or "postgres"
    password = source.get("RAG_INGESTION_POSTGRES_PASSWORD", "postgres")

    try:
        port = int(raw_port)
    except ValueError as exc:
        raise EvaluationExecutionError(
            f"Invalid RAG_INGESTION_POSTGRES_PORT={raw_port!r}"
        ) from exc

    if raw_url:
        pre_cfg = StorageConfig(database_url=raw_url)
    else:
        pre_cfg = StorageConfig(
            host=host,
            port=port,
            database=database,
            user=user,
            password=password,
        )

    # Hard fail-closed isolation check before building pool (rejects 5434, 5432, etc.).
    v_host, v_port, v_db = verify_isolated_ingestion_db_config(pre_cfg)

    if raw_url:
        parsed = urlparse(raw_url)
        query_items = dict(parse_qsl(parsed.query, keep_blank_values=True))
        existing_opts = query_items.get("options", "").strip()
        ro_opt = "-c default_transaction_read_only=on"
        if "default_transaction_read_only" not in existing_opts:
            query_items["options"] = f"{existing_opts} {ro_opt}".strip()
        ro_url = urlunparse(parsed._replace(query=urlencode(query_items)))
    else:
        auth = f"{quote(user, safe='')}:{quote(password, safe='')}"
        ro_url = (
            f"postgresql://{auth}@{v_host}:{v_port}/{v_db}"
            f"?options={quote('-c default_transaction_read_only=on', safe='')}"
        )

    ro_cfg = StorageConfig(
        host=v_host,
        port=v_port,
        database=v_db,
        user=user,
        password=password,
        min_connections=1,
        max_connections=4,
        connection_timeout_seconds=10.0,
        database_url=ro_url,
    )
    verify_isolated_ingestion_db_config(ro_cfg)
    return ro_cfg


def capture_ingestion_db_counts(config: StorageConfig) -> Dict[str, Any]:
    """Capture read-only row counts from 127.0.0.1:5435/rag_ingestion_db."""
    verify_isolated_ingestion_db_config(config)
    with psycopg.connect(config.dsn) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY;")
                cur.execute("SHOW transaction_read_only;")
                ro_row = cur.fetchone()
                if not ro_row or str(ro_row[0]).lower() != "on":
                    raise EvaluationExecutionError(
                        f"Expected PostgreSQL transaction_read_only='on', got {ro_row!r}"
                    )

                cur.execute("SELECT id::text, name FROM organizations ORDER BY id;")
                org_labels = {str(r[0]): str(r[1]) for r in cur.fetchall()}

                cur.execute("SELECT count(*) FROM organizations;")
                org_count = int(cur.fetchone()[0])

                cur.execute("SELECT count(*) FROM ingestion_jobs;")
                job_count = int(cur.fetchone()[0])

                cur.execute(
                    "SELECT count(*), count(DISTINCT document_id) "
                    "FROM knowledge_base_articles;"
                )
                kba_row = cur.fetchone()
                chunk_count = int(kba_row[0])
                doc_count = int(kba_row[1])

                cur.execute(
                    """
                    SELECT org_id::text, document_id::text, access_level, count(*)
                    FROM knowledge_base_articles
                    GROUP BY org_id, document_id, access_level
                    ORDER BY org_id, document_id, access_level;
                    """
                )
                breakdown = [
                    {
                        "org_id": r[0],
                        "document_id": r[1],
                        "access_level": r[2],
                        "chunks": int(r[3]),
                    }
                    for r in cur.fetchall()
                ]

    return {
        "organizations": org_count,
        "org_labels": org_labels,
        "ingestion_jobs": job_count,
        "documents": doc_count,
        "chunks": chunk_count,
        "by_document": breakdown,
    }


def _verify_store_session_readonly(store: PgVectorStore) -> None:
    """Prove PgVectorStore pooled transactions enforce PostgreSQL READ ONLY."""
    with store.pool.connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SHOW transaction_read_only;")
                row = cur.fetchone()
                if not row or str(row[0]).lower() != "on":
                    raise EvaluationExecutionError(
                        "Refusing evaluation: PgVectorStore connection is not running in READ ONLY mode"
                    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute M10 Stage 5 Live Retrieval & Reranking Evaluation against M9 DB (5435)."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--baseline-dir", default=str(DEFAULT_BASELINE_DIR))
    parser.add_argument("--reranked-dir", default=str(DEFAULT_RERANKED_DIR))
    parser.add_argument("--baseline-experiment-id", default="m10-baseline-v1")
    parser.add_argument("--reranked-experiment-id", default="m10-reranked-v1")
    parser.add_argument(
        "--skip-write-baseline",
        action="store_true",
        default=False,
        help="Compare against existing baseline_dir without overwriting saved baseline artifacts.",
    )
    parser.add_argument("--target-profile", default=EXPECTED_TARGET_PROFILE)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--latency-rounds", type=int, default=3)
    parser.add_argument("--latency-limit", type=int, default=5)
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        default=False,
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)

    if args.target_profile != EXPECTED_TARGET_PROFILE:
        raise EvaluationExecutionError(
            f"Refusing target_profile={args.target_profile!r}; "
            f"M10 Stage 5 strictly requires {EXPECTED_TARGET_PROFILE!r}"
        )

    # Preflight 1: Build and verify strict READ ONLY M9 ingestion DB config (port 5435).
    ro_config = build_readonly_ingestion_storage_config()
    verified_host, verified_port, verified_db = verify_isolated_ingestion_db(ro_config)
    counts_before = capture_ingestion_db_counts(ro_config)
    print(
        f"[PREFLIGHT] M9 DB verified READ ONLY at {verified_host}:{verified_port}/{verified_db}: "
        f"{counts_before['documents']} docs, {counts_before['chunks']} chunks, "
        f"{counts_before['organizations']} orgs, {counts_before['ingestion_jobs']} jobs"
    )

    # Preflight 2: Load internal CrossEncoder model once per run and verify readiness.
    env_rerank = RerankerConfig.from_env()
    strict_rerank_cfg = RerankerConfig(
        enabled=True,
        default_candidate_k=int(args.candidate_k),
        fallback_on_error=False,
        skip_single_candidate=False,
        model_name=env_rerank.model_name,
        device=env_rerank.device,
        max_length=env_rerank.max_length,
        batch_size=env_rerank.batch_size,
        local_files_only=bool(args.local_files_only),
        max_candidates=env_rerank.max_candidates,
        max_query_chars=env_rerank.max_query_chars,
        max_content_chars=env_rerank.max_content_chars,
        max_concurrent_requests=env_rerank.max_concurrent_requests,
        queue_timeout_seconds=env_rerank.queue_timeout_seconds,
    )
    reranker = CrossEncoderRerankerClient(
        strict_rerank_cfg,
        local_files_only=bool(args.local_files_only),
    )
    t_rr0 = time.perf_counter()
    reranker.load_model()
    rerank_load_ms = (time.perf_counter() - t_rr0) * 1000.0
    if not reranker.health_check() or reranker.model_name != EXPECTED_CROSS_ENCODER_MODEL:
        reranker.unload_model()
        raise EvaluationExecutionError(
            f"Internal CrossEncoderRerankerClient failed readiness verification: "
            f"ready={reranker.health_check()}, model={reranker.model_name!r}"
        )
    print(
        f"[PREFLIGHT] Internal CrossEncoderRerankerClient ready: "
        f"model={reranker.model_name} max_len={reranker.max_length} "
        f"(loaded in {rerank_load_ms:.1f} ms)"
    )

    try:
        # Preflight 3: Load embedding model cleanly & verify offline availability.
        embed_client = SentenceTransformerEmbeddingClient(
            local_files_only=bool(args.local_files_only)
        )
        t_load0 = time.perf_counter()
        embed_client.load_model()
        model_load_ms = (time.perf_counter() - t_load0) * 1000.0
        pipeline = EmbeddingPipeline(client=embed_client)
        print(
            f"[PREFLIGHT] M5 Embedding model ready: {embed_client.model_name} "
            f"({embed_client.dimensions}d, loaded in {model_load_ms:.1f} ms)"
        )

        # Preflight 4: Load live M9 corpus manifest (read-only) & validate dataset against it.
        dataset_path = Path(args.dataset)
        live_manifest = load_ingestion_corpus_manifest(ro_config)
        dataset, manifest = load_and_validate_dataset(
            dataset_path, manifest=live_manifest
        )
        print(
            f"[PREFLIGHT] Dataset validated against live M9 manifest: {dataset_path} "
            f"(version={dataset.dataset_version}, sha256={dataset.dataset_sha256[:12]}..., "
            f"quality={len(dataset.quality_cases)}, security={len(dataset.security_cases)}, "
            f"manifest={len(manifest.documents)} docs/{len(manifest.chunks)} chunks)"
        )

        if args.preflight_only:
            print("[PREFLIGHT] --preflight-only specified; exiting cleanly before evaluation.")
            return 0

        with ExitStack() as stack:
            store = stack.enter_context(PgVectorStore(ro_config))
            _verify_store_session_readonly(store)

            paired = evaluate_baseline_and_reranked(
                dataset=dataset,
                manifest=manifest,
                pipeline=pipeline,
                store=store,
                reranker=reranker,
                k_values=VALID_K_VALUES,
                candidate_k=int(args.candidate_k),
                target_profile=EXPECTED_TARGET_PROFILE,
                latency_rounds=int(args.latency_rounds),
                latency_limit=int(args.latency_limit),
                skip_latency=False,
                model_load_ms=model_load_ms,
                include_security=True,
            )
    finally:
        reranker.unload_model()

    # Verify DB integrity immediately after evaluation.
    counts_after = capture_ingestion_db_counts(ro_config)
    if counts_before != counts_after:
        raise EvaluationExecutionError(
            f"Database counts changed unexpectedly! before={counts_before!r} after={counts_after!r}"
        )
    print(
        f"[DB-SAFETY] Verified port {verified_port} unchanged before/after: "
        f"{counts_after['documents']} docs, {counts_after['chunks']} chunks"
    )

    db_target = {
        "host": verified_host,
        "port": verified_port,
        "database": verified_db,
    }

    baseline_dir = Path(args.baseline_dir)
    reranked_dir = Path(args.reranked_dir)

    baseline_report = build_eval_report(
        quality_result=paired.baseline,
        security_result=paired.security_baseline,
        dataset=dataset,
        manifest=manifest,
        experiment_id=args.baseline_experiment_id,
        db_target=db_target,
    )
    if args.skip_write_baseline:
        baseline_written = {}
    else:
        baseline_written = write_evaluation_artifacts(baseline_report, baseline_dir)
        (baseline_dir / "evaluation_summary.md").write_text(
            render_markdown_summary(baseline_report),
            encoding="utf-8",
        )

    baseline_summary_dict = serialize_evaluation_summary(baseline_report)
    reranked_report = build_eval_report(
        quality_result=paired.reranked,
        security_result=paired.security_reranked,
        dataset=dataset,
        manifest=manifest,
        experiment_id=args.reranked_experiment_id,
        db_target=db_target,
        baseline_summary=baseline_summary_dict,
        extra_metadata={
            "reranker_client_class": type(reranker).__name__,
            "reranker_load_ms": round(rerank_load_ms, 3),
        },
    )
    reranked_written = write_evaluation_artifacts(reranked_report, reranked_dir)
    (reranked_dir / "evaluation_summary.md").write_text(
        render_markdown_summary(reranked_report),
        encoding="utf-8",
    )

    inspection_path = generate_reranking_inspection_report(
        m7_dir=baseline_dir,
        m8_dir=reranked_dir,
        data_dir=None,
        manifest=manifest,
        dataset=dataset,
        security_path=reranked_written["security_report"],
        output_path=reranked_dir / "reranking_inspection.html",
        tenant_labels=counts_before.get("org_labels"),
        report_title="M10 Retrieval & Reranking Inspection Report",
    )

    if baseline_written:
        print(
            "[ARTIFACTS] Baseline written:",
            ", ".join(f"{k}={v}" for k, v in sorted(baseline_written.items())),
        )
    else:
        print(f"[ARTIFACTS] Preserved existing baseline artifacts under {baseline_dir} (skipped write).")
    print(
        "[ARTIFACTS] Reranked written:",
        ", ".join(f"{k}={v}" for k, v in sorted(reranked_written.items())),
        f"reranking_inspection={inspection_path}",
    )

    sec_b_ok = paired.security_baseline is not None and paired.security_baseline.all_passed
    sec_r_ok = paired.security_reranked is not None and paired.security_reranked.all_passed
    qual_ok = (
        paired.baseline.all_sanity_checks_passed
        and paired.reranked.all_sanity_checks_passed
    )
    if not (sec_b_ok and sec_r_ok and qual_ok):
        print(
            f"[GATE-FAIL] sec_baseline={sec_b_ok}, sec_reranked={sec_r_ok}, quality_sanity={qual_ok}",
            file=sys.stderr,
        )
        return 1

    print("[GATE-PASS] All security checks and runtime sanity checks passed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
