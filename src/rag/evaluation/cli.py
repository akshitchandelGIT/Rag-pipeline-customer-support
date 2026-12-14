"""CLI entry point for reproducible M7 quality and security evaluation.

Stage 7 deliverable grounded in:
- docs/specs/SPEC-07-retrieval-evaluation.md (§2.3, §8.2, FR-09, FR-10)
- docs/plans/07-retrieval-evaluation-plan.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Optional, Sequence

from src.rag.chunking import chunk_document
from src.rag.embeddings import EmbeddingPipeline, SentenceTransformerEmbeddingClient
from src.rag.embeddings.models import EmbeddingError
from src.rag.reranking import (
    BaseRerankerClient,
    CrossEncoderRerankerClient,
    RerankerConfig,
    RerankerError,
)
from src.rag.storage import PgVectorStore, StorageConfig, StorageError

from src.rag.evaluation.dataset import load_and_validate_dataset
from src.rag.evaluation.exceptions import (
    DatasetValidationError,
    EvaluationError,
    EvaluationExecutionError,
)
from src.rag.evaluation.models import (
    EvalReport,
    QualityEvaluationResult,
    QueryEmbeddingProtocol,
    RetrievalStoreProtocol,
    SecurityEvaluationResult,
)
from src.rag.evaluation.reporter import (
    build_eval_report,
    regenerate_reports_from_artifacts,
    render_markdown_summary,
    serialize_evaluation_summary,
    write_evaluation_artifacts,
)
from src.rag.evaluation.runner import (
    RetrievalEvaluator,
    verify_isolated_eval_db,
)

DEFAULT_DATASET_PATH = "eval/datasets/kb_eval_v1.json"
DEFAULT_DATA_DIR = "data/raw"


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser matching SPEC-07 §8.2 and Stage 7 reproducibility."""
    parser = argparse.ArgumentParser(
        prog="python -m src.rag.evaluation.cli",
        description=(
            "Run M7 retrieval quality/security evaluation and generate reproducible "
            "JSON, CSV, HTML, and Markdown artifacts."
        ),
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_PATH,
        help=f"Path to evaluation dataset JSON (default: {DEFAULT_DATASET_PATH}).",
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help=f"Path to raw corpus Markdown directory (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "quality", "security"),
        default="all",
        help="Evaluation suite to execute (default: all).",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        default=False,
        help=(
            "Explicitly chunk, embed, seed v4 orgs, and replace corpus docs in the "
            "verified isolated DB (refuses if DB isolation cannot be verified)."
        ),
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        default=False,
        help="Validate dataset and corpus manifest offline without DB or model calls.",
    )
    parser.add_argument(
        "--from-artifacts-dir",
        default=None,
        help=(
            "Regenerate reports strictly offline from saved JSON artifacts without "
            "touching DB or embedding models (cannot be combined with --ingest)."
        ),
    )
    parser.add_argument(
        "--skip-latency",
        action="store_true",
        default=False,
        help="Skip multi-round latency benchmarking pass.",
    )
    parser.add_argument(
        "--latency-rounds",
        type=int,
        default=3,
        help="Number of warm latency rounds at limit=5 (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory where evaluation_summary.json, per_query_results.csv, "
            "retrieval_details.json, security_report.json, and evaluation_report.html are saved."
        ),
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional file path to write evaluation_summary JSON.",
    )
    parser.add_argument(
        "--output-md",
        default=None,
        help="Optional file path to write Markdown summary report.",
    )
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict HuggingFace/SentenceTransformers weight loading to local cache (default: True).",
    )
    parser.add_argument(
        "--experiment-id",
        default=None,
        help="Optional deterministic experiment identifier for report metadata.",
    )
    parser.add_argument(
        "--latency-limit",
        type=int,
        default=5,
        help="Top-K retrieval limit used during latency benchmarking rounds (default: 5).",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        default=False,
        help="Enable Stage-2 cross-encoder reranking over Stage-1 candidate pool.",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="Stage-1 candidate pool size when --rerank is enabled (default: 20).",
    )
    parser.add_argument(
        "--compare-baseline",
        default=None,
        help="Path to frozen M7 evaluation_summary.json for delta & @20 invariant comparison.",
    )
    return parser


def _load_baseline_summary(path_str: str) -> Dict[str, Any]:
    """Load and validate a baseline evaluation_summary.json file fail-closed."""
    path = Path(path_str)
    if not path.is_file():
        raise EvaluationExecutionError(
            f"--compare-baseline file not found: '{path}'"
        )
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationExecutionError(
            f"Failed reading --compare-baseline '{path}': {exc}"
        ) from exc
    if not isinstance(parsed, dict) or "overall_metrics" not in parsed:
        raise EvaluationExecutionError(
            f"Invalid --compare-baseline JSON structure in '{path}': missing 'overall_metrics'"
        )
    return parsed


def _build_strict_reranker_client(
    *,
    local_files_only: bool = True,
) -> CrossEncoderRerankerClient:
    """Build strict fail-closed internal CrossEncoderRerankerClient and load weights once."""
    env_cfg = RerankerConfig.from_env()
    strict_cfg = RerankerConfig(
        enabled=True,
        default_candidate_k=env_cfg.default_candidate_k,
        fallback_on_error=False,
        skip_single_candidate=env_cfg.skip_single_candidate,
        model_name=env_cfg.model_name,
        device=env_cfg.device,
        max_length=env_cfg.max_length,
        batch_size=env_cfg.batch_size,
        local_files_only=local_files_only,
        max_candidates=env_cfg.max_candidates,
        max_query_chars=env_cfg.max_query_chars,
        max_content_chars=env_cfg.max_content_chars,
        max_concurrent_requests=env_cfg.max_concurrent_requests,
        queue_timeout_seconds=env_cfg.queue_timeout_seconds,
        length_bucket_batching=env_cfg.length_bucket_batching,
        dynamic_quantization=env_cfg.dynamic_quantization,
    )
    client = CrossEncoderRerankerClient(strict_cfg, local_files_only=local_files_only)
    client.load_model()
    return client


def _ingest_isolated_corpus(
    *,
    config: StorageConfig,
    data_dir: Path,
    client: SentenceTransformerEmbeddingClient,
    pipeline: EmbeddingPipeline,
) -> int:
    """Safely seed v4 orgs and replace ONLY data_dir documents after DB isolation proof."""
    verify_isolated_eval_db(config)

    md_files = sorted(p for p in data_dir.rglob("*.md") if p.is_file())
    if not md_files:
        raise DatasetValidationError(
            f"No Markdown (*.md) files found under '{data_dir}' for --ingest"
        )

    all_chunks = []
    for md_file in md_files:
        all_chunks.extend(chunk_document(md_file.read_text(encoding="utf-8")))

    try:
        embedded_chunks = pipeline.embed_chunks(all_chunks)
    except EmbeddingError as exc:
        raise EvaluationExecutionError(f"Failed embedding corpus during --ingest: {exc}") from exc

    by_doc = {}
    for ec in embedded_chunks:
        by_doc.setdefault((ec.document_id, ec.org_id), []).append(ec)

    org_names = {
        "11111111-1111-4111-8111-111111111111": ("Nexora Cloud", "nexora-cloud"),
        "22222222-2222-4222-8222-222222222222": (
            "VertexFlow Solutions",
            "vertexflow-solutions",
        ),
    }
    orgs_to_seed = [
        (org_id, *org_names.get(org_id, (f"Eval Org {org_id[:8]}", f"eval-{org_id[:8]}")))
        for org_id in sorted({ec.org_id for ec in embedded_chunks})
    ]

    try:
        with PgVectorStore(config) as store:
            store.seed_organizations(orgs_to_seed)
            replaced = 0
            for (doc_id, org_id), doc_chunks in sorted(by_doc.items()):
                replaced += store.replace_document_chunks(doc_id, org_id, doc_chunks)
            return replaced
    except StorageError as exc:
        raise EvaluationExecutionError(f"Corpus --ingest failed against isolated DB: {exc}") from exc


def _security_gate_passed(
    mode: str,
    quality_result: Optional[QualityEvaluationResult],
    security_result: Optional[SecurityEvaluationResult],
) -> bool:
    """Evaluate hard-gate pass status across executed modes."""
    q_ok = (
        quality_result.all_sanity_checks_passed
        if quality_result is not None
        else True
    )
    sec_ok = (
        security_result.all_passed
        if security_result is not None
        else True
    )
    if mode == "quality":
        return q_ok
    if mode == "security":
        return sec_ok
    return q_ok and sec_ok


def run_cli(
    argv: Optional[Sequence[str]] = None,
    *,
    config_factory: Optional[Callable[[], StorageConfig]] = None,
    pipeline_factory: Optional[Callable[[bool], Tuple[QueryEmbeddingProtocol, Optional[float]]]] = None,
    store_factory: Optional[Callable[[StorageConfig], RetrievalStoreProtocol]] = None,
    db_verifier: Optional[Callable[[StorageConfig], Tuple[str, int, str]]] = None,
    reranker_factory: Optional[Callable[[], BaseRerankerClient]] = None,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    """Execute M7 CLI workflow and return SPEC-07 exit code (0=pass, 1=sec fail, 2=error)."""
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    parser = build_arg_parser()

    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) and exc.code != 0 else 2

    try:
        if args.from_artifacts_dir is not None:
            if args.ingest or args.validate_only:
                raise EvaluationExecutionError(
                    "--from-artifacts-dir cannot be combined with --ingest or --validate-only"
                )
            written = regenerate_reports_from_artifacts(
                args.from_artifacts_dir,
                output_dir=args.output_dir or args.from_artifacts_dir,
            )
            print(
                "Regenerated offline artifacts: "
                + ", ".join(f"{k}={v}" for k, v in sorted(written.items())),
                file=out_stream,
            )
            return 0

        dataset_path = Path(args.dataset)
        data_dir = Path(args.data_dir)
        dataset, manifest = load_and_validate_dataset(dataset_path, data_dir=data_dir)

        if args.validate_only:
            if args.ingest:
                raise EvaluationExecutionError(
                    "--validate-only cannot be combined with --ingest"
                )
            print(
                f"Validation PASSED: {len(dataset.quality_cases)} quality cases, "
                f"{len(dataset.security_cases)} security cases, "
                f"{len(manifest.documents)} docs / {len(manifest.chunks)} chunks "
                f"(sha256={dataset.dataset_sha256}).",
                file=out_stream,
            )
            return 0

        baseline_summary: Optional[Dict[str, Any]] = (
            _load_baseline_summary(args.compare_baseline)
            if args.compare_baseline is not None
            else None
        )

        cfg = config_factory() if config_factory is not None else StorageConfig.from_env()
        verify_fn = db_verifier if db_verifier is not None else verify_isolated_eval_db
        verified_host, verified_port, verified_db = verify_fn(cfg)

        reranker_obj: Optional[BaseRerankerClient] = None
        resolved_candidate_k: Optional[int] = args.candidate_k
        if args.rerank:
            if reranker_factory is not None:
                reranker_obj = reranker_factory()
                load_fn = getattr(reranker_obj, "load_model", None)
                if callable(load_fn):
                    load_fn()
            else:
                reranker_obj = _build_strict_reranker_client(
                    local_files_only=bool(args.local_files_only),
                )
            if resolved_candidate_k is None:
                resolved_candidate_k = 20

        client_obj: Optional[SentenceTransformerEmbeddingClient] = None
        if pipeline_factory is not None:
            pipeline, model_load_ms = pipeline_factory(bool(args.local_files_only))
        else:
            client_obj = SentenceTransformerEmbeddingClient(
                local_files_only=bool(args.local_files_only)
            )
            t_load0 = time.perf_counter()
            client_obj.load_model()
            model_load_ms = (time.perf_counter() - t_load0) * 1000.0
            pipeline = EmbeddingPipeline(client=client_obj)

        if args.ingest:
            if not isinstance(pipeline, EmbeddingPipeline) or client_obj is None:
                raise EvaluationExecutionError(
                    "--ingest requires standard EmbeddingPipeline"
                )
            replaced_count = _ingest_isolated_corpus(
                config=cfg,
                data_dir=data_dir,
                client=client_obj,
                pipeline=pipeline,
            )
            print(
                f"Isolated DB --ingest complete ({verified_host}:{verified_port}/{verified_db}): "
                f"{replaced_count} chunks ingested.",
                file=out_stream,
            )

        store_obj = store_factory(cfg) if store_factory is not None else PgVectorStore(cfg)
        try:
            evaluator = RetrievalEvaluator(
                pipeline=pipeline,
                store=store_obj,
                latency_rounds=args.latency_rounds,
                latency_limit=int(args.latency_limit),
                skip_latency=bool(args.skip_latency),
                model_load_ms=model_load_ms,
                reranker=reranker_obj,
                candidate_k=resolved_candidate_k,
            )

            quality_res: Optional[QualityEvaluationResult] = None
            security_res: Optional[SecurityEvaluationResult] = None

            if args.mode in ("all", "quality"):
                quality_res = evaluator.evaluate_quality(dataset, manifest)
            if args.mode in ("all", "security"):
                sec_limit = resolved_candidate_k if resolved_candidate_k is not None else 20
                security_res = evaluator.evaluate_security(dataset, manifest, limit=sec_limit)
        finally:
            close_fn = getattr(store_obj, "close", None)
            if callable(close_fn):
                close_fn()
            if reranker_obj is not None:
                r_close = getattr(reranker_obj, "close", None)
                if callable(r_close):
                    r_close()
                r_unload = getattr(reranker_obj, "unload_model", None)
                if callable(r_unload):
                    r_unload()

        report: EvalReport = build_eval_report(
            quality_result=quality_res,
            security_result=security_res,
            dataset=dataset,
            manifest=manifest,
            experiment_id=args.experiment_id,
            db_target={
                "host": verified_host,
                "port": verified_port,
                "database": verified_db,
            },
            baseline_summary=baseline_summary,
            extra_metadata=(
                {
                    "embedding_model": (
                        quality_res.run_metadata.get("embedding_model")
                        if quality_res is not None
                        else getattr(getattr(pipeline, "client", None), "model_name", "unknown")
                    ),
                    "embedding_dimensions": (
                        quality_res.run_metadata.get("embedding_dimensions")
                        if quality_res is not None
                        else getattr(getattr(pipeline, "client", None), "dimensions", None)
                    ),
                    "execution_mode": (
                        quality_res.run_metadata.get("execution_mode")
                        if quality_res is not None
                        else (
                            "live_real_evaluation"
                            if isinstance(store_obj, PgVectorStore)
                            else "mock_or_synthetic"
                        )
                    ),
                }
            ),
        )

        if args.output_dir:
            written = write_evaluation_artifacts(report, args.output_dir)
            print(
                "Saved evaluation artifacts: "
                + ", ".join(f"{k}={v}" for k, v in sorted(written.items())),
                file=out_stream,
            )

        if args.output_json:
            json_path = Path(args.output_json)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(
                json.dumps(serialize_evaluation_summary(report), indent=2) + "\n",
                encoding="utf-8",
            )

        md_summary = render_markdown_summary(report)
        if args.output_md:
            md_path = Path(args.output_md)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(md_summary, encoding="utf-8")

        print(md_summary, file=out_stream)

        if not _security_gate_passed(args.mode, quality_res, security_res):
            return 1
        return 0

    except (DatasetValidationError, EvaluationError, StorageError, EmbeddingError, RerankerError) as exc:
        print(f"ERROR: {exc}", file=err_stream)
        return 2
    except Exception as exc:
        print(f"UNEXPECTED ERROR: {type(exc).__name__}: {exc}", file=err_stream)
        return 2


def main() -> None:
    """Script entry point returning SPEC-07 exit status."""
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
