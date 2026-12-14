#!/usr/bin/env python3
"""Experiment 6 Final Configuration Validation Runner (256/0 vs 256/50 vs 180/50).

Directly tests and compares:
  1. w256_ov0  (rag_exp6_w256_ov0_db, READ ONLY existing Exp 6 DB)
  2. w256_ov50 (rag_exp6_w256_ov50_db, newly isolated DB on port 5436)
  3. w180_ov50 (rag_exp6_w180_ov50_db, READ ONLY existing Exp 6 DB)

Preserves all previous Experiment 1-6 artifacts under eval/reports/exp* and never
touches M7 (5434) or M9/M10 (5435) databases. Writes validation summary and
representative chunk samples to eval/reports/exp6_final_validation/.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.run_exp6_pdf_overlap_evaluation as exp6_mod
from src.rag.embeddings import EmbeddingPipeline, SentenceTransformerEmbeddingClient
from src.rag.evaluation import load_and_validate_dataset
from src.rag.reranking import CrossEncoderRerankerClient, RerankerConfig

VAL_OUTPUT_ROOT = Path("eval/reports/exp6_final_validation")

VAL_CONFIGS = (
    ("w256_ov0", "rag_exp6_w256_ov0_db", 256, 0, False, "256-token window, 0 overlap (baseline)"),
    ("w256_ov50", "rag_exp6_w256_ov50_db", 256, 50, True, "256-token window, 50-token overlap (new validation)"),
    ("w180_ov50", "rag_exp6_w180_ov50_db", 180, 50, False, "180-token window, 50-token overlap (comparison)"),
)


def _pick_section_chunks(
    rows: List[Dict[str, Any]],
    doc_id: str,
    needle: str,
    embed_client: SentenceTransformerEmbeddingClient,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        if r["document_id"] == doc_id and needle in r["content"]:
            out.append(
                {
                    "chunk_index": r["chunk_index"],
                    "wordpiece_tokens": embed_client.count_tokens(r["content"]),
                    "breadcrumb": exp6_mod._extract_breadcrumb(r["content"]),
                    "content": r["content"],
                }
            )
    return out


def main() -> None:
    VAL_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    # Route artifact writes cleanly to VAL_OUTPUT_ROOT without overwriting eval/reports/exp6_pdf_overlap
    exp6_mod.OUTPUT_ROOT = VAL_OUTPUT_ROOT

    embed_client = SentenceTransformerEmbeddingClient(local_files_only=True)
    t0 = time.perf_counter()
    embed_client.load_model()
    load_ms = (time.perf_counter() - t0) * 1000.0
    embed_pipeline = EmbeddingPipeline(client=embed_client)
    embed_adapter = exp6_mod._RecordingEmbedderAdapter(embed_pipeline)

    reranker = CrossEncoderRerankerClient(
        RerankerConfig(local_files_only=True, batch_size=8, length_bucket_batching=True),
        local_files_only=True,
    )
    reranker.load_model()

    _, old_m10_manifest, _ = exp6_mod._load_db_rows_manifest_and_storage("rag_fts_m10_db")
    raw_m10_dataset, old_m10_manifest = load_and_validate_dataset(
        "eval/datasets/m9_pdf_eval_v1.json", manifest=old_m10_manifest
    )

    try:
        orgs = exp6_mod._ensure_exp6_database("rag_exp5_m10_db", "rag_exp6_w256_ov50_db")
        all_rows: Dict[str, List[Dict[str, Any]]] = {}
        results_out: Dict[str, Any] = {}

        for tag, db_name, win_toks, ov_toks, should_ingest, desc in VAL_CONFIGS:
            if should_ingest:
                exp6_mod._ingest_exp6_m10(
                    database=db_name,
                    window_tokens=win_toks,
                    overlap_tokens=ov_toks,
                    embed_client=embed_client,
                    orgs=orgs,
                )
            rows, manifest, storage = exp6_mod._load_db_rows_manifest_and_storage(db_name)
            all_rows[tag] = rows
            dist = exp6_mod._token_and_overlap_stats(
                rows, embed_client, configured_overlap=ov_toks
            )
            assert dist["over_256_wp"] == 0, f"{tag} had chunk > 256 WP"
            aligned_ds, align_audit = exp6_mod._realign_dataset(
                dataset=raw_m10_dataset,
                old_manifest=old_m10_manifest,
                new_manifest=manifest,
            )
            runs = exp6_mod._evaluate_db(
                tag=tag,
                database=db_name,
                dataset=aligned_ds,
                manifest=manifest,
                embed_adapter=embed_adapter,
                reranker=reranker,
                embed_client=embed_client,
                model_load_ms=load_ms,
            )
            results_out[tag] = {
                "database": db_name,
                "description": desc,
                "level2_window_tokens": win_toks,
                "prose_overlap_tokens": ov_toks,
                "token_distribution": dist,
                "storage": storage,
                "runs": runs,
                "ground_truth_alignment_count": len(align_audit),
            }

        refund_doc = "c1f4a2e0-8b3d-4c5e-9a11-7d2e3f4a5b01"
        privacy_doc = "a4d9e8b2-1c3f-4a7d-8e22-6c5b4a3d2e02"
        samples = [
            {
                "sample_id": "VAL-SAMPLE-1-REFUND-APPROVED-255WP",
                "document_title": "Customer Refund Policy",
                "section": "7. Refund Approved But Not Received (Page 3)",
                "note": "Largest M10 PDF section (255 WP). Both 256/0 and 256/50 keep it as 1 unsplit chunk (0 unnecessary splits -> identical output), whereas 180/50 splits into 2 overlapping chunks (173 + 154 WP, 49 WP overlap).",
                "variants": {
                    t: _pick_section_chunks(all_rows[t], refund_doc, "7. Refund Approved But Not Received", embed_client)
                    for t, _, _, _, _, _ in VAL_CONFIGS
                },
            },
            {
                "sample_id": "VAL-SAMPLE-2-PRIVACY-DATA-ACCESS-183WP",
                "document_title": "Data Privacy and Customer Information Policy",
                "section": "3. Data Access (Pages 1-2)",
                "note": "Cross-page section (183 WP). Both 256/0 and 256/50 preserve it intact in 1 chunk; 180/50 splits at Pages 1-2 boundary into 2 chunks (164 + 92 WP, 50 WP overlap).",
                "variants": {
                    t: _pick_section_chunks(all_rows[t], privacy_doc, "3. Data Access", embed_client)
                    for t, _, _, _, _, _ in VAL_CONFIGS
                },
            },
        ]

        samples_path = VAL_OUTPUT_ROOT / "exp6_validation_samples.json"
        samples_path.write_text(
            json.dumps(
                {
                    "experiment": "Exp 6 Final Configuration Validation (256/0 vs 256/50 vs 180/50)",
                    "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "samples": samples,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        summary_path = VAL_OUTPUT_ROOT / "exp6_final_validation_summary.json"
        summary_path.write_text(
            json.dumps(
                {
                    "experiment": "Exp 6 Final Configuration Validation",
                    "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "configurations": results_out,
                    "representative_samples_artifact": str(samples_path),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved {summary_path} and {samples_path}.")
    finally:
        reranker.unload_model()
        embed_client.unload_model()


if __name__ == "__main__":
    main()
