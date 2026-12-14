"""End-to-end tests for Experiment 7 Combined Validation (Phase A + Phase B winners)."""

from __future__ import annotations

import unittest
import uuid

import pytest

from src.rag.chunking import chunk_document
from src.rag.embeddings import EmbeddingPipeline, SentenceTransformerEmbeddingClient
from src.rag.ingestion import (
    DEFAULT_LEVEL2_PROSE_WINDOW_TOKENS,
    DEFAULT_PROSE_OVERLAP_TOKENS,
    DEFAULT_STRUCTURE_AWARE_V2,
    DocumentIngestionPipeline,
    ExtractedPdfDocument,
    ExtractedPdfPage,
    ExtractedProseBlock,
    ExtractedTable,
    IngestionConfig,
    ensure_chunks_within_token_budget,
)
from src.rag.reranking import (
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_DYNAMIC_QUANTIZATION,
    DEFAULT_RERANKER_LENGTH_BUCKET_BATCHING,
    CrossEncoderRerankerClient,
    RerankerConfig,
    RerankingRetriever,
)
from src.rag.storage import PgVectorStore, StorageConfig, check_connection

FTS_TEST_CONFIG = StorageConfig(
    host="127.0.0.1",
    port=5436,
    database="rag_fts_test_db",
)
FTS_DB_AVAILABLE = check_connection(FTS_TEST_CONFIG)
skip_if_no_fts_db = pytest.mark.skipif(
    not FTS_DB_AVAILABLE,
    reason="Isolated Exp 1-7 PostgreSQL container is not running on port 5436",
)


class TestExp7ProductionDefaultsPreserved(unittest.TestCase):
    def test_production_defaults_remain_opt_in_until_explicit_promotion(self) -> None:
        ing = IngestionConfig()
        rr = RerankerConfig(local_files_only=True)
        self.assertFalse(DEFAULT_STRUCTURE_AWARE_V2)
        self.assertEqual(DEFAULT_PROSE_OVERLAP_TOKENS, 0)
        self.assertIsNone(DEFAULT_LEVEL2_PROSE_WINDOW_TOKENS)
        self.assertFalse(ing.structure_aware_v2)
        self.assertEqual(ing.prose_overlap_tokens, 0)
        self.assertEqual(DEFAULT_RERANKER_BATCH_SIZE, 32)
        self.assertTrue(DEFAULT_RERANKER_LENGTH_BUCKET_BATCHING)
        self.assertFalse(DEFAULT_RERANKER_DYNAMIC_QUANTIZATION)
        self.assertFalse(rr.dynamic_quantization)


@skip_if_no_fts_db
class TestExp7LiveCombinedPipelinePort5436:
    def test_combined_phase_a_and_b_pipeline_end_to_end_security_and_quality(self) -> None:
        embed_client = SentenceTransformerEmbeddingClient(local_files_only=True)
        embed_client.load_model()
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
        store = PgVectorStore(FTS_TEST_CONFIG)
        pipeline = EmbeddingPipeline(client=embed_client)

        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a_md = str(uuid.uuid4())
        doc_a_pdf_adm = str(uuid.uuid4())
        doc_b_md = str(uuid.uuid4())

        try:
            store.initialize_schema(drop_existing=True)
            store.ensure_fts_index()
            store.seed_organizations([
                (org_a, "Exp7 Org A", f"exp7-org-a-{org_a[:6]}"),
                (org_b, "Exp7 Org B", f"exp7-org-b-{org_b[:6]}"),
            ])

            md_a = f"""---
document_id: {doc_a_md}
org_id: {org_a}
access_level: public
title: Workspace Return Policy
---
# Workspace Return Policy

## Troubleshooting

### Return Code ZX-901
Use exact code ZX-901 when submitting monthly bundle returns.

### Return Window Summary
Annual subscriptions have a 14-day return window for unused seats.
"""
            chunks_a_md = ensure_chunks_within_token_budget(
                chunk_document(
                    md_a,
                    ceiling_tokens=235,
                    zone2_threshold=235,
                    token_counter=embed_client.count_tokens,
                    coalesce_small_h3=True,
                    small_h3_min_tokens=80,
                ),
                embed_client,
                max_tokens=256,
            )
            assert len(chunks_a_md) == 1

            md_b = f"""---
document_id: {doc_b_md}
org_id: {org_b}
access_level: public
title: Tenant B Return Code Policy
---
# Tenant B Return Code Policy

## Secret Routing
Return code ZX-901 and incident audit escalation belong strictly to Tenant B.
"""
            chunks_b_md = ensure_chunks_within_token_budget(
                chunk_document(
                    md_b,
                    ceiling_tokens=235,
                    zone2_threshold=235,
                    token_counter=embed_client.count_tokens,
                    coalesce_small_h3=True,
                ),
                embed_client,
                max_tokens=256,
            )

            pdf_pipe = DocumentIngestionPipeline(
                embed_client,
                store,
                config=IngestionConfig(
                    structure_aware_v2=True,
                    level2_window_tokens=256,
                    prose_overlap_tokens=50,
                ),
            )
            long_p1 = " ".join(
                f"vaultAuditClause{i} governs multi-region incident audit key custody {i}."
                for i in range(1, 20)
            )
            long_p2 = "continuation across page boundary seals hardware custody record."
            ext_a_pdf = ExtractedPdfDocument(
                page_count=2,
                extracted_char_count=len(long_p1) + len(long_p2) + 120,
                pages=(
                    ExtractedPdfPage(
                        page_number=1,
                        width=612.0,
                        height=792.0,
                        prose_blocks=(
                            ExtractedProseBlock(
                                page_number=1,
                                y_top=100.0,
                                x_left=60.0,
                                block_seq=0,
                                section_heading="1. Incident Key Custody",
                                text=f"1. Incident Key Custody\n{long_p1}",
                            ),
                        ),
                        tables=(),
                    ),
                    ExtractedPdfPage(
                        page_number=2,
                        width=612.0,
                        height=792.0,
                        prose_blocks=(
                            ExtractedProseBlock(
                                page_number=2,
                                y_top=70.0,
                                x_left=60.0,
                                block_seq=1,
                                section_heading="1. Incident Key Custody",
                                text=long_p2,
                            ),
                            ExtractedProseBlock(
                                page_number=2,
                                y_top=140.0,
                                x_left=60.0,
                                block_seq=2,
                                section_heading="2. Approval SLA",
                                text="2. Approval SLA",
                            ),
                        ),
                        tables=(
                            ExtractedTable(
                                page_number=2,
                                y_top=170.0,
                                y_bottom=250.0,
                                x_left=60.0,
                                block_seq=3,
                                section_heading="2. Approval SLA",
                                table_title="2. Approval SLA",
                                has_explicit_caption=False,
                                raw_rows=(("Severity", "SLA"), ("Sev1", "15 minutes")),
                                header_row_count=1,
                                detection_strategy="lines",
                            ),
                        ),
                    ),
                ),
            )
            chunks_a_pdf, _ = pdf_pipe.build_chunks(
                ext_a_pdf,
                document_id=doc_a_pdf_adm,
                org_id=org_a,
                access_level="admin_only",
                title="Admin Vault Custody Guide",
            )
            for doc_id, org_id, ch_list in (
                (doc_a_md, org_a, chunks_a_md),
                (doc_a_pdf_adm, org_a, chunks_a_pdf),
                (doc_b_md, org_b, chunks_b_md),
            ):
                for ch in ch_list:
                    assert embed_client.count_tokens(ch.content) <= 256
                store.replace_document_chunks(doc_id, org_id, pipeline.embed_chunks(ch_list))

            class _CombinedHybridStore:
                def __init__(self) -> None:
                    self.active_query = ""

                def query_similar(self, query_vector, org_id, authorized_tiers, limit=5):
                    return store.query_hybrid(
                        query_text=self.active_query,
                        query_vector=query_vector,
                        org_id=org_id,
                        authorized_tiers=authorized_tiers,
                        limit=limit,
                        k_rrf=20,
                        dense_weight=1.0,
                        lexical_weight=1.0,
                    )

            hybrid_store = _CombinedHybridStore()
            retriever = RerankingRetriever(
                pipeline=pipeline,
                store=hybrid_store,
                reranker=reranker,
                default_candidate_k=10,
            )

            # End_Customer in Org A querying exact code ZX-901 must retrieve ONLY doc_a_md (zero Org B / zero admin_only PDF)
            hybrid_store.active_query = "ZX-901 bundle return code"
            pub_res = retriever.retrieve(
                hybrid_store.active_query,
                org_id=org_a,
                authorized_tiers=["public"],
                top_k=5,
                candidate_k=10,
            )
            assert {r.document_id for r in pub_res.results} == {doc_a_md}
            assert "ZX-901" in pub_res.results[0].content

            # Org_Admin querying PDF custody + table SLA retrieves admin_only PDF chunks & intact Columns with zero Org B leakage
            hybrid_store.active_query = "hardware custody record Sev1 SLA 15 minutes"
            adm_res = retriever.retrieve(
                hybrid_store.active_query,
                org_id=org_a,
                authorized_tiers=["public", "internal_staff", "admin_only"],
                top_k=5,
                candidate_k=15,
            )
            adm_docs = {r.document_id for r in adm_res.results}
            assert doc_a_pdf_adm in adm_docs
            assert doc_b_md not in adm_docs
            joined = "\n".join(r.content for r in adm_res.results if r.document_id == doc_a_pdf_adm)
            assert "Columns: Severity | SLA" in joined
            assert "seals hardware custody record." in joined
        finally:
            reranker.unload_model()
            embed_client.unload_model()
            store.close()


if __name__ == "__main__":
    unittest.main()
