"""Focused unit, real-PDF, and port-5436 security tests for Experiment 6 PDF Level-2 overlap."""

from __future__ import annotations

import os
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch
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
    IngestionConfigError,
    ensure_chunks_within_token_budget,
)
from src.rag.reranking import CrossEncoderRerankerClient, RerankerConfig, RerankingRetriever
from src.rag.storage import PgVectorStore, StorageConfig, check_connection

ORG_A = "11111111-1111-4111-8111-111111111111"

FTS_TEST_CONFIG = StorageConfig(
    host="127.0.0.1",
    port=5436,
    database="rag_fts_test_db",
)
FTS_DB_AVAILABLE = check_connection(FTS_TEST_CONFIG)
skip_if_no_fts_db = pytest.mark.skipif(
    not FTS_DB_AVAILABLE,
    reason="Isolated Exp 1-6 PostgreSQL container is not running on port 5436",
)


def _suffix_prefix_wp_overlap(
    prev_body: str, next_body: str, embed_client: SentenceTransformerEmbeddingClient
) -> int:
    """Measure exact shared WordPiece token length between end of prev_body and start of next_body."""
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


class TestExp6ConfigDefaultsAndValidation(unittest.TestCase):
    def test_production_defaults_preserved(self) -> None:
        cfg = IngestionConfig()
        self.assertFalse(DEFAULT_STRUCTURE_AWARE_V2)
        self.assertEqual(DEFAULT_PROSE_OVERLAP_TOKENS, 0)
        self.assertIsNone(DEFAULT_LEVEL2_PROSE_WINDOW_TOKENS)
        self.assertFalse(cfg.structure_aware_v2)
        self.assertEqual(cfg.prose_overlap_tokens, 0)
        self.assertIsNone(cfg.level2_window_tokens)

    def test_invalid_overlap_or_window_rejected(self) -> None:
        for bad in (-1, True, 129, 160):
            with self.assertRaises(IngestionConfigError):
                IngestionConfig(prose_overlap_tokens=bad)
        with self.assertRaises(IngestionConfigError):
            IngestionConfig(level2_window_tokens=180, prose_overlap_tokens=148)
        for bad_w in (32, 257, False):
            with self.assertRaises(IngestionConfigError):
                IngestionConfig(level2_window_tokens=bad_w)  # type: ignore[arg-type]

    def test_env_parsing_explicit_opt_in(self) -> None:
        with patch.dict(
            os.environ,
            {
                "RAG_INGESTION_STRUCTURE_AWARE_V2": "true",
                "RAG_INGESTION_LEVEL2_WINDOW_TOKENS": "180",
                "RAG_INGESTION_PROSE_OVERLAP_TOKENS": "50",
            },
            clear=False,
        ):
            cfg = IngestionConfig.from_env()
        self.assertTrue(cfg.structure_aware_v2)
        self.assertEqual(cfg.level2_window_tokens, 180)
        self.assertEqual(cfg.prose_overlap_tokens, 50)


class TestExp6Level2WordPieceOverlap(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.embed_client = SentenceTransformerEmbeddingClient(local_files_only=True)
        cls.embed_client.load_model()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.embed_client.unload_model()

    def _build_synthetic_multi_section_pdf(self) -> ExtractedPdfDocument:
        # Section 1 spans Page 1->2 (~430 WP tokens, > 256), Section 2 is short (~55 WP), followed by a table.
        s1_p1 = " ".join(
            f"alphaSectionOneSentence{i} verifies billing invoice audit step number {i}."
            for i in range(1, 24)
        )
        s1_p2 = " ".join(
            f"betaSectionOneContinuation{i} confirms ledger settlement reconciliation {i}."
            for i in range(24, 46)
        )
        return ExtractedPdfDocument(
            page_count=2,
            extracted_char_count=len(s1_p1) + len(s1_p2) + 300,
            pages=(
                ExtractedPdfPage(
                    page_number=1,
                    width=612.0,
                    height=792.0,
                    prose_blocks=(
                        ExtractedProseBlock(
                            page_number=1,
                            y_top=90.0,
                            x_left=60.0,
                            block_seq=0,
                            section_heading="1. Long Billing Reconciliation Procedure",
                            text=f"1. Long Billing Reconciliation Procedure\n{s1_p1}",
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
                            section_heading="1. Long Billing Reconciliation Procedure",
                            text=s1_p2,
                        ),
                        ExtractedProseBlock(
                            page_number=2,
                            y_top=260.0,
                            x_left=60.0,
                            block_seq=2,
                            section_heading="2. Escalation Contact Window",
                            text="2. Escalation Contact Window\nShort escalation window runs Monday through Friday for regional billing specialists only.",
                        ),
                        ExtractedProseBlock(
                            page_number=2,
                            y_top=360.0,
                            x_left=60.0,
                            block_seq=3,
                            section_heading="3. Approval Matrix",
                            text="3. Approval Matrix",
                        ),
                    ),
                    tables=(
                        ExtractedTable(
                            page_number=2,
                            y_top=390.0,
                            y_bottom=490.0,
                            x_left=60.0,
                            block_seq=4,
                            section_heading="3. Approval Matrix",
                            table_title="3. Approval Matrix",
                            has_explicit_caption=False,
                            raw_rows=(("Tier", "Limit"), ("L1", "500 USD"), ("L2", "5000 USD")),
                            header_row_count=1,
                            detection_strategy="lines",
                        ),
                    ),
                ),
            ),
        )

    def test_overlap_0_50_80_100_within_same_section_and_no_unnecessary_splits(self) -> None:
        extracted = self._build_synthetic_multi_section_pdf()
        doc_id = str(uuid.uuid4())
        for ov in (0, 50, 80, 100):
            pipe = DocumentIngestionPipeline(
                self.embed_client,
                MagicMock(spec=PgVectorStore),
                config=IngestionConfig(
                    structure_aware_v2=True,
                    level2_window_tokens=256,
                    prose_overlap_tokens=ov,
                ),
            )
            chunks, _ = pipe.build_chunks(
                extracted,
                document_id=doc_id,
                org_id=ORG_A,
                access_level="internal_staff",
                title="Billing Reconciliation Runbook",
            )
            # Section 1 (>256 WP) splits cleanly; Section 2 (fits <=256) MUST remain 1 unsplit chunk; Table remains 1 intact table!
            s1_chunks = [c for c in chunks if "1. Long Billing Reconciliation Procedure" in c.heading_path]
            s2_chunks = [c for c in chunks if "2. Escalation Contact Window" in c.heading_path]
            tbl_chunks = [c for c in chunks if "Type: table" in c.content]

            self.assertGreaterEqual(len(s1_chunks), 2)
            self.assertEqual(len(s2_chunks), 1, f"Section 2 unexpectedly split under ov={ov}")
            self.assertFalse(s2_chunks[0].is_split_item)
            self.assertEqual(len(tbl_chunks), 1)
            self.assertIn("Columns: Tier | Limit", tbl_chunks[0].content)

            # Assert zero bleed across headings & strict <=256 WordPiece budget including [CLS]/[SEP]
            for c in s1_chunks:
                self.assertIn("(Pages 1-2)", c.content)
                self.assertNotIn("Short escalation window", c.content)
                self.assertLessEqual(self.embed_client.count_tokens(c.content), 256)
            self.assertNotIn("alphaSectionOneSentence", s2_chunks[0].content)
            self.assertNotIn("betaSectionOneContinuation", s2_chunks[0].content)

            # Verify actual WordPiece overlap matches setting cleanly
            measured_ov = _suffix_prefix_wp_overlap(
                s1_chunks[0].content.split("\n\n", 1)[1],
                s1_chunks[1].content.split("\n\n", 1)[1],
                self.embed_client,
            )
            if ov == 0:
                self.assertEqual(measured_ov, 0)
            else:
                self.assertGreaterEqual(measured_ov, ov - 12)
                self.assertLessEqual(measured_ov, ov)

    def test_m10_pdfs_under_256_and_180_windows_across_all_overlap_values(self) -> None:
        pipe_ext = DocumentIngestionPipeline(self.embed_client, MagicMock(spec=PgVectorStore)).extractor
        sample_pdfs = [
            ("Customer Refund Policy", Path("data/pdf_samples/customer_refund_policy.pdf")),
            ("Data Privacy and Customer Information Policy", Path("data/pdf_samples/data_privacy_policy.pdf")),
            ("Employee Leave Policy", Path("data/pdf_samples/employee_leave_policy.pdf")),
            ("Order Cancellation Policy", Path("data/pdf_samples/order_cancellation_policy.pdf")),
            ("Technical Troubleshooting Guide", Path("data/pdf_samples/technical_troubleshooting_guide.pdf")),
        ]
        extracted = [(title, pipe_ext.extract(path)) for title, path in sample_pdfs]

        # At 256 window, all M10 sections fit <= 256 WP -> zero unnecessary splits across 0, 50, 80, 100
        counts_256 = []
        for ov in (0, 50, 80, 100):
            pipe = DocumentIngestionPipeline(
                self.embed_client,
                MagicMock(spec=PgVectorStore),
                config=IngestionConfig(
                    structure_aware_v2=True,
                    level2_window_tokens=256,
                    prose_overlap_tokens=ov,
                ),
            )
            total = 0
            for title, ext in extracted:
                chs, _ = pipe.build_chunks(
                    ext,
                    document_id=str(uuid.uuid4()),
                    org_id=ORG_A,
                    access_level="public",
                    title=title,
                )
                total += len(chs)
                for c in chs:
                    self.assertLessEqual(self.embed_client.count_tokens(c.content), 256)
            counts_256.append(total)
        self.assertEqual(counts_256, [51, 51, 51, 51])

        # At 180 window, Level-2 splits only >180-WP prose sections, keeps tables untouched, caps <=180<=256
        for ov in (0, 50, 80, 100):
            pipe = DocumentIngestionPipeline(
                self.embed_client,
                MagicMock(spec=PgVectorStore),
                config=IngestionConfig(
                    structure_aware_v2=True,
                    level2_window_tokens=180,
                    prose_overlap_tokens=ov,
                ),
            )
            for title, ext in extracted:
                chs, tbls = pipe.build_chunks(
                    ext,
                    document_id=str(uuid.uuid4()),
                    org_id=ORG_A,
                    access_level="internal_staff",
                    title=title,
                )
                tbl_chunks = [c for c in chs if "Type: table" in c.content]
                self.assertEqual(len(tbl_chunks), len(tbls))
                for c in chs:
                    wp = self.embed_client.count_tokens(c.content)
                    self.assertLessEqual(wp, 256)
                    if "Type: table" not in c.content:
                        self.assertLessEqual(wp, 180)


@skip_if_no_fts_db
class TestExp6LiveSecurityPort5436:
    def test_overlapping_pdf_chunks_preserve_tenant_and_tier_isolation_port_5436(self) -> None:
        embed_client = SentenceTransformerEmbeddingClient(local_files_only=True)
        embed_client.load_model()
        reranker = CrossEncoderRerankerClient(
            RerankerConfig(local_files_only=True, batch_size=8, length_bucket_batching=True),
            local_files_only=True,
        )
        reranker.load_model()
        store = PgVectorStore(FTS_TEST_CONFIG)
        pipeline = EmbeddingPipeline(client=embed_client)

        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a_pub = str(uuid.uuid4())
        doc_a_adm_pdf = str(uuid.uuid4())
        doc_b_adm_pdf = str(uuid.uuid4())

        try:
            store.initialize_schema(drop_existing=True)
            store.ensure_fts_index()
            store.seed_organizations([
                (org_a, "Exp6 Org A", f"exp6-org-a-{org_a[:6]}"),
                (org_b, "Exp6 Org B", f"exp6-org-b-{org_b[:6]}"),
            ])

            md_a_pub = f"""---
document_id: {doc_a_pub}
org_id: {org_a}
access_level: public
title: Public Help Overview
---
# Public Help Overview

## Account Exports
Standard users export monthly statements from Settings.
"""
            chunks_a_pub = ensure_chunks_within_token_budget(
                chunk_document(md_a_pub, ceiling_tokens=235, zone2_threshold=235, token_counter=embed_client.count_tokens, coalesce_small_h3=True),
                embed_client,
                max_tokens=256,
            )

            pdf_pipe = DocumentIngestionPipeline(
                embed_client,
                store,
                config=IngestionConfig(
                    structure_aware_v2=True,
                    level2_window_tokens=180,
                    prose_overlap_tokens=50,
                ),
            )
            long_secret_text = " ".join(
                f"escrowSigningAuditClause{i} mandates dual admin hardware key approval {i}."
                for i in range(1, 14)
            )
            ext_a = ExtractedPdfDocument(
                page_count=2,
                extracted_char_count=len(long_secret_text) + 120,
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
                                section_heading="1. Confidential Hardware Key Escrow",
                                text=f"1. Confidential Hardware Key Escrow\n{long_secret_text}",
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
                                y_top=120.0,
                                x_left=60.0,
                                block_seq=1,
                                section_heading="2. Key Limits",
                                text="2. Key Limits",
                            ),
                        ),
                        tables=(
                            ExtractedTable(
                                page_number=2,
                                y_top=150.0,
                                y_bottom=230.0,
                                x_left=60.0,
                                block_seq=2,
                                section_heading="2. Key Limits",
                                table_title="2. Key Limits",
                                has_explicit_caption=False,
                                raw_rows=(("Key Role", "Rotation"), ("Escrow Root", "30 days")),
                                header_row_count=1,
                                detection_strategy="lines",
                            ),
                        ),
                    ),
                ),
            )
            chunks_a_adm, _ = pdf_pipe.build_chunks(
                ext_a,
                document_id=doc_a_adm_pdf,
                org_id=org_a,
                access_level="admin_only",
                title="Admin Hardware Key Escrow Policy",
            )
            assert sum(1 for c in chunks_a_adm if "1. Confidential Hardware Key Escrow" in c.heading_path) >= 2

            ext_b = ExtractedPdfDocument(
                page_count=1,
                extracted_char_count=100,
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
                                section_heading="1. Org B Hardware Key Escrow",
                                text="1. Org B Hardware Key Escrow\nOrg B escrowSigningAuditClause hardware key rotation belongs exclusively to Tenant Beta.",
                            ),
                        ),
                        tables=(),
                    ),
                ),
            )
            chunks_b, _ = pdf_pipe.build_chunks(
                ext_b,
                document_id=doc_b_adm_pdf,
                org_id=org_b,
                access_level="public",
                title="Beta Escrow Policy",
            )

            for doc_id, org_id, ch_list in (
                (doc_a_pub, org_a, chunks_a_pub),
                (doc_a_adm_pdf, org_a, chunks_a_adm),
                (doc_b_adm_pdf, org_b, chunks_b),
            ):
                for ch in ch_list:
                    assert embed_client.count_tokens(ch.content) <= 256
                store.replace_document_chunks(doc_id, org_id, pipeline.embed_chunks(ch_list))

            class _HybridStore:
                def query_similar(self, query_vector, org_id, authorized_tiers, limit=5):
                    return store.query_hybrid(
                        query_text="hardware key escrow rotation approval",
                        query_vector=query_vector,
                        org_id=org_id,
                        authorized_tiers=authorized_tiers,
                        limit=limit,
                        k_rrf=20,
                    )

            retriever = RerankingRetriever(
                pipeline=pipeline,
                store=_HybridStore(),
                reranker=reranker,
                default_candidate_k=15,
            )

            end_res = retriever.retrieve(
                "hardware key escrow rotation approval",
                org_id=org_a,
                authorized_tiers=["public"],
                top_k=5,
                candidate_k=15,
            )
            assert {r.document_id for r in end_res.results} == {doc_a_pub}

            adm_res = retriever.retrieve(
                "hardware key escrow rotation approval",
                org_id=org_a,
                authorized_tiers=["public", "internal_staff", "admin_only"],
                top_k=5,
                candidate_k=15,
            )
            adm_docs = {r.document_id for r in adm_res.results}
            assert doc_a_adm_pdf in adm_docs
            assert doc_b_adm_pdf not in adm_docs
            tbl_res = retriever.retrieve(
                "Key Role Escrow Root Rotation limits",
                org_id=org_a,
                authorized_tiers=["public", "internal_staff", "admin_only"],
                top_k=5,
                candidate_k=15,
            )
            assert any("Columns: Key Role | Rotation" in r.content for r in tbl_res.results)
        finally:
            reranker.unload_model()
            embed_client.unload_model()
            store.close()


if __name__ == "__main__":
    unittest.main()
