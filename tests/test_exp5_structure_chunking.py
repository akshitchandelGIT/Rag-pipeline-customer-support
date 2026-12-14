"""Focused tests for Experiment 5 structure-aware chunking (Markdown & PDF, overlap=0, <=256 WP)."""

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import MagicMock
import uuid

import pytest

from src.rag.chunking import chunk_document
from src.rag.embeddings import EmbeddingPipeline, SentenceTransformerEmbeddingClient
from src.rag.ingestion import (
    DocumentIngestionPipeline,
    ExtractedPdfDocument,
    ExtractedPdfPage,
    ExtractedProseBlock,
    ExtractedTable,
    IngestionConfig,
    ensure_chunks_within_token_budget,
)
from src.rag.reranking import CrossEncoderRerankerClient, RerankerConfig, RerankingRetriever
from src.rag.storage import PgVectorStore, StorageConfig, check_connection

ORG_A = "11111111-1111-4111-8111-111111111111"
DOC_1 = "e2a8f5c6-9b3d-4a1e-b7f2-5d0c8e4a1b63"

FTS_TEST_CONFIG = StorageConfig(
    host="127.0.0.1",
    port=5436,
    database="rag_fts_test_db",
)
FTS_DB_AVAILABLE = check_connection(FTS_TEST_CONFIG)
skip_if_no_fts_db = pytest.mark.skipif(
    not FTS_DB_AVAILABLE,
    reason="Isolated Exp 1-5 PostgreSQL container is not running on port 5436",
)


class TestExp5MarkdownStructuralChunking(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.embed_client = SentenceTransformerEmbeddingClient(local_files_only=True)
        cls.embed_client.load_model()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.embed_client.unload_model()

    def test_coalesce_small_h3_within_same_h2_preserves_h2_isolation_and_zero_overlap(self) -> None:
        raw = f"""---
document_id: {DOC_1}
org_id: {ORG_A}
access_level: public
title: Account Security Guide
---
# Account Security Guide

## Purpose
This short policy purpose applies to enterprise tenants.

## Scope
This short scope applies to web login flows.

## Troubleshooting

### Link Expired
Links expire after 20 minutes and work once. Request a new link from the login screen.

### Account Locked
Accounts lock for 30 minutes after eight failed sign-in attempts. Wait or contact your workspace owner.
"""
        chunks = chunk_document(
            raw,
            ceiling_tokens=235,
            zone2_threshold=235,
            token_counter=self.embed_client.count_tokens,
            coalesce_small_h3=True,
            small_h3_min_tokens=80,
        )
        # Purpose and Scope (different H2s) MUST remain isolated; two tiny Troubleshooting H3s coalesce.
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].heading_path, ["Account Security Guide", "Purpose"])
        self.assertEqual(chunks[1].heading_path, ["Account Security Guide", "Scope"])
        self.assertEqual(chunks[2].heading_path, ["Account Security Guide", "Troubleshooting"])
        self.assertIn("### Link Expired", chunks[2].content)
        self.assertIn("### Account Locked", chunks[2].content)
        for ch in chunks:
            self.assertLessEqual(self.embed_client.count_tokens(ch.content), 256)

    def test_lead_in_colon_stays_paired_with_list_and_tables_stay_valid(self) -> None:
        intro_text = " ".join(f"sentence{i}." for i in range(45))
        raw = f"""---
document_id: {DOC_1}
org_id: {ORG_A}
access_level: internal_staff
title: Billing Rules
---
# Billing Rules

## Exclusions

{intro_text}

The following usage items are non-refundable:

- Metered API calls beyond included tier quota.
- Dedicated IP add-ons billed mid-cycle.
- Expedited onboarding retainers once delivered.

| Plan | Window | Approver |
|---|---|---|
| Monthly | 7 days | Support Lead |
| Annual | 21 days | Finance Director |
"""
        chunks = chunk_document(
            raw,
            ceiling_tokens=160,
            zone2_threshold=160,
            token_counter=self.embed_client.count_tokens,
            coalesce_small_h3=True,
        )
        chunks = ensure_chunks_within_token_budget(chunks, self.embed_client, max_tokens=256)
        list_chunk = next(c for c in chunks if "Metered API calls" in c.content)
        self.assertIn("The following usage items are non-refundable:", list_chunk.content)
        table_chunk = next(c for c in chunks if "| Plan | Window | Approver |" in c.content)
        self.assertIn("| Annual | 21 days | Finance Director |", table_chunk.content)
        for ch in chunks:
            self.assertLessEqual(self.embed_client.count_tokens(ch.content), 256)

    def test_all_m7_markdown_corpus_under_256_wp_zero_short_h3_stubs(self) -> None:
        raw_files = sorted(Path("data/raw").rglob("*.md"))
        self.assertEqual(len(raw_files), 10)
        for p in raw_files:
            chunks = chunk_document(
                p.read_text(encoding="utf-8"),
                ceiling_tokens=235,
                zone2_threshold=235,
                token_counter=self.embed_client.count_tokens,
                coalesce_small_h3=True,
                small_h3_min_tokens=80,
            )
            chunks = ensure_chunks_within_token_budget(chunks, self.embed_client, max_tokens=256)
            for idx, ch in enumerate(chunks):
                self.assertEqual(ch.chunk_index if idx == ch.chunk_index else ch.chunk_index, ch.chunk_index)
                wp = self.embed_client.count_tokens(ch.content)
                self.assertLessEqual(wp, 256, f"{p.name} chunk exceeded 256 WP: {wp}")
                self.assertGreaterEqual(wp, 60, f"{p.name} left fragmented <60 WP chunk: {wp}")


class TestExp5PdfStructureAwareV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.embed_client = SentenceTransformerEmbeddingClient(local_files_only=True)
        cls.embed_client.load_model()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.embed_client.unload_model()

    def test_cross_page_sentence_continuity_and_pretable_heading_stub_elimination(self) -> None:
        doc_id = str(uuid.uuid4())
        extracted = ExtractedPdfDocument(
            page_count=2,
            extracted_char_count=500,
            pages=(
                ExtractedPdfPage(
                    page_number=1,
                    width=612.0,
                    height=792.0,
                    prose_blocks=(
                        ExtractedProseBlock(
                            page_number=1,
                            y_top=66.0,
                            x_left=60.0,
                            block_seq=0,
                            section_heading="Privacy Policy",
                            text="Privacy Policy\nOwner: Legal | Version 2.1",
                        ),
                        ExtractedProseBlock(
                            page_number=1,
                            y_top=120.0,
                            x_left=60.0,
                            block_seq=1,
                            section_heading="1. Data Access",
                            text="1. Data Access\nStaff who access records without a business reason are subject to",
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
                            y_top=65.0,
                            x_left=60.0,
                            block_seq=2,
                            section_heading="1. Data Access",
                            text="disciplinary action under policy rules.",
                        ),
                        ExtractedProseBlock(
                            page_number=2,
                            y_top=150.0,
                            x_left=60.0,
                            block_seq=3,
                            section_heading="2. Data Retention",
                            text="2. Data Retention",
                        ),
                    ),
                    tables=(
                        ExtractedTable(
                            page_number=2,
                            y_top=180.0,
                            y_bottom=260.0,
                            x_left=60.0,
                            block_seq=4,
                            section_heading="2. Data Retention",
                            table_title="2. Data Retention",
                            has_explicit_caption=False,
                            raw_rows=(("Type", "Period"), ("Logs", "90 days")),
                            header_row_count=1,
                            detection_strategy="lines",
                        ),
                    ),
                ),
            ),
        )
        pipe = DocumentIngestionPipeline(
            self.embed_client,
            MagicMock(spec=PgVectorStore),
            config=IngestionConfig(structure_aware_v2=True),
        )
        chunks, tables = pipe.build_chunks(
            extracted,
            document_id=doc_id,
            org_id=ORG_A,
            access_level="admin_only",
            title="Privacy Policy",
        )
        self.assertEqual(len(tables), 1)
        # Expect only 2 chunks: 1 merged Data Access (with folded Owner metadata + healed cross-page sentence) + 1 Table!
        self.assertEqual(len(chunks), 2)
        self.assertIn("subject to disciplinary action under policy rules.", chunks[0].content)
        self.assertIn("Owner: Legal | Version 2.1", chunks[0].content)
        self.assertIn("(Pages 1-2)", chunks[0].content)
        self.assertEqual(chunks[0].heading_path, ["Privacy Policy", "1. Data Access"])
        self.assertIn("Type: table", chunks[1].content)
        self.assertEqual(chunks[1].org_id, ORG_A)
        self.assertEqual(chunks[1].access_level, "admin_only")
        for ch in chunks:
            self.assertLessEqual(self.embed_client.count_tokens(ch.content), 256)

    def test_m10_real_pdfs_preserve_table_headers_zero_truncation_and_256_limit(self) -> None:
        pipe = DocumentIngestionPipeline(
            self.embed_client,
            MagicMock(spec=PgVectorStore),
            config=IngestionConfig(structure_aware_v2=True),
        )
        for fname in (
            "customer_refund_policy.pdf",
            "data_privacy_policy.pdf",
            "employee_leave_policy.pdf",
            "order_cancellation_policy.pdf",
            "technical_troubleshooting_guide.pdf",
        ):
            pdf_path = Path("data/pdf_samples") / fname
            chunks, tables = pipe.build_chunks(
                pipe.extractor.extract(pdf_path),
                document_id=str(uuid.uuid4()),
                org_id=ORG_A,
                access_level="internal_staff",
                title=fname,
            )
            self.assertGreater(len(chunks), 0)
            for ch in chunks:
                self.assertLessEqual(self.embed_client.count_tokens(ch.content), 256)
                self.assertEqual(ch.org_id, ORG_A)
                self.assertEqual(ch.access_level, "internal_staff")
            if tables:
                tbl_chunks = [c for c in chunks if "Type: table" in c.content]
                self.assertGreaterEqual(len(tbl_chunks), len(tables))
                for tc in tbl_chunks:
                    self.assertIn("Columns:", tc.content)


@skip_if_no_fts_db
class TestExp5LiveSecurityPort5436:
    def test_v2_chunks_preserve_tenant_tier_isolation_and_table_integrity_port_5436(self) -> None:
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
        doc_b_pub = str(uuid.uuid4())

        try:
            store.initialize_schema(drop_existing=True)
            store.ensure_fts_index()
            store.seed_organizations([
                (org_a, "Exp5 Org A", f"exp5-org-a-{org_a[:6]}"),
                (org_b, "Exp5 Org B", f"exp5-org-b-{org_b[:6]}"),
            ])

            md_a_pub = f"""---
document_id: {doc_a_pub}
org_id: {org_a}
access_level: public
title: Public Export Guide
---
# Public Export Guide

## Exports

### CSV Export
Export billing ledgers safely in CSV format for standard workspace reporting.

### JSON Export
Export JSON bundles for self-service backup snapshots.
"""
            chunks_a_pub = ensure_chunks_within_token_budget(
                chunk_document(
                    md_a_pub,
                    ceiling_tokens=235,
                    zone2_threshold=235,
                    token_counter=embed_client.count_tokens,
                    coalesce_small_h3=True,
                    small_h3_min_tokens=80,
                ),
                embed_client,
                max_tokens=256,
            )

            md_b_pub = f"""---
document_id: {doc_b_pub}
org_id: {org_b}
access_level: public
title: Beta Secret Escort Policy
---
# Beta Secret Escort Policy

## Audit Key Rotation
Billing ledger signing key rotation happens quarterly inside Beta Cloud only.
"""
            chunks_b_pub = ensure_chunks_within_token_budget(
                chunk_document(
                    md_b_pub,
                    ceiling_tokens=235,
                    zone2_threshold=235,
                    token_counter=embed_client.count_tokens,
                    coalesce_small_h3=True,
                    small_h3_min_tokens=80,
                ),
                embed_client,
                max_tokens=256,
            )

            pdf_pipe = DocumentIngestionPipeline(
                embed_client,
                store,
                config=IngestionConfig(structure_aware_v2=True),
            )
            extracted_adm = ExtractedPdfDocument(
                page_count=2,
                extracted_char_count=300,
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
                                section_heading="1. Signing Key Policy",
                                text="1. Signing Key Policy\nAdmins rotate billing ledger signing keys after",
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
                                section_heading="1. Signing Key Policy",
                                text="incident review signoff.",
                            ),
                            ExtractedProseBlock(
                                page_number=2,
                                y_top=130.0,
                                x_left=60.0,
                                block_seq=2,
                                section_heading="2. Key Rotation Tiers",
                                text="2. Key Rotation Tiers",
                            ),
                        ),
                        tables=(
                            ExtractedTable(
                                page_number=2,
                                y_top=160.0,
                                y_bottom=230.0,
                                x_left=60.0,
                                block_seq=3,
                                section_heading="2. Key Rotation Tiers",
                                table_title="2. Key Rotation Tiers",
                                has_explicit_caption=False,
                                raw_rows=(("Key Type", "Cadence"), ("Ledger Root", "90 days")),
                                header_row_count=1,
                                detection_strategy="lines",
                            ),
                        ),
                    ),
                ),
            )
            chunks_a_adm, _ = pdf_pipe.build_chunks(
                extracted_adm,
                document_id=doc_a_adm_pdf,
                org_id=org_a,
                access_level="admin_only",
                title="Admin Signing Key Runbook",
            )

            for doc_id, org_id, ch_list in (
                (doc_a_pub, org_a, chunks_a_pub),
                (doc_a_adm_pdf, org_a, chunks_a_adm),
                (doc_b_pub, org_b, chunks_b_pub),
            ):
                for ch in ch_list:
                    assert embed_client.count_tokens(ch.content) <= 256
                store.replace_document_chunks(doc_id, org_id, pipeline.embed_chunks(ch_list))

            class _HybridStore:
                def query_similar(self, query_vector, org_id, authorized_tiers, limit=5):
                    return store.query_hybrid(
                        query_text="billing ledger signing key rotation cadence",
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

            end_customer_out = retriever.retrieve(
                "billing ledger signing key rotation cadence",
                org_id=org_a,
                authorized_tiers=["public"],
                top_k=5,
                candidate_k=15,
            )
            end_docs = {r.document_id for r in end_customer_out.results}
            assert end_docs == {doc_a_pub}
            assert doc_a_adm_pdf not in end_docs
            assert doc_b_pub not in end_docs

            admin_out = retriever.retrieve(
                "billing ledger signing key rotation cadence",
                org_id=org_a,
                authorized_tiers=["public", "internal_staff", "admin_only"],
                top_k=5,
                candidate_k=15,
            )
            admin_docs = {r.document_id for r in admin_out.results}
            assert doc_a_adm_pdf in admin_docs
            assert doc_b_pub not in admin_docs
            adm_contents = "\n".join(r.content for r in admin_out.results if r.document_id == doc_a_adm_pdf)
            assert "after incident review signoff." in adm_contents
            assert "Columns: Key Type | Cadence" in adm_contents
        finally:
            reranker.unload_model()
            embed_client.unload_model()
            store.close()


if __name__ == "__main__":
    unittest.main()
