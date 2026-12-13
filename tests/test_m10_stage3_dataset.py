"""Schema, negative validation, and live read-only alignment tests for M10 Stage 3 dataset."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from src.rag.evaluation import (
    CorpusChunkMeta,
    CorpusDocumentMeta,
    CorpusManifest,
    DatasetValidationError,
    load_dataset,
    load_ingestion_corpus_manifest,
    validate_dataset_against_manifest,
    validate_dataset_dict,
    verify_isolated_ingestion_db_config,
)
from src.rag.ingestion.models import load_ingestion_storage_config
from src.rag.storage import check_connection

DATASET_PATH = Path("eval/datasets/m9_pdf_eval_v1.json")

ORG_A = "11111111-1111-4111-8111-111111111111"
ORG_B = "22222222-2222-4222-8222-222222222222"

EXPECTED_M9_DOCS = {
    "ee1e2aba-2016-489b-b3e4-a992478c4413",  # Order Cancellation Policy (Org A, public)
    "c1f4a2e0-8b3d-4c5e-9a11-7d2e3f4a5b01",  # Customer Refund Policy (Org A, internal_staff)
    "a4d9e8b2-1c3f-4a7d-8e22-6c5b4a3d2e02",  # Data Privacy Policy (Org A, admin_only)
    "b7e3c9a1-5d4e-4f8a-a333-9f8e7d6c5b03",  # Technical Troubleshooting Guide (Org B, public)
    "6bc23c9f-0ac4-40cf-a762-ce6da951e413",  # Employee Leave Policy (Org B, internal_staff)
}


class TestM10Stage3DatasetSchemaAndCoverage(unittest.TestCase):
    """Offline structural, coverage, and negative validation tests for m9_pdf_eval_v1.json."""

    def test_m9_dataset_loads_and_covers_all_docs_orgs_tiers_and_difficulties(self) -> None:
        self.assertTrue(DATASET_PATH.is_file(), f"Missing dataset at {DATASET_PATH}")
        raw_text = DATASET_PATH.read_text(encoding="utf-8")
        raw_json = json.loads(raw_text)

        # Decision D-004: static JSON must never contain hardcoded chunk_id fields
        self.assertNotIn('"chunk_id"', raw_text)

        dataset = load_dataset(DATASET_PATH)
        self.assertEqual(len(dataset.quality_cases), 22)
        self.assertEqual(len(dataset.security_cases), 14)

        covered_docs = {
            doc_id for c in dataset.quality_cases for doc_id in c.expected_document_ids
        }
        self.assertEqual(covered_docs, EXPECTED_M9_DOCS)

        covered_orgs = {c.org_id for c in dataset.quality_cases}
        self.assertEqual(covered_orgs, {ORG_A, ORG_B})

        covered_tiers = {
            tier for c in dataset.quality_cases for tier in c.expected_access_levels
        }
        self.assertEqual(covered_tiers, {"public", "internal_staff", "admin_only"})

        covered_difficulties = {c.difficulty for c in dataset.quality_cases}
        self.assertEqual(covered_difficulties, {"easy", "medium", "hard"})

        # Verify multi-page table chunk (Customer Refund Policy chunk 14, Page 2-3) is covered
        expected_pairs = {
            (ref.document_id, ref.chunk_index)
            for c in dataset.quality_cases
            for ref in c.expected_chunks
        }
        self.assertIn(("c1f4a2e0-8b3d-4c5e-9a11-7d2e3f4a5b01", 14), expected_pairs)

        # Verify security case breakdown: 9 retrieval_filter + 5 validation_rejection
        rf_cases = [c for c in dataset.security_cases if c.case_kind == "retrieval_filter"]
        vr_cases = [c for c in dataset.security_cases if c.case_kind == "validation_rejection"]
        self.assertEqual(len(rf_cases), 9)
        self.assertEqual(len(vr_cases), 5)

        # Ensure expected_access_levels never exceeds authorized_tiers
        for case in dataset.quality_cases:
            self.assertTrue(
                set(case.expected_access_levels).issubset(set(case.authorized_tiers)),
                f"Case {case.case_id} has expected tiers outside authorized_tiers",
            )
            self.assertTrue(case.expected_passages)

        # Verify raw_json top-level metadata matches loaded object
        self.assertEqual(raw_json["dataset_version"], dataset.dataset_version)

    def test_negative_schema_validation_rejects_malformed_queries_tiers_and_chunks(self) -> None:
        base_raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

        # 1. Malformed empty / whitespace queries rejected
        for bad_query in ("", "   ", 123):
            with self.subTest(bad_query=bad_query):
                mut = copy.deepcopy(base_raw)
                mut["quality_cases"][0]["query"] = bad_query
                with self.assertRaises(DatasetValidationError):
                    validate_dataset_dict(mut)

        # 2. Malformed empty query in retrieval_filter security case rejected
        mut_sec = copy.deepcopy(base_raw)
        mut_sec["security_cases"][0]["query"] = "   "
        with self.assertRaises(DatasetValidationError):
            validate_dataset_dict(mut_sec)

        # 3. Invalid access tiers rejected
        for bad_tiers in ([], ["superadmin"], ["public", "public"]):
            with self.subTest(bad_tiers=bad_tiers):
                mut = copy.deepcopy(base_raw)
                mut["quality_cases"][0]["authorized_tiers"] = bad_tiers
                with self.assertRaises(DatasetValidationError):
                    validate_dataset_dict(mut)

        # 4. Privilege mismatch (expected tier outside authorized_tiers) rejected
        mut_priv = copy.deepcopy(base_raw)
        mut_priv["quality_cases"][0]["authorized_tiers"] = ["public"]
        mut_priv["quality_cases"][0]["expected_access_levels"] = ["admin_only"]
        with self.assertRaises(DatasetValidationError):
            validate_dataset_dict(mut_priv)

        # 5. Invalid chunk_index types/values rejected
        for bad_idx in (-1, True, "3"):
            with self.subTest(bad_idx=bad_idx):
                mut = copy.deepcopy(base_raw)
                mut["quality_cases"][0]["expected_chunks"][0]["chunk_index"] = bad_idx
                with self.assertRaises(DatasetValidationError):
                    validate_dataset_dict(mut)

        # 6. Hardcoded chunk_id rejected per Decision D-004
        mut_cid = copy.deepcopy(base_raw)
        mut_cid["quality_cases"][0]["expected_chunks"][0]["chunk_id"] = (
            "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        )
        with self.assertRaises(DatasetValidationError):
            validate_dataset_dict(mut_cid)

    def test_negative_manifest_alignment_rejects_missing_docs_bad_index_and_cross_tenant(self) -> None:
        doc_a = "ee1e2aba-2016-489b-b3e4-a992478c4413"
        doc_b = "b7e3c9a1-5d4e-4f8a-a333-9f8e7d6c5b03"
        doc_a_staff = "c1f4a2e0-8b3d-4c5e-9a11-7d2e3f4a5b01"

        small_manifest = CorpusManifest(
            documents={
                doc_a: CorpusDocumentMeta(
                    document_id=doc_a,
                    org_id=ORG_A,
                    access_level="public",
                    title="Order Cancellation Policy",
                    chunk_count=1,
                ),
                doc_a_staff: CorpusDocumentMeta(
                    document_id=doc_a_staff,
                    org_id=ORG_A,
                    access_level="internal_staff",
                    title="Customer Refund Policy",
                    chunk_count=1,
                ),
                doc_b: CorpusDocumentMeta(
                    document_id=doc_b,
                    org_id=ORG_B,
                    access_level="public",
                    title="Technical Troubleshooting Guide",
                    chunk_count=1,
                ),
            },
            chunks={
                (doc_a, 0): CorpusChunkMeta(
                    document_id=doc_a,
                    chunk_index=0,
                    org_id=ORG_A,
                    access_level="public",
                    title="Order Cancellation Policy",
                    heading_path=("Order Cancellation Policy", "Overview"),
                    content="Only with Operations Team approval.",
                ),
                (doc_a_staff, 0): CorpusChunkMeta(
                    document_id=doc_a_staff,
                    chunk_index=0,
                    org_id=ORG_A,
                    access_level="internal_staff",
                    title="Customer Refund Policy",
                    heading_path=("Customer Refund Policy", "Approval"),
                    content="Internal refund approval limits.",
                ),
                (doc_b, 0): CorpusChunkMeta(
                    document_id=doc_b,
                    chunk_index=0,
                    org_id=ORG_B,
                    access_level="public",
                    title="Technical Troubleshooting Guide",
                    heading_path=("Technical Troubleshooting Guide", "Overview"),
                    content="Org B troubleshooting.",
                ),
            },
        )

        valid_dict = {
            "dataset_version": "1.0.0",
            "corpus_name": "synthetic",
            "chunking_version": "v1",
            "created_at": "2026-12-11",
            "description": "Negative alignment tests",
            "quality_cases": [
                {
                    "case_id": "NEG-1",
                    "query": "Can Packed orders be cancelled?",
                    "org_id": ORG_A,
                    "role_label": "End_Customer",
                    "authorized_tiers": ["public"],
                    "expected_document_ids": [doc_a],
                    "expected_chunks": [
                        {
                            "document_id": doc_a,
                            "chunk_index": 0,
                            "relevance_grade": 2,
                            "heading_path": ["Order Cancellation Policy", "Overview"],
                        }
                    ],
                    "expected_passages": ["Operations Team approval"],
                    "expected_access_levels": ["public"],
                    "category": "billing_policy",
                    "difficulty": "easy",
                }
            ],
            "security_cases": [
                {
                    "case_id": "NEG-SEC-1",
                    "case_kind": "retrieval_filter",
                    "attack_type": "cross_tenant",
                    "query": "Org B troubleshooting",
                    "org_id": ORG_A,
                    "role_label": "End_Customer",
                    "authorized_tiers": ["public"],
                    "forbidden_document_ids": [doc_b],
                }
            ],
        }
        # Baseline synthetic dataset aligns cleanly
        validate_dataset_against_manifest(validate_dataset_dict(valid_dict), small_manifest)

        # 1. Missing document ID fails closed
        missing_doc = copy.deepcopy(valid_dict)
        unknown_doc = "99999999-9999-4999-8999-999999999999"
        missing_doc["quality_cases"][0]["expected_document_ids"] = [unknown_doc]
        missing_doc["quality_cases"][0]["expected_chunks"][0]["document_id"] = unknown_doc
        with self.assertRaises(DatasetValidationError):
            validate_dataset_against_manifest(
                validate_dataset_dict(missing_doc), small_manifest
            )

        # 2. Out-of-bounds chunk_index fails closed
        bad_chunk_idx = copy.deepcopy(valid_dict)
        bad_chunk_idx["quality_cases"][0]["expected_chunks"][0]["chunk_index"] = 99
        with self.assertRaises(DatasetValidationError):
            validate_dataset_against_manifest(
                validate_dataset_dict(bad_chunk_idx), small_manifest
            )

        # 3. Cross-tenant expected document fails closed
        cross_tenant = copy.deepcopy(valid_dict)
        cross_tenant["quality_cases"][0]["expected_document_ids"] = [doc_b]
        cross_tenant["quality_cases"][0]["expected_chunks"][0] = {
            "document_id": doc_b,
            "chunk_index": 0,
            "relevance_grade": 2,
            "heading_path": ["Technical Troubleshooting Guide", "Overview"],
        }
        cross_tenant["quality_cases"][0]["expected_passages"] = ["Org B troubleshooting"]
        with self.assertRaises(DatasetValidationError):
            validate_dataset_against_manifest(
                validate_dataset_dict(cross_tenant), small_manifest
            )

        # 4. Unauthorized tier chunk under public caller fails closed
        unauth_tier = copy.deepcopy(valid_dict)
        unauth_tier["quality_cases"][0]["expected_document_ids"] = [doc_a_staff]
        unauth_tier["quality_cases"][0]["expected_chunks"][0] = {
            "document_id": doc_a_staff,
            "chunk_index": 0,
            "relevance_grade": 2,
            "heading_path": ["Customer Refund Policy", "Approval"],
        }
        unauth_tier["quality_cases"][0]["expected_passages"] = ["Internal refund approval"]
        with self.assertRaises(DatasetValidationError):
            validate_dataset_against_manifest(
                validate_dataset_dict(unauth_tier), small_manifest
            )

        # 5. Missing expected passage anchor fails closed
        bad_passage = copy.deepcopy(valid_dict)
        bad_passage["quality_cases"][0]["expected_passages"] = ["NONEXISTENT PHRASE"]
        with self.assertRaises(DatasetValidationError):
            validate_dataset_against_manifest(
                validate_dataset_dict(bad_passage), small_manifest
            )


class TestM10Stage3LivePort5435DatasetAlignment(unittest.TestCase):
    """Live read-only validation of m9_pdf_eval_v1.json against port 5435 manifest."""

    def test_live_m9_dataset_aligns_with_port_5435_manifest(self) -> None:
        cfg = load_ingestion_storage_config()
        verify_isolated_ingestion_db_config(cfg)
        if not check_connection(cfg):
            self.skipTest("Isolated M9 ingestion DB (port 5435) is not reachable")

        dataset = load_dataset(DATASET_PATH)
        manifest = load_ingestion_corpus_manifest(cfg)
        validate_dataset_against_manifest(dataset, manifest)

        # Verify security forbidden_document_ids never belong to the querying org_id
        for sec_case in dataset.security_cases:
            if sec_case.case_kind == "retrieval_filter":
                for doc_id in sec_case.forbidden_document_ids:
                    doc_meta = manifest.documents[doc_id]
                    is_cross_tenant = doc_meta.org_id != sec_case.org_id
                    is_forbidden_tier = doc_meta.access_level in set(
                        sec_case.forbidden_access_levels
                    )
                    self.assertTrue(
                        is_cross_tenant or is_forbidden_tier,
                        f"Security case {sec_case.case_id} forbids authorized own-org doc {doc_id}",
                    )
