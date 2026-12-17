"""Unit and read-only integration tests for M10 Stage 1: M9 DB Guard & Corpus Manifest Loader."""

from __future__ import annotations

import dataclasses
from typing import Any, List, Optional, Tuple
import unittest
import uuid

import psycopg

from src.rag.chunking.models import DocumentChunk, compute_content_hash
from src.rag.embeddings import DeterministicMockEmbeddingClient, EmbeddingPipeline
from src.rag.evaluation import (
    CorpusManifest,
    DatasetValidationError,
    EvaluationExecutionError,
    REQUIRED_INGESTION_TABLES,
    build_corpus_manifest_from_rows,
    extract_heading_path_from_content,
    load_ingestion_corpus_manifest,
    summarize_corpus_manifest,
    verify_isolated_eval_db_config,
    verify_isolated_ingestion_db,
    verify_isolated_ingestion_db_config,
)
from src.rag.ingestion.models import load_ingestion_storage_config
from src.rag.storage import PgVectorStore, StorageConfig, check_connection

ORG_A_V4 = "11111111-1111-4111-8111-111111111111"
ORG_B_V4 = "22222222-2222-4222-8222-222222222222"
ORG_A_NON_V4 = "11111111-1111-1111-1111-111111111111"

DOC_A1 = "ee1e2aba-2016-489b-b3e4-a992478c4413"
DOC_A2 = "c1f4a2e0-8b3d-4c5e-9a11-7d2e3f4a5b01"
DOC_B1 = "b7e3c9a1-5d4e-4f8a-a333-9f8e7d6c5b03"

EXPECTED_M10_BENCHMARK_SIGNATURE = frozenset(
    {
        (ORG_A_V4, DOC_A1, "public", 13),
        (ORG_A_V4, DOC_A2, "internal_staff", 18),
        (ORG_A_V4, "a4d9e8b2-1c3f-4a7d-8e22-6c5b4a3d2e02", "admin_only", 12),
        (ORG_B_V4, DOC_B1, "public", 16),
        (ORG_B_V4, "6bc23c9f-0ac4-40cf-a762-ce6da951e413", "internal_staff", 12),
    }
)


class _FakeIngestionCursor:
    """Offline cursor double supporting DB guard checks and parameterized manifest SELECT."""

    def __init__(
        self,
        current_db: str,
        public_tables: List[str],
        rows: Optional[List[Tuple[Any, ...]]] = None,
    ) -> None:
        self._current_db = current_db
        self._public_tables = [(name,) for name in public_tables]
        self._rows = list(rows or [])
        self.executed: List[Tuple[str, Any]] = []
        self._last_mode = ""

    def __enter__(self) -> "_FakeIngestionCursor":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))
        lower = sql.lower()
        if "select current_database()" in lower:
            self._last_mode = "db"
        elif "information_schema.tables" in lower:
            self._last_mode = "tables"
        elif "from knowledge_base_articles" in lower:
            self._last_mode = "rows"
        else:
            self._last_mode = ""

    def fetchone(self) -> Optional[Tuple[str]]:
        if self._last_mode == "db":
            return (self._current_db,)
        return None

    def fetchall(self) -> List[Tuple[Any, ...]]:
        if self._last_mode == "tables":
            return list(self._public_tables)
        if self._last_mode == "rows":
            return list(self._rows)
        return []


class _FakeIngestionConnection:
    """Offline connection double for verify_isolated_ingestion_db and manifest tests."""

    def __init__(
        self,
        current_db: str,
        public_tables: List[str],
        rows: Optional[List[Tuple[Any, ...]]] = None,
    ) -> None:
        self._cursor = _FakeIngestionCursor(current_db, public_tables, rows=rows)

    def cursor(self) -> _FakeIngestionCursor:
        return self._cursor


class TestM10Stage1IngestionDBGuard(unittest.TestCase):
    """Offline tests for port 5435 M9 ingestion DB isolation guard."""

    def test_accepts_isolated_local_5435_configs_and_urls(self) -> None:
        for cfg in (
            StorageConfig(host="localhost", port=5435, database="rag_ingestion_db"),
            StorageConfig(host="127.0.0.1", port=5435, database="rag_ingestion_db"),
            StorageConfig(host="::1", port=5435, database="rag_ingestion_db"),
            StorageConfig(
                database_url="postgresql://postgres:secret@127.0.0.1:5435/rag_ingestion_db"
            ),
        ):
            host, port, db_name = verify_isolated_ingestion_db_config(cfg)
            self.assertIn(host, {"localhost", "127.0.0.1", "::1"})
            self.assertEqual(port, 5435)
            self.assertEqual(db_name, "rag_ingestion_db")

    def test_rejects_m7_5434_backend_5433_host_5432_and_non_local_hosts(self) -> None:
        secret_dsn = "postgresql://user:SecretM9Pass!@127.0.0.1:5434/rag_storage_db"
        bad_configs = [
            StorageConfig(),  # Default M7 5434 / rag_storage_db must be rejected
            StorageConfig(host="localhost", port=5434, database="rag_ingestion_db"),
            StorageConfig(host="localhost", port=5433, database="rag_ingestion_db"),
            StorageConfig(host="localhost", port=5432, database="rag_ingestion_db"),
            StorageConfig(host="db.prod.internal", port=5435, database="rag_ingestion_db"),
            StorageConfig(host="127.0.0.1", port=5435, database="rag_storage_db"),
            StorageConfig(database_url=secret_dsn),
            StorageConfig(database_url="mysql://postgres:pw@127.0.0.1:5435/rag_ingestion_db"),
            StorageConfig(database_url="postgresql://postgres:pw@127.0.0.1/rag_ingestion_db"),
        ]
        for cfg in bad_configs:
            with self.subTest(cfg=cfg):
                with self.assertRaises(EvaluationExecutionError) as ctx:
                    verify_isolated_ingestion_db_config(cfg)
                self.assertNotIn("SecretM9Pass!", str(ctx.exception))

    def test_m7_guard_still_rejects_5435(self) -> None:
        m9_cfg = StorageConfig(host="localhost", port=5435, database="rag_ingestion_db")
        with self.assertRaises(EvaluationExecutionError):
            verify_isolated_eval_db_config(m9_cfg)

    def test_live_schema_and_db_identity_verification(self) -> None:
        cfg = StorageConfig(host="localhost", port=5435, database="rag_ingestion_db")
        good_conn = _FakeIngestionConnection(
            "rag_ingestion_db",
            sorted(REQUIRED_INGESTION_TABLES),
        )
        self.assertEqual(
            verify_isolated_ingestion_db(cfg, conn=good_conn),
            ("localhost", 5435, "rag_ingestion_db"),
        )

        # Wrong DB identity fails closed
        with self.assertRaises(EvaluationExecutionError):
            verify_isolated_ingestion_db(
                cfg,
                conn=_FakeIngestionConnection(
                    "rag_storage_db", sorted(REQUIRED_INGESTION_TABLES)
                ),
            )

        # Missing ingestion_jobs or knowledge_base_articles fails closed
        with self.assertRaises(EvaluationExecutionError):
            verify_isolated_ingestion_db(
                cfg,
                conn=_FakeIngestionConnection(
                    "rag_ingestion_db", ["organizations", "knowledge_base_articles"]
                ),
            )

        # Shared backend tables fail closed
        for forbidden in ("alembic_version", "users", "tickets", "customers", "invoices"):
            with self.subTest(forbidden=forbidden):
                with self.assertRaises(EvaluationExecutionError):
                    verify_isolated_ingestion_db(
                        cfg,
                        conn=_FakeIngestionConnection(
                            "rag_ingestion_db",
                            sorted(REQUIRED_INGESTION_TABLES | {forbidden}),
                        ),
                    )


class TestM10Stage1ManifestBuilder(unittest.TestCase):
    """Offline tests for breadcrumb extraction, row validation, and tenant/tier isolation."""

    def test_extract_heading_path_from_prose_and_table_breadcrumbs(self) -> None:
        prose_content = (
            "[Document: Customer Refund Policy > Page 1 > 1. Purpose and Scope]\n\n"
            "1. Purpose and Scope\nThis policy explains refunds."
        )
        self.assertEqual(
            extract_heading_path_from_content(prose_content, "Customer Refund Policy"),
            ("Customer Refund Policy", "Page 1", "1. Purpose and Scope"),
        )

        table_content = (
            "[Document: Customer Refund Policy > 5.2 Approval levels > Page 2 "
            "| Type: table | Table: 5.2 Approval levels (Part 1/1)]\n"
            "TableID: tbl-002 | Columns: Refund amount | Approved by"
        )
        self.assertEqual(
            extract_heading_path_from_content(table_content, "Customer Refund Policy"),
            ("Customer Refund Policy", "5.2 Approval levels", "Page 2"),
        )

        self.assertEqual(
            extract_heading_path_from_content("Plain fallback body", "Fallback Title"),
            ("Fallback Title",),
        )

    def test_build_corpus_manifest_from_rows_and_summarize(self) -> None:
        rows = [
            {
                "document_id": DOC_A1,
                "org_id": ORG_A_V4,
                "chunk_index": 0,
                "title": "Order Cancellation Policy",
                "content": "[Document: Order Cancellation Policy > Page 1 > 1. Overview]\n\nOverview text.",
                "access_level": "public",
            },
            {
                "document_id": DOC_A1,
                "org_id": ORG_A_V4,
                "chunk_index": 1,
                "title": "Order Cancellation Policy",
                "content": "[Document: Order Cancellation Policy > 2. Status > Page 1 | Type: table | Table: T1 (Part 1/1)]\nTableID: tbl-001",
                "access_level": "public",
            },
            {
                "document_id": DOC_B1,
                "org_id": ORG_B_V4,
                "chunk_index": 0,
                "title": "Technical Troubleshooting Guide",
                "content": "[Document: Technical Troubleshooting Guide > Page 1 > 1. Purpose]\n\nSteps.",
                "access_level": "public",
            },
        ]
        manifest = build_corpus_manifest_from_rows(rows)
        self.assertIsInstance(manifest, CorpusManifest)
        self.assertTrue(dataclasses.is_dataclass(manifest))
        self.assertEqual(len(manifest.documents), 2)
        self.assertEqual(len(manifest.chunks), 3)
        self.assertEqual(
            manifest.chunks[(DOC_A1, 1)].heading_path,
            ("Order Cancellation Policy", "2. Status", "Page 1"),
        )

        summary = summarize_corpus_manifest(manifest)
        self.assertEqual(summary["total_documents"], 2)
        self.assertEqual(summary["total_chunks"], 3)
        self.assertEqual(summary["by_org"][ORG_A_V4]["chunk_count"], 2)
        self.assertEqual(summary["by_org"][ORG_B_V4]["chunk_count"], 1)

    def test_build_corpus_manifest_from_rows_fail_closed_invariants(self) -> None:
        base_row = {
            "document_id": DOC_A1,
            "org_id": ORG_A_V4,
            "chunk_index": 0,
            "title": "Order Cancellation Policy",
            "content": "[Document: Order Cancellation Policy > Page 1 > 1. Overview]\n\nBody",
            "access_level": "public",
        }

        # Empty rows rejected
        with self.assertRaises(DatasetValidationError):
            build_corpus_manifest_from_rows([])

        # Non-v4 org_id rejected
        with self.assertRaises(DatasetValidationError):
            build_corpus_manifest_from_rows([{**base_row, "org_id": ORG_A_NON_V4}])

        # Bool chunk_index rejected
        with self.assertRaises(DatasetValidationError):
            build_corpus_manifest_from_rows([{**base_row, "chunk_index": True}])

        # Non-contiguous chunk indices rejected
        with self.assertRaises(DatasetValidationError):
            build_corpus_manifest_from_rows([base_row, {**base_row, "chunk_index": 2}])

        # Duplicate chunk key rejected
        with self.assertRaises(DatasetValidationError):
            build_corpus_manifest_from_rows([base_row, dict(base_row)])

        # Inconsistent access_level within same document rejected
        with self.assertRaises(DatasetValidationError):
            build_corpus_manifest_from_rows(
                [base_row, {**base_row, "chunk_index": 1, "access_level": "internal_staff"}]
            )

        # Tenant boundary violation rejected when org_id filter specified
        with self.assertRaises(DatasetValidationError):
            build_corpus_manifest_from_rows(
                [{**base_row, "org_id": ORG_B_V4}], org_id=ORG_A_V4
            )

        # Tier boundary violation rejected when authorized_tiers filter specified
        with self.assertRaises(DatasetValidationError):
            build_corpus_manifest_from_rows(
                [{**base_row, "access_level": "admin_only"}],
                authorized_tiers=["public", "internal_staff"],
            )

    def test_load_ingestion_corpus_manifest_offline_with_fake_connection(self) -> None:
        cfg = StorageConfig(host="localhost", port=5435, database="rag_ingestion_db")
        fake_rows = [
            (
                DOC_A2,
                ORG_A_V4,
                0,
                "Customer Refund Policy",
                "[Document: Customer Refund Policy > Page 1 > 1. Purpose]\n\nRefund scope.",
                "internal_staff",
            ),
        ]
        conn = _FakeIngestionConnection(
            "rag_ingestion_db", sorted(REQUIRED_INGESTION_TABLES), rows=fake_rows
        )
        manifest = load_ingestion_corpus_manifest(
            cfg,
            org_id=ORG_A_V4,
            authorized_tiers=["public", "internal_staff"],
            conn=conn,
        )
        self.assertEqual(len(manifest.documents), 1)
        self.assertEqual(len(manifest.chunks), 1)
        self.assertEqual(manifest.documents[DOC_A2].access_level, "internal_staff")
        select_calls = [
            (sql, params)
            for sql, params in conn._cursor.executed
            if "from knowledge_base_articles" in sql.lower()
        ]
        self.assertEqual(len(select_calls), 1)
        sql_text, sql_params = select_calls[0]
        self.assertIn("org_id = %(org_id)s", sql_text)
        self.assertIn("access_level = ANY(%(authorized_tiers)s)", sql_text)
        self.assertEqual(sql_params["org_id"], ORG_A_V4)
        self.assertEqual(sql_params["authorized_tiers"], ["public", "internal_staff"])

        # Refuses port 5434 config without touching connection
        bad_cfg = StorageConfig(host="localhost", port=5434, database="rag_storage_db")
        with self.assertRaises(EvaluationExecutionError):
            load_ingestion_corpus_manifest(bad_cfg, conn=conn)


class TestM10Stage1LiveReadOnlyPort5435(unittest.TestCase):
    """Layer B: Live read-only benchmark tests against clean 5-doc / 71-chunk M10 DB (port 5435)."""

    def _get_live_m9_config(self) -> StorageConfig:
        cfg = load_ingestion_storage_config()
        verify_isolated_ingestion_db_config(cfg)
        if not check_connection(cfg):
            self.skipTest("Isolated M9 ingestion DB (port 5435) is not reachable")
        return cfg

    def _require_clean_m10_benchmark_corpus(self, cfg: StorageConfig) -> None:
        """Skip Layer B benchmark checks unless port 5435 holds the exact 5-doc / 71-chunk M10 corpus."""
        verify_isolated_ingestion_db(cfg)
        with psycopg.connect(cfg.dsn, connect_timeout=5) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("SET TRANSACTION READ ONLY;")
                    cur.execute(
                        "SELECT org_id::text, document_id::text, access_level, COUNT(*) "
                        "FROM knowledge_base_articles "
                        "GROUP BY org_id, document_id, access_level;"
                    )
                    actual = frozenset(
                        (str(r[0]), str(r[1]), str(r[2]), int(r[3]))
                        for r in cur.fetchall()
                    )
        if not actual:
            self.skipTest(
                "Clean 5-doc / 71-chunk M10 benchmark corpus is absent on port 5435 "
                "(knowledge_base_articles has 0 rows; expected on a fresh clone)"
            )
        if actual != EXPECTED_M10_BENCHMARK_SIGNATURE:
            total_chunks = sum(row[3] for row in actual)
            self.skipTest(
                "Clean 5-doc / 71-chunk v4 M10 benchmark corpus is not exclusively loaded on port 5435 "
                f"(found {len(actual)} documents / {total_chunks} chunks)"
            )

    def test_live_m9_db_guard_and_read_only_transaction_enforced(self) -> None:
        cfg = self._get_live_m9_config()
        self.assertEqual(
            verify_isolated_ingestion_db(cfg),
            (cfg.host, 5435, "rag_ingestion_db"),
        )

        # Explicitly verify PostgreSQL rejects writes inside a READ ONLY transaction
        with psycopg.connect(cfg.dsn, connect_timeout=5) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("SET TRANSACTION READ ONLY;")
                    cur.execute("SHOW transaction_read_only;")
                    self.assertEqual(cur.fetchone()[0], "on")
                    with self.assertRaises(psycopg.errors.ReadOnlySqlTransaction):
                        cur.execute(
                            "INSERT INTO organizations (id, name, slug) "
                            "VALUES ('99999999-9999-4999-8999-999999999999', 'NoWrite', 'nowrite');"
                        )

    def test_live_load_full_m9_manifest_and_verify_tenant_and_tier_isolation(self) -> None:
        cfg = self._get_live_m9_config()
        self._require_clean_m10_benchmark_corpus(cfg)
        manifest = load_ingestion_corpus_manifest(cfg)
        summary = summarize_corpus_manifest(manifest)

        self.assertEqual(summary["total_documents"], 5)
        self.assertEqual(summary["total_chunks"], 71)
        self.assertEqual(summary["by_org"][ORG_A_V4]["document_count"], 3)
        self.assertEqual(summary["by_org"][ORG_A_V4]["chunk_count"], 43)
        self.assertEqual(summary["by_org"][ORG_B_V4]["document_count"], 2)
        self.assertEqual(summary["by_org"][ORG_B_V4]["chunk_count"], 28)

        # Verify every chunk has populated required fields
        for key, chunk in manifest.chunks.items():
            self.assertEqual(key, (chunk.document_id, chunk.chunk_index))
            self.assertTrue(chunk.title)
            self.assertTrue(chunk.content.strip())
            self.assertTrue(chunk.heading_path)
            self.assertIn(chunk.access_level, {"public", "internal_staff", "admin_only"})

        # Tenant + End_Customer ('public' only) isolation on Org A
        org_a_public = load_ingestion_corpus_manifest(
            cfg, org_id=ORG_A_V4, authorized_tiers=["public"]
        )
        self.assertEqual(len(org_a_public.documents), 1)
        self.assertEqual(len(org_a_public.chunks), 13)
        self.assertTrue(
            all(
                d.org_id == ORG_A_V4 and d.access_level == "public"
                for d in org_a_public.documents.values()
            )
        )

        # Tenant + Support_Agent ('public', 'internal_staff') isolation on Org A (excludes admin_only)
        org_a_agent = load_ingestion_corpus_manifest(
            cfg, org_id=ORG_A_V4, authorized_tiers=["public", "internal_staff"]
        )
        self.assertEqual(len(org_a_agent.documents), 2)
        self.assertEqual(len(org_a_agent.chunks), 31)
        self.assertTrue(
            all(
                d.org_id == ORG_A_V4 and d.access_level in {"public", "internal_staff"}
                for d in org_a_agent.documents.values()
            )
        )

        # Tenant isolation on Org B
        org_b_agent = load_ingestion_corpus_manifest(
            cfg, org_id=ORG_B_V4, authorized_tiers=["public", "internal_staff"]
        )
        self.assertEqual(len(org_b_agent.documents), 2)
        self.assertEqual(len(org_b_agent.chunks), 28)
        self.assertTrue(all(d.org_id == ORG_B_V4 for d in org_b_agent.documents.values()))

    def test_live_non_superuser_app_user_rls_enforced_read_only(self) -> None:
        base_cfg = self._get_live_m9_config()
        self._require_clean_m10_benchmark_corpus(base_cfg)
        app_cfg = StorageConfig(
            host=base_cfg.host,
            port=base_cfg.port,
            database=base_cfg.database,
            user="app_user",
            password="app_password",
        )
        # With verified org_id, RLS permits reading Org B chunks in READ ONLY mode
        org_b_manifest = load_ingestion_corpus_manifest(
            app_cfg, org_id=ORG_B_V4, authorized_tiers=["public"]
        )
        self.assertEqual(len(org_b_manifest.documents), 1)
        self.assertEqual(len(org_b_manifest.chunks), 16)
        self.assertTrue(all(d.org_id == ORG_B_V4 for d in org_b_manifest.documents.values()))

        # Without org_id bound, app_user RLS fail-closes with 0 rows -> DatasetValidationError
        with self.assertRaises(DatasetValidationError):
            load_ingestion_corpus_manifest(app_cfg)


class TestM10Stage1LiveEphemeralPort5435(unittest.TestCase):
    """Layer A: Self-contained live port-5435 manifest & RLS tests (fresh-clone safe)."""

    def test_live_ephemeral_uuid_v4_manifest_tier_isolation_and_app_user_rls(self) -> None:
        cfg = load_ingestion_storage_config()
        verify_isolated_ingestion_db_config(cfg)
        if not check_connection(cfg):
            self.skipTest("Isolated M9 ingestion DB (port 5435) is not reachable")

        org_a = str(uuid.uuid4())
        org_b = str(uuid.uuid4())
        doc_a_pub = str(uuid.uuid4())
        doc_a_staff = str(uuid.uuid4())
        doc_a_admin = str(uuid.uuid4())
        doc_b_pub = str(uuid.uuid4())

        pipeline = EmbeddingPipeline(DeterministicMockEmbeddingClient())

        def _make_chunk(
            org_id: str,
            doc_id: str,
            idx: int,
            title: str,
            section: str,
            body: str,
            tier: str,
        ) -> DocumentChunk:
            content = f"[Document: {title} > Page 1 > {section}]\n\n{body}"
            return DocumentChunk(
                chunk_id=str(uuid.uuid4()),
                org_id=org_id,
                document_id=doc_id,
                chunk_index=idx,
                title=title,
                content=content,
                access_level=tier,
                heading_path=[title, "Page 1", section],
                token_count_est=max(1, len(content.split())),
                content_hash=compute_content_hash(content),
            )

        batches = [
            (
                doc_a_pub,
                org_a,
                pipeline.embed_chunks(
                    [
                        _make_chunk(
                            org_a,
                            doc_a_pub,
                            0,
                            "Ephemeral Public Guide",
                            "1. Overview",
                            "Public shipping SLA details.",
                            "public",
                        )
                    ]
                ),
            ),
            (
                doc_a_staff,
                org_a,
                pipeline.embed_chunks(
                    [
                        _make_chunk(
                            org_a,
                            doc_a_staff,
                            0,
                            "Ephemeral Staff Runbook",
                            "1. Escalation",
                            "Internal staff refund escalation workflow.",
                            "internal_staff",
                        )
                    ]
                ),
            ),
            (
                doc_a_admin,
                org_a,
                pipeline.embed_chunks(
                    [
                        _make_chunk(
                            org_a,
                            doc_a_admin,
                            0,
                            "Ephemeral Admin Policy",
                            "1. Keys",
                            "Admin-only webhook secret rotation.",
                            "admin_only",
                        )
                    ]
                ),
            ),
            (
                doc_b_pub,
                org_b,
                pipeline.embed_chunks(
                    [
                        _make_chunk(
                            org_b,
                            doc_b_pub,
                            0,
                            "Ephemeral Org B Guide",
                            "1. Support",
                            "Org B public troubleshooting guide.",
                            "public",
                        )
                    ]
                ),
            ),
        ]

        app_cfg = StorageConfig(
            host=cfg.host,
            port=cfg.port,
            database=cfg.database,
            user="app_user",
            password="app_password",
        )

        with PgVectorStore(cfg) as store:
            try:
                store.seed_organizations(
                    [
                        (org_a, "M10 Ephemeral Org A", f"m10-eph-a-{org_a[:8]}"),
                        (org_b, "M10 Ephemeral Org B", f"m10-eph-b-{org_b[:8]}"),
                    ]
                )
                for doc_id, owner_org, embedded in batches:
                    store.replace_document_chunks(doc_id, owner_org, embedded)

                # Tenant-scoped full read across all 3 tiers in READ ONLY mode
                org_a_full = load_ingestion_corpus_manifest(cfg, org_id=org_a)
                self.assertEqual(set(org_a_full.documents.keys()), {doc_a_pub, doc_a_staff, doc_a_admin})
                self.assertEqual(len(org_a_full.chunks), 3)

                # Public tier filtering (End_Customer)
                org_a_pub = load_ingestion_corpus_manifest(
                    cfg, org_id=org_a, authorized_tiers=["public"]
                )
                self.assertEqual(set(org_a_pub.documents.keys()), {doc_a_pub})

                # Staff tier filtering (Support_Agent) excludes admin_only and Org B
                org_a_staff = load_ingestion_corpus_manifest(
                    cfg, org_id=org_a, authorized_tiers=["public", "internal_staff"]
                )
                self.assertEqual(set(org_a_staff.documents.keys()), {doc_a_pub, doc_a_staff})

                # Non-superuser app_user RLS: scoped tenant succeeds in READ ONLY mode
                app_org_b = load_ingestion_corpus_manifest(
                    app_cfg, org_id=org_b, authorized_tiers=["public"]
                )
                self.assertEqual(set(app_org_b.documents.keys()), {doc_b_pub})

                # Non-superuser app_user without app.current_org_id sees 0 rows
                with psycopg.connect(app_cfg.dsn, connect_timeout=5) as app_conn:
                    with app_conn.cursor() as cur:
                        cur.execute(
                            "SELECT count(*) FROM knowledge_base_articles WHERE document_id = ANY(%s::uuid[]);",
                            ([doc_a_pub, doc_a_staff, doc_a_admin, doc_b_pub],),
                        )
                        self.assertEqual(cur.fetchone()[0], 0)
            finally:
                for doc_id, owner_org, _ in batches:
                    try:
                        store.delete_document(doc_id, owner_org)
                    except Exception:
                        pass
                with psycopg.connect(cfg.dsn, connect_timeout=5) as clean_conn:
                    with clean_conn.transaction():
                        with clean_conn.cursor() as cur:
                            cur.execute(
                                "DELETE FROM organizations WHERE id = ANY(%s::uuid[]);",
                                ([org_a, org_b],),
                            )
