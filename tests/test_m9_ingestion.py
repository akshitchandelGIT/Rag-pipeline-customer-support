"""Automated test suite for M9 Independent Document Ingestion Pipeline.

Stage 1 tests grounded in:
- docs/plans/09-document-ingestion-plan.md
- docs/specs/SPEC-09-document-ingestion.md (§3.2, §3.3, §4.2, §5, §10, §11 Stage 1)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple
from unittest.mock import MagicMock, patch
import uuid

import psycopg
import pypdf
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

from src.rag.chunking.models import (
    DocumentChunk,
    compute_content_hash,
    estimate_tokens,
    generate_chunk_id,
)
from src.rag.embeddings.client import (
    DeterministicMockEmbeddingClient,
    HAS_SENTENCE_TRANSFORMERS,
    SentenceTransformerEmbeddingClient,
)
from src.rag.embeddings.models import EmbeddedChunk
from src.rag.ingestion import (
    CallerContext,
    CorruptPdfError,
    DEFAULT_INGESTION_POSTGRES_DB,
    DEFAULT_INGESTION_POSTGRES_PORT,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_FILE_BYTES,
    DocumentIngestionPipeline,
    DocumentStatusSummary,
    EmptyPdfError,
    EncryptedPdfError,
    ExtractedPdfDocument,
    ExtractedPdfPage,
    ExtractedProseBlock,
    ExtractedTable,
    IngestionConfig,
    IngestionConfigError,
    IngestionError,
    IngestionJob,
    IngestionJobRepository,
    IngestionPipelineResult,
    IngestionValidationError,
    IngestionWorker,
    JobConflictError,
    JobLeaseLostError,
    JobNotFoundError,
    LocalStagingStore,
    NormalizedTable,
    PdfExtractionError,
    PdfLimitError,
    PdfPlumberExtractor,
    ScannedPdfError,
    StagingStorageError,
    chunk_normalized_table,
    clean_extracted_page_text,
    ensure_chunks_within_token_budget,
    flatten_table_headers,
    has_pdf_magic_bytes,
    load_ingestion_storage_config,
    normalize_table,
    run_worker,
    sanitize_error_message,
    sanitize_prose_for_m3,
    stitch_multipage_tables,
    validate_pdf_magic_bytes,
)
from src.rag.storage import (
    PgVectorStore,
    StorageConfig,
    StorageConnectionError,
    StorageValidationError,
    check_connection,
    set_tenant_session_context,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
COMPOSE_FILE = REPO_ROOT / "docker" / "docker-compose.ingestion-db.yml"
INIT_SQL_FILE = REPO_ROOT / "docker" / "init-ingestion-db.sql"

ORG_A_V4 = "11111111-1111-4111-8111-111111111111"
ORG_B_V4 = "22222222-2222-4222-8222-222222222222"
ORG_A_NON_V4 = "11111111-1111-1111-1111-111111111111"

INGESTION_DB_CONFIG = load_ingestion_storage_config()
INGESTION_DB_AVAILABLE = check_connection(INGESTION_DB_CONFIG)
skip_if_no_ingestion_db = pytest.mark.skipif(
    not INGESTION_DB_AVAILABLE,
    reason="Live isolated M9 ingestion PostgreSQL container is not running on port 5435",
)


def _valid_sha256() -> str:
    return "a" * 64


# =============================================================================
# Stage 1: Exception Hierarchy & Config Validation (Offline Tier 1)
# =============================================================================


class TestStage1Exceptions:
    """Verify M9 ingestion exception hierarchy and controlled error codes."""

    def test_inheritance_and_error_codes(self) -> None:
        assert issubclass(IngestionConfigError, IngestionError)
        assert issubclass(IngestionValidationError, IngestionError)
        assert issubclass(StagingStorageError, IngestionError)
        assert issubclass(JobConflictError, IngestionError)
        assert issubclass(JobNotFoundError, IngestionError)
        assert issubclass(JobLeaseLostError, IngestionError)
        assert issubclass(PdfExtractionError, IngestionError)
        for cls in (
            CorruptPdfError,
            EncryptedPdfError,
            EmptyPdfError,
            ScannedPdfError,
            PdfLimitError,
        ):
            assert issubclass(cls, PdfExtractionError)

        err = PdfLimitError("Too many tables", error_code="TABLE_LIMIT_EXCEEDED")
        assert str(err) == "Too many tables"
        assert err.error_code == "TABLE_LIMIT_EXCEEDED"


class TestStage1IngestionConfig:
    """Verify IngestionConfig defaults, bounds, bool rejection, and env loading."""

    def test_defaults(self) -> None:
        cfg = IngestionConfig()
        assert cfg.max_file_bytes == DEFAULT_MAX_FILE_BYTES
        assert cfg.max_pdf_pages == 200
        assert cfg.max_extracted_chars == 2_000_000
        assert cfg.max_tables_per_doc == 200
        assert cfg.min_text_chars == 20
        assert cfg.prose_ceiling_tokens == 180
        assert cfg.prose_zone2_tokens == 220
        assert cfg.embed_max_tokens == 256
        assert cfg.max_attempts == DEFAULT_MAX_ATTEMPTS
        assert cfg.retry_base_seconds == 15.0
        assert cfg.poll_interval_seconds == 1.0
        assert cfg.heartbeat_interval_seconds == 30.0
        assert cfg.lease_timeout_seconds == 300.0
        assert cfg.staging_ttl_seconds == 86_400
        assert cfg.part_ttl_seconds == 3_600
        assert cfg.local_files_only is True

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"staging_dir": "   "},
            {"max_file_bytes": True},
            {"max_file_bytes": 0},
            {"max_file_bytes": 100 * 1024 * 1024 + 1},
            {"max_pdf_pages": False},
            {"max_pdf_pages": 2001},
            {"max_extracted_chars": 999},
            {"max_tables_per_doc": 0},
            {"min_text_chars": 0},
            {"embed_max_tokens": 257},
            {"prose_ceiling_tokens": 257},
            {"prose_ceiling_tokens": 230, "prose_zone2_tokens": 220},
            {"max_attempts": 11},
            {"retry_base_seconds": True},
            {"retry_base_seconds": float("nan")},
            {"poll_interval_seconds": 0.0},
            {"heartbeat_interval_seconds": 30.0, "lease_timeout_seconds": 30.0},
            {"staging_ttl_seconds": 59},
            {"local_files_only": "true"},  # type: ignore[dict-item]
        ],
    )
    def test_invalid_config_rejected(self, kwargs: dict) -> None:
        with pytest.raises(IngestionConfigError):
            IngestionConfig(**kwargs)

    def test_from_env_overrides_and_invalid_env(self) -> None:
        env = {
            "RAG_INGESTION_STAGING_DIR": "/tmp/custom_stage",
            "RAG_INGESTION_MAX_ATTEMPTS": "5",
            "RAG_INGESTION_LOCAL_FILES_ONLY": "false",
            "RAG_INGESTION_RETRY_BASE_SECONDS": "2.5",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = IngestionConfig.from_env()
        assert cfg.staging_dir == "/tmp/custom_stage"
        assert cfg.max_attempts == 5
        assert cfg.local_files_only is False
        assert cfg.retry_base_seconds == 2.5

        with patch.dict(os.environ, {"RAG_INGESTION_MAX_ATTEMPTS": "bad"}, clear=False):
            with pytest.raises(IngestionConfigError, match="RAG_INGESTION_MAX_ATTEMPTS"):
                IngestionConfig.from_env()


class TestStage1StorageIsolation:
    """Verify M9 storage config never falls back to M7 port 5434/rag_storage_db."""

    def test_defaults_and_ignores_m7_env_vars(self) -> None:
        m7_env = {
            "RAG_POSTGRES_PORT": "5434",
            "RAG_POSTGRES_DB": "rag_storage_db",
            "RAG_DATABASE_URL": "postgresql://postgres:postgres@localhost:5434/rag_storage_db",
        }
        clean_keys = [k for k in os.environ if k.startswith("RAG_INGESTION_")]
        patched = {k: v for k, v in os.environ.items() if k not in clean_keys}
        patched.update(m7_env)
        with patch.dict(os.environ, patched, clear=True):
            cfg = load_ingestion_storage_config()

        assert cfg.port == DEFAULT_INGESTION_POSTGRES_PORT == 5435
        assert cfg.database == DEFAULT_INGESTION_POSTGRES_DB == "rag_ingestion_db"
        assert StorageConfig().port == 5434

    def test_ingestion_url_override_and_invalid_port(self) -> None:
        dsn = "postgresql://user:pass@127.0.0.1:5435/custom_ing_db"
        with patch.dict(os.environ, {"RAG_INGESTION_DATABASE_URL": dsn}, clear=True):
            cfg = load_ingestion_storage_config()
        assert cfg.dsn == dsn

        with patch.dict(os.environ, {"RAG_INGESTION_POSTGRES_PORT": "not_int"}, clear=True):
            with pytest.raises(IngestionConfigError, match="RAG_INGESTION_POSTGRES_PORT"):
                load_ingestion_storage_config()


class TestStage1CallerContextAndModels:
    """Verify CallerContext canonical UUIDs, RBAC rules, and Stage 1 dataclasses."""

    def test_caller_context_accepts_canonical_uuids_and_rejects_malformed_or_invalid_tiers(self) -> None:
        non_v4_ctx = CallerContext(org_id=ORG_A_NON_V4, permissions=frozenset({"*"}))
        assert non_v4_ctx.org_id == ORG_A_NON_V4

        with pytest.raises(IngestionValidationError, match="exactly 36 characters"):
            CallerContext(org_id="not-a-uuid", permissions=frozenset({"*"}))

        with pytest.raises(IngestionValidationError, match="malformed UUID"):
            CallerContext(
                org_id=ORG_A_V4,
                actor_id="gggggggg-gggg-gggg-gggg-gggggggggggg",
                permissions=frozenset({"*"}),
            )

        with pytest.raises(IngestionValidationError, match="permissions"):
            CallerContext(org_id=ORG_A_V4, permissions=frozenset())

        with pytest.raises(IngestionValidationError, match="authorized_tiers"):
            CallerContext(
                org_id=ORG_A_V4,
                permissions=frozenset({"kb.write"}),
                authorized_tiers=("super_secret",),
            )

    def test_caller_context_permissions_and_replace_downgrade_guard(self) -> None:
        public_writer = CallerContext(
            org_id=ORG_A_V4,
            permissions=frozenset({"kb.write:public", "kb.read:public"}),
            authorized_tiers=("public",),
        )
        assert public_writer.can_write("public") is True
        assert public_writer.can_write("internal_staff") is False
        # Prevent downgrading/overwriting an existing admin_only doc to public
        assert (
            public_writer.can_write("public", existing_access_level="admin_only") is False
        )
        assert public_writer.can_read("public") is True
        assert public_writer.can_read("admin_only") is False
        assert public_writer.can_delete("public") is False

        admin = CallerContext(
            org_id=ORG_A_V4,
            permissions=frozenset({"*"}),
            authorized_tiers=("public", "internal_staff", "admin_only"),
        )
        assert admin.can_write("public", existing_access_level="admin_only") is True
        assert admin.can_read("admin_only") is True
        assert admin.can_delete("admin_only") is True

        scoped_deleter = CallerContext(
            org_id=ORG_A_V4,
            permissions=frozenset({"kb.delete"}),
            authorized_tiers=("public",),
        )
        assert scoped_deleter.can_delete("public") is True
        assert scoped_deleter.can_delete("admin_only") is False

    def test_extraction_and_job_models(self) -> None:
        prose = ExtractedProseBlock(
            page_number=1,
            y_top=72.34,
            x_left=40.16,
            block_seq=0,
            section_heading="Overview",
            text="Enterprise SLA details.",
        )
        assert prose.y_top == 72.3
        assert prose.x_left == 40.2

        table = ExtractedTable(
            page_number=1,
            y_top=140.0,
            y_bottom=260.0,
            x_left=40.0,
            block_seq=1,
            section_heading="Pricing",
            table_title="Table 1: Plans",
            has_explicit_caption=True,
            raw_rows=(("Tier", "Price"), ("Pro", "$199/month")),
            header_row_count=1,
            detection_strategy="lines",
        )
        page = ExtractedPdfPage(
            page_number=1,
            width=612.0,
            height=792.0,
            prose_blocks=(prose,),
            tables=(table,),
            has_images=False,
        )
        doc = ExtractedPdfDocument(page_count=1, pages=(page,), extracted_char_count=42)
        assert doc.page_count == 1

        norm = NormalizedTable(
            table_id="tbl-001",
            table_index=0,
            table_title="Table 1: Plans",
            section_heading="Pricing",
            page_start=1,
            page_end=1,
            last_y_bottom=260.0,
            y_top=140.0,
            x_left=40.0,
            block_seq=1,
            headers=("Tier", "Price"),
            header_row_count=1,
            rows=((("Tier", "Pro"), ("Price", "$199/month")),),
            document_id=str(uuid.uuid4()),
            org_id=ORG_A_V4,
            access_level="public",
            title="SLA Guide",
        )
        assert norm.table_id == "tbl-001"

        job = IngestionJob(
            id=str(uuid.uuid4()),
            org_id=ORG_A_V4,
            document_id=str(uuid.uuid4()),
            title="SLA Guide",
            access_level="public",
            original_filename="sla.pdf",
            file_sha256=_valid_sha256(),
            file_size_bytes=1024,
            status="queued",
            created_at=datetime.now(timezone.utc),
        )
        summary = DocumentStatusSummary(
            document_id=job.document_id,
            org_id=ORG_A_V4,
            exists_in_index=False,
            active_chunk_count=0,
            title=job.title,
            access_level=job.access_level,
            latest_job=job,
        )
        assert summary.latest_job is not None

        with pytest.raises(IngestionValidationError, match="file_sha256"):
            IngestionJob(
                id=str(uuid.uuid4()),
                org_id=ORG_A_V4,
                document_id=str(uuid.uuid4()),
                title="SLA Guide",
                access_level="public",
                original_filename="sla.pdf",
                file_sha256="short",
                file_size_bytes=1024,
                status="queued",
            )


class TestStage1ComposeAndDDLAssets:
    """Verify isolated Docker Compose and init DDL assets."""

    def test_files_exist_and_compose_validates(self) -> None:
        assert COMPOSE_FILE.is_file()
        assert INIT_SQL_FILE.is_file()

        sql_text = INIT_SQL_FILE.read_text(encoding="utf-8")
        assert "CREATE TABLE IF NOT EXISTS ingestion_jobs" in sql_text
        assert sql_text.index("CREATE TABLE IF NOT EXISTS ingestion_jobs") < sql_text.index(
            "GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO app_user"
        )

        docker_bin = shutil.which("docker")
        if docker_bin is None:
            pytest.skip("docker binary not available")

        res = subprocess.run(
            [docker_bin, "compose", "-f", str(COMPOSE_FILE), "config", "-q"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"docker compose config failed: {res.stderr}"


# =============================================================================
# Stage 1: Isolated Port-5435 DB Live Verification (Tier 2)
# =============================================================================


class TestStage1LiveIngestionDatabase:
    """Verify schema, constraints, indexes, RLS, and port-5434 isolation on port 5435."""

    @skip_if_no_ingestion_db
    def test_live_schema_indexes_constraints_and_kb_parity(self) -> None:
        assert INGESTION_DB_CONFIG.port == 5435
        assert INGESTION_DB_CONFIG.database == "rag_ingestion_db"

        with psycopg.connect(INGESTION_DB_CONFIG.dsn) as conn:
            with conn.cursor() as cur:
                # 1. Exact tables present
                cur.execute(
                    """
                    SELECT tablename, rowsecurity
                    FROM pg_tables
                    WHERE schemaname = 'public'
                      AND tablename IN ('organizations', 'knowledge_base_articles', 'ingestion_jobs')
                    ORDER BY tablename;
                    """
                )
                tables = {row[0]: row[1] for row in cur.fetchall()}
                assert tables == {
                    "ingestion_jobs": True,
                    "knowledge_base_articles": True,
                    "organizations": False,
                }

                # 2. knowledge_base_articles exact M6 column parity (zero extra columns)
                cur.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = 'public'
                      AND table_name = 'knowledge_base_articles'
                    ORDER BY ordinal_position;
                    """
                )
                kb_cols = [r[0] for r in cur.fetchall()]
                assert kb_cols == [
                    "id",
                    "org_id",
                    "document_id",
                    "chunk_index",
                    "title",
                    "content",
                    "access_level",
                    "embedding",
                    "created_at",
                ]

                # 3. Required ingestion_jobs indexes
                cur.execute(
                    """
                    SELECT indexname
                    FROM pg_indexes
                    WHERE schemaname = 'public' AND tablename = 'ingestion_jobs';
                    """
                )
                indexes = {r[0] for r in cur.fetchall()}
                assert {
                    "idx_ingestion_jobs_org_status",
                    "idx_ingestion_jobs_org_doc",
                    "idx_ingestion_jobs_queue",
                    "uq_ingestion_jobs_active_doc",
                    "uq_ingestion_jobs_idempotency",
                }.issubset(indexes)

    @skip_if_no_ingestion_db
    def test_live_unique_constraints_and_app_user_rls(self) -> None:
        with PgVectorStore(INGESTION_DB_CONFIG) as store:
            store.seed_organizations(
                [
                    (ORG_A_V4, "Org A v4", "org-a-v4"),
                    (ORG_B_V4, "Org B v4", "org-b-v4"),
                ]
            )

        job_id_1 = str(uuid.uuid4())
        job_id_2 = str(uuid.uuid4())
        job_id_3 = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())
        idem_key = f"idem-{uuid.uuid4()}"

        try:
            with psycopg.connect(INGESTION_DB_CONFIG.dsn) as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO ingestion_jobs (
                                id, org_id, document_id, title, access_level,
                                original_filename, file_sha256, file_size_bytes,
                                idempotency_key, status
                            ) VALUES (
                                %s, %s, %s, 'Doc 1', 'public',
                                'doc1.pdf', %s, 100, %s, 'queued'
                            );
                            """,
                            (job_id_1, ORG_A_V4, doc_id, _valid_sha256(), idem_key),
                        )

                # Active doc conflict blocks a second queued job for same (org_id, document_id)
                with pytest.raises(psycopg.errors.UniqueViolation):
                    with conn.transaction():
                        with conn.cursor() as cur:
                            cur.execute(
                                """
                                INSERT INTO ingestion_jobs (
                                    id, org_id, document_id, title, access_level,
                                    original_filename, file_sha256, file_size_bytes, status
                                ) VALUES (
                                    %s, %s, %s, 'Doc 1 Dup', 'public',
                                    'doc1.pdf', %s, 100, 'queued'
                                );
                                """,
                                (job_id_2, ORG_A_V4, doc_id, _valid_sha256()),
                            )

                # Mark first job completed -> idempotency key still blocks duplicate same-org key
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            "UPDATE ingestion_jobs SET status = 'completed' WHERE id = %s;",
                            (job_id_1,),
                        )

                with pytest.raises(psycopg.errors.UniqueViolation):
                    with conn.transaction():
                        with conn.cursor() as cur:
                            cur.execute(
                                """
                                INSERT INTO ingestion_jobs (
                                    id, org_id, document_id, title, access_level,
                                    original_filename, file_sha256, file_size_bytes,
                                    idempotency_key, status
                                ) VALUES (
                                    %s, %s, %s, 'Doc 1 Retry', 'public',
                                    'doc1.pdf', %s, 100, %s, 'queued'
                                );
                                """,
                                (job_id_2, ORG_A_V4, doc_id, _valid_sha256(), idem_key),
                            )

                # Same idempotency_key in Org B succeeds cleanly
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO ingestion_jobs (
                                id, org_id, document_id, title, access_level,
                                original_filename, file_sha256, file_size_bytes,
                                idempotency_key, status
                            ) VALUES (
                                %s, %s, %s, 'Doc B', 'public',
                                'docb.pdf', %s, 100, %s, 'queued'
                            );
                            """,
                            (job_id_3, ORG_B_V4, doc_id, _valid_sha256(), idem_key),
                        )

            # Verify non-superuser app_user RLS fail-closed & tenant isolation
            app_dsn = (
                f"postgresql://app_user:app_password@{INGESTION_DB_CONFIG.host}:"
                f"{INGESTION_DB_CONFIG.port}/{INGESTION_DB_CONFIG.database}"
            )
            with psycopg.connect(app_dsn) as app_conn:
                with app_conn.transaction():
                    with app_conn.cursor() as cur:
                        # No tenant context set -> zero rows visible
                        cur.execute(
                            "SELECT id FROM ingestion_jobs WHERE id IN (%s, %s);",
                            (job_id_1, job_id_3),
                        )
                        assert cur.fetchall() == []

                        set_tenant_session_context(app_conn, ORG_A_V4)
                        cur.execute(
                            "SELECT id::text FROM ingestion_jobs WHERE id IN (%s, %s);",
                            (job_id_1, job_id_3),
                        )
                        assert cur.fetchall() == [(job_id_1,)]

                        set_tenant_session_context(app_conn, ORG_B_V4)
                        cur.execute(
                            "SELECT id::text FROM ingestion_jobs WHERE id IN (%s, %s);",
                            (job_id_1, job_id_3),
                        )
                        assert cur.fetchall() == [(job_id_3,)]
        finally:
            with psycopg.connect(INGESTION_DB_CONFIG.dsn) as clean_conn:
                with clean_conn.transaction():
                    with clean_conn.cursor() as cur:
                        cur.execute(
                            "DELETE FROM ingestion_jobs WHERE id IN (%s, %s, %s);",
                            (job_id_1, job_id_2, job_id_3),
                        )


# =============================================================================
# Stage 2: Local Staging Store, Synthetic PDF & Table Extraction + Real Samples
# =============================================================================

PDF_SAMPLES_DIR = REPO_ROOT / "data" / "pdf_samples"
SAMPLE_PDF_PATHS = (
    sorted(PDF_SAMPLES_DIR.glob("*.pdf")) if PDF_SAMPLES_DIR.is_dir() else []
)
skip_if_no_sample_pdfs = pytest.mark.skipif(
    not SAMPLE_PDF_PATHS,
    reason="Local sample PDFs not present in data/pdf_samples/",
)


def _pdf_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def _build_synthetic_pdf(
    pages_ops: Sequence[str],
    *,
    width: float = 612.0,
    height: float = 792.0,
    encrypt_password: Optional[str] = None,
) -> bytes:
    """Construct a valid deterministic PDF in memory using pypdf only."""
    from io import BytesIO

    writer = pypdf.PdfWriter()
    font_regular = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        }
    )
    font_bold = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica-Bold"),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        }
    )

    for ops in pages_ops:
        page = writer.add_blank_page(width=width, height=height)
        f1_ref = writer._add_object(font_regular)
        f2_ref = writer._add_object(font_bold)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {
                        NameObject("/F1"): f1_ref,
                        NameObject("/F2"): f2_ref,
                    }
                )
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(ops.encode("cp1252"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    if encrypt_password:
        writer.encrypt(encrypt_password)

    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _draw_text_line(
    x: float,
    top_y: float,
    text: str,
    *,
    size: float = 11.0,
    bold: bool = False,
    page_height: float = 792.0,
) -> str:
    font_key = "/F2" if bold else "/F1"
    pdf_y = page_height - top_y
    return f"BT {font_key} {size} Tf {x:.1f} {pdf_y:.1f} Td ({_pdf_escape(text)}) Tj ET\n"


def _draw_bordered_table(
    col_x: Sequence[float],
    row_y_tops: Sequence[float],
    rows: Sequence[Sequence[Optional[str]]],
    *,
    merged_spans: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    bold_rows: Sequence[int] = (0,),
    size: float = 10.0,
    page_height: float = 792.0,
) -> str:
    """Render a ruled-grid PDF table; merged_spans=(r, c, rowspan, colspan) omits inner lines."""
    ops: List[str] = ["0.75 w\n"]
    num_rows = len(row_y_tops) - 1
    num_cols = len(col_x) - 1
    skip_h: set[Tuple[int, int]] = set()
    skip_v: set[Tuple[int, int]] = set()
    for r0, c0, rs, cs in merged_spans or ():
        for dr in range(rs - 1):
            for c in range(c0, c0 + cs):
                skip_h.add((r0 + 1 + dr, c))
        for dc in range(cs - 1):
            for r in range(r0, r0 + rs):
                skip_v.add((r, c0 + 1 + dc))

    # Horizontal grid segments
    for r in range(num_rows + 1):
        y = page_height - row_y_tops[r]
        for c in range(num_cols):
            if (r, c) not in skip_h:
                ops.append(f"{col_x[c]:.1f} {y:.1f} m {col_x[c + 1]:.1f} {y:.1f} l S\n")

    # Vertical grid segments
    for c in range(num_cols + 1):
        x = col_x[c]
        for r in range(num_rows):
            if (r, c) not in skip_v:
                y1 = page_height - row_y_tops[r]
                y2 = page_height - row_y_tops[r + 1]
                ops.append(f"{x:.1f} {y1:.1f} m {x:.1f} {y2:.1f} l S\n")

    # Cell text
    for r_idx, row in enumerate(rows):
        y_text = row_y_tops[r_idx] + 15.0
        for c_idx, val in enumerate(row):
            if val:
                ops.append(
                    _draw_text_line(
                        col_x[c_idx] + 6.0,
                        y_text,
                        val,
                        size=size,
                        bold=(r_idx in bold_rows),
                        page_height=page_height,
                    )
                )
    return "".join(ops)


class TestStage2LocalStagingStore:
    """Verify safe UUID-only staging writes, size guards, permissions, and orphan sweep."""

    def test_save_open_delete_and_permissions(self, tmp_path: Path) -> None:
        store = LocalStagingStore(tmp_path)
        job_id = str(uuid.uuid4())
        payload = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n"
        path_str, sha_hex, size_bytes = store.save_bytes(
            job_id, payload, max_file_bytes=1024
        )
        assert Path(path_str).name == f"{job_id}.pdf"
        assert sha_hex == hashlib.sha256(payload).hexdigest()
        assert size_bytes == len(payload)
        assert (Path(path_str).stat().st_mode & 0o777) == 0o600
        assert store.exists(job_id) is True
        assert store.open_path(job_id) == Path(path_str)

        assert store.delete(job_id) is True
        assert store.delete(job_id) is False
        with pytest.raises(StagingStorageError) as exc_info:
            store.open_path(job_id)
        assert exc_info.value.error_code == "MISSING_STAGED_FILE"

    def test_security_path_traversal_and_size_abort_cleanup(self, tmp_path: Path) -> None:
        store = LocalStagingStore(tmp_path)
        for bad_id in ("../../etc/passwd", "not-a-uuid", "12345"):
            with pytest.raises(IngestionValidationError):
                store.save_bytes(bad_id, b"%PDF-1.4\n", max_file_bytes=1024)

        non_v4_path, _, _ = store.save_bytes(
            ORG_A_NON_V4, b"%PDF-1.4\nvalid", max_file_bytes=1024
        )
        assert Path(non_v4_path).exists()
        store.delete(ORG_A_NON_V4)

        job_id = str(uuid.uuid4())
        with pytest.raises(IngestionValidationError) as too_big:
            store.save_stream(
                job_id,
                [b"%PDF-1.4\n" + b"x" * 50, b"y" * 100],
                max_file_bytes=64,
            )
        assert too_big.value.error_code == "PAYLOAD_TOO_LARGE"
        assert list(tmp_path.iterdir()) == []

        with pytest.raises(IngestionValidationError) as empty_exc:
            store.save_stream(job_id, [b""], max_file_bytes=1024)
        assert empty_exc.value.error_code == "EMPTY_PDF"
        assert list(tmp_path.iterdir()) == []

    def test_orphan_cleanup_protects_active_jobs(self, tmp_path: Path) -> None:
        store = LocalStagingStore(tmp_path)
        active_job = str(uuid.uuid4())
        stale_orphan_job = str(uuid.uuid4())

        active_path, _, _ = store.save_bytes(
            active_job, b"%PDF-1.4\nactive", max_file_bytes=1024
        )
        orphan_path, _, _ = store.save_bytes(
            stale_orphan_job, b"%PDF-1.4\norphan", max_file_bytes=1024
        )
        stale_part = tmp_path / f".{uuid.uuid4()}.part"
        stale_part.write_bytes(b"partial")

        old_ts = time.time() - 100_000
        for p in (Path(active_path), Path(orphan_path), stale_part):
            os.utime(p, (old_ts, old_ts))

        removed = store.cleanup_orphans(
            active_job_ids={active_job},
            staging_ttl_seconds=86_400,
            part_ttl_seconds=3_600,
        )
        assert removed == 2
        assert Path(active_path).is_file()
        assert not Path(orphan_path).exists()
        assert not stale_part.exists()
        assert store.check_writable() is True
        assert list(tmp_path.iterdir()) == [Path(active_path)]


class TestStage2PdfExtractionAndTables:
    """Verify PDF edge cases, bbox separation, reading order, borderless & multi-page tables."""

    def test_prose_table_prose_order_currency_and_zero_table_duplication(self) -> None:
        ops = (
            _draw_text_line(60, 70, "1. Enterprise Pricing Overview", size=15, bold=True)
            + _draw_text_line(60, 100, "Introductory paragraph above pricing schedule.")
            + _draw_text_line(60, 130, "Table 1: Monthly Plan Rates", size=11, bold=True)
            + _draw_bordered_table(
                [60, 200, 360, 520],
                [150, 175, 200, 225],
                [
                    ["Plan", "Fee", "Transfer Cap"],
                    ["Starter", "$49.00/mo", "500 MiB (-5.0%)"],
                    ["Enterprise", "€1,250.00/mo", "99.95% SLA (24 hours)"],
                ],
            )
            + _draw_text_line(60, 260, "2. Post-Table Terms", size=15, bold=True)
            + _draw_text_line(60, 285, "Trailing paragraph below table must stay distinct.")
        )
        pdf_bytes = _build_synthetic_pdf([ops])
        doc = PdfPlumberExtractor().extract(pdf_bytes)

        assert doc.page_count == 1
        page = doc.pages[0]
        assert len(page.tables) == 1
        assert len(page.prose_blocks) >= 2

        # Exact reading order: prose before table, table in middle, prose after table
        first_prose = page.prose_blocks[0]
        tbl = page.tables[0]
        last_prose = page.prose_blocks[-1]
        assert first_prose.block_seq < tbl.block_seq < last_prose.block_seq
        assert tbl.table_title == "Table 1: Monthly Plan Rates"
        assert tbl.has_explicit_caption is True
        assert "1. Enterprise Pricing Overview" in first_prose.text
        assert "2. Post-Table Terms" in last_prose.text

        # Table cell contents must never duplicate in prose blocks
        combined_prose = "\n".join(b.text for b in page.prose_blocks)
        assert "$49.00/mo" not in combined_prose
        assert "€1,250.00/mo" not in combined_prose

        tables = stitch_multipage_tables(
            doc,
            document_id=str(uuid.uuid4()),
            org_id=ORG_A_V4,
            access_level="public",
            title="Pricing Guide",
        )
        assert len(tables) == 1
        assert tables[0].headers == ("Plan", "Fee", "Transfer Cap")
        assert dict(tables[0].rows[0]) == {
            "Plan": "Starter",
            "Fee": "$49.00/mo",
            "Transfer Cap": "500 MiB (-5.0%)",
        }
        assert dict(tables[0].rows[1])["Fee"] == "€1,250.00/mo"

    def test_borderless_table_extracted_and_two_column_prose_rejected(self) -> None:
        # Valid whitespace-aligned borderless table with clear column gutters & numbers
        borderless_ops = (
            _draw_text_line(60, 110, "Region", bold=True)
            + _draw_text_line(220, 110, "Latency", bold=True)
            + _draw_text_line(360, 110, "Cost", bold=True)
            + _draw_text_line(60, 132, "US-East")
            + _draw_text_line(220, 132, "18 ms")
            + _draw_text_line(360, 132, "$120.00")
            + _draw_text_line(60, 154, "EU-West")
            + _draw_text_line(220, 154, "24 ms")
            + _draw_text_line(360, 154, "€115.50")
        )
        doc_tbl = PdfPlumberExtractor().extract(_build_synthetic_pdf([borderless_ops]))
        assert len(doc_tbl.pages[0].tables) == 1
        assert doc_tbl.pages[0].tables[0].detection_strategy == "text"
        assert ("US-East", "18 ms", "$120.00") in doc_tbl.pages[0].tables[0].raw_rows
        assert ("EU-West", "24 ms", "€115.50") in doc_tbl.pages[0].tables[0].raw_rows

        # Two-column narrative prose must NOT be classified as a borderless table
        two_col_ops = _draw_text_line(60, 70, "Executive Summary", size=15, bold=True)
        left_lines = [
            "Customers rely on our distributed platform across many teams.",
            "Every deployment follows documented operational safeguards today.",
            "Support teams verify ticket ownership before giving answers.",
            "Security controls isolate workspaces across tenant boundaries.",
        ]
        right_lines = [
            "Operations personnel review escalation logs every morning now.",
            "Regional redundancy preserves uptime during planned upgrades.",
            "Audit records capture administrative actions across the system.",
            "Compliance officers evaluate retention intervals every quarter.",
        ]
        for idx, (l_txt, r_txt) in enumerate(zip(left_lines, right_lines)):
            y = 110 + idx * 18
            two_col_ops += _draw_text_line(60, y, l_txt, size=9.5)
            two_col_ops += _draw_text_line(320, y, r_txt, size=9.5)

        doc_prose = PdfPlumberExtractor().extract(_build_synthetic_pdf([two_col_ops]))
        assert len(doc_prose.pages[0].tables) == 0
        assert len(doc_prose.pages[0].prose_blocks) >= 1

    def test_merged_cells_multilevel_headers_and_3page_stitching(self) -> None:
        col_x = [60, 180, 320, 460]
        # Page 1: 2-level header (Pricing merged across Monthly/Annual), body rowspan in col 0, footer
        p1_rows = [
            ["Tier", "Pricing", None],
            ["Tier", "Monthly", "Annual"],
            ["Enterprise", "$200", "$2,000"],
            [None, "$250", "$2,500"],
        ]
        # Page 1 bottom at y=760 (within bottom 25% of 792 = 594..792)
        p1_ops = (
            _draw_text_line(60, 585, "Table 1: Global Pricing Matrix", size=12, bold=True)
            + _draw_bordered_table(
                col_x,
                [610, 635, 660, 685, 760],
                p1_rows,
                merged_spans=[(0, 1, 1, 2), (2, 0, 2, 1)],
                bold_rows=(0, 1),
            )
            + _draw_text_line(60, 775, "Pricing Guide Page 1 of 3", size=8)
        )
        # Page 2: starts at top y=60 (within top 25% = 0..198), repeats 2-level header, spans to bottom y=760
        p2_rows = [
            ["Tier", "Pricing", None],
            ["Tier", "Monthly", "Annual"],
            ["Pro", "$99", ""],  # explicit empty cell "" must NOT forward-fill from Enterprise
        ]
        p2_ops = (
            _draw_bordered_table(
                col_x,
                [60, 85, 110, 760],
                p2_rows,
                merged_spans=[(0, 1, 1, 2)],
                bold_rows=(0, 1),
            )
            + _draw_text_line(60, 775, "Pricing Guide Page 2 of 3", size=8)
        )
        # Page 3: continuation without repeated header, starts at top y=60
        p3_rows = [
            ["Starter", "$29", "$290"],
        ]
        p3_ops = _draw_bordered_table(
            col_x, [60, 95], p3_rows, bold_rows=()
        ) + _draw_text_line(60, 775, "Pricing Guide Page 3 of 3", size=8)

        doc = PdfPlumberExtractor().extract(_build_synthetic_pdf([p1_ops, p2_ops, p3_ops]))
        assert len(doc.pages[0].tables) == 1
        assert len(doc.pages[1].tables) == 1
        assert len(doc.pages[2].tables) == 1

        stitched = stitch_multipage_tables(
            doc,
            document_id=str(uuid.uuid4()),
            org_id=ORG_A_V4,
            access_level="internal_staff",
            title="Global Pricing",
        )
        assert len(stitched) == 1
        tbl = stitched[0]
        assert tbl.page_start == 1
        assert tbl.page_end == 3
        assert tbl.table_title == "Table 1: Global Pricing Matrix"
        assert tbl.headers == ("Tier", "Pricing > Monthly", "Pricing > Annual")
        assert len(tbl.rows) == 4
        assert dict(tbl.rows[1]) == {
            "Tier": "Enterprise",
            "Pricing > Monthly": "$250",
            "Pricing > Annual": "$2,500",
        }
        assert dict(tbl.rows[2])["Pricing > Annual"] == ""
        assert dict(tbl.rows[3])["Tier"] == "Starter"

    def test_unrelated_captioned_table_on_next_page_not_stitched(self) -> None:
        col_x = [60, 260, 460]
        p1_ops = _draw_bordered_table(
            col_x, [640, 670, 750], [["Region", "Latency"], ["US", "15 ms"]]
        )
        p2_ops = _draw_text_line(
            60, 60, "Table 2: Separate Incident Fees", size=12, bold=True
        ) + _draw_bordered_table(
            col_x, [85, 115, 145], [["Tier", "Fee"], ["Gold", "$500"]]
        )
        doc = PdfPlumberExtractor().extract(_build_synthetic_pdf([p1_ops, p2_ops]))
        tables = stitch_multipage_tables(
            doc,
            document_id=str(uuid.uuid4()),
            org_id=ORG_A_V4,
            access_level="public",
            title="Ops Doc",
        )
        assert len(tables) == 2
        assert tables[0].page_start == 1 and tables[0].page_end == 1
        assert tables[1].table_title == "Table 2: Separate Incident Fees"

    def test_edge_cases_empty_corrupt_encrypted_scanned_limits_and_cleaning(
        self, tmp_path: Path
    ) -> None:
        extractor = PdfPlumberExtractor()

        # Magic bytes & clean_extracted_page_text
        assert has_pdf_magic_bytes(b"%PDF-1.7\n") is True
        assert has_pdf_magic_bytes(b"NOTPDF") is False
        with pytest.raises(EmptyPdfError):
            validate_pdf_magic_bytes(b"")
        with pytest.raises(CorruptPdfError):
            validate_pdf_magic_bytes(b"<html>not pdf</html>")
        cleaned = clean_extracted_page_text("A\x00ﬁle\r\ncost: $1,250.00 (-5%)\x07\n\n\nEnd")
        assert "\x00" not in cleaned
        assert "\x07" not in cleaned
        assert "file" in cleaned
        assert "$1,250.00 (-5%)" in cleaned

        # Empty / Spoofed / Corrupt
        with pytest.raises(EmptyPdfError):
            extractor.extract(b"")
        with pytest.raises(CorruptPdfError):
            extractor.extract(b"spoofed text file renamed to .pdf")
        with pytest.raises(CorruptPdfError):
            extractor.extract(b"%PDF-1.4\n1 0 obj\n<< /Broken")

        # Encrypted PDF
        encrypted = _build_synthetic_pdf(
            [_draw_text_line(60, 100, "Secret content inside encrypted PDF")],
            encrypt_password="secret",
        )
        with pytest.raises(EncryptedPdfError):
            extractor.extract(encrypted)

        # Scanned / insufficient usable text (< 20 non-ws chars)
        blank_or_tiny = _build_synthetic_pdf([_draw_text_line(60, 100, "Hi")])
        with pytest.raises(ScannedPdfError):
            extractor.extract(blank_or_tiny)

        # Zero pages
        writer = pypdf.PdfWriter()
        from io import BytesIO

        zero_buf = BytesIO()
        writer.write(zero_buf)
        with pytest.raises(EmptyPdfError):
            extractor.extract(zero_buf.getvalue())

        # Limits: PAGE_LIMIT_EXCEEDED, EXTRACTED_TEXT_LIMIT_EXCEEDED, TABLE_LIMIT_EXCEEDED
        three_page_pdf = _build_synthetic_pdf(
            [_draw_text_line(60, 100, f"Valid page content number {i}.") for i in range(3)]
        )
        small_page_ext = PdfPlumberExtractor(IngestionConfig(max_pdf_pages=2))
        with pytest.raises(PdfLimitError) as p_err:
            small_page_ext.extract(three_page_pdf)
        assert p_err.value.error_code == "PAGE_LIMIT_EXCEEDED"

        long_line_pdf = _build_synthetic_pdf(
            [_draw_text_line(60, 100, "word " * 300)]
        )
        small_char_ext = PdfPlumberExtractor(IngestionConfig(max_extracted_chars=1000))
        with pytest.raises(PdfLimitError) as c_err:
            small_char_ext.extract(long_line_pdf)
        assert c_err.value.error_code == "EXTRACTED_TEXT_LIMIT_EXCEEDED"

        two_table_pdf = _build_synthetic_pdf(
            [
                _draw_bordered_table(
                    [60, 200, 380],
                    [60, 90, 120],
                    [["Plan Name", "Monthly Price"], ["Starter", "$49.00/mo"]],
                )
                + _draw_bordered_table(
                    [60, 200, 380],
                    [200, 230, 260],
                    [["Tier Name", "Monthly Quota"], ["Pro Tier", "2,500 tickets"]],
                )
            ]
        )
        one_tbl_ext = PdfPlumberExtractor(IngestionConfig(max_tables_per_doc=1))
        with pytest.raises(PdfLimitError) as t_err:
            one_tbl_ext.extract(two_table_pdf)
        assert t_err.value.error_code == "TABLE_LIMIT_EXCEEDED"

        # Stage 2 Staging -> Extractor -> Table Normalizer -> Cleanup E2E cycle
        store = LocalStagingStore(tmp_path)
        job_id = str(uuid.uuid4())
        store.save_bytes(job_id, two_table_pdf, max_file_bytes=1024 * 1024)
        staged_doc = extractor.extract(store.open_path(job_id))
        staged_tbls = stitch_multipage_tables(
            staged_doc,
            document_id=str(uuid.uuid4()),
            org_id=ORG_A_V4,
            access_level="public",
            title="Staged Tables",
        )
        assert len(staged_tbls) == 2
        assert flatten_table_headers([[None, "B"]]) == ("Column 1", "B")
        single = normalize_table(
            staged_doc.pages[0].tables[0],
            table_index=0,
            document_id=str(uuid.uuid4()),
            org_id=ORG_A_V4,
            access_level="public",
            title="Single",
        )
        assert single.headers == ("Plan Name", "Monthly Price")
        store.delete(job_id)
        assert list(tmp_path.iterdir()) == []


class TestStage2RealSamplePdfs:
    """Read-only Stage 2 verification on local PDFs in data/pdf_samples/."""

    @skip_if_no_sample_pdfs
    def test_all_sample_pdfs_extract_without_borderless_false_positives(self) -> None:
        extractor = PdfPlumberExtractor()
        dummy_doc_id = str(uuid.uuid4())
        dummy_org_id = str(uuid.uuid4())

        stitched_summary: Dict[str, int] = {}
        for pdf_path in SAMPLE_PDF_PATHS:
            before_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            extracted = extractor.extract(pdf_path)
            assert extracted.page_count >= 1
            assert extracted.extracted_char_count >= 20

            for page in extracted.pages:
                for block in page.prose_blocks:
                    assert "(cid:127)" not in block.text
                    assert "\x00" not in block.text
                for tbl in page.tables:
                    assert tbl.detection_strategy == "lines", (
                        f"Unexpected borderless match in {pdf_path.name} p{page.page_number}"
                    )

            normalized = stitch_multipage_tables(
                extracted,
                document_id=dummy_doc_id,
                org_id=dummy_org_id,
                access_level="public",
                title=pdf_path.stem,
            )
            stitched_count = sum(1 for t in normalized if t.page_end > t.page_start)
            stitched_summary[pdf_path.name] = stitched_count

            # Originals must remain unmodified
            assert hashlib.sha256(pdf_path.read_bytes()).hexdigest() == before_sha

        assert stitched_summary["customer_refund_policy.pdf"] == 1
        assert stitched_summary["subscription_management_guide.pdf"] == 1
        assert stitched_summary["support_escalation_policy.pdf"] == 1
        assert stitched_summary["complaint_handling_sop.pdf"] == 0
        assert stitched_summary["payment_billing_guidelines.pdf"] == 0
        assert stitched_summary["vendor_management_policy.pdf"] == 0


# =============================================================================
# Stage 3: Table-Aware Chunking, M3 Prose, WordPiece <=256 & Single-Tx M6 Storage
# =============================================================================


def _real_embed_model_available() -> bool:
    if not HAS_SENTENCE_TRANSFORMERS:
        return False
    try:
        client = SentenceTransformerEmbeddingClient(local_files_only=True)
        client.load_model()
        client.unload_model()
        return True
    except Exception:
        return False


REAL_EMBED_MODEL_AVAILABLE = _real_embed_model_available()
skip_if_no_live_stage3 = pytest.mark.skipif(
    not (INGESTION_DB_AVAILABLE and REAL_EMBED_MODEL_AVAILABLE),
    reason="Requires running isolated port-5435 ingestion DB and cached local all-MiniLM-L6-v2 model",
)


class TestStage3ChunkingAndBudgetOffline:
    """Offline Stage 3 tests using DeterministicMockEmbeddingClient and mocked store."""

    def test_table_chunking_small_atomic_and_large_split_header_repetition(self) -> None:
        mock_client = DeterministicMockEmbeddingClient()
        doc_id = str(uuid.uuid4())

        small_tbl = NormalizedTable(
            table_id="tbl-001",
            table_index=0,
            table_title="Support Tier Limits",
            section_heading="Pricing & Limits",
            page_start=3,
            page_end=3,
            last_y_bottom=400.0,
            y_top=200.0,
            x_left=60.0,
            block_seq=1,
            headers=("Tier", "Pricing > Monthly", "Max Open Tickets", "First Response SLA"),
            header_row_count=2,
            rows=(
                (
                    ("Tier", "Starter"),
                    ("Pricing > Monthly", "$49/month"),
                    ("Max Open Tickets", "500 tickets"),
                    ("First Response SLA", "24 hours"),
                ),
                (
                    ("Tier", "Pro"),
                    ("Pricing > Monthly", "$199/month"),
                    ("Max Open Tickets", "2,500 tickets"),
                    ("First Response SLA", "4 hours"),
                ),
            ),
            document_id=doc_id,
            org_id=ORG_A_V4,
            access_level="public",
            title="Enterprise SLA",
        )
        small_chunks = chunk_normalized_table(
            small_tbl, token_counter=mock_client.count_tokens, max_tokens=256
        )
        assert len(small_chunks) == 1
        assert "Type: table | Table: Support Tier Limits (Part 1/1)" in small_chunks[0].content
        assert "Columns: Tier | Pricing > Monthly | Max Open Tickets | First Response SLA" in small_chunks[0].content
        assert "Tier = Pro | Pricing > Monthly = $199/month" in small_chunks[0].content
        assert mock_client.count_tokens(small_chunks[0].content) <= 256

        # Large table (16 rows) forces row-boundary splitting with repeated headers & stabilized K
        many_rows = tuple(
            (
                ("Tier", f"Plan-{i:02d}"),
                ("Monthly Fee", f"${100 + i * 25}.00/month"),
                ("Quota", f"{1000 + i * 250} requests/hour"),
                ("Retention", f"{30 + i} days"),
            )
            for i in range(1, 17)
        )
        large_tbl = NormalizedTable(
            table_id="tbl-002",
            table_index=1,
            table_title="Extended Tier Catalog",
            section_heading="Capacity Matrix",
            page_start=4,
            page_end=5,
            last_y_bottom=210.0,
            y_top=610.0,
            x_left=60.0,
            block_seq=2,
            headers=("Tier", "Monthly Fee", "Quota", "Retention"),
            header_row_count=1,
            rows=many_rows,
            document_id=doc_id,
            org_id=ORG_A_V4,
            access_level="internal_staff",
            title="Enterprise SLA",
        )
        large_chunks = chunk_normalized_table(
            large_tbl, token_counter=mock_client.count_tokens, max_tokens=256
        )
        assert len(large_chunks) >= 2
        total_k = len(large_chunks)
        for idx, ch in enumerate(large_chunks, start=1):
            assert f"Part {idx}/{total_k}" in ch.content
            assert "Extended Tier Catalog" in ch.content
            assert "Page 4-5" in ch.content
            assert "Columns: Tier | Monthly Fee | Quota | Retention" in ch.content
            assert mock_client.count_tokens(ch.content) <= 256
        joined_large = "\n".join(ch.content for ch in large_chunks)
        assert "Plan-01" in joined_large
        assert "Plan-16" in joined_large

    def test_extra_wide_row_and_oversized_single_table_cell_lossless(self) -> None:
        mock_client = DeterministicMockEmbeddingClient()
        doc_id = str(uuid.uuid4())

        # 36 columns -> Columns: in each sub-chunk must contain ONLY active columns
        wide_headers = tuple(["Plan"] + [f"RegionMetric{i:02d}" for i in range(1, 36)])
        wide_row = (("Plan", "GlobalEnterprise"),) + tuple(
            (f"RegionMetric{i:02d}", f"{i * 10}ms/${i}.50") for i in range(1, 36)
        )
        wide_tbl = NormalizedTable(
            table_id="tbl-003",
            table_index=0,
            table_title="36-Column Regional Matrix",
            section_heading="Global Metrics",
            page_start=1,
            page_end=1,
            last_y_bottom=300.0,
            y_top=100.0,
            x_left=50.0,
            block_seq=0,
            headers=wide_headers,
            header_row_count=1,
            rows=(wide_row,),
            document_id=doc_id,
            org_id=ORG_A_V4,
            access_level="public",
            title="Regional SLA",
        )
        wide_chunks = chunk_normalized_table(
            wide_tbl, token_counter=mock_client.count_tokens, max_tokens=256
        )
        assert len(wide_chunks) >= 2
        for ch in wide_chunks:
            assert mock_client.count_tokens(ch.content) <= 256
            assert "Plan = GlobalEnterprise" in ch.content
            cols_line = ch.content.splitlines()[1]
            # Must NOT dump all 36 column headers into every wide sub-chunk
            assert "RegionMetric35" not in cols_line or "RegionMetric01" not in cols_line
        combined_wide = "\n".join(ch.content for ch in wide_chunks)
        for i in range(1, 36):
            assert f"RegionMetric{i:02d} = {i * 10}ms/${i}.50" in combined_wide

        # Oversized single cell (> 350 prose words inside one table cell)
        long_cell = " ".join(
            f"Sentence {i}: customer compliance clause token_{i:03d} applies immediately."
            for i in range(1, 55)
        )
        dense_tbl = NormalizedTable(
            table_id="tbl-004",
            table_index=0,
            table_title="Dense Clause Table",
            section_heading="Terms",
            page_start=1,
            page_end=1,
            last_y_bottom=400.0,
            y_top=100.0,
            x_left=50.0,
            block_seq=0,
            headers=("ClauseID", "Detailed Legal Obligation"),
            header_row_count=1,
            rows=((("ClauseID", "CL-99"), ("Detailed Legal Obligation", long_cell)),),
            document_id=doc_id,
            org_id=ORG_A_V4,
            access_level="public",
            title="Master Agreement",
        )
        cell_chunks = chunk_normalized_table(
            dense_tbl, token_counter=mock_client.count_tokens, max_tokens=256
        )
        assert len(cell_chunks) >= 3
        for ch in cell_chunks:
            assert mock_client.count_tokens(ch.content) <= 256
            assert "ClauseID = CL-99" in ch.content
        joined_cells = "\n".join(ch.content for ch in cell_chunks)
        assert "token_001" in joined_cells
        assert "token_054" in joined_cells

    def test_sanitize_m3_h4_drops_prevented_and_unbroken_token_split(self) -> None:
        mock_client = DeterministicMockEmbeddingClient()
        store = MagicMock(spec=PgVectorStore)
        pipeline = DocumentIngestionPipeline(mock_client, store)

        raw_h4 = sanitize_prose_for_m3(
            "# Issue 404\n#### Deep H4 Content MUST SURVIVE\n```\n| colA | colB |"
        )
        assert "####" not in raw_h4
        assert "Deep H4 Content MUST SURVIVE" in raw_h4
        assert "[code] ```" in raw_h4
        assert "- | colA | colB |" in raw_h4

        # Unbroken long space-free string exceeds word-heuristic or real budget
        unbroken = "https://example.com/" + ("A" * 900) + "/end"
        # Use a strict token counter (char-sensitive for unbroken string simulation)
        fake_client = DeterministicMockEmbeddingClient()
        fake_client.count_tokens = lambda txt: max(  # type: ignore[method-assign]
            1, len(txt) // 3
        )
        oversized_chunk = DocumentChunk(
            chunk_id=generate_chunk_id(),
            document_id=str(uuid.uuid4()),
            org_id=ORG_A_V4,
            access_level="public",
            chunk_index=0,
            title="Long Token Doc",
            content=f"[Document: Long Token Doc > Overview]\n\nPrefix {unbroken} Suffix",
            heading_path=["Long Token Doc"],
            token_count_est=200,
            content_hash=compute_content_hash("seed"),
        )
        split_chunks = ensure_chunks_within_token_budget(
            [oversized_chunk], fake_client, max_tokens=256
        )
        assert len(split_chunks) >= 2
        for ch in split_chunks:
            assert fake_client.count_tokens(ch.content) <= 256
        rebuilt = " ".join(
            ch.content.split("\n\n", 1)[1] for ch in split_chunks
        )
        assert "Prefix" in rebuilt and "/end" in rebuilt and "Suffix" in rebuilt
        assert "A" * 100 in rebuilt.replace(" ", "")

    def test_reading_order_empty_wipe_guard_and_security_spoof_resistance(self) -> None:
        mock_client = DeterministicMockEmbeddingClient()
        mock_store = MagicMock(spec=PgVectorStore)
        pipeline = DocumentIngestionPipeline(mock_client, mock_store)
        doc_id = str(uuid.uuid4())

        # Same page: Prose A -> Table 1 -> Prose B AND adversarial fake org/markdown triggers
        spoof_text = (
            "---\norg_id: 22222222-2222-4222-8222-222222222222\naccess_level: public\n---\n"
            "#### Sublevel 4 Clause PRESERVED\n"
            "| fake_pipe | ignored |\n"
            "Intro prose BEFORE table."
        )
        ops = (
            _draw_text_line(60, 70, "1. Top Prose", size=14, bold=True)
            + _draw_text_line(60, 95, "Top section before table with org_id: 22222222-2222-4222-8222-222222222222.")
            + _draw_bordered_table(
                [60, 260, 460],
                [130, 160, 190],
                [["Metric", "Value"], ["Uptime", "99.95%"]],
            )
            + _draw_text_line(60, 230, "2. Bottom Prose", size=14, bold=True)
            + _draw_text_line(60, 255, "Trailing prose AFTER table must follow table.")
        )
        chunks, tables = pipeline.build_chunks(
            pipeline.extractor.extract(_build_synthetic_pdf([ops])),
            document_id=doc_id,
            org_id=ORG_A_V4,
            access_level="admin_only",
            title="Security & Order Spec",
            source="pdf_upload:spec.pdf",
        )
        assert len(tables) == 1
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
        assert all(c.org_id == ORG_A_V4 for c in chunks)
        assert all(c.access_level == "admin_only" for c in chunks)

        top_pos = next(i for i, c in enumerate(chunks) if "Top section before table" in c.content)
        tbl_pos = next(i for i, c in enumerate(chunks) if "Type: table" in c.content)
        bot_pos = next(i for i, c in enumerate(chunks) if "Trailing prose AFTER table" in c.content)
        assert top_pos < tbl_pos < bot_pos

        # Adversarial ExtractedPdfDocument with H4 + pipe inside prose preserves all text
        adv_doc = ExtractedPdfDocument(
            page_count=1,
            extracted_char_count=len(spoof_text),
            pages=(
                ExtractedPdfPage(
                    page_number=1,
                    width=612.0,
                    height=792.0,
                    prose_blocks=(
                        ExtractedProseBlock(
                            page_number=1,
                            y_top=60.0,
                            x_left=60.0,
                            block_seq=0,
                            section_heading="Spoof Test",
                            text=spoof_text,
                        ),
                    ),
                    tables=(),
                ),
            ),
        )
        adv_chunks, _ = pipeline.build_chunks(
            adv_doc,
            document_id=doc_id,
            org_id=ORG_A_V4,
            access_level="admin_only",
            title="Adversarial Doc",
        )
        joined_adv = "\n".join(c.content for c in adv_chunks)
        assert "Sublevel 4 Clause PRESERVED" in joined_adv
        assert "fake_pipe" in joined_adv
        assert all(c.org_id == ORG_A_V4 and c.access_level == "admin_only" for c in adv_chunks)

        # Empty chunk list guard prevents wiping existing chunks in PgVectorStore
        empty_doc = ExtractedPdfDocument(page_count=1, pages=(), extracted_char_count=0)
        with pytest.raises(IngestionValidationError, match="zero chunks"):
            pipeline.build_chunks(
                empty_doc,
                document_id=doc_id,
                org_id=ORG_A_V4,
                access_level="public",
                title="Empty",
            )


class TestStage3M6AtomicConn:
    """Verify additive M6 conn=None compatibility and single-tx rollback safety."""

    def test_invalid_or_closed_conn_rejected_before_db(self) -> None:
        store = PgVectorStore(INGESTION_DB_CONFIG)
        doc_id = str(uuid.uuid4())
        with pytest.raises(StorageValidationError, match="psycopg.Connection"):
            store.replace_document_chunks(doc_id, ORG_A_V4, [], conn="not-a-conn")  # type: ignore[arg-type]

        mock_closed = MagicMock(spec=psycopg.Connection)
        mock_closed.closed = True
        with pytest.raises(StorageConnectionError, match="closed"):
            store.replace_document_chunks(doc_id, ORG_A_V4, [], conn=mock_closed)

    @skip_if_no_ingestion_db
    def test_conn_none_compat_and_caller_transaction_rollback(self) -> None:
        client = DeterministicMockEmbeddingClient()
        doc_id = str(uuid.uuid4())
        with PgVectorStore(INGESTION_DB_CONFIG) as store:
            store.seed_organizations([(ORG_A_V4, "Org A v4", "org-a-v4")])

            def _make_emb(text: str, idx: int) -> EmbeddedChunk:
                ch = DocumentChunk(
                    chunk_id=generate_chunk_id(),
                    document_id=doc_id,
                    org_id=ORG_A_V4,
                    access_level="public",
                    chunk_index=idx,
                    title="Atomic Test",
                    content=text,
                    heading_path=["Atomic Test"],
                    token_count_est=estimate_tokens(text),
                    content_hash=compute_content_hash(text),
                )
                return EmbeddedChunk(
                    chunk=ch, embedding=client.embed_text(text), model=client.model_name
                )

            try:
                # 1. Existing conn=None path still commits atomically
                assert (
                    store.replace_document_chunks(
                        doc_id, ORG_A_V4, [_make_emb("Version 1 chunk", 0)]
                    )
                    == 1
                )

                # 2. Caller-supplied conn rolls back replacement if outer tx fails
                with pytest.raises(RuntimeError, match="Simulated failure after write"):
                    with psycopg.connect(INGESTION_DB_CONFIG.dsn) as outer_conn:
                        with outer_conn.transaction():
                            store.replace_document_chunks(
                                doc_id,
                                ORG_A_V4,
                                [
                                    _make_emb("Version 2 chunk A", 0),
                                    _make_emb("Version 2 chunk B", 1),
                                ],
                                conn=outer_conn,
                            )
                            raise RuntimeError("Simulated failure after write")

                # Verify Version 1 remained intact and zero Version 2 chunks committed
                results = store.query_similar(
                    client.embed_text("Version 1 chunk"),
                    ORG_A_V4,
                    ["public"],
                    limit=10,
                )
                doc_results = [r for r in results if r.document_id == doc_id]
                assert len(doc_results) == 1
                assert doc_results[0].content == "Version 1 chunk"
            finally:
                store.delete_document(doc_id, ORG_A_V4)


class TestStage3LiveEmbeddingsAndRetrieval:
    """Live Tier 2 Stage 3 tests against port-5435 DB with real all-MiniLM-L6-v2."""

    @skip_if_no_live_stage3
    def test_7_table_retrieval_scenarios_zero_truncation_and_shrunk_replace(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger="src.rag.embeddings.client")
        client = SentenceTransformerEmbeddingClient(local_files_only=True)
        config = IngestionConfig(local_files_only=True)
        doc_id = str(uuid.uuid4())

        # Large table (14 rows) guaranteeing split into multiple <=256 WordPiece chunks
        large_rows: List[List[Optional[str]]] = [
            ["Tier", "Monthly Price", "Max Open Tickets", "First Response SLA"],
            ["Starter", "$49/month", "500 tickets", "24 hours"],
            ["Growth", "$99/month", "1,200 tickets", "12 hours"],
            ["Pro", "$199/month", "2,500 tickets", "4 hours"],
        ] + [
            [
                f"RegionTier-{i:02d}",
                f"€{200 + i * 25}/month",
                f"{3000 + i * 100} tickets",
                f"{50 + i} MiB (99.95%)",
            ]
            for i in range(4, 15)
        ]

        ops = (
            _draw_text_line(60, 65, "1. Enterprise Pricing & SLA", size=14, bold=True)
            + _draw_text_line(
                60,
                90,
                "Overview of support entitlements across customer tiers.",
            )
            + _draw_text_line(60, 118, "Table 1: Support Tier Limits", size=11, bold=True)
            + _draw_bordered_table(
                [50, 155, 275, 415, 560],
                [135 + i * 22 for i in range(len(large_rows) + 1)],
                large_rows,
                size=9.0,
            )
        )
        pdf_bytes = _build_synthetic_pdf([ops], height=792.0)

        with PgVectorStore(INGESTION_DB_CONFIG) as store:
            store.seed_organizations([(ORG_A_V4, "Org A v4", "org-a-v4")])
            pipeline = DocumentIngestionPipeline(client, store, config=config)
            try:
                result = pipeline.ingest(
                    pdf_bytes,
                    document_id=doc_id,
                    org_id=ORG_A_V4,
                    access_level="public",
                    title="Enterprise SLA",
                )
                assert isinstance(result, IngestionPipelineResult)
                assert result.table_count == 1
                assert result.chunk_count >= 3

                # Zero silent truncation warnings in M5
                trunc_warnings = [
                    rec
                    for rec in caplog.records
                    if getattr(rec, "category", None) == "token_truncation_warning"
                ]
                assert trunc_warnings == []
                assert all(
                    client.count_tokens(ch.content) <= 256 for ch in result.chunks
                )

                # Confirm table split into early and late chunks
                table_chunks = [c for c in result.chunks if "Type: table" in c.content]
                assert len(table_chunks) >= 2

                def _search(q: str, k: int = 5) -> List[str]:
                    q_vec = pipeline.embedding_pipeline.embed_query(q)
                    hits = store.query_similar(q_vec, ORG_A_V4, ["public"], limit=k)
                    return [h.content for h in hits if h.document_id == doc_id]

                # 1. Specific table cell lookup
                hits_1 = _search("What is the Pro tier monthly price?")
                assert any("$199/month" in c and "Tier = Pro" in c for c in hits_1)

                # 2. Single row lookup
                hits_2 = _search("What are the limits and SLA for Starter?")
                assert any(
                    "Tier = Starter" in c and "500 tickets" in c and "24 hours" in c
                    for c in hits_2
                )

                # 3. Multi-row lookup
                hits_3 = _search("Compare Starter and Pro ticket limits")
                combined_3 = "\n".join(hits_3)
                assert "Tier = Starter" in combined_3 and "Tier = Pro" in combined_3

                # 4. Cross-row value comparison
                hits_4 = _search("Which tier offers a 4 hours first response SLA?")
                assert any("Tier = Pro" in c and "4 hours" in c for c in hits_4)

                # 5. Units and currency preservation
                hits_5 = _search("€350/month 56 MiB 99.95% RegionTier")
                combined_5 = "\n".join(hits_5)
                assert "99.95%" in combined_5 and "MiB" in combined_5 and "€" in combined_5

                # 6 & 7. Multi-chunk split table retrieval + provenance header retention
                hits_late = _search("RegionTier-14 €550/month")
                assert any(
                    "RegionTier-14" in c
                    and "Table: Table 1: Support Tier Limits (Part " in c
                    and "1. Enterprise Pricing & SLA" in c
                    and "Page 1" in c
                    and "Columns: Tier | Monthly Price | Max Open Tickets | First Response SLA" in c
                    for c in hits_late
                )

                # Atomic shrunk re-upload leaves zero ghost tail chunks
                shrunk_pdf = _build_synthetic_pdf(
                    [_draw_text_line(60, 100, "Minimal updated policy version 2.0 text body.")]
                )
                shrunk_res = pipeline.ingest(
                    shrunk_pdf,
                    document_id=doc_id,
                    org_id=ORG_A_V4,
                    access_level="public",
                    title="Enterprise SLA v2",
                )
                assert shrunk_res.chunk_count == 1
                remaining = store.query_similar(
                    pipeline.embedding_pipeline.embed_query("Minimal updated policy"),
                    ORG_A_V4,
                    ["public"],
                    limit=20,
                )
                assert len([r for r in remaining if r.document_id == doc_id]) == 1
            finally:
                store.delete_document(doc_id, ORG_A_V4)
                client.unload_model()

    @skip_if_no_live_stage3
    @skip_if_no_sample_pdfs
    def test_all_15_real_sample_pdfs_end_to_end_live_port_5435(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger="src.rag.embeddings.client")
        client = SentenceTransformerEmbeddingClient(local_files_only=True)
        config = IngestionConfig(local_files_only=True)
        ingested_docs: List[Tuple[str, str]] = []

        with PgVectorStore(INGESTION_DB_CONFIG) as store:
            store.seed_organizations([(ORG_A_V4, "Org A v4", "org-a-v4")])
            pipeline = DocumentIngestionPipeline(client, store, config=config)
            try:
                for pdf_path in SAMPLE_PDF_PATHS:
                    doc_id = str(uuid.uuid4())
                    res = pipeline.ingest(
                        pdf_path,
                        document_id=doc_id,
                        org_id=ORG_A_V4,
                        access_level="internal_staff",
                        title=pdf_path.stem.replace("_", " ").title(),
                        source=f"pdf_upload:{pdf_path.name}",
                    )
                    ingested_docs.append((pdf_path.name, doc_id))
                    assert res.chunk_count >= 1
                    assert [c.chunk_index for c in res.chunks] == list(range(res.chunk_count))
                    assert all(len(ec.embedding) == 384 for ec in res.embedded_chunks)
                    assert all(
                        client.count_tokens(c.content) <= 256 for c in res.chunks
                    )

                trunc_warnings = [
                    rec
                    for rec in caplog.records
                    if getattr(rec, "category", None) == "token_truncation_warning"
                ]
                assert trunc_warnings == []

                # Verify semantic retrieval of multi-page stitched table content from sample PDFs
                refund_doc_id = dict(ingested_docs)["customer_refund_policy.pdf"]
                q_vec = pipeline.embedding_pipeline.embed_query(
                    "Store credit refund converted customer request Immediate"
                )
                hits = store.query_similar(
                    q_vec, ORG_A_V4, ["public", "internal_staff"], limit=10
                )
                assert any(
                    h.document_id == refund_doc_id
                    and "Store credit" in h.content
                    and "Immediate" in h.content
                    and "Page 2-3" in h.content
                    for h in hits
                )
            finally:
                for _name, d_id in ingested_docs:
                    store.delete_document(d_id, ORG_A_V4)
                client.unload_model()


# =============================================================================
# Stage 4: Durable Job Repository, Background Worker, Concurrency & Crash Recovery
# =============================================================================


def _make_dummy_job(
    *,
    job_id: Optional[str] = None,
    org_id: str = ORG_A_V4,
    document_id: Optional[str] = None,
    status: str = "processing",
    attempt_count: int = 1,
    max_attempts: int = 3,
    staging_path: Optional[str] = None,
) -> IngestionJob:
    return IngestionJob(
        id=job_id or str(uuid.uuid4()),
        org_id=org_id,
        document_id=document_id or str(uuid.uuid4()),
        title="Worker Test Doc",
        access_level="public",
        original_filename="test.pdf",
        file_sha256=_valid_sha256(),
        file_size_bytes=512,
        status=status,
        attempt_count=attempt_count,
        max_attempts=max_attempts,
        staging_path=staging_path,
        locked_by="worker-test",
    )


class TestStage4WorkerLifecycleUnit:
    """Offline Stage 4 tests for error sanitization, retry policy, and worker shutdown."""

    def test_sanitize_error_message_masks_secrets_and_paths(self) -> None:
        raw = (
            "Failed connecting to postgresql://postgres:supersecret123@db.internal:5435/rag_ingestion_db "
            "while reading /var/rag_ingestion_staging/file.pdf\x00\n"
            + ("x" * 600)
        )
        sanitized = sanitize_error_message(raw)
        assert "supersecret123" not in sanitized
        assert "postgresql://postgres:***@" in sanitized
        assert "/var/rag_ingestion_staging" not in sanitized
        assert "\x00" not in sanitized
        assert len(sanitized) <= 500

    def test_non_retryable_vs_retryable_and_db_outage_cleanup_guards(
        self, tmp_path: Path
    ) -> None:
        staging = LocalStagingStore(tmp_path)
        mock_client = DeterministicMockEmbeddingClient()

        # 1. Non-retryable PDF error -> marks failed immediately and unlinks staged PDF
        job1_id = str(uuid.uuid4())
        path1, _, _ = staging.save_bytes(job1_id, b"%PDF-1.4\nbroken", max_file_bytes=1024)
        repo1 = MagicMock(spec=IngestionJobRepository)
        repo1.heartbeat_job.return_value = True
        repo1.fail_or_retry_job.return_value = (True, "failed")
        bad_extractor = MagicMock()
        bad_extractor.extract.side_effect = CorruptPdfError("Bad stream")

        w1 = IngestionWorker(
            config=IngestionConfig(staging_dir=str(tmp_path), heartbeat_interval_seconds=60.0),
            storage_config=INGESTION_DB_CONFIG,
            repo=repo1,
            store=MagicMock(spec=PgVectorStore),
            staging_store=staging,
            extractor=bad_extractor,
            embedding_client=mock_client,
            worker_id="w-unit",
        )
        outcome1 = w1.process_job(_make_dummy_job(job_id=job1_id, staging_path=path1))
        assert outcome1 == "failed"
        assert repo1.fail_or_retry_job.call_args.kwargs["retryable"] is False
        assert not staging.exists(job1_id)

        # 2. Retryable transient error -> transitions to queued AND preserves staged PDF
        job2_id = str(uuid.uuid4())
        path2, _, _ = staging.save_bytes(job2_id, b"%PDF-1.4\nok", max_file_bytes=1024)
        repo2 = MagicMock(spec=IngestionJobRepository)
        repo2.heartbeat_job.return_value = True
        repo2.fail_or_retry_job.return_value = (True, "queued")
        repo2.finalize_job_completion.side_effect = ConnectionError("transient drop")

        good_doc = _build_synthetic_pdf(
            [_draw_text_line(60, 100, "Valid retryable PDF content body text.")]
        )
        staging.save_bytes(job2_id, good_doc, max_file_bytes=1024 * 1024)

        w2 = IngestionWorker(
            config=IngestionConfig(
                staging_dir=str(tmp_path),
                heartbeat_interval_seconds=60.0,
                retry_base_seconds=1.0,
            ),
            storage_config=INGESTION_DB_CONFIG,
            repo=repo2,
            store=MagicMock(spec=PgVectorStore),
            staging_store=staging,
            embedding_client=mock_client,
            worker_id="w-unit",
        )
        # Force finalize_job_completion to raise transient StorageConnectionError
        from src.rag.storage import StorageConnectionError as _SCE

        repo2.finalize_job_completion.side_effect = _SCE("DB unreachable")
        outcome2 = w2.process_job(_make_dummy_job(job_id=job2_id, staging_path=path2))
        assert outcome2 == "queued"
        assert repo2.fail_or_retry_job.call_args.kwargs["retryable"] is True
        assert staging.exists(job2_id) is True

        # 3. DB outage during fail_or_retry_job preserves staged PDF without crashing
        repo2.fail_or_retry_job.side_effect = _SCE("DB still down")
        outcome3 = w2.process_job(_make_dummy_job(job_id=job2_id, staging_path=path2))
        assert outcome3 == "db_error"
        assert staging.exists(job2_id) is True

        # 4. JobLeaseLostError aborts without deleting staged PDF
        repo2.finalize_job_completion.side_effect = JobLeaseLostError("stale worker")
        outcome4 = w2.process_job(_make_dummy_job(job_id=job2_id, staging_path=path2))
        assert outcome4 == "lease_lost"
        assert staging.exists(job2_id) is True
        staging.delete(job2_id)

    def test_run_worker_graceful_shutdown_finishes_active_job_and_unloads(
        self, tmp_path: Path
    ) -> None:
        stop_event = threading.Event()
        staging = LocalStagingStore(tmp_path)
        job_id = str(uuid.uuid4())
        pdf_bytes = _build_synthetic_pdf(
            [_draw_text_line(60, 100, "Graceful shutdown active job text content.")]
        )
        p_str, _, _ = staging.save_bytes(job_id, pdf_bytes, max_file_bytes=1024 * 1024)
        job = _make_dummy_job(job_id=job_id, staging_path=p_str)

        repo = MagicMock(spec=IngestionJobRepository)
        repo.recover_stale_jobs.return_value = (0, 0)
        repo.list_active_job_ids.return_value = frozenset()
        claim_calls = 0

        def _claim(_worker_id: str) -> Optional[IngestionJob]:
            nonlocal claim_calls
            claim_calls += 1
            if claim_calls == 1:
                stop_event.set()  # Signal shutdown while active job is running
                return job
            return None

        repo.claim_next_job.side_effect = _claim
        repo.finalize_job_completion.return_value = True
        repo.heartbeat_job.return_value = True

        mock_client = MagicMock(spec=SentenceTransformerEmbeddingClient)
        real_mock = DeterministicMockEmbeddingClient()
        mock_client.dimensions = real_mock.dimensions
        mock_client.model_name = real_mock.model_name
        mock_client.count_tokens.side_effect = real_mock.count_tokens
        mock_client.embed_texts.side_effect = real_mock.embed_texts

        worker = IngestionWorker(
            config=IngestionConfig(
                staging_dir=str(tmp_path),
                poll_interval_seconds=0.05,
                heartbeat_interval_seconds=60.0,
            ),
            storage_config=INGESTION_DB_CONFIG,
            repo=repo,
            store=MagicMock(spec=PgVectorStore),
            staging_store=staging,
            embedding_client=mock_client,
            worker_id="w-shutdown",
        )
        rc = run_worker(worker, stop_event=stop_event)
        assert rc == 0
        assert claim_calls == 1
        repo.finalize_job_completion.assert_called_once()
        assert not staging.exists(job_id)
        mock_client.load_model.assert_called_once()
        mock_client.unload_model.assert_called_once()
        repo.close.assert_called_once()


class TestStage4LiveJobsAndRecovery:
    """Live port-5435 concurrency, single-tx ACID commit/rollback, recovery & RLS tests."""

    @skip_if_no_ingestion_db
    def test_single_tx_commit_no_locks_during_embed_and_failure_rollback(
        self, tmp_path: Path
    ) -> None:
        staging = LocalStagingStore(tmp_path)
        mock_client = DeterministicMockEmbeddingClient()
        doc_id = str(uuid.uuid4())
        created_jobs: List[str] = []

        with PgVectorStore(INGESTION_DB_CONFIG) as store:
            store.seed_organizations([(ORG_A_V4, "Org A v4", "org-a-v4")])
            repo = IngestionJobRepository(INGESTION_DB_CONFIG, pool=store.pool)
            repo.ensure_integration_schema()

            try:
                # 1. Enqueue v1 job and verify ZERO held DB row locks after claim_next_job
                j1_id = str(uuid.uuid4())
                created_jobs.append(j1_id)
                pdf_v1 = _build_synthetic_pdf(
                    [_draw_text_line(60, 100, "Atomic Version 1 PDF body content preserved.")]
                )
                p1, sha1, sz1 = staging.save_bytes(j1_id, pdf_v1, max_file_bytes=1024 * 1024)
                repo.create_job(
                    job_id=j1_id,
                    org_id=ORG_A_V4,
                    document_id=doc_id,
                    title="ACID Doc",
                    access_level="public",
                    original_filename="v1.pdf",
                    file_sha256=sha1,
                    file_size_bytes=sz1,
                    staging_path=p1,
                    replace_existing=True,
                )

                # Inspect locks via worker heartbeat / claim cycle
                worker = IngestionWorker(
                    config=IngestionConfig(
                        staging_dir=str(tmp_path),
                        heartbeat_interval_seconds=0.1,
                    ),
                    storage_config=INGESTION_DB_CONFIG,
                    pool=store.pool,
                    repo=repo,
                    store=store,
                    staging_store=staging,
                    embedding_client=mock_client,
                    worker_id="worker-acid",
                )
                claimed = repo.claim_next_job("worker-acid")
                assert claimed is not None and claimed.id == j1_id

                # Verify zero RowExclusiveLock / ShareRowExclusiveLock held while extraction runs
                with psycopg.connect(INGESTION_DB_CONFIG.dsn) as obs_conn:
                    with obs_conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT COUNT(*)
                            FROM pg_locks
                            WHERE relation = 'ingestion_jobs'::regclass
                              AND granted = TRUE
                              AND mode LIKE '%%Exclusive%%'
                              AND pid <> pg_backend_pid();
                            """
                        )
                        assert cur.fetchone()[0] == 0

                assert worker.process_job(claimed) == "completed"
                assert not staging.exists(j1_id)
                finished = repo.get_job(j1_id, ORG_A_V4)
                assert finished is not None
                assert finished.status == "completed"
                assert finished.chunk_count and finished.chunk_count >= 1
                assert finished.staging_path is None

                # 2. Failure rollback test: simulate job completion failure after chunk replacement
                j2_id = str(uuid.uuid4())
                created_jobs.append(j2_id)
                pdf_v2 = _build_synthetic_pdf(
                    [_draw_text_line(60, 100, "Atomic Version 2 replacement MUST rollback.")]
                )
                p2, sha2, sz2 = staging.save_bytes(j2_id, pdf_v2, max_file_bytes=1024 * 1024)
                repo.create_job(
                    job_id=j2_id,
                    org_id=ORG_A_V4,
                    document_id=doc_id,
                    title="ACID Doc v2",
                    access_level="public",
                    original_filename="v2.pdf",
                    file_sha256=sha2,
                    file_size_bytes=sz2,
                    staging_path=p2,
                    replace_existing=True,
                )
                claimed2 = repo.claim_next_job("worker-acid")
                assert claimed2 is not None and claimed2.id == j2_id

                # Inject failure in job UPDATE inside finalize_job_completion via mocked store side-effect after write
                with psycopg.connect(INGESTION_DB_CONFIG.dsn) as tx_conn:
                    with pytest.raises(RuntimeError, match="post-write job update failed"):
                        with tx_conn.transaction():
                            set_tenant_session_context(tx_conn, ORG_A_V4)
                            chunks_v2, _ = worker.pipeline.build_chunks(
                                worker.extractor.extract(p2),
                                document_id=doc_id,
                                org_id=ORG_A_V4,
                                access_level="public",
                                title="ACID Doc v2",
                            )
                            emb_v2 = worker.pipeline.embedding_pipeline.embed_chunks(chunks_v2)
                            store.replace_document_chunks(
                                doc_id, ORG_A_V4, emb_v2, conn=tx_conn
                            )
                            raise RuntimeError("post-write job update failed")

                # Verify Version 1 remained untouched and zero Version 2 chunks exist
                hits = store.query_similar(
                    mock_client.embed_text("Atomic Version 1"),
                    ORG_A_V4,
                    ["public"],
                    limit=10,
                )
                doc_hits = [h for h in hits if h.document_id == doc_id]
                assert len(doc_hits) == 1
                assert "Version 1" in doc_hits[0].content
                assert all("Version 2" not in h.content for h in doc_hits)
            finally:
                with psycopg.connect(INGESTION_DB_CONFIG.dsn) as clean_conn:
                    with clean_conn.transaction():
                        with clean_conn.cursor() as cur:
                            if created_jobs:
                                cur.execute(
                                    "DELETE FROM ingestion_jobs WHERE id = ANY(%s::uuid[]);",
                                    (created_jobs,),
                                )
                store.delete_document(doc_id, ORG_A_V4)

    @skip_if_no_ingestion_db
    def test_stale_lease_recovery_split_brain_fencing_and_final_attempt_failure(
        self, tmp_path: Path
    ) -> None:
        staging = LocalStagingStore(tmp_path)
        mock_client = DeterministicMockEmbeddingClient()
        doc_id = str(uuid.uuid4())
        job_id = str(uuid.uuid4())

        with PgVectorStore(INGESTION_DB_CONFIG) as store:
            store.seed_organizations([(ORG_A_V4, "Org A v4", "org-a-v4")])
            repo = IngestionJobRepository(INGESTION_DB_CONFIG, pool=store.pool)
            repo.ensure_integration_schema()

            try:
                # Seed baseline Version 1 chunk in index
                pdf_v1 = _build_synthetic_pdf(
                    [_draw_text_line(60, 100, "Baseline Index Version 1 content stays safe.")]
                )
                doc_v1 = PdfPlumberExtractor().extract(pdf_v1)
                pipe = IngestionWorker(
                    config=IngestionConfig(staging_dir=str(tmp_path)),
                    storage_config=INGESTION_DB_CONFIG,
                    pool=store.pool,
                    repo=repo,
                    store=store,
                    staging_store=staging,
                    embedding_client=mock_client,
                ).pipeline
                c1, _ = pipe.build_chunks(
                    doc_v1,
                    document_id=doc_id,
                    org_id=ORG_A_V4,
                    access_level="public",
                    title="Recovery Doc",
                )
                store.replace_document_chunks(
                    doc_id, ORG_A_V4, pipe.embedding_pipeline.embed_chunks(c1)
                )

                # Enqueue replacement job (max_attempts=3)
                pdf_v2 = _build_synthetic_pdf(
                    [_draw_text_line(60, 100, "Replacement Version 2 content.")]
                )
                p2, sha2, sz2 = staging.save_bytes(job_id, pdf_v2, max_file_bytes=1024 * 1024)
                repo.create_job(
                    job_id=job_id,
                    org_id=ORG_A_V4,
                    document_id=doc_id,
                    title="Recovery Doc v2",
                    access_level="public",
                    original_filename="v2.pdf",
                    file_sha256=sha2,
                    file_size_bytes=sz2,
                    staging_path=p2,
                    replace_existing=True,
                    max_attempts=3,
                )

                # Attempt 1: Worker-1 claims, stalls past lease timeout -> recovered to queued
                c_att1 = repo.claim_next_job("worker-1")
                assert c_att1 is not None and c_att1.attempt_count == 1
                with psycopg.connect(INGESTION_DB_CONFIG.dsn) as conn:
                    with conn.transaction():
                        conn.execute(
                            "UPDATE ingestion_jobs SET heartbeat_at = NOW() - INTERVAL '600 seconds' WHERE id = %s;",
                            (job_id,),
                        )
                requeued, failed = repo.recover_stale_jobs(
                    lease_timeout_seconds=300.0, staging_store=staging
                )
                assert (requeued, failed) == (1, 0)
                assert staging.exists(job_id) is True

                # Attempt 2: Worker-2 claims -> split-brain Worker-1 attempts finalize -> blocked by JobLeaseLostError!
                c_att2 = repo.claim_next_job("worker-2")
                assert c_att2 is not None and c_att2.attempt_count == 2
                c2, _ = pipe.build_chunks(
                    PdfPlumberExtractor().extract(pdf_v2),
                    document_id=doc_id,
                    org_id=ORG_A_V4,
                    access_level="public",
                    title="Stale Write Attempt",
                )
                emb2 = pipe.embedding_pipeline.embed_chunks(c2)
                with pytest.raises(JobLeaseLostError):
                    repo.finalize_job_completion(
                        job_id=job_id,
                        org_id=ORG_A_V4,
                        worker_id="worker-1",
                        document_id=doc_id,
                        embedded_chunks=emb2,
                        store=store,
                        page_count=1,
                    )
                assert staging.exists(job_id) is True

                # Attempt 2 fails transiently -> queued retry -> force next_retry_at=NOW() for attempt 3
                updated, st = repo.fail_or_retry_job(
                    job_id=job_id,
                    org_id=ORG_A_V4,
                    worker_id="worker-2",
                    error_code="TRANSIENT_ERR",
                    error_message="Simulated transient fault",
                    retryable=True,
                )
                assert (updated, st) == (True, "queued")
                with psycopg.connect(INGESTION_DB_CONFIG.dsn) as conn:
                    with conn.transaction():
                        conn.execute(
                            "UPDATE ingestion_jobs SET next_retry_at = NOW() WHERE id = %s;",
                            (job_id,),
                        )

                # Attempt 3 (FINAL attempt 3/3): Worker-3 claims, crashes before finalize -> fails cleanly
                c_att3 = repo.claim_next_job("worker-3")
                assert c_att3 is not None and c_att3.attempt_count == 3
                with psycopg.connect(INGESTION_DB_CONFIG.dsn) as conn:
                    with conn.transaction():
                        conn.execute(
                            "UPDATE ingestion_jobs SET heartbeat_at = NOW() - INTERVAL '600 seconds' WHERE id = %s;",
                            (job_id,),
                        )
                requeued3, failed3 = repo.recover_stale_jobs(
                    lease_timeout_seconds=300.0, staging_store=staging
                )
                assert (requeued3, failed3) == (0, 1)
                final_job = repo.get_job(job_id, ORG_A_V4)
                assert final_job is not None
                assert final_job.status == "failed"
                assert final_job.error_code == "WORKER_CRASH_OR_TIMEOUT"
                assert not staging.exists(job_id)

                # Crucial invariant: failed final job NEVER left Version 2 committed
                kb_rows = store.query_similar(
                    mock_client.embed_text("Baseline Index Version 1"),
                    ORG_A_V4,
                    ["public"],
                    limit=10,
                )
                doc_rows = [r for r in kb_rows if r.document_id == doc_id]
                assert len(doc_rows) == 1
                assert "Version 1" in doc_rows[0].content
                assert all("Version 2" not in r.content for r in doc_rows)
            finally:
                with psycopg.connect(INGESTION_DB_CONFIG.dsn) as conn:
                    with conn.transaction():
                        conn.execute("DELETE FROM ingestion_jobs WHERE id = %s;", (job_id,))
                store.delete_document(doc_id, ORG_A_V4)

    @skip_if_no_ingestion_db
    def test_concurrent_skip_locked_idempotency_fk_rls_and_delete_guard(
        self, tmp_path: Path
    ) -> None:
        staging = LocalStagingStore(tmp_path)
        job_ids: List[str] = []

        with PgVectorStore(INGESTION_DB_CONFIG) as store:
            store.seed_organizations(
                [
                    (ORG_A_V4, "Org A v4", "org-a-v4"),
                    (ORG_B_V4, "Org B v4", "org-b-v4"),
                ]
            )
            repo = IngestionJobRepository(INGESTION_DB_CONFIG, pool=store.pool)
            repo.ensure_integration_schema()

            try:
                # 1. Unknown org_id UUID v4 -> JobNotFoundError (FK violation mapped cleanly)
                unknown_org = str(uuid.uuid4())
                unknown_job = str(uuid.uuid4())
                with pytest.raises(JobNotFoundError, match="Organization"):
                    repo.create_job(
                        job_id=unknown_job,
                        org_id=unknown_org,
                        document_id=str(uuid.uuid4()),
                        title="Unknown Org",
                        access_level="public",
                        original_filename="u.pdf",
                        file_sha256=_valid_sha256(),
                        file_size_bytes=123,
                        staging_path=str(tmp_path / f"{unknown_job}.pdf"),
                    )

                # 2. Concurrent Idempotency-Key race & payload mismatch conflict
                idem_key = f"race-{uuid.uuid4()}"
                shared_doc = str(uuid.uuid4())
                barrier = threading.Barrier(4)

                def _race_create(idx: int) -> Tuple[str, bool]:
                    jid = str(uuid.uuid4())
                    barrier.wait()
                    created, is_new = repo.create_job(
                        job_id=jid,
                        org_id=ORG_A_V4,
                        document_id=shared_doc,
                        title="Idem Title",
                        access_level="public",
                        original_filename="idem.pdf",
                        file_sha256=_valid_sha256(),
                        file_size_bytes=256,
                        staging_path=str(tmp_path / f"{jid}.pdf"),
                        idempotency_key=idem_key,
                        explicit_document_id=False,
                    )
                    return created.id, is_new

                with ThreadPoolExecutor(max_workers=4) as ex:
                    race_out = list(ex.map(_race_create, range(4)))
                winning_ids = {r[0] for r in race_out}
                assert len(winning_ids) == 1
                winner_id = next(iter(winning_ids))
                job_ids.append(winner_id)
                assert sum(1 for _, is_new in race_out if is_new) == 1

                # Reusing same Idempotency-Key with mismatched title -> JobConflictError
                with pytest.raises(JobConflictError, match="Idempotency-Key"):
                    repo.create_job(
                        job_id=str(uuid.uuid4()),
                        org_id=ORG_A_V4,
                        document_id=shared_doc,
                        title="Different Title",
                        access_level="public",
                        original_filename="idem.pdf",
                        file_sha256=_valid_sha256(),
                        file_size_bytes=256,
                        staging_path="/tmp/ignored.pdf",
                        idempotency_key=idem_key,
                    )

                # Active job blocks deletion with JobConflictError
                with pytest.raises(JobConflictError, match="queued or processing"):
                    repo.delete_document_with_guard(shared_doc, ORG_A_V4)

                # Cross-tenant isolation: Org B sees None
                assert repo.get_job(winner_id, ORG_B_V4) is None
                assert repo.get_document_status(shared_doc, ORG_B_V4) is None

                # RLS check via non-superuser app_user
                app_cfg = StorageConfig(
                    host=INGESTION_DB_CONFIG.host,
                    port=INGESTION_DB_CONFIG.port,
                    database=INGESTION_DB_CONFIG.database,
                    user="app_user",
                    password="app_password",
                )
                with IngestionJobRepository(app_cfg) as app_repo:
                    assert app_repo.get_job(winner_id, ORG_A_V4) is not None
                    assert app_repo.get_job(winner_id, ORG_B_V4) is None

                # 3. Concurrent FOR UPDATE SKIP LOCKED multi-worker claiming across 4 jobs
                extra_jobs: List[str] = []
                for i in range(3):
                    jid = str(uuid.uuid4())
                    extra_jobs.append(jid)
                    job_ids.append(jid)
                    repo.create_job(
                        job_id=jid,
                        org_id=ORG_A_V4,
                        document_id=str(uuid.uuid4()),
                        title=f"SkipLock-{i}",
                        access_level="public",
                        original_filename=f"s{i}.pdf",
                        file_sha256=_valid_sha256(),
                        file_size_bytes=128,
                        staging_path=str(tmp_path / f"{jid}.pdf"),
                    )

                claim_barrier = threading.Barrier(4)

                def _claim_concurrent(w_idx: int) -> Optional[str]:
                    claim_barrier.wait()
                    claimed_j = repo.claim_next_job(f"concurrent-w-{w_idx}")
                    return claimed_j.id if claimed_j else None

                with ThreadPoolExecutor(max_workers=4) as ex:
                    claimed_ids = list(ex.map(_claim_concurrent, range(4)))
                non_none = [c for c in claimed_ids if c is not None]
                assert len(non_none) == 4
                assert len(set(non_none)) == 4
                assert repo.claim_next_job("extra-worker") is None
            finally:
                with psycopg.connect(INGESTION_DB_CONFIG.dsn) as conn:
                    with conn.transaction():
                        if job_ids:
                            conn.execute(
                                "DELETE FROM ingestion_jobs WHERE id = ANY(%s::uuid[]);",
                                (job_ids,),
                            )
                staging.cleanup_orphans(staging_ttl_seconds=0, part_ttl_seconds=0)

    @skip_if_no_live_stage3
    @skip_if_no_sample_pdfs
    def test_real_sample_pdf_end_to_end_via_ingestion_worker(
        self, tmp_path: Path
    ) -> None:
        sample_pdf = PDF_SAMPLES_DIR / "subscription_management_guide.pdf"
        if not sample_pdf.is_file():
            pytest.skip("subscription_management_guide.pdf missing")

        staging = LocalStagingStore(tmp_path)
        client = SentenceTransformerEmbeddingClient(local_files_only=True)
        job_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())

        with PgVectorStore(INGESTION_DB_CONFIG) as store:
            store.seed_organizations([(ORG_A_V4, "Org A v4", "org-a-v4")])
            worker = IngestionWorker(
                config=IngestionConfig(
                    staging_dir=str(tmp_path),
                    heartbeat_interval_seconds=0.15,
                    local_files_only=True,
                ),
                storage_config=INGESTION_DB_CONFIG,
                pool=store.pool,
                store=store,
                staging_store=staging,
                embedding_client=client,
                worker_id="worker-real-e2e",
            )
            worker.repo.ensure_integration_schema()
            try:
                raw_bytes = sample_pdf.read_bytes()
                p_str, sha_hex, size_bytes = staging.save_bytes(
                    job_id, raw_bytes, max_file_bytes=20 * 1024 * 1024
                )
                worker.repo.create_job(
                    job_id=job_id,
                    org_id=ORG_A_V4,
                    document_id=doc_id,
                    title="Subscription Management Guide",
                    access_level="internal_staff",
                    original_filename=sample_pdf.name,
                    file_sha256=sha_hex,
                    file_size_bytes=size_bytes,
                    staging_path=p_str,
                )

                outcome = worker.run_once()
                assert outcome == "completed"
                assert not staging.exists(job_id)

                done_job = worker.repo.get_job(job_id, ORG_A_V4)
                assert done_job is not None
                assert done_job.status == "completed"
                assert done_job.page_count == 3
                assert done_job.chunk_count and done_job.chunk_count >= 12

                summary = worker.repo.get_document_status(doc_id, ORG_A_V4)
                assert summary is not None
                assert summary.exists_in_index is True
                assert summary.active_chunk_count == done_job.chunk_count

                q_vec = worker.pipeline.embedding_pipeline.embed_query(
                    "annual billing monthly downgrade takes effect"
                )
                hits = store.query_similar(
                    q_vec, ORG_A_V4, ["public", "internal_staff"], limit=5
                )
                assert any(
                    h.document_id == doc_id and "Page 1-2" in h.content for h in hits
                )

                deleted = worker.repo.delete_document_with_guard(doc_id, ORG_A_V4)
                assert deleted == done_job.chunk_count
            finally:
                with psycopg.connect(INGESTION_DB_CONFIG.dsn) as conn:
                    with conn.transaction():
                        conn.execute("DELETE FROM ingestion_jobs WHERE id = %s;", (job_id,))
                store.delete_document(doc_id, ORG_A_V4)
                worker.close()


# =============================================================================
# Stage 5 Tests: FastAPI Ingestion API, Auth/RBAC & Live E2E Pipeline
# =============================================================================

import hashlib  # noqa: E402
import time  # noqa: E402
from fastapi import Depends, FastAPI, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from src.rag.api import ApiSettings, create_app  # noqa: E402
from src.rag.api.auth import build_hmac_signature, verify_service_auth  # noqa: E402
from src.rag.api.errors import register_exception_handlers  # noqa: E402
from src.rag.ingestion.exceptions import (  # noqa: E402
    IngestionConfigError,
    IngestionValidationError,
    JobConflictError,
    JobNotFoundError,
)
from src.rag.ingestion.models import (  # noqa: E402
    DEFAULT_MAX_FILE_BYTES,
    DocumentStatusSummary,
    IngestionJob,
)

ACTOR_A_UUID = "0195a8c0-1111-7222-8333-444455556666"
NON_V4_CANONICAL_UUID = "12345678-1234-1234-1234-123456789012"


def _signed_request(
    client: TestClient,
    method: str,
    url: str,
    *,
    hmac_key: Optional[str] = "stage5-hmac-secret",
    service_id: Optional[str] = "agentic-backend",
    timestamp: Optional[int] = None,
    request_id: Optional[str] = "__AUTO__",
    org_id: Optional[str] = ORG_A_V4,
    actor_id: Optional[str] = ACTOR_A_UUID,
    permissions: Optional[str] = "*",
    authorized_tiers: Optional[str] = "public,internal_staff,admin_only",
    idempotency_key: Optional[str] = None,
    signature_override: Optional[str] = None,
    data: Optional[dict[str, Any]] = None,
    files: Optional[dict[str, Any]] = None,
    extra_headers: Optional[dict[str, str]] = None,
) -> Any:
    headers: dict[str, str] = {}
    if org_id is not None:
        headers["X-Org-ID"] = org_id
    if actor_id is not None:
        headers["X-Actor-ID"] = actor_id
    if permissions is not None:
        headers["X-Permissions"] = permissions
    if authorized_tiers is not None:
        headers["X-Authorized-Tiers"] = authorized_tiers
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key
    if extra_headers:
        headers.update(extra_headers)

    req = client.build_request(method, url, headers=headers, data=data, files=files)
    raw_body = req.read()
    body_sha256 = hashlib.sha256(raw_body).hexdigest()
    req_ts = int(time.time()) if timestamp is None else int(timestamp)
    resolved_req_id = str(uuid.uuid4()) if request_id == "__AUTO__" else request_id
    if service_id is not None:
        req.headers["X-Service-Id"] = service_id
    req.headers["X-Timestamp"] = str(req_ts)
    if resolved_req_id is not None:
        req.headers["X-Request-ID"] = resolved_req_id
    if signature_override is not None:
        req.headers["X-Service-Signature"] = signature_override
    elif hmac_key is not None and service_id is not None and resolved_req_id is not None:
        req.headers["X-Service-Signature"] = build_hmac_signature(
            service_id=service_id,
            timestamp=req_ts,
            request_id=resolved_req_id,
            method=method.upper(),
            path=req.url.path,
            body_sha256=body_sha256,
            secret=hmac_key,
        )
    return client.send(req)


class _FakeApiRepo:
    """In-memory mock repository and HMAC replay store for offline API tests."""

    def __init__(self) -> None:
        self.jobs: dict[str, IngestionJob] = {}
        self.docs: dict[str, DocumentStatusSummary] = {}
        self.deleted_counts: dict[str, int] = {}
        self.replay_cache: dict[tuple[str, str], float] = {}
        self.raise_on_create: Optional[Exception] = None
        self.raise_on_delete: Optional[Exception] = None
        self.raise_on_replay_check: Optional[Exception] = None

    def claim_hmac_request(
        self,
        *,
        service_id: str,
        request_id: str,
        ttl_seconds: int = 120,
    ) -> bool:
        if self.raise_on_replay_check is not None:
            raise self.raise_on_replay_check
        now = time.time()
        expired = [k for k, exp in self.replay_cache.items() if exp <= now]
        for k in expired:
            del self.replay_cache[k]
        key = (service_id, request_id)
        if key in self.replay_cache:
            return False
        self.replay_cache[key] = now + float(ttl_seconds)
        return True

    def create_job(
        self,
        *,
        job_id: str,
        org_id: str,
        document_id: str,
        title: str,
        access_level: str,
        original_filename: str,
        file_sha256: str,
        file_size_bytes: int,
        staging_path: str,
        replace_existing: bool = False,
        actor_id: Optional[str] = None,
        category: Optional[str] = None,
        source: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        max_attempts: int = 3,
        explicit_document_id: bool = True,
        caller: Any = None,
    ) -> tuple[IngestionJob, bool]:
        if self.raise_on_create is not None:
            raise self.raise_on_create

        if idempotency_key is not None:
            for existing in self.jobs.values():
                if (
                    existing.org_id == org_id
                    and existing.idempotency_key == idempotency_key
                ):
                    if existing.file_sha256 != file_sha256 or existing.title != title:
                        raise JobConflictError("Idempotency-Key payload mismatch.")
                    return existing, False

        resolved_actor_id = (
            actor_id
            if actor_id is not None
            else (caller.actor_id if caller is not None else None)
        )
        job = IngestionJob(
            id=job_id,
            org_id=org_id,
            document_id=document_id,
            actor_id=resolved_actor_id,
            title=title,
            access_level=access_level,
            original_filename=original_filename,
            file_sha256=file_sha256,
            file_size_bytes=file_size_bytes,
            status="queued",
            max_attempts=max_attempts,
            replace_existing=replace_existing,
            category=category,
            source=source,
            staging_path=staging_path,
            idempotency_key=idempotency_key,
        )
        self.jobs[job_id] = job
        return job, True

    def get_job(self, job_id: str, org_id: str) -> Optional[IngestionJob]:
        job = self.jobs.get(job_id)
        if job is None or job.org_id != org_id:
            return None
        return job

    def get_document_status(
        self, document_id: str, org_id: str
    ) -> Optional[DocumentStatusSummary]:
        summary = self.docs.get(document_id)
        if summary is None or summary.org_id != org_id:
            return None
        return summary

    def list_documents(
        self,
        org_id: str,
        *,
        authorized_tiers: Sequence[str],
        access_level: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[DocumentStatusSummary], int]:
        allowed = set(authorized_tiers)
        merged: dict[str, DocumentStatusSummary] = {}
        for summary in self.docs.values():
            if summary.org_id == org_id:
                merged[summary.document_id] = summary
        for job in self.jobs.values():
            if job.org_id != org_id:
                continue
            existing = merged.get(job.document_id)
            if existing is None:
                merged[job.document_id] = DocumentStatusSummary(
                    document_id=job.document_id,
                    org_id=org_id,
                    exists_in_index=False,
                    active_chunk_count=0,
                    title=job.title,
                    access_level=job.access_level,
                    latest_job=job,
                )

        filtered: list[DocumentStatusSummary] = []
        for item in merged.values():
            if item.access_level is not None and item.access_level not in allowed:
                continue
            if item.latest_job is not None and item.latest_job.access_level not in allowed:
                continue
            if access_level is not None and item.access_level != access_level:
                continue
            if status is not None and (item.latest_job is None or item.latest_job.status != status):
                continue
            filtered.append(item)

        filtered.sort(key=lambda d: d.document_id)
        total = len(filtered)
        return filtered[offset : offset + limit], total

    def delete_document_with_guard(
        self, document_id: str, org_id: str, *, caller: Any = None
    ) -> int:
        if self.raise_on_delete is not None:
            raise self.raise_on_delete
        key = f"{org_id}:{document_id}"
        count = self.deleted_counts.pop(key, 0)
        return count


class TestStage5ApiOffline:
    """Offline FastAPI validation, HMAC auth/RBAC, size limits, and listing tests."""

    def test_api_settings_fail_closed_in_production_and_mask_secrets(self) -> None:
        with pytest.raises(IngestionConfigError):
            ApiSettings(env="production", auth_required=False, internal_service_key="abc")
        with pytest.raises(IngestionConfigError):
            ApiSettings(env="production", auth_required=True, service_token=None, internal_service_key=None)
        with pytest.raises(IngestionConfigError):
            ApiSettings(env="production", auth_required=True, service_token="   ", internal_service_key="   ")
        with pytest.raises(IngestionConfigError):
            ApiSettings(env="prod", auth_required=False, internal_service_key="abc")
        with pytest.raises(IngestionConfigError):
            ApiSettings(env="staging", auth_required=True, internal_service_key="abc")
        with pytest.raises(IngestionConfigError):
            ApiSettings(
                env="production",
                auth_required=True,
                internal_service_key="abc",
                log_level="TRACE",
            )

        dev = ApiSettings(env="development", auth_required=False, service_token=None, internal_service_key=None)
        assert dev.auth_required is False
        assert dev.env == "development"
        assert dev.port == 8004

        prod = ApiSettings(
            env="production",
            auth_required=True,
            service_token="super-secret-token",
            internal_service_key="super-secret-hmac-key",
        )
        assert "super-secret-token" not in str(prod)
        assert "super-secret-token" not in repr(prod)
        assert "super-secret-hmac-key" not in str(prod)
        assert "super-secret-hmac-key" not in repr(prod)
        assert "***" in str(prod)

    def test_health_live_and_ready_states(self, tmp_path: Path) -> None:
        staging = LocalStagingStore(tmp_path / "staging")
        fake_repo = _FakeApiRepo()
        cfg = IngestionConfig(staging_dir=str(staging.root))
        settings = ApiSettings(
            env="production", auth_required=True, service_token="stage5-test-secret"
        )

        db_ok = True
        app = create_app(
            settings=settings,
            ingestion_config=cfg,
            repo=fake_repo,
            staging_store=staging,
            db_health_check=lambda: db_ok,
            manage_lifecycle=False,
        )
        client = TestClient(app)

        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json() == {"status": "alive"}

        # Non-blocking check: even if /health/ready DB probe blocks 0.4s in a worker
        # thread, /health/live responds immediately without waiting on it.
        import concurrent.futures
        import time

        def _slow_db() -> bool:
            time.sleep(0.4)
            return True

        slow_app = create_app(
            settings=settings,
            ingestion_config=cfg,
            repo=fake_repo,
            staging_store=staging,
            db_health_check=_slow_db,
            manage_lifecycle=False,
        )
        slow_client = TestClient(slow_app)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            ready_fut = pool.submit(slow_client.get, "/health/ready")
            time.sleep(0.05)
            t0 = time.monotonic()
            live_resp = slow_client.get("/health/live")
            elapsed = time.monotonic() - t0
            assert live_resp.status_code == 200
            assert elapsed < 0.25
            assert ready_fut.result(timeout=2.0).status_code == 200

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json() == {
            "status": "ready",
            "db": "ok",
            "staging_writable": True,
        }

        db_ok = False
        unhealthy = client.get("/health/ready")
        assert unhealthy.status_code == 503
        body = unhealthy.json()
        assert body["error"]["code"] == "SERVICE_UNAVAILABLE"
        assert body["error"]["details"] == {"db": "error", "staging_writable": True}

        db_ok = True
        original_check = staging.check_writable
        staging.check_writable = lambda: False  # type: ignore[method-assign]
        try:
            unhealthy_staging = client.get("/health/ready")
            assert unhealthy_staging.status_code == 503
            staging_body = unhealthy_staging.json()
            assert staging_body["error"]["code"] == "SERVICE_UNAVAILABLE"
            assert staging_body["error"]["details"] == {
                "db": "ok",
                "staging_writable": False,
            }
        finally:
            staging.check_writable = original_check  # type: ignore[method-assign]

    def test_auth_401_403_422_and_replay_header_matrix(self, tmp_path: Path) -> None:
        staging = LocalStagingStore(tmp_path / "staging")
        fake_repo = _FakeApiRepo()
        hmac_secret = "stage5-hmac-secret"
        app = create_app(
            settings=ApiSettings(
                env="production",
                auth_required=True,
                internal_service_key=hmac_secret,
            ),
            ingestion_config=IngestionConfig(staging_dir=str(staging.root)),
            repo=fake_repo,
            staging_store=staging,
            db_health_check=lambda: True,
            manage_lifecycle=False,
        )
        client = TestClient(app)
        job_id = str(uuid.uuid4())
        now_ts = int(time.time())

        # Missing HMAC headers -> 401 with details=None
        r_unauth = client.get(f"/v1/ingestion/jobs/{job_id}")
        assert r_unauth.status_code == 401
        assert r_unauth.json()["error"]["code"] == "UNAUTHORIZED"
        assert r_unauth.json()["error"]["details"] is None

        # Unknown service ID -> 401
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                service_id="unknown-caller",
            ).status_code
            == 401
        )
        # Wrong HMAC secret -> 401
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key="wrong-secret",
            ).status_code
            == 401
        )
        # Expired past timestamp (> 60s) & future skew (> 60s) -> 401
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                timestamp=now_ts - 65,
            ).status_code
            == 401
        )
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                timestamp=now_ts + 65,
            ).status_code
            == 401
        )

        # Missing, uppercase, non-v4, or malformed X-Request-ID -> 401
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                request_id=None,
            ).status_code
            == 401
        )
        for bad_req_id in (
            str(uuid.uuid4()).upper(),
            NON_V4_CANONICAL_UUID,
            "not-a-uuid",
        ):
            bad_sig = build_hmac_signature(
                service_id="agentic-backend",
                timestamp=now_ts,
                request_id=bad_req_id,
                method="GET",
                path=f"/v1/ingestion/jobs/{job_id}",
                body_sha256=hashlib.sha256(b"").hexdigest(),
                secret=hmac_secret,
            )
            assert (
                _signed_request(
                    client,
                    "GET",
                    f"/v1/ingestion/jobs/{job_id}",
                    timestamp=now_ts,
                    request_id=bad_req_id,
                    signature_override=bad_sig,
                ).status_code
                == 401
            )

        # Repeated identical GET at the exact same timestamp succeeds with distinct request IDs;
        # reusing the same (service_id, request_id) is rejected -> 401
        req_id_1 = str(uuid.uuid4())
        req_id_2 = str(uuid.uuid4())
        valid_sig_1 = build_hmac_signature(
            service_id="agentic-backend",
            timestamp=now_ts,
            request_id=req_id_1,
            method="GET",
            path=f"/v1/ingestion/jobs/{job_id}",
            body_sha256=hashlib.sha256(b"").hexdigest(),
            secret=hmac_secret,
        )
        r_ok_missing = _signed_request(
            client,
            "GET",
            f"/v1/ingestion/jobs/{job_id}",
            timestamp=now_ts,
            request_id=req_id_1,
            signature_override=valid_sig_1,
        )
        assert r_ok_missing.status_code == 404
        assert r_ok_missing.json()["error"]["details"] is None

        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                timestamp=now_ts,
                request_id=req_id_2,
            ).status_code
            == 404
        )

        r_replay = _signed_request(
            client,
            "GET",
            f"/v1/ingestion/jobs/{job_id}",
            timestamp=now_ts,
            request_id=req_id_1,
            signature_override=valid_sig_1,
        )
        assert r_replay.status_code == 401

        # Replay DB unavailable -> 503 fail-closed
        fake_repo.raise_on_replay_check = RuntimeError("pg connection refused")
        try:
            r_503 = _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
            )
            assert r_503.status_code == 503
            assert r_503.json()["error"]["code"] == "SERVICE_UNAVAILABLE"
        finally:
            fake_repo.raise_on_replay_check = None

        app.state.replay_store = None
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
            ).status_code
            == 503
        )
        app.state.replay_store = fake_repo

        # Modified body after signing -> 401
        valid_pdf = _build_synthetic_pdf(
            [_draw_text_line(72, 100, "Signed Body", bold=True)]
        )
        signed_req = client.build_request(
            "POST",
            "/v1/ingestion/documents",
            headers={
                "X-Org-ID": ORG_A_V4,
                "X-Actor-ID": ACTOR_A_UUID,
                "X-Permissions": "*",
                "X-Authorized-Tiers": "public,internal_staff,admin_only",
            },
            data={"title": "Original Title", "access_level": "public"},
            files={"file": ("doc.pdf", valid_pdf, "application/pdf")},
        )
        orig_sha = hashlib.sha256(signed_req.read()).hexdigest()
        req_ts = int(time.time())
        body_req_id = str(uuid.uuid4())
        body_sig = build_hmac_signature(
            service_id="agentic-backend",
            timestamp=req_ts,
            request_id=body_req_id,
            method="POST",
            path="/v1/ingestion/documents",
            body_sha256=orig_sha,
            secret=hmac_secret,
        )
        tampered_req = client.build_request(
            "POST",
            "/v1/ingestion/documents",
            headers={
                "X-Service-Id": "agentic-backend",
                "X-Timestamp": str(req_ts),
                "X-Request-ID": body_req_id,
                "X-Service-Signature": body_sig,
                "X-Org-ID": ORG_A_V4,
                "X-Actor-ID": ACTOR_A_UUID,
                "X-Permissions": "*",
                "X-Authorized-Tiers": "public,internal_staff,admin_only",
            },
            data={"title": "Tampered Title", "access_level": "public"},
            files={"file": ("doc.pdf", valid_pdf, "application/pdf")},
        )
        assert client.send(tampered_req).status_code == 401

        # Missing X-Org-ID or X-Actor-ID -> 401; missing X-Authorized-Tiers -> 403
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                org_id=None,
            ).status_code
            == 401
        )
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                actor_id=None,
            ).status_code
            == 401
        )
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                authorized_tiers=None,
            ).status_code
            == 403
        )
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                permissions="kb.read:public,unknown.scope",
            ).status_code
            == 403
        )

        # Canonical non-v4 UUID accepted for X-Org-ID, X-Actor-ID, and path IDs (404 when absent)
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{NON_V4_CANONICAL_UUID}",
                hmac_key=hmac_secret,
                org_id=NON_V4_CANONICAL_UUID,
                actor_id=NON_V4_CANONICAL_UUID,
            ).status_code
            == 404
        )

        # Malformed UUIDs -> 422
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                org_id="not-a-uuid",
            ).status_code
            == 422
        )
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                actor_id="not-a-uuid",
            ).status_code
            == 422
        )
        assert (
            _signed_request(
                client,
                "GET",
                "/v1/ingestion/jobs/bad-id",
                hmac_key=hmac_secret,
            ).status_code
            == 422
        )
        assert (
            _signed_request(
                client,
                "GET",
                "/v1/ingestion/documents/bad-id",
                hmac_key=hmac_secret,
            ).status_code
            == 422
        )
        assert (
            _signed_request(
                client,
                "DELETE",
                "/v1/ingestion/documents/bad-id",
                hmac_key=hmac_secret,
            ).status_code
            == 422
        )
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{job_id}",
                hmac_key=hmac_secret,
                authorized_tiers="public,superuser",
            ).status_code
            == 422
        )

    def test_upload_validation_magic_bytes_filename_and_streaming_413(
        self, tmp_path: Path
    ) -> None:
        staging = LocalStagingStore(tmp_path / "staging")
        fake_repo = _FakeApiRepo()
        cfg = IngestionConfig(staging_dir=str(staging.root), max_file_bytes=100_000)
        app = create_app(
            settings=ApiSettings(
                env="production",
                auth_required=True,
                internal_service_key="stage5-hmac-secret",
            ),
            ingestion_config=cfg,
            repo=fake_repo,
            staging_store=staging,
            db_health_check=lambda: True,
            manage_lifecycle=False,
        )
        client = TestClient(app)

        valid_pdf = _build_synthetic_pdf(
            [
                _draw_text_line(72, 100, "Policy Section", bold=True)
                + _draw_text_line(72, 130, "Refunds apply within 30 days.")
            ]
        )

        # 0-byte file -> 422, no staged files
        r_empty = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            data={"title": "Empty", "access_level": "public"},
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        assert r_empty.status_code == 422
        assert list(staging.root.iterdir()) == []

        # Magic-byte spoof -> 422, no staged files
        r_spoof = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            data={"title": "Spoof", "access_level": "public"},
            files={"file": ("evil.pdf", b"<html>not a pdf</html>", "application/pdf")},
        )
        assert r_spoof.status_code == 422
        assert list(staging.root.iterdir()) == []

        # Unsupported Content-Type -> 422
        r_mime = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            data={"title": "Text", "access_level": "public"},
            files={"file": ("doc.pdf", valid_pdf, "text/plain")},
        )
        assert r_mime.status_code == 422

        # Non-.pdf filename -> 422
        r_ext = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            data={"title": "WrongExt", "access_level": "public"},
            files={"file": ("doc.txt", valid_pdf, "application/pdf")},
        )
        assert r_ext.status_code == 422

        # Canonical non-v4 document_id -> 202 (accepted) while malformed -> 422
        r_non_v4_doc = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            data={
                "title": "NonV4 Doc ID",
                "access_level": "public",
                "document_id": NON_V4_CANONICAL_UUID,
            },
            files={"file": ("non_v4.pdf", valid_pdf, "application/pdf")},
        )
        assert r_non_v4_doc.status_code == 202
        assert r_non_v4_doc.json()["document_id"] == NON_V4_CANONICAL_UUID
        assert r_non_v4_doc.json()["actor_id"] == ACTOR_A_UUID
        assert uuid.UUID(r_non_v4_doc.json()["job_id"]).version == 4
        staging.delete(r_non_v4_doc.json()["job_id"])

        assert (
            _signed_request(
                client,
                "POST",
                "/v1/ingestion/documents",
                data={
                    "title": "Bad Doc ID",
                    "access_level": "public",
                    "document_id": "not-a-uuid",
                },
                files={"file": ("doc.pdf", valid_pdf, "application/pdf")},
            ).status_code
            == 422
        )
        assert (
            _signed_request(
                client,
                "POST",
                "/v1/ingestion/documents",
                idempotency_key="bad\x7fkey",
                data={"title": "Bad Idem Key", "access_level": "public"},
                files={"file": ("doc.pdf", valid_pdf, "application/pdf")},
            ).status_code
            == 422
        )

        # Content-Type with explicit parameter suffix -> 202 and omitted document_id is v4
        r_mime_param = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            data={"title": "Mime Param PDF", "access_level": "public"},
            files={"file": ("param.pdf", valid_pdf, "application/pdf; charset=binary")},
        )
        assert r_mime_param.status_code == 202
        assert uuid.UUID(r_mime_param.json()["document_id"]).version == 4
        assert uuid.UUID(r_mime_param.json()["job_id"]).version == 4
        staging.delete(r_mime_param.json()["job_id"])

        # Multi-chunk > max_file_bytes -> 413 (route-level and middleware pre-check) + no .part leftover
        oversized_pdf = b"%PDF-1.4\n" + (b"A" * 120_000)
        r_big = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            data={"title": "Huge PDF", "access_level": "public"},
            files={"file": ("huge.pdf", oversized_pdf, "application/pdf")},
        )
        assert r_big.status_code == 413
        assert r_big.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
        assert list(staging.root.iterdir()) == []

        too_big_middleware = b"%PDF-1.4\n" + (b"A" * 1_200_000)
        r_mw_413 = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            data={"title": "Too Huge PDF", "access_level": "public"},
            files={"file": ("mw_huge.pdf", too_big_middleware, "application/pdf")},
        )
        assert r_mw_413.status_code == 413
        assert r_mw_413.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

        # Windows path traversal + >255 char filename sanitization + octet-stream with .pdf -> 202
        long_stem = "A" * 300
        dirty_name = f"C:\\fakepath\\..\\secret\\{long_stem}.pdf"
        r_ok = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            idempotency_key="idem-sanitize-1",
            data={"title": "Sanitized Name", "access_level": "public"},
            files={"file": (dirty_name, valid_pdf, "application/octet-stream")},
        )
        assert r_ok.status_code == 202
        payload = r_ok.json()
        stored_job = fake_repo.jobs[payload["job_id"]]
        assert stored_job.actor_id == ACTOR_A_UUID
        assert len(stored_job.original_filename) <= 255
        assert stored_job.original_filename.endswith(".pdf")
        assert "\\" not in stored_job.original_filename
        assert "/" not in stored_job.original_filename

        # Idempotency replay cleans duplicate staged file
        before_files = set(p.name for p in staging.root.iterdir())
        r_replay = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            idempotency_key="idem-sanitize-1",
            data={"title": "Sanitized Name", "access_level": "public"},
            files={"file": ("clean.pdf", valid_pdf, "application/pdf")},
        )
        assert r_replay.status_code == 202
        assert r_replay.json()["idempotency_replayed"] is True
        assert r_replay.json()["job_id"] == payload["job_id"]
        assert set(p.name for p in staging.root.iterdir()) == before_files

        # Staging cleaned up when repo.create_job raises error (409 conflict)
        fake_repo.raise_on_create = JobConflictError("Active job exists.")
        r_conflict = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            data={"title": "Conflict", "access_level": "public"},
            files={"file": ("conflict.pdf", valid_pdf, "application/pdf")},
        )
        assert r_conflict.status_code == 409
        assert set(p.name for p in staging.root.iterdir()) == before_files

    def test_25mib_default_limit_and_spooled_multipart_streaming(self, tmp_path: Path) -> None:
        assert DEFAULT_MAX_FILE_BYTES == 25 * 1024 * 1024
        staging = LocalStagingStore(tmp_path / "staging")
        fake_repo = _FakeApiRepo()
        cfg = IngestionConfig(staging_dir=str(staging.root))
        assert cfg.max_file_bytes == 26_214_400

        app = create_app(
            settings=ApiSettings(
                env="production",
                auth_required=True,
                internal_service_key="stage5-hmac-secret",
                max_multipart_overhead_bytes=64 * 1024,
            ),
            ingestion_config=cfg,
            repo=fake_repo,
            staging_store=staging,
            db_health_check=lambda: True,
            manage_lifecycle=False,
        )
        client = TestClient(app)

        # > 1 MiB spooled disk rollover succeeds with valid HMAC signature
        medium_pdf = b"%PDF-1.4\n" + (b"X" * 1_500_000) + b"\n%%EOF"
        r_med = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            data={"title": "Spooled 1.5MB PDF", "access_level": "public"},
            files={"file": ("spooled.pdf", medium_pdf, "application/pdf")},
        )
        assert r_med.status_code == 202
        staging.delete(r_med.json()["job_id"])

        # Oversized 25 MiB + 1 byte rejected with 413 cleanly
        r_over_content_length = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            data={"title": "Exact 25MiB + 1", "access_level": "public"},
            files={
                "file": (
                    "too_large.pdf",
                    b"%PDF-1.4\n" + b"Z" * (DEFAULT_MAX_FILE_BYTES - 8),
                    "application/pdf",
                )
            },
        )
        assert r_over_content_length.status_code == 413

    def test_intra_tenant_rbac_matrix_upload_get_list_and_delete(self, tmp_path: Path) -> None:
        staging = LocalStagingStore(tmp_path / "staging")
        fake_repo = _FakeApiRepo()
        app = create_app(
            settings=ApiSettings(
                env="production",
                auth_required=True,
                internal_service_key="stage5-hmac-secret",
            ),
            ingestion_config=IngestionConfig(staging_dir=str(staging.root)),
            repo=fake_repo,
            staging_store=staging,
            db_health_check=lambda: True,
            manage_lifecycle=False,
        )
        client = TestClient(app)
        valid_pdf = _build_synthetic_pdf(
            [
                _draw_text_line(72, 100, "Admin Policy", bold=True)
                + _draw_text_line(72, 130, "Confidential internal note.")
            ]
        )

        pub_doc_id = str(uuid.uuid4())
        staff_doc_id = str(uuid.uuid4())
        admin_job_id = str(uuid.uuid4())
        admin_doc_id = str(uuid.uuid4())
        pub_job = IngestionJob(
            id=str(uuid.uuid4()),
            org_id=ORG_A_V4,
            document_id=pub_doc_id,
            actor_id=ACTOR_A_UUID,
            title="Public FAQ",
            access_level="public",
            original_filename="faq.pdf",
            file_sha256="a" * 64,
            file_size_bytes=512,
            status="completed",
            chunk_count=2,
        )
        staff_job = IngestionJob(
            id=str(uuid.uuid4()),
            org_id=ORG_A_V4,
            document_id=staff_doc_id,
            actor_id=ACTOR_A_UUID,
            title="Agent Playbook",
            access_level="internal_staff",
            original_filename="playbook.pdf",
            file_sha256="b" * 64,
            file_size_bytes=512,
            status="queued",
        )
        admin_job = IngestionJob(
            id=admin_job_id,
            org_id=ORG_A_V4,
            document_id=admin_doc_id,
            actor_id=ACTOR_A_UUID,
            title="Admin Runbook",
            access_level="admin_only",
            original_filename="admin.pdf",
            file_sha256="0" * 64,
            file_size_bytes=512,
            status="completed",
            chunk_count=3,
        )
        fake_repo.jobs[pub_job.id] = pub_job
        fake_repo.jobs[staff_job.id] = staff_job
        fake_repo.jobs[admin_job_id] = admin_job
        fake_repo.docs[pub_doc_id] = DocumentStatusSummary(
            document_id=pub_doc_id,
            org_id=ORG_A_V4,
            exists_in_index=True,
            active_chunk_count=2,
            title="Public FAQ",
            access_level="public",
            latest_job=pub_job,
        )
        fake_repo.docs[staff_doc_id] = DocumentStatusSummary(
            document_id=staff_doc_id,
            org_id=ORG_A_V4,
            exists_in_index=False,
            active_chunk_count=0,
            title="Agent Playbook",
            access_level="internal_staff",
            latest_job=staff_job,
        )
        fake_repo.docs[admin_doc_id] = DocumentStatusSummary(
            document_id=admin_doc_id,
            org_id=ORG_A_V4,
            exists_in_index=True,
            active_chunk_count=3,
            title="Admin Runbook",
            access_level="admin_only",
            latest_job=admin_job,
        )

        # Missing or unrecognized X-Permissions -> 403
        assert (
            _signed_request(
                client, "GET", f"/v1/ingestion/jobs/{admin_job_id}", permissions=None
            ).status_code
            == 403
        )
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{admin_job_id}",
                permissions="unknown.scope",
            ).status_code
            == 403
        )

        # Canonical kb.write allows uploading public/staff, narrowed by X-Authorized-Tiers
        assert (
            _signed_request(
                client,
                "POST",
                "/v1/ingestion/documents",
                permissions="kb.write",
                authorized_tiers="public",
                data={"title": "Staff Guide", "access_level": "internal_staff"},
                files={"file": ("staff.pdf", valid_pdf, "application/pdf")},
            ).status_code
            == 403
        )
        assert list(staging.root.iterdir()) == []

        r_canonical_write = _signed_request(
            client,
            "POST",
            "/v1/ingestion/documents",
            permissions="kb.write",
            authorized_tiers="public,internal_staff",
            data={"title": "Staff Guide", "access_level": "internal_staff"},
            files={"file": ("staff.pdf", valid_pdf, "application/pdf")},
        )
        assert r_canonical_write.status_code == 202
        staging.delete(r_canonical_write.json()["job_id"])
        del fake_repo.jobs[r_canonical_write.json()["job_id"]]

        # GET /v1/ingestion/documents respects tier filtering, explicit filter auth, pagination & query exclusion
        r_list_pub = _signed_request(
            client,
            "GET",
            "/v1/ingestion/documents?limit=10&offset=0",
            permissions="kb.read:public",
        )
        assert r_list_pub.status_code == 200
        pub_ids = {item["document_id"] for item in r_list_pub.json()["items"]}
        assert pub_ids == {pub_doc_id}
        assert r_list_pub.json()["total"] == 1

        assert (
            _signed_request(
                client,
                "GET",
                "/v1/ingestion/documents?access_level=admin_only",
                permissions="kb.read:public",
            ).status_code
            == 403
        )
        r_list_status = _signed_request(
            client,
            "GET",
            "/v1/ingestion/documents?status=completed&limit=1&offset=1",
            permissions="kb.read:public,kb.read:internal_staff,kb.read:admin_only",
        )
        assert r_list_status.status_code == 200
        assert r_list_status.json()["total"] == 2
        assert len(r_list_status.json()["items"]) == 1

        r_list_org_b = _signed_request(
            client,
            "GET",
            "/v1/ingestion/documents",
            org_id=ORG_B_V4,
            permissions="*",
        )
        assert r_list_org_b.status_code == 200
        assert r_list_org_b.json()["items"] == []
        assert r_list_org_b.json()["total"] == 0

        # kb.read:public reading admin_only job or doc -> 403
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{admin_job_id}",
                permissions="kb.read:public",
            ).status_code
            == 403
        )
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/documents/{admin_doc_id}",
                permissions="kb.read:public",
            ).status_code
            == 403
        )
        assert (
            _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{admin_job_id}",
                permissions="kb.read:admin_only",
            ).status_code
            == 200
        )

        # kb.read:public calling DELETE -> 403
        assert (
            _signed_request(
                client,
                "DELETE",
                f"/v1/ingestion/documents/{admin_doc_id}",
                permissions="kb.read:public",
            ).status_code
            == 403
        )

        fake_repo.raise_on_delete = IngestionValidationError(
            "Tier forbidden", error_code="FORBIDDEN"
        )
        assert (
            _signed_request(
                client,
                "DELETE",
                f"/v1/ingestion/documents/{admin_doc_id}",
                permissions="kb.delete",
            ).status_code
            == 403
        )
        fake_repo.raise_on_delete = None
        assert (
            _signed_request(
                client,
                "DELETE",
                f"/v1/ingestion/documents/{admin_doc_id}",
                permissions="kb.delete",
            ).status_code
            == 404
        )

    def test_bearer_service_auth_compatibility_preserved(self) -> None:
        app = FastAPI()
        register_exception_handlers(app)
        app.state.settings = ApiSettings(
            env="production",
            auth_required=True,
            service_token="orchestrator-bearer-secret",
            internal_service_key="hmac-secret",
        )

        @app.get("/v1/kb/retrieve", dependencies=[Depends(verify_service_auth)])
        def mock_retrieve(request: Request) -> dict[str, bool]:
            del request
            return {"ok": True}

        client = TestClient(app)
        assert client.get("/v1/kb/retrieve").status_code == 401
        assert (
            client.get(
                "/v1/kb/retrieve",
                headers={"Authorization": "Bearer wrong-secret"},
            ).status_code
            == 401
        )
        assert (
            client.get(
                "/v1/kb/retrieve",
                headers={
                    "Authorization": "Bearer orchestrator-bearer-secret",
                    "X-Internal-Service-Token": "mismatch",
                },
            ).status_code
            == 401
        )
        r_ok_bearer = client.get(
            "/v1/kb/retrieve",
            headers={"Authorization": "Bearer orchestrator-bearer-secret"},
        )
        assert r_ok_bearer.status_code == 200
        assert r_ok_bearer.json() == {"ok": True}
        r_ok_hdr = client.get(
            "/v1/kb/retrieve",
            headers={"X-Internal-Service-Token": "orchestrator-bearer-secret"},
        )
        assert r_ok_hdr.status_code == 200

    def test_swagger_docs_dev_only_with_auth_and_tenant_enforced(
        self, tmp_path: Path
    ) -> None:
        prod_staging = LocalStagingStore(tmp_path / "prod_staging")
        dev_staging = LocalStagingStore(tmp_path / "dev_staging")
        prod_repo = _FakeApiRepo()
        dev_repo = _FakeApiRepo()

        with pytest.raises(IngestionConfigError):
            ApiSettings(env="development", service_token=None, internal_service_key=None)

        prod_secret = "prod-only-hmac-secret"
        prod_app = create_app(
            settings=ApiSettings(
                env="production", auth_required=True, internal_service_key=prod_secret
            ),
            ingestion_config=IngestionConfig(staging_dir=str(prod_staging.root)),
            repo=prod_repo,
            staging_store=prod_staging,
            db_health_check=lambda: True,
            manage_lifecycle=False,
        )
        prod_client = TestClient(prod_app)
        assert prod_client.get("/docs").status_code == 404
        assert prod_client.get("/redoc").status_code == 404
        assert prod_client.get("/openapi.json").status_code == 404

        dev_secret = "dev-strict-hmac-secret"
        dev_settings = ApiSettings(env="development", internal_service_key=dev_secret)
        assert dev_settings.auth_required is True
        dev_app = create_app(
            settings=dev_settings,
            ingestion_config=IngestionConfig(staging_dir=str(dev_staging.root)),
            repo=dev_repo,
            staging_store=dev_staging,
            db_health_check=lambda: True,
            manage_lifecycle=False,
        )
        dev_client = TestClient(dev_app)

        r_docs = dev_client.get("/docs")
        assert r_docs.status_code == 200
        assert "Swagger UI" in r_docs.text or "swagger-ui" in r_docs.text
        assert dev_client.get("/redoc").status_code == 200

        r_openapi = dev_client.get("/openapi.json")
        assert r_openapi.status_code == 200
        assert dev_secret not in r_openapi.text
        spec = r_openapi.json()

        schemes = spec["components"]["securitySchemes"]
        assert "ServiceIdHeader" in schemes
        assert "ServiceTimestampHeader" in schemes
        assert "ServiceRequestIdHeader" in schemes
        assert "ServiceSignatureHeader" in schemes
        assert "BearerServiceToken" in schemes

        post_op = spec["paths"]["/v1/ingestion/documents"]["post"]
        post_header_names = {
            p["name"] for p in post_op.get("parameters", []) if p.get("in") == "header"
        }
        assert {
            "X-Service-Id",
            "X-Timestamp",
            "X-Request-ID",
            "X-Service-Signature",
            "X-Org-ID",
            "X-Actor-ID",
            "X-Permissions",
            "X-Authorized-Tiers",
            "Idempotency-Key",
        }.issubset(post_header_names)
        assert post_op["security"] == [
            {
                "ServiceIdHeader": [],
                "ServiceTimestampHeader": [],
                "ServiceRequestIdHeader": [],
                "ServiceSignatureHeader": [],
            }
        ]

        staff_job_id = str(uuid.uuid4())
        staff_doc_id = str(uuid.uuid4())
        dev_repo.jobs[staff_job_id] = IngestionJob(
            id=staff_job_id,
            org_id=ORG_A_V4,
            document_id=staff_doc_id,
            actor_id=ACTOR_A_UUID,
            title="Staff Guide",
            access_level="internal_staff",
            original_filename="staff.pdf",
            file_sha256="1" * 64,
            file_size_bytes=256,
            status="completed",
            chunk_count=2,
        )

        assert dev_client.get(f"/v1/ingestion/jobs/{staff_job_id}").status_code == 401
        assert (
            _signed_request(
                dev_client,
                "GET",
                f"/v1/ingestion/jobs/{staff_job_id}",
                hmac_key="wrong-dev-secret",
            ).status_code
            == 401
        )
        assert (
            _signed_request(
                dev_client,
                "GET",
                f"/v1/ingestion/jobs/{staff_job_id}",
                hmac_key=dev_secret,
                org_id=None,
            ).status_code
            == 401
        )
        assert (
            _signed_request(
                dev_client,
                "GET",
                f"/v1/ingestion/jobs/{staff_job_id}",
                hmac_key=dev_secret,
                org_id="not-a-uuid",
            ).status_code
            == 422
        )
        assert (
            _signed_request(
                dev_client,
                "GET",
                f"/v1/ingestion/jobs/{staff_job_id}",
                hmac_key=dev_secret,
                permissions=None,
            ).status_code
            == 403
        )
        assert (
            _signed_request(
                dev_client,
                "GET",
                f"/v1/ingestion/jobs/{staff_job_id}",
                hmac_key=dev_secret,
                permissions="kb.read:public",
            ).status_code
            == 403
        )
        assert (
            _signed_request(
                dev_client,
                "GET",
                f"/v1/ingestion/jobs/{staff_job_id}",
                hmac_key=dev_secret,
                org_id=ORG_B_V4,
            ).status_code
            == 404
        )
        assert (
            _signed_request(
                dev_client,
                "GET",
                f"/v1/ingestion/jobs/{staff_job_id}",
                hmac_key=dev_secret,
                org_id=ORG_A_V4,
                permissions="kb.read:internal_staff",
            ).status_code
            == 200
        )


@skip_if_no_live_stage3
class TestStage5LiveE2EApiToVector:
    """Live port-5435 API -> Staging -> IngestionWorker -> PgVectorStore E2E tests."""

    def test_upload_process_query_list_and_delete_end_to_end(self, tmp_path: Path) -> None:
        doc_id = str(uuid.uuid4())
        created_job_ids: list[str] = []
        staging = LocalStagingStore(tmp_path / "staging")
        cfg = IngestionConfig(
            staging_dir=str(staging.root), max_attempts=3, local_files_only=True
        )
        embedder = SentenceTransformerEmbeddingClient(local_files_only=True)
        live_hmac_secret = "stage5-live-hmac-secret"

        with PgVectorStore(INGESTION_DB_CONFIG, allow_non_v4_identifiers=True) as store:
            other_org_v4 = str(uuid.uuid4())
            store.seed_organizations(
                [
                    (ORG_A_V4, "Org A v4", "org-a-v4"),
                    (ORG_B_V4, "Org B v4", "org-b-v4"),
                    (other_org_v4, "Isolated Empty Org", f"iso-{other_org_v4[:8]}"),
                ]
            )
            repo = IngestionJobRepository(INGESTION_DB_CONFIG, pool=store.pool)
            repo.ensure_integration_schema()
            worker = IngestionWorker(
                config=cfg,
                storage_config=INGESTION_DB_CONFIG,
                pool=store.pool,
                store=store,
                staging_store=staging,
                embedding_client=embedder,
                worker_id=f"stage5-e2e-{uuid.uuid4().hex[:6]}",
            )
            app = create_app(
                settings=ApiSettings(
                    env="production",
                    auth_required=True,
                    internal_service_key=live_hmac_secret,
                ),
                ingestion_config=cfg,
                storage_config=INGESTION_DB_CONFIG,
                pool=store.pool,
                repo=repo,
                staging_store=staging,
                manage_lifecycle=False,
            )
            client = TestClient(app)

            try:
                r_ready = client.get("/health/ready")
                assert r_ready.status_code == 200
                assert r_ready.json() == {
                    "status": "ready",
                    "db": "ok",
                    "staging_writable": True,
                }

                sample_pdf = Path("data/pdf_samples/customer_refund_policy.pdf")
                if sample_pdf.is_file():
                    pdf_bytes = sample_pdf.read_bytes()
                    upload_name = sample_pdf.name
                else:
                    pdf_bytes = _build_synthetic_pdf(
                        [
                            _draw_text_line(72, 100, "Customer Refund Policy", bold=True)
                            + _draw_text_line(
                                72,
                                130,
                                "Full refund eligibility window is 30 calendar days from invoice date.",
                            )
                        ]
                    )
                    upload_name = "refund_policy.pdf"

                unknown_org = str(uuid.uuid4())
                r_unknown = _signed_request(
                    client,
                    "POST",
                    "/v1/ingestion/documents",
                    hmac_key=live_hmac_secret,
                    org_id=unknown_org,
                    data={"title": "Unknown Org Doc", "access_level": "public"},
                    files={"file": (upload_name, pdf_bytes, "application/pdf")},
                )
                assert r_unknown.status_code == 404
                assert list(staging.root.iterdir()) == []

                # Replay & repeated GET check against real PostgreSQL hmac_replay_cache
                replay_ts = int(time.time())
                replay_req_id_1 = str(uuid.uuid4())
                replay_req_id_2 = str(uuid.uuid4())
                replay_sig_1 = build_hmac_signature(
                    service_id="agentic-backend",
                    timestamp=replay_ts,
                    request_id=replay_req_id_1,
                    method="GET",
                    path="/v1/ingestion/documents",
                    body_sha256=hashlib.sha256(b"").hexdigest(),
                    secret=live_hmac_secret,
                )
                assert (
                    _signed_request(
                        client,
                        "GET",
                        "/v1/ingestion/documents",
                        hmac_key=live_hmac_secret,
                        timestamp=replay_ts,
                        request_id=replay_req_id_1,
                        signature_override=replay_sig_1,
                        org_id=other_org_v4,
                    ).status_code
                    == 200
                )
                assert (
                    _signed_request(
                        client,
                        "GET",
                        "/v1/ingestion/documents",
                        hmac_key=live_hmac_secret,
                        timestamp=replay_ts,
                        request_id=replay_req_id_2,
                        org_id=other_org_v4,
                    ).status_code
                    == 200
                )
                assert (
                    _signed_request(
                        client,
                        "GET",
                        "/v1/ingestion/documents",
                        hmac_key=live_hmac_secret,
                        timestamp=replay_ts,
                        request_id=replay_req_id_1,
                        signature_override=replay_sig_1,
                        org_id=other_org_v4,
                    ).status_code
                    == 401
                )

                # Upload valid PDF for ORG_A_V4 with actor_id + Idempotency-Key -> 202 Accepted
                r_up = _signed_request(
                    client,
                    "POST",
                    "/v1/ingestion/documents",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    actor_id=ACTOR_A_UUID,
                    permissions="kb.write,kb.read:internal_staff",
                    authorized_tiers="public,internal_staff",
                    idempotency_key="stage5-e2e-key-1",
                    data={
                        "title": "Refund Policy Guide",
                        "access_level": "internal_staff",
                        "document_id": doc_id,
                        "category": "billing",
                        "source": "policy_pdf",
                    },
                    files={"file": (upload_name, pdf_bytes, "application/pdf")},
                )
                assert r_up.status_code == 202
                up_body = r_up.json()
                job_id = up_body["job_id"]
                created_job_ids.append(job_id)
                assert up_body["document_id"] == doc_id
                assert up_body["org_id"] == ORG_A_V4
                assert up_body["actor_id"] == ACTOR_A_UUID
                assert up_body["status"] == "queued"
                assert up_body["idempotency_replayed"] is False
                assert staging.exists(job_id)

                # Idempotency replay -> 202 same job_id; payload mismatch -> 409
                r_replay = _signed_request(
                    client,
                    "POST",
                    "/v1/ingestion/documents",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    actor_id=ACTOR_A_UUID,
                    permissions="kb.write",
                    idempotency_key="stage5-e2e-key-1",
                    data={
                        "title": "Refund Policy Guide",
                        "access_level": "internal_staff",
                        "document_id": doc_id,
                    },
                    files={"file": (upload_name, pdf_bytes, "application/pdf")},
                )
                assert r_replay.status_code == 202
                assert r_replay.json()["job_id"] == job_id
                assert r_replay.json()["idempotency_replayed"] is True

                r_idem_conflict = _signed_request(
                    client,
                    "POST",
                    "/v1/ingestion/documents",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    actor_id=ACTOR_A_UUID,
                    permissions="kb.write",
                    idempotency_key="stage5-e2e-key-1",
                    data={
                        "title": "Different Title",
                        "access_level": "internal_staff",
                        "document_id": doc_id,
                    },
                    files={"file": (upload_name, pdf_bytes, "application/pdf")},
                )
                assert r_idem_conflict.status_code == 409

                # Active queued job blocks DELETE -> 409
                assert (
                    _signed_request(
                        client,
                        "DELETE",
                        f"/v1/ingestion/documents/{doc_id}",
                        hmac_key=live_hmac_secret,
                        org_id=ORG_A_V4,
                        permissions="kb.delete",
                    ).status_code
                    == 409
                )

                assert worker.run_once() == "completed"
                assert not staging.exists(job_id)

                r_job = _signed_request(
                    client,
                    "GET",
                    f"/v1/ingestion/jobs/{job_id}",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    permissions="kb.read:internal_staff",
                )
                assert r_job.status_code == 200
                job_data = r_job.json()
                assert job_data["status"] == "completed"
                assert job_data["actor_id"] == ACTOR_A_UUID
                assert job_data["chunk_count"] >= 1
                assert job_data["page_count"] >= 1

                r_doc = _signed_request(
                    client,
                    "GET",
                    f"/v1/ingestion/documents/{doc_id}",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    permissions="kb.read:internal_staff",
                )
                assert r_doc.status_code == 200
                doc_data = r_doc.json()
                assert doc_data["exists_in_index"] is True
                assert doc_data["active_chunk_count"] == job_data["chunk_count"]

                # Document listing against real PostgreSQL with tier & tenant filtering
                r_list_staff = _signed_request(
                    client,
                    "GET",
                    "/v1/ingestion/documents?status=completed&limit=20&offset=0",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    permissions="kb.read:public,kb.read:internal_staff",
                )
                assert r_list_staff.status_code == 200
                assert any(
                    item["document_id"] == doc_id
                    for item in r_list_staff.json()["items"]
                )
                r_list_pub_only = _signed_request(
                    client,
                    "GET",
                    "/v1/ingestion/documents",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    permissions="kb.read:public",
                )
                assert r_list_pub_only.status_code == 200
                assert all(
                    item["document_id"] != doc_id
                    for item in r_list_pub_only.json()["items"]
                )

                # Cross-tenant Org B cannot see job or document or delete it -> 404
                assert (
                    _signed_request(
                        client,
                        "GET",
                        f"/v1/ingestion/jobs/{job_id}",
                        hmac_key=live_hmac_secret,
                        org_id=ORG_B_V4,
                    ).status_code
                    == 404
                )
                assert (
                    _signed_request(
                        client,
                        "GET",
                        f"/v1/ingestion/documents/{doc_id}",
                        hmac_key=live_hmac_secret,
                        org_id=ORG_B_V4,
                    ).status_code
                    == 404
                )
                assert (
                    _signed_request(
                        client,
                        "DELETE",
                        f"/v1/ingestion/documents/{doc_id}",
                        hmac_key=live_hmac_secret,
                        org_id=ORG_B_V4,
                    ).status_code
                    == 404
                )

                q_vec = worker.pipeline.embedding_pipeline.embed_query(
                    "refund eligibility window days"
                )
                hits_a = store.query_similar(
                    q_vec, ORG_A_V4, ["public", "internal_staff"], limit=20
                )
                assert any(h.document_id == doc_id for h in hits_a)
                hits_public_only = store.query_similar(
                    q_vec, ORG_A_V4, ["public"], limit=20
                )
                assert all(h.document_id != doc_id for h in hits_public_only)
                hits_org_b = store.query_similar(
                    q_vec,
                    ORG_B_V4,
                    ["public", "internal_staff", "admin_only"],
                    limit=20,
                )
                assert all(h.document_id != doc_id for h in hits_org_b)
                assert (
                    store.query_similar(
                        q_vec,
                        other_org_v4,
                        ["public", "internal_staff", "admin_only"],
                        limit=5,
                    )
                    == []
                )

                r_dup = _signed_request(
                    client,
                    "POST",
                    "/v1/ingestion/documents",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    data={
                        "title": "Refund Policy Guide",
                        "access_level": "internal_staff",
                        "document_id": doc_id,
                        "replace_existing": "false",
                    },
                    files={"file": (upload_name, pdf_bytes, "application/pdf")},
                )
                assert r_dup.status_code == 409

                r_tier_forbidden = _signed_request(
                    client,
                    "POST",
                    "/v1/ingestion/documents",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    permissions="kb.write:public",
                    data={
                        "title": "Downgraded",
                        "access_level": "public",
                        "document_id": doc_id,
                        "replace_existing": "true",
                    },
                    files={"file": (upload_name, pdf_bytes, "application/pdf")},
                )
                assert r_tier_forbidden.status_code == 403

                replacement_pdf = _build_synthetic_pdf(
                    [
                        _draw_text_line(72, 100, "Enterprise SLA Addendum", bold=True)
                        + _draw_text_line(
                            72,
                            130,
                            "Enterprise Escalation Window is 72 hours for Platinum accounts.",
                        )
                    ]
                )
                r_replace_ok = _signed_request(
                    client,
                    "POST",
                    "/v1/ingestion/documents",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    permissions="kb.write",
                    data={
                        "title": "Enterprise SLA Addendum",
                        "access_level": "internal_staff",
                        "document_id": doc_id,
                        "replace_existing": "true",
                    },
                    files={"file": ("sla_addendum.pdf", replacement_pdf, "application/pdf")},
                )
                assert r_replace_ok.status_code == 202
                replace_job_id = r_replace_ok.json()["job_id"]
                created_job_ids.append(replace_job_id)

                assert worker.run_once() == "completed"
                assert not staging.exists(replace_job_id)

                r_replace_job = _signed_request(
                    client,
                    "GET",
                    f"/v1/ingestion/jobs/{replace_job_id}",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    permissions="kb.read:internal_staff",
                )
                assert r_replace_job.status_code == 200
                replaced_job_data = r_replace_job.json()
                assert replaced_job_data["status"] == "completed"
                assert replaced_job_data["chunk_count"] >= 1

                q_new = worker.pipeline.embedding_pipeline.embed_query(
                    "Enterprise Escalation Window Platinum accounts"
                )
                hits_replaced = store.query_similar(
                    q_new, ORG_A_V4, ["public", "internal_staff"], limit=20
                )
                assert any(
                    h.document_id == doc_id and "Platinum accounts" in h.content
                    for h in hits_replaced
                )
                hits_old_after = store.query_similar(
                    q_vec, ORG_A_V4, ["public", "internal_staff"], limit=20
                )
                assert all(
                    "calendar days from invoice date" not in h.content
                    and "Customer Refund Policy" not in h.title
                    for h in hits_old_after
                    if h.document_id == doc_id
                )

                assert (
                    _signed_request(
                        client,
                        "DELETE",
                        f"/v1/ingestion/documents/{doc_id}",
                        hmac_key=live_hmac_secret,
                        org_id=ORG_A_V4,
                        permissions="kb.delete",
                        authorized_tiers="public",
                    ).status_code
                    == 403
                )

                r_del = _signed_request(
                    client,
                    "DELETE",
                    f"/v1/ingestion/documents/{doc_id}",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                    permissions="kb.delete",
                )
                assert r_del.status_code == 200
                assert r_del.json() == {
                    "document_id": doc_id,
                    "org_id": ORG_A_V4,
                    "deleted_chunks": replaced_job_data["chunk_count"],
                    "status": "deleted",
                }
                assert (
                    _signed_request(
                        client,
                        "DELETE",
                        f"/v1/ingestion/documents/{doc_id}",
                        hmac_key=live_hmac_secret,
                        org_id=ORG_A_V4,
                        permissions="kb.delete",
                    ).status_code
                    == 404
                )
                r_doc_after = _signed_request(
                    client,
                    "GET",
                    f"/v1/ingestion/documents/{doc_id}",
                    hmac_key=live_hmac_secret,
                    org_id=ORG_A_V4,
                )
                assert r_doc_after.status_code == 200
                assert r_doc_after.json()["exists_in_index"] is False
                assert r_doc_after.json()["active_chunk_count"] == 0
            finally:
                with psycopg.connect(INGESTION_DB_CONFIG.dsn) as conn:
                    with conn.transaction():
                        if created_job_ids:
                            conn.execute(
                                "DELETE FROM ingestion_jobs WHERE id = ANY(%s);",
                                (created_job_ids,),
                            )
                        conn.execute(
                            "DELETE FROM organizations WHERE id = %s;",
                            (other_org_v4,),
                        )
                store.delete_document(doc_id, ORG_A_V4)
                worker.close()

    def test_default_lifespan_startup_shutdown_and_readiness(self, tmp_path: Path) -> None:
        staging_dir = tmp_path / "lifespan_staging"
        lifespan_hmac = "stage5-lifespan-hmac-secret"
        app = create_app(
            settings=ApiSettings(
                env="production",
                auth_required=True,
                internal_service_key=lifespan_hmac,
            ),
            ingestion_config=IngestionConfig(staging_dir=str(staging_dir)),
            storage_config=INGESTION_DB_CONFIG,
        )
        with TestClient(app) as client:
            r_live = client.get("/health/live")
            assert r_live.status_code == 200
            r_ready = client.get("/health/ready")
            assert r_ready.status_code == 200
            assert r_ready.json() == {
                "status": "ready",
                "db": "ok",
                "staging_writable": True,
            }
            r_missing = _signed_request(
                client,
                "GET",
                f"/v1/ingestion/jobs/{uuid.uuid4()}",
                hmac_key=lifespan_hmac,
                org_id=ORG_A_V4,
            )
            assert r_missing.status_code == 404
