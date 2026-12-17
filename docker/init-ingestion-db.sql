-- =============================================================================
-- RAG Subsystem — Isolated M9 Ingestion Database Initialization DDL & Seed
--
-- Milestone M9 Stage 1 deliverable grounded in:
-- - docs/plans/09-document-ingestion-plan.md
-- - docs/specs/SPEC-09-document-ingestion.md (§5)
-- - M6 / Backend schema parity: organizations & knowledge_base_articles verbatim
--   from docker/init-rag-db.sql (migrations a60f22bfa6a3 & b71e33cfa5d2)
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Required PostgreSQL Extensions
-- -----------------------------------------------------------------------------

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";

-- -----------------------------------------------------------------------------
-- 2. Organizations Table (Referential Integrity Root — Exact M6 Parity)
-- -----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS organizations (
    id UUID PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    slug VARCHAR(64) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_organizations_slug ON organizations (slug);

-- -----------------------------------------------------------------------------
-- 3. Knowledge Base Articles Table (Exact M6 Parity — Zero Extra Columns)
-- -----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS knowledge_base_articles (
    id UUID PRIMARY KEY,
    org_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    document_id UUID NOT NULL,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    access_level VARCHAR(32) NOT NULL,
    embedding VECTOR(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_kb_access_level CHECK (access_level IN ('public', 'internal_staff', 'admin_only'))
);

CREATE INDEX IF NOT EXISTS idx_kb_lookup ON knowledge_base_articles (org_id, access_level);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_document_id ON knowledge_base_articles (document_id);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_org_id ON knowledge_base_articles (org_id);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_access_level ON knowledge_base_articles (access_level);

ALTER TABLE knowledge_base_articles ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation_policy ON knowledge_base_articles;
CREATE POLICY tenant_isolation_policy ON knowledge_base_articles
    FOR ALL
    USING (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid);

-- -----------------------------------------------------------------------------
-- 4. Ingestion Jobs Queue & Lifecycle Table (RAG-Owned — SPEC-09 §5.2)
-- -----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id UUID PRIMARY KEY,
    org_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    document_id UUID NOT NULL,
    actor_id UUID NULL,
    title VARCHAR(255) NOT NULL,
    access_level VARCHAR(32) NOT NULL
        CONSTRAINT chk_ingestion_access_level CHECK (access_level IN ('public', 'internal_staff', 'admin_only')),
    category VARCHAR(128) NULL,
    source VARCHAR(255) NULL,
    original_filename VARCHAR(255) NOT NULL,
    file_sha256 CHAR(64) NOT NULL,
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes > 0),
    staging_path TEXT NULL,
    idempotency_key VARCHAR(128) NULL,
    replace_existing BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(32) NOT NULL
        CONSTRAINT chk_ingestion_status CHECK (status IN ('queued', 'processing', 'completed', 'failed')),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts >= 1),
    page_count INTEGER NULL,
    chunk_count INTEGER NULL,
    error_code VARCHAR(64) NULL,
    error_message TEXT NULL,
    locked_by VARCHAR(128) NULL,
    heartbeat_at TIMESTAMPTZ NULL,
    next_retry_at TIMESTAMPTZ NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ NULL,
    completed_at TIMESTAMPTZ NULL
);

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_org_status
    ON ingestion_jobs (org_id, status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_org_doc
    ON ingestion_jobs (org_id, document_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_org_actor
    ON ingestion_jobs (org_id, actor_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_queue
    ON ingestion_jobs (status, next_retry_at, created_at) WHERE status = 'queued';
CREATE UNIQUE INDEX IF NOT EXISTS uq_ingestion_jobs_active_doc
    ON ingestion_jobs (org_id, document_id) WHERE status IN ('queued', 'processing');
CREATE UNIQUE INDEX IF NOT EXISTS uq_ingestion_jobs_idempotency
    ON ingestion_jobs (org_id, idempotency_key) WHERE idempotency_key IS NOT NULL;

ALTER TABLE ingestion_jobs ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation_policy ON ingestion_jobs;
CREATE POLICY tenant_isolation_policy ON ingestion_jobs
    FOR ALL
    USING (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid);

-- -----------------------------------------------------------------------------
-- 4b. Service-Level HMAC Replay Protection Cache (120s Single-Use Window)
-- -----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS hmac_replay_cache (
    service_id VARCHAR(64) NOT NULL,
    request_id UUID NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (service_id, request_id)
);

CREATE INDEX IF NOT EXISTS idx_hmac_replay_cache_expires_at
    ON hmac_replay_cache (expires_at);

-- -----------------------------------------------------------------------------
-- 5. Application Non-Superuser Role for RLS Verification (Placed AFTER all tables)
-- -----------------------------------------------------------------------------

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_user') THEN
        CREATE ROLE app_user WITH LOGIN PASSWORD 'app_password';
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO app_user;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO app_user;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL PRIVILEGES ON TABLES TO app_user;

-- -----------------------------------------------------------------------------
-- 6. Deterministic Test Organizations Seeding (M6 Parity — Contract §1)
-- Note: Live M9 UUID v4 tests also seed v4 orgs via PgVectorStore.seed_organizations().
-- -----------------------------------------------------------------------------

INSERT INTO organizations (id, name, slug)
VALUES
    ('11111111-1111-1111-1111-111111111111', 'Org A', 'org-a'),
    ('22222222-2222-2222-2222-222222222222', 'Org B', 'org-b')
ON CONFLICT (id) DO NOTHING;
