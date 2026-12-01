-- =============================================================================
-- RAG Subsystem — Database Initialization DDL & Seed Script
--
-- Milestone M6 deliverable grounded in:
-- - docs/specs/SPEC-06-database-pgvector-integration.md
-- - docs/plans/06-database-pgvector-implementation-plan.md
-- - Shared Team Contract v3.0 Locked (docs/CONTRACTS.md §1 & §5)
-- - Backend schema parity: migration a60f22bfa6a3
-- - Backend RLS parity: migration b71e33cfa5d2
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Required PostgreSQL Extensions
-- -----------------------------------------------------------------------------

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";

-- -----------------------------------------------------------------------------
-- 2. Organizations Table (Referential Integrity Root)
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
-- 3. Knowledge Base Articles Table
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

-- -----------------------------------------------------------------------------
-- 4. B-Tree Indexes for Operational Lookups and Prefiltering
-- Matching Backend migration a60f22bfa6a3 exactly.
-- Note: Synthetic composite unique constraints are omitted per backend parity.
-- -----------------------------------------------------------------------------

CREATE INDEX IF NOT EXISTS idx_kb_lookup ON knowledge_base_articles (org_id, access_level);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_document_id ON knowledge_base_articles (document_id);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_org_id ON knowledge_base_articles (org_id);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_access_level ON knowledge_base_articles (access_level);

-- -----------------------------------------------------------------------------
-- 5. Row-Level Security (RLS) Configuration
-- Matching Backend migration b71e33cfa5d2 for fail-closed tenant isolation.
-- -----------------------------------------------------------------------------

ALTER TABLE knowledge_base_articles ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation_policy ON knowledge_base_articles;
CREATE POLICY tenant_isolation_policy ON knowledge_base_articles
    FOR ALL
    USING (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid);

-- -----------------------------------------------------------------------------
-- 6. Application Non-Superuser Role for RLS Verification
-- Superuser ('postgres') bypasses RLS by default.
-- 'app_user' enables testing query behavior under enforced RLS policies.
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
-- 7. Deterministic Test Organizations Seeding
-- Strictly aligns with Shared Team Contract v3.0 Locked §1 identities.
-- -----------------------------------------------------------------------------

INSERT INTO organizations (id, name, slug)
VALUES
    ('11111111-1111-1111-1111-111111111111', 'Org A', 'org-a'),
    ('22222222-2222-2222-2222-222222222222', 'Org B', 'org-b')
ON CONFLICT (id) DO NOTHING;
