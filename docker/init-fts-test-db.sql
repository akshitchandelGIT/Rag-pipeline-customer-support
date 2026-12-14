-- =============================================================================
-- RAG Subsystem — Experiment 1 Isolated Test DB Initialization DDL
--
-- Mirrors docker/init-rag-db.sql (migrations a60f22bfa6a3 & b71e33cfa5d2) with
-- zero extra table columns, adding a GIN expression index for PostgreSQL FTS.
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";

CREATE TABLE IF NOT EXISTS organizations (
    id UUID PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    slug VARCHAR(64) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_organizations_slug ON organizations (slug);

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

-- Standard operational & prefiltering B-Tree indexes (matching backend a60f22bfa6a3)
CREATE INDEX IF NOT EXISTS idx_kb_lookup ON knowledge_base_articles (org_id, access_level);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_document_id ON knowledge_base_articles (document_id);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_org_id ON knowledge_base_articles (org_id);
CREATE INDEX IF NOT EXISTS ix_knowledge_base_articles_access_level ON knowledge_base_articles (access_level);

-- Experiment 1: GIN expression index for PostgreSQL FTS (zero extra columns)
CREATE INDEX IF NOT EXISTS idx_kb_fts_en ON knowledge_base_articles
    USING GIN (to_tsvector('english', coalesce(title, '') || ' ' || content));

-- Row-Level Security (matching backend b71e33cfa5d2)
ALTER TABLE knowledge_base_articles ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation_policy ON knowledge_base_articles;
CREATE POLICY tenant_isolation_policy ON knowledge_base_articles
    FOR ALL
    USING (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid);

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

INSERT INTO organizations (id, name, slug)
VALUES
    ('11111111-1111-1111-1111-111111111111', 'Org A', 'org-a'),
    ('22222222-2222-2222-2222-222222222222', 'Org B', 'org-b')
ON CONFLICT (id) DO NOTHING;
