-- PostgreSQL 16 + pgvector schema（方案 5.2）
-- 主键统一 UUID，时间统一 timestamptz。正文快照首期留在库内，后续可迁对象存储。

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS search_session (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         VARCHAR(64),
    client_hash     VARCHAR(64),
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_active_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    client_info     JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS search_query (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id        UUID REFERENCES search_session(id),
    request_id        VARCHAR(64) NOT NULL UNIQUE,
    raw_query         TEXT NOT NULL,
    normalized_query  TEXT NOT NULL,
    intent            JSONB NOT NULL,
    query_plan        JSONB NOT NULL,
    query_type        VARCHAR(32) NOT NULL,
    status            VARCHAR(16) NOT NULL,
    degraded          BOOLEAN NOT NULL DEFAULT false,
    latency_ms        INTEGER,
    errors            JSONB NOT NULL DEFAULT '[]'::jsonb,
    token_usage       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS search_candidate (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_id        UUID NOT NULL REFERENCES search_query(id) ON DELETE CASCADE,
    provider        VARCHAR(64) NOT NULL,
    raw_rank        INTEGER NOT NULL,
    title           TEXT,
    url             TEXT NOT NULL,
    normalized_url  TEXT NOT NULL,
    domain          VARCHAR(255) NOT NULL,
    snippet         TEXT,
    published_at    TIMESTAMPTZ,
    content         TEXT,
    content_hash    CHAR(64),
    simhash         BIGINT,
    embedding       vector(1024),
    quality_score   REAL,
    rrf_score       REAL,
    coarse_score    REAL,
    final_score     REAL,
    score_detail    JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_selected     BOOLEAN NOT NULL DEFAULT false,
    dropped_reason  VARCHAR(40),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS search_result (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_id      UUID NOT NULL REFERENCES search_query(id) ON DELETE CASCADE,
    candidate_id  UUID NOT NULL REFERENCES search_candidate(id) ON DELETE CASCADE,
    rank          INTEGER NOT NULL,
    title         TEXT NOT NULL,
    url           TEXT NOT NULL,
    snippet       TEXT,
    reason        TEXT,
    final_score   REAL,
    citation_ids  JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS search_feedback (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_id     UUID REFERENCES search_query(id) ON DELETE SET NULL,
    request_id   VARCHAR(64) NOT NULL,
    result_id    VARCHAR(64),
    action       VARCHAR(16) NOT NULL,
    position     INTEGER,
    dwell_ms     INTEGER,
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS source_registry (
    domain         VARCHAR(255) PRIMARY KEY,
    tier           CHAR(1) NOT NULL DEFAULT 'C',
    is_blocked     BOOLEAN NOT NULL DEFAULT false,
    fetch_policy   JSONB NOT NULL DEFAULT '{}'::jsonb,
    quality_stat   JSONB NOT NULL DEFAULT '{}'::jsonb,
    note           TEXT,
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_sample (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    set_name      VARCHAR(32) NOT NULL,
    split         VARCHAR(16) NOT NULL DEFAULT 'holdout',
    query         TEXT NOT NULL,
    query_type    VARCHAR(32) NOT NULL,
    expected_urls TEXT[] NOT NULL DEFAULT '{}',
    judgments     JSONB NOT NULL DEFAULT '{}'::jsonb,
    note          TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_candidate_query ON search_candidate(query_id);
CREATE INDEX IF NOT EXISTS idx_candidate_domain ON search_candidate(domain);
CREATE INDEX IF NOT EXISTS idx_candidate_simhash ON search_candidate(simhash);
CREATE INDEX IF NOT EXISTS idx_candidate_selected ON search_candidate(query_id, is_selected);
CREATE INDEX IF NOT EXISTS idx_query_created ON search_query(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_query ON search_feedback(query_id);
CREATE INDEX IF NOT EXISTS idx_query_trgm ON search_query USING gin (normalized_query gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_candidate_embedding ON search_candidate
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
