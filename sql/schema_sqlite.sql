-- SQLite 开发/演示 schema：字段与 Postgres 版对齐，去掉 pgvector 与分区。
-- 目的是让本地零依赖启动也能保留「过程数据可回放」的能力。

CREATE TABLE IF NOT EXISTS search_query (
    id                TEXT PRIMARY KEY,
    session_id        TEXT,
    request_id        TEXT NOT NULL UNIQUE,
    raw_query         TEXT NOT NULL,
    normalized_query  TEXT NOT NULL,
    intent            TEXT NOT NULL,
    query_plan        TEXT NOT NULL,
    query_type        TEXT NOT NULL,
    status            TEXT NOT NULL,
    degraded          INTEGER NOT NULL DEFAULT 0,
    latency_ms        INTEGER,
    errors            TEXT NOT NULL DEFAULT '[]',
    token_usage       TEXT NOT NULL DEFAULT '{}',
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS search_candidate (
    id              TEXT PRIMARY KEY,
    query_id        TEXT NOT NULL,
    provider        TEXT NOT NULL,
    raw_rank        INTEGER NOT NULL,
    title           TEXT,
    url             TEXT NOT NULL,
    normalized_url  TEXT NOT NULL,
    domain          TEXT NOT NULL,
    snippet         TEXT,
    published_at    TEXT,
    content         TEXT,
    content_hash    TEXT,
    simhash         INTEGER,
    quality_score   REAL,
    rrf_score       REAL,
    coarse_score    REAL,
    final_score     REAL,
    score_detail    TEXT NOT NULL DEFAULT '{}',
    is_selected     INTEGER NOT NULL DEFAULT 0,
    dropped_reason  TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS search_result (
    id            TEXT PRIMARY KEY,
    query_id      TEXT NOT NULL,
    candidate_id  TEXT NOT NULL,
    rank          INTEGER NOT NULL,
    title         TEXT NOT NULL,
    url           TEXT NOT NULL,
    snippet       TEXT,
    reason        TEXT,
    final_score   REAL,
    citation_ids  TEXT NOT NULL DEFAULT '[]',
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS search_summary (
    query_id      TEXT PRIMARY KEY,
    answer        TEXT,
    citations     TEXT NOT NULL DEFAULT '[]',
    confidence    TEXT,
    caveats       TEXT NOT NULL DEFAULT '[]',
    validation    TEXT NOT NULL DEFAULT '[]',
    downgraded    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS search_feedback (
    id           TEXT PRIMARY KEY,
    query_id     TEXT,
    request_id   TEXT NOT NULL,
    result_id    TEXT,
    action       TEXT NOT NULL,
    position     INTEGER,
    dwell_ms     INTEGER,
    metadata     TEXT NOT NULL DEFAULT '{}',
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_candidate_query ON search_candidate(query_id);
CREATE INDEX IF NOT EXISTS idx_candidate_domain ON search_candidate(domain);
CREATE INDEX IF NOT EXISTS idx_query_created ON search_query(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_request ON search_feedback(request_id);
