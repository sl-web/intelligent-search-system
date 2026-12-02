"""过程数据落库（方案 5.2）：SQLite 为默认的零依赖实现，Postgres+pgvector 为生产实现。

写入是「尽力而为」：失败只记日志，不影响用户拿到结果。
这样做的原因是搜索主链路的可用性优先于过程数据的完整性。
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from packages.core.config import PROJECT_ROOT, StorageConfig
from packages.core.models import FeedbackEvent, QueryRecord, stable_hash

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _signed64(value: int | None) -> int | None:
    """SimHash 是 64 位无符号数，SQLite INTEGER 只到 2^63-1，按二进制补码存。"""
    if value is None:
        return None
    return value - 2**64 if value >= 2**63 else value


class Repository(Protocol):
    backend: str

    async def init(self) -> None: ...
    async def save_run(self, record: QueryRecord) -> None: ...
    async def save_feedback(self, event: FeedbackEvent) -> None: ...
    async def get_run(self, request_id: str) -> dict[str, Any] | None: ...
    async def stats(self) -> dict[str, Any]: ...
    async def close(self) -> None: ...


class NullRepository:
    backend = "none"

    async def init(self) -> None:
        return None

    async def save_run(self, record: QueryRecord) -> None:
        return None

    async def save_feedback(self, event: FeedbackEvent) -> None:
        return None

    async def get_run(self, request_id: str) -> dict[str, Any] | None:
        return None

    async def stats(self) -> dict[str, Any]:
        return {"backend": "none"}

    async def close(self) -> None:
        return None


class SQLiteRepository:
    backend = "sqlite"

    def __init__(self, config: StorageConfig) -> None:
        path = Path(config.sqlite_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        self.path = path
        self._schema = PROJECT_ROOT / "sql" / "schema_sqlite.sql"
        self._lock = asyncio.Lock()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    async def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        script = self._schema.read_text(encoding="utf-8")

        def run() -> None:
            conn = self._connect()
            try:
                conn.executescript(script)
                conn.commit()
            finally:
                conn.close()

        await asyncio.to_thread(run)

    async def save_run(self, record: QueryRecord) -> None:
        def run() -> None:
            conn = self._connect()
            try:
                query_id = stable_hash(record.request_id, 32)
                conn.execute(
                    """INSERT OR REPLACE INTO search_query
                    (id, session_id, request_id, raw_query, normalized_query, intent, query_plan,
                     query_type, status, degraded, latency_ms, errors, token_usage, created_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        query_id,
                        record.session_id,
                        record.request_id,
                        record.raw_query,
                        record.normalized_query,
                        _json(record.intent),
                        _json(record.query_plan),
                        record.query_type,
                        record.status,
                        int(record.degraded),
                        record.latency_ms,
                        _json(record.errors),
                        _json(record.token_usage),
                        record.created_at.isoformat(),
                    ),
                )
                for cand in record.candidates:
                    conn.execute(
                        """INSERT OR REPLACE INTO search_candidate
                        (id, query_id, provider, raw_rank, title, url, normalized_url, domain, snippet,
                         published_at, content_hash, simhash, quality_score, rrf_score, coarse_score,
                         final_score, score_detail, is_selected, dropped_reason, created_at)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            stable_hash(f"{query_id}:{cand.normalized_url}:{cand.provider}", 32),
                            query_id,
                            cand.provider,
                            cand.raw_rank,
                            cand.title,
                            cand.url,
                            cand.normalized_url,
                            cand.domain,
                            cand.snippet,
                            cand.published_at.isoformat() if cand.published_at else None,
                            cand.content_hash,
                            _signed64(cand.simhash),
                            cand.quality_score,
                            cand.rrf_score,
                            cand.coarse_score,
                            cand.final_score,
                            _json(cand.score_detail),
                            int(cand.is_selected),
                            cand.dropped_reason,
                            _now_iso(),
                        ),
                    )
                citation_ids: list[int] = []
                if record.summary:
                    citation_ids = [c["id"] for c in (record.summary.get("citations") or [])]
                for item in record.selected:
                    conn.execute(
                        """INSERT OR REPLACE INTO search_result
                        (id, query_id, candidate_id, rank, title, url, snippet, reason,
                         final_score, citation_ids, created_at)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            stable_hash(f"{query_id}:result:{item.rank}", 32),
                            query_id,
                            item.candidate_id,
                            item.rank,
                            item.title,
                            item.url,
                            item.snippet,
                            item.reason,
                            item.scores.get("final", 0.0),
                            _json(citation_ids),
                            _now_iso(),
                        ),
                    )
                if record.summary:
                    conn.execute(
                        """INSERT OR REPLACE INTO search_summary
                        (query_id, answer, citations, confidence, caveats, validation, downgraded)
                        VALUES (?,?,?,?,?,?,?)""",
                        (
                            query_id,
                            record.summary.get("answer", ""),
                            _json(record.summary.get("citations", [])),
                            record.summary.get("confidence"),
                            _json(record.summary.get("caveats", [])),
                            _json(record.summary.get("validation_errors", [])),
                            int(bool(record.summary.get("downgraded"))),
                        ),
                    )
                conn.commit()
            finally:
                conn.close()

        async with self._lock:
            await asyncio.to_thread(run)

    async def save_feedback(self, event: FeedbackEvent) -> None:
        def run() -> None:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT INTO search_feedback
                    (id, query_id, request_id, result_id, action, position, dwell_ms, metadata, created_at)
                    VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        stable_hash(f"{event.request_id}:{event.action}:{event.created_at.isoformat()}", 32),
                        stable_hash(event.request_id, 32),
                        event.request_id,
                        event.result_id,
                        event.action.value,
                        event.position,
                        event.dwell_ms,
                        _json(event.metadata),
                        event.created_at.isoformat(),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

        await asyncio.to_thread(run)

    async def get_run(self, request_id: str) -> dict[str, Any] | None:
        def run() -> dict[str, Any] | None:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM search_query WHERE request_id = ?", (request_id,)
                ).fetchone()
                if row is None:
                    return None
                data = dict(row)
                query_id = data["id"]
                data["intent"] = json.loads(data["intent"])
                data["query_plan"] = json.loads(data["query_plan"])
                data["errors"] = json.loads(data["errors"])
                candidates: list[dict[str, Any]] = []
                for row in conn.execute(
                    "SELECT * FROM search_candidate WHERE query_id = ? ORDER BY final_score DESC",
                    (query_id,),
                ).fetchall():
                    item = dict(row)
                    try:
                        item["score_detail"] = json.loads(item.get("score_detail") or "{}")
                    except json.JSONDecodeError:
                        item["score_detail"] = {}
                    candidates.append(item)
                data["candidates"] = candidates
                data["results"] = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM search_result WHERE query_id = ? ORDER BY rank", (query_id,)
                    ).fetchall()
                ]
                summary = conn.execute(
                    "SELECT * FROM search_summary WHERE query_id = ?", (query_id,)
                ).fetchone()
                data["summary"] = dict(summary) if summary else None
                return data
            finally:
                conn.close()

        return await asyncio.to_thread(run)

    async def stats(self) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            conn = self._connect()
            try:
                def count(table: str) -> int:
                    try:
                        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                    except sqlite3.Error:
                        return 0

                return {
                    "backend": "sqlite",
                    "path": str(self.path),
                    "queries": count("search_query"),
                    "candidates": count("search_candidate"),
                    "feedback": count("search_feedback"),
                }
            finally:
                conn.close()

        return await asyncio.to_thread(run)

    async def close(self) -> None:
        return None


class PostgresRepository:
    backend = "postgres"

    def __init__(self, config: StorageConfig) -> None:
        self.dsn = config.database_url or ""
        self._pool: Any = None
        self._schema = PROJECT_ROOT / "sql" / "schema.sql"

    async def init(self) -> None:
        import asyncpg  # 可选依赖

        self._pool = await asyncpg.create_pool(self.dsn, min_size=1, max_size=5, command_timeout=15)
        statements = [s.strip() for s in self._schema.read_text(encoding="utf-8").split(";") if s.strip()]
        async with self._pool.acquire() as conn:
            for statement in statements:
                try:
                    await conn.execute(statement)
                except Exception as exc:  # noqa: BLE001 - 已存在的索引/扩展不阻塞启动
                    logger.info("schema 语句跳过", extra={"extra_fields": {"error": str(exc)}})

    async def save_run(self, record: QueryRecord) -> None:
        if self._pool is None:
            return
        import uuid

        query_id = uuid.uuid4()
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    """INSERT INTO search_query
                    (id, session_id, request_id, raw_query, normalized_query, intent, query_plan,
                     query_type, status, degraded, latency_ms, errors, token_usage)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)
                    ON CONFLICT (request_id) DO NOTHING""",
                    query_id,
                    None,
                    record.request_id,
                    record.raw_query,
                    record.normalized_query,
                    _json(record.intent),
                    _json(record.query_plan),
                    record.query_type,
                    record.status,
                    record.degraded,
                    record.latency_ms,
                    _json(record.errors),
                    _json(record.token_usage),
                )
                for cand in record.candidates:
                    await conn.execute(
                        """INSERT INTO search_candidate
                        (query_id, provider, raw_rank, title, url, normalized_url, domain, snippet,
                         published_at, content_hash, simhash, quality_score, rrf_score, coarse_score,
                         final_score, score_detail, is_selected, dropped_reason)
                        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)""",
                        query_id,
                        cand.provider,
                        cand.raw_rank,
                        cand.title,
                        cand.url,
                        cand.normalized_url,
                        cand.domain,
                        cand.snippet,
                        cand.published_at,
                        cand.content_hash,
                        cand.simhash,
                        cand.quality_score,
                        cand.rrf_score,
                        cand.coarse_score,
                        cand.final_score,
                        _json(cand.score_detail),
                        cand.is_selected,
                        cand.dropped_reason,
                    )
                for item in record.selected:
                    await conn.execute(
                        """INSERT INTO search_result
                        (query_id, candidate_id, rank, title, url, snippet, reason, final_score, citation_ids)
                        SELECT $1, c.id, $3, $4, $5, $6, $7, $8, $9
                        FROM search_candidate c
                        WHERE c.query_id = $1 AND c.normalized_url = $2
                        LIMIT 1""",
                        query_id,
                        item.url,
                        item.rank,
                        item.title,
                        item.url,
                        item.snippet,
                        item.reason,
                        item.scores.get("final", 0.0),
                        _json([]),
                    )

    async def save_feedback(self, event: FeedbackEvent) -> None:
        if self._pool is None:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO search_feedback
                (request_id, result_id, action, position, dwell_ms, metadata)
                VALUES ($1,$2,$3,$4,$5,$6)""",
                event.request_id,
                event.result_id,
                event.action.value,
                event.position,
                event.dwell_ms,
                _json(event.metadata),
            )

    async def get_run(self, request_id: str) -> dict[str, Any] | None:
        if self._pool is None:
            return None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM search_query WHERE request_id = $1", request_id)
            if row is None:
                return None
            return {k: (str(v) if isinstance(v, uuid.UUID) else v) for k, v in dict(row).items()}

    async def stats(self) -> dict[str, Any]:
        if self._pool is None:
            return {"backend": "postgres", "connected": False}
        async with self._pool.acquire() as conn:
            queries = await conn.fetchval("SELECT COUNT(*) FROM search_query")
            candidates = await conn.fetchval("SELECT COUNT(*) FROM search_candidate")
            feedback = await conn.fetchval("SELECT COUNT(*) FROM search_feedback")
        return {
            "backend": "postgres",
            "connected": True,
            "queries": int(queries or 0),
            "candidates": int(candidates or 0),
            "feedback": int(feedback or 0),
        }

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None


async def build_repository(config: StorageConfig) -> Repository:
    if config.driver == "none":
        return NullRepository()
    if config.driver == "postgres" and config.database_url:
        repo = PostgresRepository(config)
    else:
        repo = SQLiteRepository(config)
    try:
        await repo.init()
        return repo
    except Exception as exc:  # noqa: BLE001 - 落库失败不影响服务可用性
        logger.warning("存储初始化失败，降级为不落库", extra={"extra_fields": {"error": str(exc)}})
        return NullRepository()
