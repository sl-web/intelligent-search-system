"""并发抓取 + 超时控制（方案 7.5）。

约束：单页 5s、单域名并发 2、全局并发 16、响应体上限 2MB、遵守 robots.txt。
抓取失败回退搜索摘要，绝不让单个慢站点拖垮整条链路。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from packages.core.cache import Cache
from packages.core.config import FetchConfig
from packages.core.models import Candidate, stable_hash
from packages.fetch.extract import extract_from_html
from packages.fetch.quality import (
    derive_quality_from_snippet,
    quality_score,
    should_drop,
)

logger = logging.getLogger(__name__)


class ContentFetcher:
    def __init__(self, config: FetchConfig, cache: Cache, page_ttl: int = 21600) -> None:
        self._config = config
        self._cache = cache
        self._page_ttl = page_ttl
        self._sem = asyncio.Semaphore(config.max_concurrency)
        self._domain_sems: dict[str, asyncio.Semaphore] = defaultdict(
            lambda: asyncio.Semaphore(config.per_domain_concurrency)
        )
        self._robots: dict[str, tuple[float, RobotFileParser | None]] = {}
        self._robots_lock = asyncio.Lock()
        self._client: httpx.AsyncClient | None = None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._config.timeout_seconds, connect=self._config.connect_timeout_seconds),
                follow_redirects=True,
                headers={
                    "User-Agent": self._config.user_agent,
                    "Accept": "text/html,application/xhtml+xml",
                    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                },
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
        return self._client

    async def _allowed(self, url: str) -> bool:
        if not self._config.respect_robots:
            return True
        host = (urlparse(url).hostname or "").lower()
        if not host:
            return False
        async with self._robots_lock:
            cached = self._robots.get(host)
            if cached and time.time() - cached[0] < 3600:
                parser = cached[1]
                return True if parser is None else parser.can_fetch(self._config.user_agent, url)
        parser: RobotFileParser | None = None
        try:
            resp = await asyncio.wait_for(
                self._http().get(f"https://{host}/robots.txt"), timeout=2.0
            )
            if resp.status_code == 200:
                parser = RobotFileParser()
                parser.parse(resp.text.splitlines())
        except Exception:  # noqa: BLE001 - 取不到 robots 时按保守策略放行但限速
            parser = None
        async with self._robots_lock:
            self._robots[host] = (time.time(), parser)
        return True if parser is None else parser.can_fetch(self._config.user_agent, url)

    async def _fetch_one(self, url: str) -> tuple[str, int] | None:
        host = (urlparse(url).hostname or "").lower()
        async with self._sem, self._domain_sems[host]:
            try:
                async with self._http().stream("GET", url) as resp:
                    if resp.status_code in (403, 429):
                        logger.info(
                            "目标站点拒绝抓取",
                            extra={"extra_fields": {"url": url, "status": resp.status_code}},
                        )
                        return None
                    resp.raise_for_status()
                    parts: list[bytes] = []
                    size = 0
                    async for chunk in resp.aiter_bytes():
                        size += len(chunk)
                        if size > self._config.max_body_bytes:
                            break
                        parts.append(chunk)
                    body = b"".join(parts)
                    return (url, len(body))
            except (httpx.HTTPError, asyncio.TimeoutError):
                return None

    async def _get_html(self, url: str) -> str | None:
        key = f"page:v1:{stable_hash(url, 32)}"
        cached = await self._cache.get_json(key)
        if cached and cached.get("html"):
            return str(cached["html"])
        host = (urlparse(url).hostname or "").lower()
        async with self._sem, self._domain_sems[host]:
            try:
                resp = await self._http().get(url)
                resp.raise_for_status()
                if len(resp.content) > self._config.max_body_bytes:
                    return None
                html = resp.text
            except (httpx.HTTPError, asyncio.TimeoutError):
                return None
        await self._cache.set_json(key, {"html": html[: self._config.max_body_bytes]}, self._page_ttl)
        return html

    async def enrich(self, candidates: list[Candidate]) -> tuple[list[Candidate], list[str]]:
        """为候选补齐正文、质量分与发布时间；返回 (保留列表, 错误)。"""
        errors: list[str] = []
        kept: list[Candidate] = []

        pending: list[Candidate] = []
        for cand in candidates:
            if cand.content:
                extracted_content = cand.content[: self._config.max_content_chars]
                cand.content = extracted_content
                from packages.fetch.extract import Extracted

                score, _ = quality_score(
                    Extracted(content=extracted_content, chars=len(extracted_content), block_count=3),
                    self._config,
                )
                cand.quality_score = max(score, 0.5)  # 内联正文来自可信语料，下限 0.5
                cand.fetch_status = cand.fetch_status or "inline"
                kept.append(cand)
            elif not self._config.enabled:
                cand.quality_score = derive_quality_from_snippet(cand.snippet, self._config)
                cand.fetch_status = "fallback"
                kept.append(cand)
            else:
                pending.append(cand)

        if pending:
            async def load(cand: Candidate) -> None:
                if not await self._allowed(cand.url):
                    cand.fetch_status = "blocked"
                    cand.dropped_reason = "robots_disallow"
                    errors.append(f"robots_disallow:{cand.domain}")
                    return
                html = await self._get_html(cand.url)
                if not html:
                    cand.quality_score = derive_quality_from_snippet(cand.snippet, self._config)
                    cand.fetch_status = "fallback"
                    errors.append(f"fetch_failed:{cand.domain}")
                    return
                extracted = extract_from_html(html, cand.url)
                if not extracted.content:
                    cand.quality_score = derive_quality_from_snippet(cand.snippet, self._config)
                    cand.fetch_status = "fallback"
                    return
                drop, reason = should_drop(extracted, self._config)
                score, reasons = quality_score(extracted, self._config)
                cand.quality_score = score
                cand.content = extracted.content[: self._config.max_content_chars]
                cand.fetch_status = "fetched"
                if not cand.title and extracted.title:
                    cand.title = extracted.title
                if extracted.published_at and cand.published_at is None:
                    cand.published_at = extracted.published_at
                if drop:
                    cand.fetch_status = "failed"
                    cand.dropped_reason = reason or "low_quality"
                    errors.append(f"low_quality:{cand.domain}:{','.join(reasons)}")

            await asyncio.gather(*(load(cand) for cand in pending))

            for cand in pending:
                if cand.dropped_reason:
                    continue
                kept.append(cand)

        return kept, errors

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
