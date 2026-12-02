"""缓存层（方案 5.4）：结果缓存 / 意图缓存 / 正文缓存，带抖动与互斥锁。

默认进程内 TTL 缓存；配置 REDIS_URL 后使用 Redis，接口保持一致。
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Any

from packages.core.config import CacheConfig


class _MemoryBackend:
    def __init__(self) -> None:
        self._data: dict[str, tuple[float, str]] = {}
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> str | None:
        async with self._lock:
            item = self._data.get(key)
            if not item:
                return None
            expire_at, payload = item
            if expire_at < time.time():
                self._data.pop(key, None)
                return None
            return payload

    async def set(self, key: str, value: str, ttl: int) -> None:
        async with self._lock:
            self._data[key] = (time.time() + ttl, value)
            if len(self._data) > 5000:
                self._purge()

    def _purge(self) -> None:
        now = time.time()
        expired = [k for k, (exp, _) in self._data.items() if exp < now]
        for key in expired:
            self._data.pop(key, None)
        if len(self._data) > 5000:
            for key in list(self._data)[: len(self._data) - 4000]:
                self._data.pop(key, None)

    async def close(self) -> None:
        return None


class _RedisBackend:
    def __init__(self, url: str) -> None:
        import redis.asyncio as redis  # 可选依赖

        self._client = redis.from_url(url, decode_responses=True)

    async def get(self, key: str) -> str | None:
        return await self._client.get(key)

    async def set(self, key: str, value: str, ttl: int) -> None:
        await self._client.set(key, value, ex=ttl)

    async def close(self) -> None:
        await self._client.aclose()


class Cache:
    def __init__(self, config: CacheConfig) -> None:
        self._config = config
        self._jitter = max(0.0, min(0.5, config.ttl_jitter_ratio))
        self._backend: Any = None
        self._locks: dict[str, asyncio.Lock] = {}

    def _ensure(self) -> Any:
        if self._backend is None:
            if self._config.driver == "redis" and self._config.redis_url:
                try:
                    self._backend = _RedisBackend(self._config.redis_url)
                except Exception:  # noqa: BLE001 - Redis 不可用时静默降级
                    self._backend = _MemoryBackend()
            else:
                self._backend = _MemoryBackend()
        return self._backend

    def _ttl(self, base: int) -> int:
        if base <= 1:
            return base
        return max(1, int(base * (1 + random.uniform(-self._jitter, self._jitter))))

    async def get_json(self, key: str) -> Any | None:
        raw = await self._ensure().get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    async def set_json(self, key: str, value: Any, ttl: int) -> None:
        await self._ensure().set(key, json.dumps(value, ensure_ascii=False, default=str), self._ttl(ttl))

    async def set_null(self, key: str, ttl: int = 60) -> None:
        await self._ensure().set(key, "__null__", ttl)

    async def get_null(self, key: str) -> bool:
        return (await self._ensure().get(key)) == "__null__"

    def lock(self, key: str) -> asyncio.Lock:
        """缓存击穿互斥锁：同一键只有一个请求回源。"""
        return self._locks.setdefault(key, asyncio.Lock())

    async def close(self) -> None:
        if self._backend is not None:
            await self._backend.close()
