"""Redis 令牌桶限流（方案 6.6）。未配置 Redis 时退化为进程内令牌桶。"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from packages.core.config import RateLimitConfig


@dataclass
class _Bucket:
    tokens: float
    updated_at: float = field(default_factory=time.monotonic)


class RateLimiter:
    def __init__(self, config: RateLimitConfig, redis_url: str | None = None) -> None:
        self._config = config
        self._buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()
        self._redis = None
        if redis_url:
            try:
                import redis.asyncio as redis

                self._redis = redis.from_url(redis_url, decode_responses=True)
            except Exception:  # noqa: BLE001
                self._redis = None

    async def acquire(self, identity: str, *, debug: bool = False) -> tuple[bool, float]:
        """返回 (是否放行, 建议等待秒数)。"""
        if not self._config.enabled:
            return True, 0.0
        capacity = self._config.debug_per_minute if debug else self._config.per_minute
        burst = self._config.burst
        rate = capacity / 60.0
        now = time.monotonic()

        if self._redis is not None:
            try:
                bucket = f"{identity}:{'d' if debug else 'n'}"
                window = int(now)
                key = f"rl:{bucket}:{window}"
                count = await self._redis.incr(key)
                if count == 1:
                    await self._redis.expire(key, 61)
                allowed = count <= capacity + burst
                return allowed, 0.0 if allowed else 60.0 / max(rate, 0.001)
            except Exception:  # noqa: BLE001 - 回退本地桶
                pass

        async with self._lock:
            bucket = self._buckets.get(identity)
            if bucket is None:
                bucket = _Bucket(tokens=float(capacity + burst))
                self._buckets[identity] = bucket
            elapsed = now - bucket.updated_at
            bucket.tokens = min(float(capacity + burst), bucket.tokens + elapsed * rate)
            bucket.updated_at = now
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return True, 0.0
            return False, (1.0 - bucket.tokens) / max(rate, 0.001)

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
