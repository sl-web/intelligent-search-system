"""搜索源适配器协议（方案 4.4）。适配器内部处理鉴权、超时、重试与错误映射。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from packages.core.models import RawHit


class ProviderError(RuntimeError):
    def __init__(self, provider: str, message: str) -> None:
        self.provider = provider
        self.message = message
        super().__init__(f"[{provider}] {message}")


@runtime_checkable
class SearchProvider(Protocol):
    name: str
    weight: float
    timeout: float
    source_type: str

    async def search(
        self,
        query: str,
        top_k: int = 10,
        time_range: str | None = None,
        sites: list[str] | None = None,
    ) -> list[RawHit]:
        ...

    async def close(self) -> None:
        ...
