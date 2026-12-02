"""Tavily 搜索适配器（方案 7.4 示例的完整版）。"""

from __future__ import annotations

import asyncio
from datetime import datetime

import httpx

from packages.core.config import ProviderConfig
from packages.core.models import RawHit
from packages.providers.base import ProviderError

TIME_RANGE_MAP = {
    "day": "day",
    "last_week": "week",
    "week": "week",
    "last_month": "month",
    "month": "month",
    "last_6_months": "year",
    "last_year": "year",
    "year": "year",
}


class TavilyProvider:
    name = "tavily"

    def __init__(self, config: ProviderConfig) -> None:
        self.weight = config.weight
        self.timeout = config.timeout_seconds
        self.top_k_default = config.top_k
        self.source_type = config.source_type or "web"
        self._api_key = config.resolve_api_key() or ""
        self._client = httpx.AsyncClient(
            base_url=(config.base_url or "https://api.tavily.com").rstrip("/"),
            timeout=httpx.Timeout(self.timeout, connect=1.5),
        )

    async def search(
        self,
        query: str,
        top_k: int = 10,
        time_range: str | None = None,
        sites: list[str] | None = None,
    ) -> list[RawHit]:
        if not self._api_key:
            raise ProviderError(self.name, "缺少 API Key")
        payload: dict = {
            "api_key": self._api_key,
            "query": query,
            "max_results": min(top_k or self.top_k_default, 20),
            "search_depth": "basic",
            "include_raw_content": False,
            "include_answer": False,
        }
        mapped = TIME_RANGE_MAP.get((time_range or "").lower())
        if mapped:
            payload["days"] = {"day": 1, "week": 7, "month": 31, "year": 366}[mapped]
        if sites:
            payload["include_domains"] = sites[:10]
        try:
            resp = await asyncio.wait_for(
                self._client.post("/search", json=payload), timeout=self.timeout + 0.5
            )
            resp.raise_for_status()
            data = resp.json()
        except asyncio.TimeoutError as exc:
            raise ProviderError(self.name, "timeout") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, f"http_error: {exc}") from exc

        hits: list[RawHit] = []
        for index, item in enumerate(data.get("results", [])):
            published = None
            for key in ("published_date", "published_at", "date"):
                raw = item.get(key)
                if not raw:
                    continue
                published = _parse_datetime(str(raw))
                if published:
                    break
            hits.append(
                RawHit(
                    provider=self.name,
                    raw_rank=index + 1,
                    title=(item.get("title") or "").strip(),
                    url=item.get("url") or "",
                    snippet=(item.get("content") or "").strip(),
                    published_at=published,
                    source_type=self.source_type,
                    extra={"score": item.get("score")},
                )
            )
        return [hit for hit in hits if hit.url]

    async def close(self) -> None:
        await self._client.aclose()


def _parse_datetime(raw: str) -> datetime | None:
    text = raw.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
