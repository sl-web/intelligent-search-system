"""DuckDuckGo HTML 端点适配器（无官方 API，默认关闭）。

仅作为「多路召回」的免费验证源；生产环境请使用有服务条款保障的商业 API。
"""

from __future__ import annotations

import asyncio
import html
import re

import httpx

from packages.core.config import ProviderConfig
from packages.core.models import RawHit
from packages.providers.base import ProviderError

_RESULT_RE = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>.*?'
    r'(?:class="result__snippet"[^>]*>(?P<snippet>.*?)</a>)?',
    re.S,
)
_TAG_RE = re.compile(r"<[^>]+>")


def _clean(fragment: str) -> str:
    return html.unescape(_TAG_RE.sub("", fragment or "")).strip()


def _unwrap(url: str) -> str:
    if url.startswith("//"):
        url = "https:" + url
    if "uddg=" in url:
        match = re.search(r"uddg=([^&]+)", url)
        if match:
            from urllib.parse import unquote

            return unquote(match.group(1))
    return url


class DuckDuckGoProvider:
    name = "duckduckgo"

    def __init__(self, config: ProviderConfig) -> None:
        self.weight = config.weight
        self.timeout = config.timeout_seconds
        self.top_k_default = config.top_k
        self.source_type = config.source_type or "web"
        self._client = httpx.AsyncClient(
            base_url=(config.base_url or "https://html.duckduckgo.com").rstrip("/"),
            timeout=httpx.Timeout(self.timeout, connect=1.5),
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; SmartSearchBot/1.0)",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            },
            follow_redirects=True,
        )

    async def search(
        self,
        query: str,
        top_k: int = 10,
        time_range: str | None = None,
        sites: list[str] | None = None,
    ) -> list[RawHit]:
        text = " ".join([query, *[f"site:{s}" for s in (sites or [])]]).strip()
        try:
            resp = await asyncio.wait_for(
                self._client.post("/html/", data={"q": text, "kl": "cn-zh"}),
                timeout=self.timeout + 0.5,
            )
            resp.raise_for_status()
        except asyncio.TimeoutError as exc:
            raise ProviderError(self.name, "timeout") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, f"http_error: {exc}") from exc

        hits: list[RawHit] = []
        for index, match in enumerate(_RESULT_RE.finditer(resp.text), start=1):
            url = _unwrap(match.group("url"))
            if not url.startswith("http"):
                continue
            hits.append(
                RawHit(
                    provider=self.name,
                    raw_rank=index,
                    title=_clean(match.group("title")),
                    url=url,
                    snippet=_clean(match.group("snippet") or ""),
                    source_type=self.source_type,
                )
            )
            if len(hits) >= (top_k or self.top_k_default):
                break
        if not hits:
            raise ProviderError(self.name, "no_results")
        return hits

    async def close(self) -> None:
        await self._client.aclose()
