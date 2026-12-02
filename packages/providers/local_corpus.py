"""内置语料源：无任何密钥也能跑通全链路（离线演示与评测基线）。

正文直接内联返回，跳过网络抓取；URL 使用 demo.smartsearch.local 域名，
避免把演示内容伪装成真实站点。
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import yaml

from packages.core.config import ProviderConfig, PROJECT_ROOT
from packages.core.models import RawHit
from packages.providers.base import ProviderError
from packages.rank.tokenize import keyword_set

_FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)


class CorpusDoc:
    __slots__ = (
        "doc_id", "title", "url", "published_at", "source_type", "author", "content", "tags", "tier",
    )

    def __init__(self, doc_id: str, meta: dict, content: str) -> None:
        self.doc_id = doc_id
        self.title = str(meta.get("title") or doc_id)
        self.url = str(meta.get("url") or f"https://demo.smartsearch.local/{doc_id}")
        self.published_at = _parse_date(meta.get("published_at"))
        self.source_type = str(meta.get("source_type") or "web")
        self.author = str(meta.get("author") or "")
        self.content = content.strip()
        self.tags = [str(t) for t in (meta.get("tags") or [])]
        self.tier = str(meta.get("tier") or "") or None

    @property
    def full_text(self) -> str:
        return f"{self.title} {self.content}"


def _parse_date(raw) -> datetime | None:
    if not raw:
        return None
    text = str(raw).strip()
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class LocalCorpusProvider:
    name = "local_corpus"

    def __init__(self, config: ProviderConfig) -> None:
        self.weight = config.weight
        self.timeout = config.timeout_seconds
        self.top_k_default = config.top_k
        self.source_type = config.source_type or "corpus"
        corpus_dir = Path(config.options.get("corpus_dir", "data/corpus"))
        if not corpus_dir.is_absolute():
            corpus_dir = PROJECT_ROOT / corpus_dir
        self._dir = corpus_dir
        self._docs: list[CorpusDoc] = []
        self._token_sets: list[set[str]] = []
        self._load()

    def _load(self) -> None:
        if not self._dir.exists():
            return
        for path in sorted(self._dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            meta: dict = {}
            body = raw
            if match := _FRONT_MATTER.match(raw):
                try:
                    meta = yaml.safe_load(match.group(1)) or {}
                except yaml.YAMLError:
                    meta = {}
                body = raw[match.end() :]
            if not isinstance(meta, dict):
                meta = {}
            self._docs.append(CorpusDoc(path.stem, meta, body))
        self._token_sets = [keyword_set(doc.full_text) for doc in self._docs]

    @property
    def docs(self) -> list[CorpusDoc]:
        return list(self._docs)

    def _score(self, query: str, idx: int) -> float:
        q = keyword_set(query)
        if not q:
            return 0.0
        doc_tokens = self._token_sets[idx]
        overlap = len(q & doc_tokens)
        if not overlap:
            return 0.0
        coverage = overlap / len(q)
        title_tokens = keyword_set(self._docs[idx].title)
        title_bonus = len(q & title_tokens) / len(q) * 0.5
        # 长度归一，避免长文无脑占优
        length_penalty = 1.0 / (1.0 + len(doc_tokens) / 400.0)
        return coverage * 1.6 + title_bonus + length_penalty * 0.2

    async def search(
        self,
        query: str,
        top_k: int = 10,
        time_range: str | None = None,
        sites: list[str] | None = None,
    ) -> list[RawHit]:
        if not self._docs:
            raise ProviderError(self.name, "语料为空，检查 data/corpus 目录")
        scored = [(self._score(query, idx), idx) for idx in range(len(self._docs))]
        scored = [(s, idx) for s, idx in scored if s > 0.01]
        if not scored:
            return []
        scored.sort(reverse=True)

        hits: list[RawHit] = []
        for rank, (score, idx) in enumerate(scored[: max(top_k, self.top_k_default)], start=1):
            doc = self._docs[idx]
            if sites and not any(doc.url.find(site) >= 0 for site in sites):
                continue
            hits.append(
                RawHit(
                    provider=self.name,
                    raw_rank=rank,
                    title=doc.title,
                    url=doc.url,
                    snippet=_make_snippet(doc.content, query),
                    published_at=doc.published_at,
                    source_type=doc.source_type,
                    content_inline=doc.content,
                    extra={
                        "corpus_score": round(score, 4),
                        "author": doc.author,
                        # 演示语料自带可信度档位，模拟真实环境中的来源分层
                        "authority_tier": doc.tier,
                    },
                )
            )
        return hits

    async def close(self) -> None:
        return None


def _make_snippet(content: str, query: str, limit: int = 180) -> str:
    """截取包含查询词的片段，而不是固定取开头。"""
    flat = re.sub(r"\s+", " ", content).strip()
    if len(flat) <= limit:
        return flat
    q_tokens = sorted(keyword_set(query), key=len, reverse=True)[:5]
    for token in q_tokens:
        pos = flat.find(token)
        if pos > 0:
            start = max(0, pos - 40)
            return ("…" if start else "") + flat[start : start + limit].strip() + "…"
    return flat[:limit].strip() + "…"
