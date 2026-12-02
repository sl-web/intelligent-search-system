"""正文抽取（方案 4.5）。

优先 trafilatura（若已安装），否则退到 stdlib 的段落聚合抽取器：
按 <p>/<li>/<h*>/<pre>/<blockquote> 归集正文块，统计锚文本占比用于质量判断。
不引入 lxml，保证零系统依赖也能跑。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser

try:  # 可选增强
    import trafilatura  # type: ignore
except Exception:  # noqa: BLE001
    trafilatura = None

BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "pre", "blockquote", "td", "dd"}
SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "form", "nav", "footer", "aside"}
_DATE_PATTERNS = [
    re.compile(r"(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})"),
    re.compile(r"(20\d{2})[-/](\d{1,2})"),
]


@dataclass
class Extracted:
    title: str = ""
    content: str = ""
    author: str = ""
    published_at: datetime | None = None
    link_density: float = 0.0
    block_count: int = 0
    chars: int = 0
    method: str = "stdlib"
    meta: dict = field(default_factory=dict)


class _ArticleParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.blocks: list[str] = []
        self.anchor_chars = 0
        self.total_chars = 0
        self.meta: dict[str, str] = {}
        self._skip_depth = 0
        self._in_title = False
        self._in_anchor = 0
        self._buffer: list[str] = []
        self._buffer_tag: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = {k.lower(): (v or "") for k, v in attrs}
        if tag == "meta":
            key = (attr.get("property") or attr.get("name") or "").lower()
            content = attr.get("content", "")
            if key and content:
                self.meta.setdefault(key, content)
            return
        if tag == "title":
            self._in_title = True
            return
        if tag in SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag == "a":
            self._in_anchor += 1
        if tag == "time" and not self.meta.get("article:published_time"):
            if attr.get("datetime"):
                self.meta.setdefault("article:published_time", attr["datetime"])
        if tag in BLOCK_TAGS and self._skip_depth == 0:
            self._flush()
            self._buffer_tag = tag
            self._buffer = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
            return
        if tag in SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag == "a":
            self._in_anchor = max(0, self._in_anchor - 1)
        if tag in BLOCK_TAGS and self._skip_depth == 0:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._skip_depth:
            return
        text = data.strip()
        if not text:
            return
        self.total_chars += len(text)
        if self._in_anchor:
            self.anchor_chars += len(text)
        self._buffer.append(text)

    def _flush(self) -> None:
        if self._buffer:
            block = " ".join(self._buffer).strip()
            if block:
                self.blocks.append(block)
        self._buffer = []
        self._buffer_tag = None

    def close(self) -> None:
        self._flush()
        super().close()


def _parse_date(text: str) -> datetime | None:
    for pattern in _DATE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        groups = [int(g) for g in match.groups()]
        year, month = groups[0], groups[1]
        day = groups[2] if len(groups) > 2 else 1
        try:
            return datetime(year, month, day, tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _normalize_blocks(blocks: list[str]) -> str:
    cleaned: list[str] = []
    seen: set[str] = set()
    for block in blocks:
        block = re.sub(r"\s+", " ", unescape(block)).strip()
        if len(block) < 2:
            continue
        if block in seen:
            continue
        seen.add(block)
        cleaned.append(block)
    return "\n\n".join(cleaned)


def extract_from_html(html_text: str, url: str = "") -> Extracted:
    if not html_text:
        return Extracted()

    parser = _ArticleParser()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:  # noqa: BLE001 - 破损 HTML 也要尽力抽取
        pass

    content = _normalize_blocks(parser.blocks)
    title = " ".join(parser.title_parts).strip() or parser.meta.get("og:title", "")
    density = (parser.anchor_chars / parser.total_chars) if parser.total_chars else 0.0
    published_raw = (
        parser.meta.get("article:published_time")
        or parser.meta.get("publishdate")
        or parser.meta.get("pubdate")
        or parser.meta.get("og:release_date")
        or parser.meta.get("date")
        or ""
    )
    published = _parse_date(published_raw) or _parse_date(content[:600])
    author = parser.meta.get("author") or parser.meta.get("article:author") or ""

    extracted = Extracted(
        title=re.sub(r"\s+", " ", title).strip(),
        content=content,
        author=author.strip(),
        published_at=published,
        link_density=round(density, 4),
        block_count=len(parser.blocks),
        chars=len(content),
        method="stdlib",
        meta={k: v for k, v in parser.meta.items() if k in ("description", "og:description")},
    )

    # trafilatura 在正文识别上更强，若可用则优先采用它的正文与标题
    if trafilatura is not None and html_text:
        try:
            better = trafilatura.extract(
                html_text,
                include_comments=False,
                include_tables=True,
                favor_recall=True,
                url=url or None,
            )
            if better and len(better) > len(extracted.content) * 0.9:
                extracted.content = better.strip()
                extracted.chars = len(extracted.content)
                extracted.method = "trafilatura"
                if not extracted.title:
                    extracted.title = (trafilatura.extract_metadata(html_text).title or "") if hasattr(
                        trafilatura, "extract_metadata"
                    ) else ""
        except Exception:  # noqa: BLE001
            pass

    return extracted
