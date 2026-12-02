"""三层去重（方案 4.6）：URL 规范化 → SimHash 内容指纹 → 语义向量。

从便宜到昂贵依次执行；任何一层删掉的候选都写入 dropped_reason，落库后可回放。
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from packages.core.config import DedupConfig
from packages.core.models import Candidate
from packages.rank.tokenize import tokenize

DEFAULT_PORTS = {"http": 80, "https": 443}
DEFAULT_TRACKING_PARAMS = (
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "spm", "from", "ref", "share_token",
)


def normalize_url(url: str, tracking_params: Sequence[str] | None = None) -> str:
    url = (url or "").strip()
    if not url:
        return ""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "https://" + url
    try:
        parsed = urlparse(url)
    except ValueError:
        return url
    scheme = (parsed.scheme or "https").lower()
    # http 与 https 指向同一页面，去重键统一按 https 处理（展示 URL 仍用原值）
    if scheme in ("http", "https"):
        scheme = "https"
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = parsed.port
    netloc = host if port in (None, DEFAULT_PORTS.get(scheme)) else f"{host}:{port}"
    path = re.sub(r"/+", "/", parsed.path or "/")
    if path != "/":
        path = path.rstrip("/")
    drop = {p.lower() for p in (tracking_params or DEFAULT_TRACKING_PARAMS)}
    query_pairs = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=False) if k.lower() not in drop
    ]
    query_pairs.sort()
    query = urlencode(query_pairs)
    return urlunparse((scheme, netloc, path, "", query, ""))


def extract_domain(url: str) -> str:
    try:
        host = (urlparse(url if "://" in url else "https://" + url).hostname or "").lower()
    except ValueError:
        return ""
    if host.startswith("www."):
        host = host[4:]
    return host


def registrable_domain(domain: str) -> str:
    """粗粒度主域名：用于「同一主域名最多 2 条」配额。"""
    parts = [p for p in (domain or "").split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    two_level_suffixes = {"com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn", "co.uk", "ac.cn"}
    if ".".join(parts[-2:]) in two_level_suffixes:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _hash64(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def simhash(text: str, bits: int = 64) -> int:
    tokens = tokenize(text or "")
    if not tokens:
        return 0
    counter = Counter(tokens)
    vector = [0.0] * bits
    for token, freq in counter.items():
        weight = 1.0 + math.log(1 + freq)
        h = _hash64(token)
        for i in range(bits):
            vector[i] += weight if (h >> i) & 1 else -weight
    out = 0
    for i in range(bits):
        if vector[i] > 0:
            out |= 1 << i
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def _authority_rank(candidate: Candidate) -> tuple[int, float]:
    # 保留更权威的一条：档位靠前优先，其次发布时间更早
    tier_order = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
    ts = candidate.published_at.timestamp() if candidate.published_at else float("inf")
    return (tier_order.get(candidate.authority_tier, 9), ts)


class Deduplicator:
    def __init__(self, config: DedupConfig) -> None:
        self._config = config

    def dedup_by_url(self, candidates: list[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
        kept: list[Candidate] = []
        dropped: list[Candidate] = []
        seen: dict[str, Candidate] = {}
        for cand in candidates:
            cand.normalized_url = cand.normalized_url or normalize_url(
                cand.url, self._config.tracking_params
            )
            cand.domain = cand.domain or extract_domain(cand.url)
            if not cand.normalized_url:
                cand.dropped_reason = "url_invalid"
                dropped.append(cand)
                continue
            existing = seen.get(cand.normalized_url)
            if existing is None:
                seen[cand.normalized_url] = cand
                kept.append(cand)
            else:
                # 同一 URL 多路命中：保留先到达者，但累加 RRF 贡献由融合阶段处理
                cand.dropped_reason = "url_duplicate"
                dropped.append(cand)
        return kept, dropped

    def dedup_by_content(
        self, candidates: list[Candidate]
    ) -> tuple[list[Candidate], list[Candidate]]:
        kept: list[Candidate] = []
        dropped: list[Candidate] = []
        threshold = self._config.simhash_hamming_threshold
        for cand in candidates:
            text = cand.embed_text
            if not text:
                kept.append(cand)
                continue
            cand.simhash = simhash(text)
            duplicate_index = None
            for idx, existing in enumerate(kept):
                if existing.simhash is None or not text:
                    continue
                if hamming(existing.simhash, cand.simhash) <= threshold:
                    duplicate_index = idx
                    break
            if duplicate_index is None:
                kept.append(cand)
                continue
            winner_new = _authority_rank(cand) < _authority_rank(kept[duplicate_index])
            if winner_new:
                loser = kept[duplicate_index]
                loser.dropped_reason = "near_duplicate"
                kept[duplicate_index] = cand
                dropped.append(loser)
            else:
                cand.dropped_reason = "near_duplicate"
                dropped.append(cand)
        return kept, dropped

    def dedup_semantic(
        self, candidates: list[Candidate]
    ) -> tuple[list[Candidate], list[Candidate]]:
        kept: list[Candidate] = []
        dropped: list[Candidate] = []
        threshold = self._config.semantic_similarity_threshold
        for cand in candidates:
            if not cand.embedding:
                kept.append(cand)
                continue
            duplicate_index = None
            for idx, existing in enumerate(kept):
                if not existing.embedding:
                    continue
                if cosine(existing.embedding, cand.embedding) >= threshold:
                    duplicate_index = idx
                    break
            if duplicate_index is None:
                kept.append(cand)
                continue
            winner_new = _authority_rank(cand) < _authority_rank(kept[duplicate_index])
            if winner_new:
                loser = kept[duplicate_index]
                loser.dropped_reason = "semantic_duplicate"
                kept[duplicate_index] = cand
                dropped.append(loser)
            else:
                cand.dropped_reason = "semantic_duplicate"
                dropped.append(cand)
        return kept, dropped

    def run(self, candidates: list[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
        kept, dropped_url = self.dedup_by_url(candidates)
        kept, dropped_hash = self.dedup_by_content(kept)
        kept, dropped_sem = self.dedup_semantic(kept)
        return kept, [*dropped_url, *dropped_hash, *dropped_sem]
