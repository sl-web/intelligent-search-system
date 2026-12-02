"""URL 规范化、SimHash 与三层去重。"""

from __future__ import annotations

from datetime import datetime, timezone

from packages.core.config import DedupConfig
from packages.core.models import Candidate
from packages.rank.dedup import (
    Deduplicator,
    cosine,
    extract_domain,
    hamming,
    normalize_url,
    registrable_domain,
    simhash,
)

TRACKING = DedupConfig().tracking_params


def test_normalize_url_strips_tracking_and_fragment():
    url = "HTTPS://WWW.Example.com:443/a/b/?utm_source=x&id=7&fbclid=1#top"
    assert normalize_url(url, TRACKING) == "https://example.com/a/b?id=7"


def test_normalize_url_sorts_query_and_trims_slash():
    a = normalize_url("example.com/path/?b=2&a=1", TRACKING)
    b = normalize_url("http://example.com/path?a=1&b=2", TRACKING)
    assert a == b == "https://example.com/path?a=1&b=2"


def test_normalize_url_keeps_meaningful_query():
    url = "https://demo-zhihu.local/question/8827314?utm_medium=social"
    assert normalize_url(url, TRACKING) == "https://demo-zhihu.local/question/8827314"


def test_extract_and_registrable_domain():
    assert extract_domain("https://www.36kr.com/p/1") == "36kr.com"
    assert registrable_domain("news.sina.com.cn") == "sina.com.cn"
    assert registrable_domain("docs.python.org") == "python.org"


def test_simhash_near_duplicate_distance():
    text = "智能搜索系统采用多路召回与两阶段重排，先粗排再精排。" * 6
    same = text + "关注公众号领取资料。"
    other = "成都小微企业社保补贴标准为每人每年六千元，最长十二个月。"
    assert hamming(simhash(text), simhash(same)) <= 12
    assert hamming(simhash(text), simhash(other)) > 12


def _candidate(url: str, content: str, *, tier: str = "C", published: datetime | None = None):
    return Candidate(
        provider="test",
        raw_rank=1,
        title=content[:20],
        url=url,
        normalized_url=url,
        domain=extract_domain(url),
        content=content,
        published_at=published,
        authority_tier=tier,
    )


def test_dedup_by_url_keeps_first():
    dedup = Deduplicator(DedupConfig())
    cands = [_candidate("https://a.com/x", "内容一" * 30), _candidate("https://a.com/x", "内容二" * 30)]
    kept, dropped = dedup.run(cands)
    assert len(kept) == 1
    assert dropped[0].dropped_reason == "url_duplicate"


def test_dedup_prefers_more_authoritative_source():
    dedup = Deduplicator(DedupConfig())
    older = datetime(2026, 1, 1, tzinfo=timezone.utc)
    body = "混合检索把 BM25 与向量召回合并，使用 RRF 融合排名，再做重排。" * 4
    farm = _candidate("https://farm.local/a", body, tier="D")
    official = _candidate("https://docs.local/a", body, tier="A", published=older)
    kept, dropped = dedup.run([farm, official])
    assert len(kept) == 1
    assert kept[0].authority_tier == "A"
    assert dropped[0].authority_tier == "D"


def test_cosine_bounds():
    assert cosine([1, 0], [1, 0]) == 1.0
    assert cosine([1, 0], [0, 1]) == 0.0
    assert cosine([], [1]) == 0.0
