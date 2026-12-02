"""融合、粗排、时效、MMR 与评分合成。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from packages.core.config import RankingConfig
from packages.core.models import Candidate, RawHit
from packages.rank.coarse import coarse_rank, keyword_coverage
from packages.rank.fusion import fuse_rrf
from packages.rank.mmr import diversify, select_diverse
from packages.rank.recency import humanize_age, recency_score
from packages.rank.rerank import combine_final, compute_penalties
from packages.core.models import ScoreDetail


def _hit(provider: str, url: str, rank: int, title: str = "", snippet: str = "") -> RawHit:
    return RawHit(provider=provider, raw_rank=rank, title=title or url, url=url, snippet=snippet)


def test_rrf_rewards_multi_source_hits():
    a = [_hit("p1", "https://a.com/1", 1), _hit("p1", "https://a.com/2", 2)]
    b = [_hit("p2", "https://a.com/2", 1), _hit("p2", "https://a.com/3", 2)]
    merged = fuse_rrf([(1.0, a), (1.0, b)], k=60)
    by_url = {c.normalized_url: c for c in merged}
    # 两路都命中的 a.com/2 应该拿到最高 RRF 分
    assert merged[0].normalized_url == "https://a.com/2"
    assert by_url["https://a.com/2"].rrf_score > by_url["https://a.com/1"].rrf_score


def test_rrf_merges_duplicates_into_one_candidate():
    a = [_hit("p1", "https://a.com/1?utm_source=x", 1)]
    b = [_hit("p2", "https://a.com/1", 1)]
    merged = fuse_rrf([(1.0, a), (0.5, b)], k=60)
    assert len(merged) == 1
    assert merged[0].provider == "p1+p2"


def test_recency_half_life():
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    assert recency_score(None, 7) == 0.5
    assert recency_score(now - timedelta(days=7), 7, now) == 0.5
    assert recency_score(now - timedelta(days=14), 7, now) < 0.3
    assert recency_score(now, 7, now) > 0.99


def test_humanize_age():
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    assert humanize_age(None) is None
    assert humanize_age(now - timedelta(days=2), now) == "2 天前"
    assert humanize_age(now - timedelta(days=40), now).endswith("个月前")


def test_keyword_coverage_prefers_matching_title():
    hit = keyword_coverage("LangGraph 生产环境", "LangGraph 生产环境实践", "")
    miss = keyword_coverage("LangGraph 生产环境", "成都社保补贴", "")
    assert hit > 0.5
    assert miss == 0.0


def test_mmr_limits_same_domain():
    config = RankingConfig(max_per_domain=2, min_source_types=1)
    cands = [
        Candidate(
            provider="t", raw_rank=i, title=f"t{i}", url=f"https://same.com/{i}",
            normalized_url=f"https://same.com/{i}", domain="same.com",
            source_type="web", final_score=0.9 - i * 0.01,
        )
        for i in range(4)
    ]
    selected = select_diverse(cands, k=4, config=config, query_type="fact")
    assert len(selected) == 2  # 同一主域名最多 2 条


def test_mmr_keeps_more_results_when_pool_is_single_type():
    config = RankingConfig(max_per_domain=5, min_source_types=2)
    cands = [
        Candidate(
            provider="t", raw_rank=i, title=f"t{i}", url=f"https://m{i}.com/a",
            normalized_url=f"https://m{i}.com/a", domain=f"m{i}.com",
            source_type="media", final_score=0.8 - i * 0.01,
        )
        for i in range(4)
    ]
    selected = select_diverse(cands, k=4, config=config, query_type="latest")
    assert len(selected) == 4  # 池子里只有一种来源类型时不做裁剪


def test_diversify_assigns_unified_score():
    config = RankingConfig()
    cands = [
        Candidate(
            provider="t", raw_rank=1, title="a", url="https://a.com/1", normalized_url="https://a.com/1",
            domain="a.com", source_type="official", final_score=0.8, semantic=0.7,
            kw_coverage=0.6, authority_score=0.9, recency_score=0.8, quality_score=0.7,
        )
    ]
    selected = diversify(cands, k=3, config=config, query_type="fact")
    assert 0 <= selected[0].score_detail.unified <= 1


def test_penalties_for_offtopic_and_paywall():
    config = RankingConfig()
    cand = Candidate(
        provider="t", raw_rank=1, title="无关", url="https://x.com/1", normalized_url="https://x.com/1",
        domain="x.com", content="本文为付费阅读内容，订阅后阅读全文", kw_coverage=0.0, semantic=0.05,
        authority_tier="B",
    )
    penalties = compute_penalties(cand, "fact", config)
    assert "paywall" in penalties
    assert "offtopic" in penalties


def test_combine_final_is_bounded():
    config = RankingConfig()
    detail = ScoreDetail(relevance=5, density=5, credibility=5, recency=5)
    assert combine_final(detail, {}, config.weights_for("compare")) == 1.0
    detail2 = ScoreDetail(relevance=1, density=1, credibility=1, recency=1)
    assert combine_final(detail2, {"spam": 0.3}, config.weights_for("compare")) == 0.0


def test_coarse_rank_normalizes_scores():
    config = RankingConfig()
    from packages.rank.authority import AuthorityResolver

    resolver = AuthorityResolver(
        {"tiers": {"A": 0.9, "B": 0.8, "C": 0.55, "D": 0.2}, "domain_rules": {"a.com": "A"}}
    )
    cands = [
        Candidate(
            provider="t", raw_rank=1, title="LangGraph 生产环境", url="https://a.com/1",
            normalized_url="https://a.com/1", domain="a.com",
            content="LangGraph 生产环境的持久化与人工审批", embedding=[1.0, 0.0],
        ),
        Candidate(
            provider="t", raw_rank=2, title="社保补贴", url="https://b.com/2",
            normalized_url="https://b.com/2", domain="b.com",
            content="成都小微企业社保补贴标准", embedding=[0.0, 1.0],
        ),
    ]
    ranked = coarse_rank(
        cands, query="LangGraph 生产环境", query_embedding=[1.0, 0.0],
        authority=resolver, config=config, query_type="fact",
    )
    assert ranked[0].domain == "a.com"
    assert ranked[0].authority_tier == "A"
    assert all(0 <= c.coarse_score <= 1.6 for c in ranked)
