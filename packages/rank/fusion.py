"""RRF 多路融合（方案 4.4）。

RRF(d) = Σ_i w_i / (k + rank_i(d))
只依赖排名，不需要把不同源的原始分数校准到同一量纲。
同一 URL 被多路命中时累加贡献，这正是 RRF 的价值所在。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from packages.core.models import Candidate, RawHit, utcnow
from packages.rank.dedup import DEFAULT_TRACKING_PARAMS, extract_domain, normalize_url


def fuse_rrf(
    ranked_lists: Iterable[tuple[float, list[RawHit]]],
    *,
    k: int = 60,
    tracking_params: list[str] | None = None,
) -> list[Candidate]:
    """ranked_lists: [(w_i, hits_i)]，hits 内顺序即该路排名。"""
    merged: dict[str, Candidate] = {}
    rrf_scores: dict[str, float] = defaultdict(float)
    hit_lists: dict[str, set[str]] = defaultdict(set)

    for weight, hits in ranked_lists:
        for position, hit in enumerate(hits, start=1):
            key = normalize_url(hit.url, tracking_params or DEFAULT_TRACKING_PARAMS)
            if not key:
                continue
            rank = hit.raw_rank or position
            rrf_scores[key] += weight / (k + rank)
            hit_lists[key].add(hit.provider)
            existing = merged.get(key)
            if existing is None:
                created = Candidate(
                    provider=hit.provider,
                    raw_rank=rank,
                    title=hit.title.strip(),
                    url=hit.url,
                    normalized_url=key,
                    domain=extract_domain(hit.url),
                    snippet=hit.snippet.strip(),
                    content=(hit.content_inline or "").strip(),
                    published_at=hit.published_at,
                    source_type=hit.source_type,
                    content_hash="",
                    fetch_status="inline" if hit.content_inline else "pending",
                    query_spec=hit.extra.get("query_spec", ""),
                    query_weight=weight,
                    declared_tier=hit.extra.get("authority_tier"),
                )
                merged[key] = created
            else:
                # 合并多路元数据：优先有正文的一路，其次更长的摘要
                if hit.content_inline and not existing.content:
                    existing.content = hit.content_inline
                    existing.fetch_status = "inline"
                if len(hit.snippet) > len(existing.snippet):
                    existing.snippet = hit.snippet.strip()
                if hit.published_at and (
                    existing.published_at is None or hit.published_at < existing.published_at
                ):
                    existing.published_at = hit.published_at
                if not existing.title and hit.title:
                    existing.title = hit.title.strip()
                if existing.source_type == "web" and hit.source_type != "web":
                    existing.source_type = hit.source_type

    candidates: list[Candidate] = []
    for key, cand in merged.items():
        cand.rrf_score = round(rrf_scores[key], 6)
        cand.provider = "+".join(sorted(hit_lists[key]))
        if cand.published_at and cand.published_at > utcnow():
            cand.published_at = utcnow()
        candidates.append(cand)
    candidates.sort(key=lambda c: c.rrf_score, reverse=True)
    return candidates
