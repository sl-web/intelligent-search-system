"""粗排（方案 4.7）：候选集内 BM25 + 向量相似度 + 来源先验，快速收敛到 20 条。"""

from __future__ import annotations

from collections.abc import Sequence

from packages.core.config import RankingConfig
from packages.core.models import Candidate
from packages.rank.authority import AuthorityResolver
from packages.rank.bm25 import BM25, min_max_normalize
from packages.rank.dedup import cosine
from packages.rank.recency import recency_score
from packages.rank.tokenize import keyword_set


def keyword_coverage(query: str, title: str, content: str) -> float:
    q = keyword_set(query)
    if not q:
        return 0.0
    doc = keyword_set(f"{title} {content[:2000]}")
    if not doc:
        return 0.0
    return len(q & doc) / len(q)


def coarse_rank(
    candidates: Sequence[Candidate],
    *,
    query: str,
    query_embedding: Sequence[float],
    authority: AuthorityResolver,
    config: RankingConfig,
    query_type: str,
) -> list[Candidate]:
    if not candidates:
        return []

    corpus = [f"{c.title} {c.title} {c.content[:3000] or c.snippet}" for c in candidates]
    bm25_scores = BM25(corpus).scores(query)
    bm25_norm = min_max_normalize(bm25_scores)

    half_life = config.half_life_for(query_type)
    vw = config.coarse_weights.get("vector", 0.35)
    bw = config.coarse_weights.get("bm25", 0.45)
    sw = config.coarse_weights.get("source", 0.20)

    for idx, cand in enumerate(candidates):
        cand.semantic = cosine(query_embedding, cand.embedding) if cand.embedding else 0.0
        cand.kw_coverage = keyword_coverage(query, cand.title, cand.content or cand.snippet)
        cand.recency_score = recency_score(cand.published_at, half_life)
        if cand.declared_tier:
            tier = cand.declared_tier
            auth_score = authority.score_for_tier(tier)
        else:
            tier, auth_score = authority.score_of(cand.url, cand.domain)
        cand.authority_tier = tier
        cand.authority_score = auth_score
        prior = authority.source_prior(tier)
        cand.coarse_score = round(
            bw * bm25_norm[idx] + vw * cand.semantic + sw * prior, 6
        )
        cand.score_detail.components.update(
            {
                "bm25": round(bm25_scores[idx], 4),
                "bm25_norm": round(bm25_norm[idx], 4),
                "vector": round(cand.semantic, 4),
                "kw": round(cand.kw_coverage, 4),
                "rec": round(cand.recency_score, 4),
                "source_prior": round(prior, 4),
                "rrf": round(cand.rrf_score, 6),
            }
        )

    ranked = sorted(candidates, key=lambda c: c.coarse_score, reverse=True)
    return ranked[: max(config.coarse_top_n, 1)]
