"""多样性选择（方案 4.8）：MMR + 单域名配额 + 来源类型约束。

MMR = argmax[ λ·rel(d) - (1-λ)·max sim(d, S) ]
约束无法满足时宁可少返回一条，也不凑数。
"""

from __future__ import annotations

from collections.abc import Sequence

from packages.core.config import RankingConfig
from packages.core.models import Candidate
from packages.rank.dedup import cosine, registrable_domain


def _similarity(a: Candidate, b: Candidate) -> float:
    if a.embedding and b.embedding:
        return cosine(a.embedding, b.embedding)
    return 0.0


def select_diverse(
    candidates: Sequence[Candidate],
    *,
    k: int,
    config: RankingConfig,
    query_type: str,
) -> list[Candidate]:
    if k <= 0 or not candidates:
        return []

    lam = config.mmr_lambda_for(query_type)
    pool = list(candidates)
    pool_types = {c.source_type for c in pool}
    selected: list[Candidate] = []
    domain_count: dict[str, int] = {}
    used_types: set[str] = set()
    need_types = max(1, config.min_source_types)

    while pool and len(selected) < k:
        best_idx = -1
        best_value = float("-inf")
        for idx, cand in enumerate(pool):
            main_domain = registrable_domain(cand.domain)
            if domain_count.get(main_domain, 0) >= config.max_per_domain:
                continue
            max_sim = max((_similarity(cand, s) for s in selected), default=0.0)
            value = lam * cand.final_score - (1 - lam) * max_sim
            # 来源类型尚未覆盖时给一点微小加成，帮助满足结构多样性
            if len(used_types) < need_types and cand.source_type not in used_types:
                value += 0.02
            if value > best_value:
                best_value = value
                best_idx = idx
        if best_idx < 0:
            break
        chosen = pool.pop(best_idx)
        chosen.score_detail.components["div"] = round(
            1.0 - max((_similarity(chosen, s) for s in selected), default=0.0), 4
        )
        chosen.is_selected = True
        selected.append(chosen)
        main_domain = registrable_domain(chosen.domain)
        domain_count[main_domain] = domain_count.get(main_domain, 0) + 1
        used_types.add(chosen.source_type)

    # 来源类型不足：只有在「池子里本来就有别的类型」时才裁剪。
    # 如果候选池本身只有一种类型（例如全是媒体），强行裁剪只会让用户少拿结果。
    if (
        len(pool_types) >= need_types
        and k >= 2
        and len(selected) >= 2
        and len(used_types) < need_types
    ):
        seen: set[str] = set()
        trimmed: list[Candidate] = []
        for cand in selected:
            if cand.source_type in seen:
                cand.is_selected = False
                continue
            seen.add(cand.source_type)
            trimmed.append(cand)
        selected = trimmed

    return selected


def apply_unified_score(selected: Sequence[Candidate], config: RankingConfig) -> None:
    """方案 4.10 的统一评分：S = 0.35sem + 0.20kw + 0.15auth + 0.15rec + 0.10qual + 0.05div - P"""
    w = config.unified_weights
    for cand in selected:
        detail = cand.score_detail
        div = detail.components.get("div", 0.5)
        stress = (
            w.get("sem", 0.35) * cand.semantic
            + w.get("kw", 0.20) * cand.kw_coverage
            + w.get("auth", 0.15) * cand.authority_score
            + w.get("rec", 0.15) * cand.recency_score
            + w.get("qual", 0.10) * cand.quality_score
            + w.get("div", 0.05) * div
            - sum(detail.penalties.values())
        )
        detail.unified = round(max(0.0, min(1.0, stress)), 4)
        detail.components.update(
            {
                "sem": round(cand.semantic, 4),
                "kw": round(cand.kw_coverage, 4),
                "auth": round(cand.authority_score, 4),
                "rec": round(cand.recency_score, 4),
                "qual": round(cand.quality_score, 4),
            }
        )


def diversify(
    candidates: Sequence[Candidate],
    *,
    k: int,
    config: RankingConfig,
    query_type: str,
) -> list[Candidate]:
    selected = select_diverse(candidates, k=k, config=config, query_type=query_type)
    apply_unified_score(selected, config)
    return selected
