"""离线评测指标（方案 8.2）。

judgments: {url: grade}，grade ∈ {0,1,2}
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _grade(judgments: dict[str, int], url: str) -> int:
    return int(judgments.get(url, 0))


def recall_at_k(ranked_urls: Sequence[str], judgments: dict[str, int], k: int = 20) -> float:
    relevant = {u for u, g in judgments.items() if g >= 1}
    if not relevant:
        return 0.0
    hit = {u for u in ranked_urls[:k] if u in relevant}
    return len(hit) / len(relevant)


def dcg(grades: Sequence[int], k: int = 5) -> float:
    total = 0.0
    for i, rel in enumerate(grades[:k], start=1):
        total += (2**rel - 1) / math.log2(i + 1)
    return total


def ndcg_at_k(ranked_urls: Sequence[str], judgments: dict[str, int], k: int = 5) -> float:
    grades = [_grade(judgments, u) for u in ranked_urls[:k]]
    ideal = sorted((g for g in judgments.values()), reverse=True)[:k]
    idcg = dcg(ideal, k)
    if idcg <= 0:
        return 0.0
    return dcg(grades, k) / idcg


def mrr_at_k(ranked_urls: Sequence[str], judgments: dict[str, int], k: int = 5) -> float:
    for i, url in enumerate(ranked_urls[:k], start=1):
        if _grade(judgments, url) >= 2:
            return 1.0 / i
    return 0.0


def relevance_rate_at_k(ranked_urls: Sequence[str], judgments: dict[str, int], k: int = 5) -> float:
    top = ranked_urls[:k]
    if not top:
        return 0.0
    return sum(1 for u in top if _grade(judgments, u) >= 1) / len(top)


def distinct_domains(urls: Sequence[str]) -> int:
    domains = set()
    for url in urls:
        host = url.split("://", 1)[-1].split("/", 1)[0]
        if host:
            domains.add(host)
    return len(domains)


def citation_accuracy(citations: Sequence[dict], sources: dict[int, str]) -> float:
    """粗略核对：引用段落是否能在对应来源原文中找到足够词面重叠。"""
    if not citations:
        return 1.0
    ok = 0
    for cite in citations:
        quote = str(cite.get("quote") or "")
        source = sources.get(int(cite.get("id", 0)), "")
        if not quote or not source:
            continue
        tokens = [t for t in quote[:80].replace("，", " ").split() if len(t) >= 2]
        if not tokens:
            ok += 1
            continue
        hit = sum(1 for t in tokens if t in source)
        if hit / len(tokens) >= 0.5:
            ok += 1
    return ok / len(citations)


def summarize_metrics(rows: Sequence[dict]) -> dict:
    if not rows:
        return {}
    keys = ["recall@20", "ndcg@5", "mrr@5", "relevance@5", "domains@5", "latency_ms", "degraded"]
    out = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        if not values:
            continue
        out[key] = round(sum(values) / len(values), 4)
    out["count"] = len(rows)
    return out
