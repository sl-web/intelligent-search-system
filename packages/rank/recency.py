"""时效性衰减（方案 4.10）：rec = 0.5 ** (Δt / T_half)。"""

from __future__ import annotations

import math
from datetime import datetime, timezone


def recency_score(
    published_at: datetime | None,
    half_life_days: float,
    now: datetime | None = None,
) -> float:
    if published_at is None:
        return 0.5  # 时间缺失：中性分，卡片标注「时间未知」
    current = now or datetime.now(timezone.utc)
    if published_at.tzinfo is None:
        published_at = published_at.replace(tzinfo=timezone.utc)
    delta_days = (current - published_at).total_seconds() / 86400.0
    if delta_days < 0:
        delta_days = 0.0
    if half_life_days <= 0:
        return 0.5
    return float(0.5 ** (delta_days / half_life_days))


def recency_to_scale(score: float) -> float:
    """0~1 映射到 1~5 分，供精排维度使用。"""
    return round(1 + 4 * max(0.0, min(1.0, score)), 2)


def parse_time_range_label(time_range: str | None) -> float | None:
    """把接口的 time_range 转成天数上限，用于硬过滤。"""
    return {
        "day": 1,
        "week": 7,
        "month": 31,
        "year": 366,
        "all": None,
        None: None,
    }.get((time_range or "").lower(), None)


def is_stale(published_at: datetime | None, max_days: float, now: datetime | None = None) -> bool:
    days = parse_time_range_label(None)
    if days is not None or published_at is None:
        return False
    current = now or datetime.now(timezone.utc)
    if published_at.tzinfo is None:
        published_at = published_at.replace(tzinfo=timezone.utc)
    return (current - published_at).total_seconds() / 86400.0 > max_days


def humanize_age(published_at: datetime | None, now: datetime | None = None) -> str | None:
    if published_at is None:
        return None
    current = now or datetime.now(timezone.utc)
    if published_at.tzinfo is None:
        published_at = published_at.replace(tzinfo=timezone.utc)
    delta = (current - published_at).total_seconds()
    if delta < 0:
        return "刚刚"
    days = int(delta // 86400)
    if days == 0:
        hours = max(1, int(delta // 3600))
        return f"{hours} 小时前" if delta >= 3600 else "刚刚"
    if days < 30:
        return f"{days} 天前"
    if days < 365:
        return f"{days // 30} 个月前"
    return f"{days // 365} 年前"


def certainty_weight(score: float) -> float:
    return math.tanh(score)
