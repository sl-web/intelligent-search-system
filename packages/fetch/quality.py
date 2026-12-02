"""正文质量分与低质过滤（方案 4.5）。"""

from __future__ import annotations

import re
from datetime import datetime, timezone

from packages.core.config import FetchConfig
from packages.fetch.extract import Extracted

AD_MARKERS = ("广告", "点击购买", "扫码", "优惠券", "限时特惠", "sponsored", "advertisement")
PAYWALL_MARKERS = ("订阅后阅读", "付费阅读", "开通会员", "登录后查看全文")


def quality_score(
    extracted: Extracted, config: FetchConfig, *, now: datetime | None = None
) -> tuple[float, list[str]]:
    """返回 (0~1 质量分, 命中的低质原因)。分数直接用作品质分与过滤依据。"""
    reasons: list[str] = []
    text = extracted.content or ""
    chars = len(text)
    if chars < config.min_content_chars:
        return 0.0, ["content_too_short"]

    paragraphs = [p for p in text.split("\n\n") if len(p.strip()) >= 12]
    score = 0.0

    # 1. 长度（0~0.4）
    score += min(0.4, chars / 3000.0) if chars < 3000 else 0.4
    if chars < config.low_quality_chars:
        reasons.append("low_chars")

    # 2. 段落结构（0~0.25）
    if len(paragraphs) >= config.min_paragraphs:
        score += 0.25
    else:
        score += 0.25 * (len(paragraphs) / max(config.min_paragraphs, 1))
        reasons.append("few_paragraphs")

    # 3. 链接密度（0~0.2）
    if extracted.link_density <= config.max_link_density:
        score += 0.2
    else:
        reasons.append("high_link_density")

    # 4. 标点密度（0~0.1）：过低通常是代码页或列表页
    punctuation = len(re.findall(r"[，。！？；：,.!?;:]", text))
    density = punctuation / max(chars, 1)
    if density >= 0.005:
        score += 0.1
    else:
        reasons.append("low_punctuation")

    # 5. 广告 / 付费墙（扣分）
    ad_hits = sum(1 for marker in AD_MARKERS if marker in text)
    if ad_hits >= 3:
        score -= 0.1
        reasons.append("ad_heavy")
    if any(marker in text for marker in PAYWALL_MARKERS):
        score -= 0.05
        reasons.append("paywall")

    # 6. 有明确时间（0~0.05）
    if extracted.published_at is not None:
        score += 0.05

    return round(max(0.0, min(1.0, score)), 4), reasons


def should_drop(extracted: Extracted, config: FetchConfig) -> tuple[bool, str | None]:
    score, reasons = quality_score(extracted, config)
    if score <= 0.0:
        return True, reasons[0] if reasons else "low_quality"
    if extracted.chars < config.min_content_chars:
        return True, "content_too_short"
    return False, None


def derive_quality_from_snippet(snippet: str, config: FetchConfig) -> float:
    """抓取失败时只能用搜索摘要，给一个封顶的保守分。"""
    chars = len(snippet or "")
    if chars <= 0:
        return 0.1
    return round(min(0.35, chars / 600.0), 4)


def is_recent(published_at: datetime | None, max_days: float, now: datetime | None = None) -> bool:
    if published_at is None:
        return False
    current = now or datetime.now(timezone.utc)
    if published_at.tzinfo is None:
        published_at = published_at.replace(tzinfo=timezone.utc)
    return (current - published_at).total_seconds() / 86400.0 <= max_days
