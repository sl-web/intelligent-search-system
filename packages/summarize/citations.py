"""引用校验（方案 7.7）：拦截「编号存在但内容对不上」。

三步：编号是否存在 → 词面重叠是否达标 → 关键实体与数字是否一致。
校验失败的句子直接删除；删完不足以表达结论时整体降级为列表模式。
"""

from __future__ import annotations

import re

CITATION_PATTERN = re.compile(r"\[(\d{1,2})\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?\n])")
_TOKEN_RE = re.compile(r"[\u4e00-\u9fa5]{2,4}|[A-Za-z][A-Za-z0-9+#.\-]{1,}|[0-9]+(?:\.[0-9]+)?%?")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")

# 摘要里常见的连接性表述，不参与重叠率分子
_STOP_PHRASES = ("现有资料", "综合来看", "需要注意", "总体而言", "此外", "同时")


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text) if t not in _STOP_PHRASES]


def has_overlap(sentence: str, source: str, threshold: float = 0.35) -> bool:
    tokens = _tokens(sentence)
    if not tokens:
        return False
    source_lower = source.lower()
    hit = sum(1 for token in tokens if token.lower() in source_lower)
    return hit / len(tokens) >= threshold


def numbers_consistent(sentence: str, source: str) -> bool:
    """摘要里出现的数字必须能在原文找到，避免模型编造金额与日期。

    先剥掉 [n] 引用标记，否则引用编号本身会被当成「数字」参与校验。
    """
    numbers = _NUMBER_RE.findall(CITATION_PATTERN.sub("", sentence))
    if not numbers:
        return True
    return all(num in source for num in numbers)


def validate_citations(
    answer: str, citations: dict[int, str], *, threshold: float = 0.35
) -> tuple[str, list[str]]:
    problems: list[str] = []
    kept: list[str] = []

    for sentence in _SENTENCE_SPLIT.split(answer or ""):
        raw = sentence.strip()
        if not raw:
            continue
        ids = [int(x) for x in CITATION_PATTERN.findall(raw)]
        if not ids:
            problems.append(f"缺少引用：{raw[:30]}")
            continue
        missing = [i for i in ids if i not in citations]
        if missing:
            problems.append(f"引用编号不存在：{missing}")
            continue
        source_text = " ".join(citations[i] for i in ids)
        if not has_overlap(raw, source_text, threshold):
            problems.append(f"引用支撑不足：{raw[:30]}")
            continue
        if not numbers_consistent(raw, source_text):
            problems.append(f"数字与原文不一致：{raw[:30]}")
            continue
        kept.append(raw)

    return "".join(kept), problems


def strip_citation_marks(text: str) -> str:
    return CITATION_PATTERN.sub("", text).strip()
