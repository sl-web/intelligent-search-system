"""中英混排分词（BM25 / 关键词覆盖 / hashing 向量共用）。

不引入 jieba：中文按「连续汉字串 → 二元组 + 单字」，英文/数字按词。
对检索场景够用，且完全确定性，便于单测与离线评测复现。
"""

from __future__ import annotations

import re
from functools import lru_cache

_CJK = r"\u4e00-\u9fa5"
_TOKEN_RE = re.compile(rf"([{_CJK}]+)|([A-Za-z][A-Za-z0-9+#.\-_]*)|(\d+(?:\.\d+)?%?)")

STOPWORDS_ZH = {
    "的", "了", "是", "在", "和", "与", "及", "或", "有", "没有", "我", "我们", "你", "你们",
    "他", "她", "它", "这", "那", "这个", "那个", "什么", "怎么", "如何", "哪些", "多少",
    "一下", "一些", "可以", "需要", "应该", "还是", "就是", "已经", "并且", "但是", "因为",
    "所以", "如果", "以及", "对于", "关于", "通过", "进行", "目前", "现在", "最近", "最新",
    "帮我", "请问", "有没有", "吗", "呢", "吧", "啊", "个", "把", "被", "让", "给", "对",
}
STOPWORDS_EN = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were",
    "be", "with", "by", "at", "from", "as", "that", "this", "it", "which", "what", "how",
    "vs", "versus", "best", "good", "can", "should", "i", "we", "you", "me", "my",
}

# 中文技术词 → 英文同义（方案 4.3 的规则扩展）
SYNONYMS = {
    "混合检索": ["hybrid retrieval", "hybrid search"],
    "重排": ["rerank", "re-ranking"],
    "召回": ["recall", "retrieval"],
    "向量": ["embedding", "vector"],
    "多智能体": ["multi-agent", "multi agent"],
    "智能体": ["agent"],
    "检索增强": ["rag", "retrieval augmented generation"],
    "知识库": ["knowledge base", "kb"],
    "提示词": ["prompt"],
    "微调": ["fine-tuning", "finetune"],
    "基准测试": ["benchmark"],
    "开源": ["open source", "open-source"],
    "社保补贴": ["social insurance subsidy"],
    "小微企业": ["small and micro enterprise", "sme"],
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


@lru_cache(maxsize=8192)
def tokenize(text: str) -> tuple[str, ...]:
    """返回去停用词后的 token 序列。中文输出单字 + 二元组。"""
    if not text:
        return ()
    lowered = text.lower()
    tokens: list[str] = []
    for cjk, latin, num in _TOKEN_RE.findall(lowered):
        if cjk:
            chars = [c for c in cjk if c not in STOPWORDS_ZH]
            tokens.extend(chars)
            for i in range(len(cjk) - 1):
                bigram = cjk[i : i + 2]
                if bigram not in STOPWORDS_ZH:
                    tokens.append(bigram)
        elif latin:
            word = latin.strip(".-_")
            if len(word) > 1 and word not in STOPWORDS_EN:
                tokens.append(word)
        elif num:
            tokens.append(num)
    return tuple(tokens)


def keyword_set(text: str) -> set[str]:
    """用于「关键词覆盖」与引用校验的词面集合：保留二元组与英文词，丢弃单字噪声。"""
    return {t for t in tokenize(text) if len(t) > 1}


def expand_synonyms(text: str) -> list[str]:
    extras: list[str] = []
    for zh, ens in SYNONYMS.items():
        if zh in text:
            extras.extend(ens)
    return extras


_QUOTED_RE = re.compile(r"[“\"「『《]([^”\"」』》]{2,40})[”\"」』》]")


def quoted_phrases(text: str) -> list[str]:
    return [m.strip() for m in _QUOTED_RE.findall(text or "") if m.strip()]


_CHATTER_PREFIX = re.compile(
    r"^(?:请问一下|请问|麻烦问一下|帮我查一下|帮我查|帮我看看|帮我|我想知道|想了解|想系统学习|有没有|能不能|可以帮我)+"
)


def strip_chatter(text: str) -> str:
    cleaned = _CHATTER_PREFIX.sub("", (text or "").strip())
    cleaned = re.sub(r"[?？!！。]+$", "", cleaned).strip()
    return cleaned or (text or "").strip()
