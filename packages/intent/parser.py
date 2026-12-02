"""意图解析（方案 4.2）：把隐含约束显式化，而不是改写 query。

优先用 LLM（JSON 模式）；无 Key 或解析失败时用规则版，
两者输出同一套 SearchIntent，下游不感知差异。
"""

from __future__ import annotations

import json
import re

from packages.core.cache import Cache
from packages.core.models import QueryType, SearchIntent
from packages.llm.client import LLMClient, LLMError
from packages.llm.prompts import INTENT_PROMPT
from packages.rank.tokenize import normalize, quoted_phrases, strip_chatter

_TYPE_RULES: list[tuple[QueryType, tuple[str, ...]]] = [
    (QueryType.COMPARE, ("对比", "比较", "区别", "差异", "哪个更", " vs ", "vs.", "还是", "优劣")),
    (QueryType.LATEST, ("最新", "最近", "近期", "新功能", "今年", "上个月", "本周", "发布")),
    (QueryType.HOWTO, ("怎么", "如何", "步骤", "教程", "搭建", "配置", "部署", "实现")),
    (QueryType.RECOMMEND, ("推荐", "有哪些", "学习资料", "入门", "书单", "资料", "值得")),
    (QueryType.NAVIGATE, ("官网", "下载", "登录", "文档地址", "入口")),
    (QueryType.FACT, ("是否", "是不是", "有没有", "多少", "什么时候", "完成", "融资")),
]

_TIME_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("last_week", ("这周", "本周", "最近一周", "近一周")),
    ("last_month", ("最近", "近期", "上个月", "一个月内", "这个月")),
    ("last_6_months", ("半年", "最近半年", "近半年", "近几个月")),
    ("last_year", ("今年", "今年内", "本年度", "近一年")),
]

_SITE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("zhihu.com", ("知乎",)),
    ("github.com", ("github", "开源仓库")),
    ("36kr.com", ("36氪", "36kr")),
    ("arxiv.org", ("论文", "paper", "arxiv")),
    ("docs.python.org", ("python 官方文档",)),
    ("langchain-ai.github.io", ("langgraph",)),
    ("gov.cn", ("政策", "政府", "官方通知", "红头文件")),
    ("infoq.cn", ("infoq",)),
]

_CONSTRAINT_WORDS = (
    "开源", "可私有化", "私有化部署", "免费", "国内", "中文", "离线", "生产环境",
    "小微企业", "补贴", "权威", "官方原文", "不要广告",
)

_ENTITY_SPLIT = re.compile(r"(?:和|与|、|/|,|，|\bvs\b|\bversus\b|对比|比较|哪个)")

_LATIN_ENTITY = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-]{1,24}")


def _detect_type(query: str) -> tuple[QueryType, float]:
    lowered = f" {query.lower()} "
    for qtype, keywords in _TYPE_RULES:
        if any(kw in lowered for kw in keywords):
            return qtype, 0.82
    if re.search(r"\b(vs|versus)\b", lowered):
        return QueryType.COMPARE, 0.8
    return QueryType.FACT, 0.6


def _detect_entities(query: str) -> list[str]:
    entities: list[str] = list(quoted_phrases(query))
    for chunk in _ENTITY_SPLIT.split(query):
        chunk = chunk.strip(" 的了？?，,。")
        if not chunk or len(chunk) > 40:
            continue
        latin = _LATIN_ENTITY.findall(chunk)
        if latin:
            entities.extend(latin)
        # 纯中文短名词短语：取 2~8 字且不含疑问词
        if not latin and 2 <= len(chunk) <= 8 and not re.search(r"[怎么如何哪些什吗呢]", chunk):
            entities.append(chunk)
    seen: set[str] = set()
    result: list[str] = []
    for entity in entities:
        key = entity.lower()
        if key in seen or len(entity) < 2:
            continue
        seen.add(key)
        result.append(entity)
    return result[:6]


def rule_based_intent(query: str) -> SearchIntent:
    qtype, confidence = _detect_type(query)
    time_range = None
    for label, keywords in _TIME_RULES:
        if any(kw in query for kw in keywords):
            time_range = label
            break
    if qtype == QueryType.LATEST and time_range is None:
        time_range = "last_month"
    sites: list[str] = []
    for domain, keywords in _SITE_RULES:
        if any(kw.lower() in query.lower() for kw in keywords):
            sites.append(domain)
    constraints = [word for word in _CONSTRAINT_WORDS if word in query]
    entities = _detect_entities(query)

    return SearchIntent(
        query=strip_chatter(query),
        query_type=qtype,
        entities=entities,
        time_range=time_range,
        site_preference=sites,
        language="zh" if re.search(r"[\u4e00-\u9fa5]", query) else "en",
        constraints=constraints,
        confidence=confidence if entities or qtype != QueryType.FACT else 0.55,
        source="rule",
    )


class IntentParser:
    def __init__(self, llm: LLMClient, cache: Cache, cache_ttl: int = 86400) -> None:
        self._llm = llm
        self._cache = cache
        self._ttl = cache_ttl

    async def parse(self, query: str, *, overrides: dict | None = None) -> tuple[SearchIntent, bool]:
        """返回 (意图, 是否缓存命中)。"""
        key = f"intent:v1:{normalize(query)}"
        cached = await self._cache.get_json(key)
        cache_hit = False
        if cached:
            try:
                intent = SearchIntent.model_validate(cached)
                cache_hit = True
            except Exception:  # noqa: BLE001
                intent = rule_based_intent(query)
        else:
            intent = rule_based_intent(query)
            if self._llm.available:
                intent = await self._llm_intent(query, fallback=intent)
            await self._cache.set_json(key, intent.model_dump(mode="json"), self._ttl)

        if overrides:
            for field, value in overrides.items():
                if value is None:
                    continue
                if field == "time_range" and value:
                    intent.time_range = f"last_{value}" if value in ("week", "month", "year") else value
                elif field == "sites" and value:
                    merged = {*intent.site_preference, *[s.lower() for s in value]}
                    intent.site_preference = sorted(merged)
                elif field == "locale" and value:
                    intent.language = "zh" if str(value).lower().startswith("zh") else "en"
        return intent, cache_hit

    async def _llm_intent(self, query: str, *, fallback: SearchIntent) -> SearchIntent:
        try:
            payload = await self._llm.chat_json(
                INTENT_PROMPT.format(user_query=query), max_tokens=900
            )
        except LLMError:
            fallback.source = "fallback"
            return fallback
        if not isinstance(payload, dict):
            return fallback
        try:
            qtype_raw = str(payload.get("query_type") or "").lower()
            qtype = QueryType(qtype_raw) if qtype_raw in {t.value for t in QueryType} else fallback.query_type
            entities = [str(e).strip() for e in (payload.get("entities") or []) if str(e).strip()]
            constraints = [str(c).strip() for c in (payload.get("constraints") or []) if str(c).strip()]
            sites = [str(s).strip() for s in (payload.get("site_preference") or []) if str(s).strip()]
            confidence = float(payload.get("confidence") or fallback.confidence)
            return SearchIntent(
                query=str(payload.get("query") or fallback.query).strip() or fallback.query,
                query_type=qtype,
                entities=entities[:6] or fallback.entities,
                time_range=(payload.get("time_range") or fallback.time_range),
                site_preference=sites or fallback.site_preference,
                language=str(payload.get("language") or fallback.language),
                constraints=constraints or fallback.constraints,
                confidence=max(0.0, min(1.0, confidence)),
                source="llm",
            )
        except (TypeError, ValueError):
            fallback.source = "fallback"
            return fallback


def intent_to_json(intent: SearchIntent) -> str:
    return json.dumps(intent.model_dump(mode="json"), ensure_ascii=False)
