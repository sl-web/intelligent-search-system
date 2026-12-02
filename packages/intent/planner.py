"""查询规划（方案 4.3）：规则负责确定性清洗与扩展，模型负责语义互补。

硬约束：保留一条原始查询、最多 5 条、检索式之间必须体现不同角度。
规划结果全量落库，便于区分「规划错了」还是「排序错了」。
"""

from __future__ import annotations

import re

from packages.core.models import QuerySpec, SearchIntent, QueryType
from packages.llm.client import LLMClient, LLMError
from packages.llm.prompts import INTENT_PROMPT
from packages.rank.tokenize import expand_synonyms, quoted_phrases, strip_chatter

MAX_QUERIES = 5

_YEAR = "2026"
_TIME_SUFFIX = {
    "last_week": "本周",
    "last_month": "最近一个月",
    "last_6_months": "近半年",
    "last_year": _YEAR,
}
_AUTHORITY_HINT = {
    "fact": "site:gov.cn OR 官方通报",
    "latest": "官方发布",
    "compare": "官方文档 对比",
    "howto": "官方文档 教程",
    "recommend": "高质量 教程 论文",
    "navigate": "官网",
}


def _dedupe_specs(specs: list[QuerySpec]) -> list[QuerySpec]:
    seen: set[str] = set()
    out: list[QuerySpec] = []
    for spec in specs:
        key = re.sub(r"\s+", " ", spec.query.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(spec)
    return out


def rule_based_plan(intent: SearchIntent) -> list[QuerySpec]:
    base = strip_chatter(intent.query)
    specs: list[QuerySpec] = [QuerySpec(query=base, purpose="保留原始意图", weight=1.0)]

    quoted = quoted_phrases(intent.query)
    if quoted:
        specs.append(
            QuerySpec(query=" ".join(quoted), purpose="锁定精确短语", weight=0.9)
        )

    if intent.time_range:
        label = _TIME_SUFFIX.get(intent.time_range, "最新")
        specs.append(
            QuerySpec(query=f"{base} {label}", purpose="补充时间限定", weight=0.8)
        )

    if intent.query_type == QueryType.COMPARE and len(intent.entities) >= 2:
        a, b = intent.entities[0], intent.entities[1]
        specs.append(
            QuerySpec(query=f"{a} {b} 区别 优缺点 生产环境", purpose="引入对比维度", weight=0.75)
        )

    if intent.query_type == QueryType.RECOMMEND:
        specs.append(
            QuerySpec(query=f"{base} 教程 论文 开源项目", purpose="覆盖多种资料形态", weight=0.7)
        )

    if intent.site_preference:
        domain = intent.site_preference[0]
        specs.append(
            QuerySpec(query=f"site:{domain} {base}", purpose=f"限定优先站点 {domain}", weight=0.65)
        )

    authority_hint = _AUTHORITY_HINT.get(intent.query_type.value)
    if authority_hint and not intent.site_preference:
        specs.append(
            QuerySpec(query=f"{base} {authority_hint}", purpose="引入权威源限定", weight=0.6)
        )

    synonyms = expand_synonyms(intent.query)
    if synonyms and len(specs) < MAX_QUERIES:
        specs.append(
            QuerySpec(query=f"{base} {synonyms[0]}", purpose="补充英文同义词", weight=0.55)
        )

    return _dedupe_specs(specs)[:MAX_QUERIES]


class QueryPlanner:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    async def plan(self, intent: SearchIntent, raw_query: str) -> list[QuerySpec]:
        specs = rule_based_plan(intent)
        if self._llm.available:
            llm_specs = await self._llm_plan(raw_query, intent)
            if llm_specs:
                # 规则版保证至少有一条原始查询，永远排在第一位
                specs = _dedupe_specs([specs[0], *llm_specs, *specs[1:]])[:MAX_QUERIES]
        return specs

    async def _llm_plan(self, raw_query: str, intent: SearchIntent) -> list[QuerySpec]:
        try:
            payload = await self._llm.chat_json(
                INTENT_PROMPT.format(user_query=raw_query), max_tokens=900
            )
        except LLMError:
            return []
        if not isinstance(payload, dict):
            return []
        raw_queries = payload.get("queries")
        if not isinstance(raw_queries, list):
            return []
        specs: list[QuerySpec] = []
        for item in raw_queries:
            if isinstance(item, str):
                specs.append(QuerySpec(query=item.strip(), purpose="模型生成", weight=0.7))
                continue
            if not isinstance(item, dict):
                continue
            text = str(item.get("query") or "").strip()
            if not text:
                continue
            try:
                weight = float(item.get("weight", 0.7))
            except (TypeError, ValueError):
                weight = 0.7
            specs.append(
                QuerySpec(
                    query=text,
                    purpose=str(item.get("purpose") or "模型生成")[:40],
                    weight=max(0.1, min(1.0, weight)),
                )
            )
        return specs[: MAX_QUERIES - 1]
