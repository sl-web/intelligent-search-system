"""意图解析、查询规划与端到端链路。"""

from __future__ import annotations

import asyncio

from packages.core.config import get_settings
from packages.core.models import QueryType
from packages.intent.parser import rule_based_intent
from packages.intent.planner import MAX_QUERIES, rule_based_plan


def test_detect_compare_type():
    intent = rule_based_intent("LangGraph 和 AutoGen 做多智能体，哪个更适合生产环境")
    assert intent.query_type is QueryType.COMPARE
    assert any("LangGraph" in e for e in intent.entities)
    assert "生产环境" in intent.constraints


def test_detect_latest_type_and_time_range():
    intent = rule_based_intent("国内 AI 搜索产品最近有哪些新功能")
    assert intent.query_type is QueryType.LATEST
    assert intent.time_range == "last_month"


def test_detect_howto_and_recommend():
    assert rule_based_intent("如何给 pgvector 建 HNSW 索引").query_type is QueryType.HOWTO
    assert rule_based_intent("想系统学习 RAG，有哪些高质量资料").query_type is QueryType.RECOMMEND


def test_site_preference_detected():
    intent = rule_based_intent("知乎上关于成都社保补贴的说法")
    assert "zhihu.com" in intent.site_preference


def test_plan_keeps_original_query_first_and_caps_length():
    intent = rule_based_intent("LangGraph 和 AutoGen 做多智能体，哪个更适合生产环境")
    plan = rule_based_plan(intent)
    assert plan[0].query.startswith("LangGraph")
    assert plan[0].weight == 1.0
    assert 1 <= len(plan) <= MAX_QUERIES
    queries = {spec.query for spec in plan}
    assert len(queries) == len(plan)  # 无重复检索式


def test_plan_adds_time_constraint_for_latest():
    intent = rule_based_intent("国内 AI 搜索产品最近有哪些新功能")
    plan = rule_based_plan(intent)
    assert any("最近一个月" in spec.query for spec in plan)


def test_end_to_end_pipeline_with_local_corpus():
    """无需密钥即可跑通全链路：召回 → 抽取 → 去重 → 重排 → 多样性 → 摘要。"""

    async def run():
        from apps.api.deps import build_container
        from packages.core.models import SearchRequestOptions

        container = await build_container(get_settings())
        try:
            response = await container.pipeline.search(
                SearchRequestOptions(
                    query="成都对小微企业社保补贴的最新政策", top_k=5, mode="answer", debug=True
                ),
                use_cache=False,
            )
            assert response.results, "应至少召回一条结果"
            assert response.results[0].authority_tier == "A", "官方原文应排第一"
            assert response.results[0].scores["final"] > 0
            assert response.diagnostics is not None
            assert response.diagnostics.candidate_counts["candidates"] > 0
            if response.summary and response.summary.answer:
                assert "[1]" in response.summary.answer
                assert response.summary.citations
            return response
        finally:
            await container.aclose()

    asyncio.run(run())


def test_stream_emits_expected_events():
    async def run():
        from apps.api.deps import build_container
        from packages.core.models import SearchRequestOptions

        container = await build_container(get_settings())
        events: list[str] = []
        try:
            async for event, _data in container.pipeline.stream(
                SearchRequestOptions(query="LangGraph 和 AutoGen 对比", top_k=3, mode="answer")
            ):
                events.append(event)
        finally:
            await container.aclose()
        assert events[0] == "intent"
        assert "results" in events
        assert events[-1] == "done"

    asyncio.run(run())
