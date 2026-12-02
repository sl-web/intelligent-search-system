"""流水线节点实现（方案 7.2 的六个阶段 + 降级节点）。

每个节点：
1. 只读自己需要的状态字段；
2. 返回增量更新（errors / degraded_reasons / funnel 用 add reducer 累加）；
3. 不抛异常，错误写入 errors，由条件边决定走向。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import timedelta, timezone
from typing import Any

from packages.core.cache import Cache
from packages.core.config import Settings
from packages.core.models import (
    Candidate,
    ResultItem,
    SearchIntent,
    SearchRequestOptions,
    utcnow,
)
from packages.fetch.fetcher import ContentFetcher
from packages.graph.state import SearchState
from packages.intent.parser import IntentParser
from packages.intent.planner import QueryPlanner
from packages.llm.client import LLMClient
from packages.llm.embedding import Embedder
from packages.providers.orchestrator import SearchOrchestrator
from packages.rank.authority import AuthorityResolver
from packages.rank.coarse import coarse_rank
from packages.rank.dedup import Deduplicator
from packages.rank.mmr import diversify as mmr_diversify
from packages.rank.recency import humanize_age, parse_time_range_label
from packages.rank.rerank import Reranker
from packages.summarize.summarizer import Summarizer

logger = logging.getLogger(__name__)


@dataclass
class Deps:
    settings: Settings
    intent_parser: IntentParser
    planner: QueryPlanner
    orchestrator: SearchOrchestrator
    fetcher: ContentFetcher
    deduplicator: Deduplicator
    authority: AuthorityResolver
    embedder: Embedder
    reranker: Reranker
    summarizer: Summarizer
    cache: Cache
    llm: LLMClient


def _stage(state: SearchState, name: str, started: float, *, counts: dict[str, int] | None = None) -> dict:
    timings = {**state.get("timings", {}), name: int((time.perf_counter() - started) * 1000)}
    delta: dict[str, Any] = {"timings": timings}
    if counts is not None:
        delta["counts"] = {**state.get("counts", {}), **counts}
    return delta


async def parse_intent(deps: Deps, state: SearchState) -> dict:
    started = time.perf_counter()
    options: SearchRequestOptions = state["options"]
    try:
        intent, cache_hit = await deps.intent_parser.parse(
            state["raw_query"],
            overrides={
                "time_range": options.time_range,
                "sites": options.sites,
                "locale": options.locale,
            },
        )
    except Exception as exc:  # noqa: BLE001 - 意图解析失败退化为通用查询
        from packages.intent.parser import rule_based_intent

        intent = rule_based_intent(state["raw_query"])
        cache_hit = False
        return {
            "intent": intent,
            "cache_hit_intent": False,
            "errors": [f"intent_failed:{exc}"],
            "degraded": True,
            "degraded_reasons": ["意图解析失败，已退化为通用查询"],
            **_stage(state, "parse_intent", started),
        }

    # 置信度低只做「乐观检索 + 提示」，不标记为降级：
    # 降级应该反映链路能力受损，而不是意图不够明确。
    notices: list[str] = []
    if intent.confidence < 0.6:
        notices.append("意图置信度较低，已按广义理解检索")
    return {
        "intent": intent,
        "cache_hit_intent": cache_hit,
        "notices": notices,
        **_stage(state, "parse_intent", started),
    }


async def plan_queries(deps: Deps, state: SearchState) -> dict:
    started = time.perf_counter()
    intent: SearchIntent = state["intent"]
    try:
        plan = await deps.planner.plan(intent, state["raw_query"])
    except Exception as exc:  # noqa: BLE001 - 规划失败只用原始 query
        from packages.core.models import QuerySpec

        plan = [QuerySpec(query=state["raw_query"], purpose="原始查询（规划失败）", weight=1.0)]
        return {
            "plan": plan,
            "errors": [f"plan_failed:{exc}"],
            "degraded": True,
            "degraded_reasons": ["查询规划失败，仅使用原始查询"],
            **_stage(state, "plan_queries", started),
        }
    return {"plan": plan, **_stage(state, "plan_queries", started)}


async def retrieve(deps: Deps, state: SearchState) -> dict:
    started = time.perf_counter()
    intent: SearchIntent = state["intent"]
    options: SearchRequestOptions = state["options"]
    try:
        outcome = await deps.orchestrator.retrieve(
            state["plan"],
            intent,
            top_k=10,
            time_range=options.time_range or intent.time_range,
            sites=options.sites or None,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "candidates": [],
            "errors": [f"retrieve_failed:{exc}"],
            "degraded": True,
            "degraded_reasons": ["召回阶段异常"],
            **_stage(state, "retrieve", started, counts={"candidates": 0}),
            "funnel": [{"stage": "retrieve", "count": 0}],
        }

    degraded = False
    reasons: list[str] = []
    if outcome.providers_failed:
        degraded = True
        reasons.append(f"部分搜索源不可用：{', '.join(outcome.providers_failed)}")
    return {
        "candidates": outcome.candidates,
        "providers_used": outcome.providers_used,
        "providers_failed": outcome.providers_failed,
        "errors": outcome.errors,
        "degraded": degraded,
        "degraded_reasons": reasons,
        **_stage(state, "retrieve", started, counts={"candidates": len(outcome.candidates)}),
        "funnel": [{"stage": "retrieve", "count": len(outcome.candidates)}],
    }


async def fetch_content(deps: Deps, state: SearchState) -> dict:
    started = time.perf_counter()
    candidates: list[Candidate] = state.get("candidates", [])
    if not candidates:
        return _stage(state, "fetch_content", started, counts={"fetched": 0})

    kept, errors = await deps.fetcher.enrich(candidates)
    fallback = sum(1 for c in kept if c.fetch_status == "fallback")
    degraded = fallback > max(1, len(kept) // 2)
    reasons = ["正文抽取失败较多，部分结果仅基于搜索摘要排序"] if degraded else []
    return {
        "candidates": kept,
        "errors": errors,
        "degraded": degraded,
        "degraded_reasons": reasons,
        **_stage(state, "fetch_content", started, counts={"fetched": len(kept)}),
        "funnel": [{"stage": "fetch_content", "count": len(kept)}],
    }


async def clean_dedup(deps: Deps, state: SearchState) -> dict:
    started = time.perf_counter()
    candidates: list[Candidate] = list(state.get("candidates", []))
    options: SearchRequestOptions = state["options"]
    errors: list[str] = []

    # 1. 黑名单
    before = len(candidates)
    candidates = [c for c in candidates if not deps.authority.is_blocked(c.url, c.domain)]
    blocked = before - len(candidates)

    # 2. 时效硬过滤（用户显式指定的时间范围）
    dropped_stale = 0
    max_days = parse_time_range_label(options.time_range)
    if max_days:
        cutoff = utcnow() - timedelta(days=max_days)
        keep: list[Candidate] = []
        for cand in candidates:
            if cand.published_at is None:
                keep.append(cand)
                continue
            published = cand.published_at
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
            if published >= cutoff:
                keep.append(cand)
            else:
                cand.dropped_reason = "out_of_time_range"
                dropped_stale += 1
        candidates = keep

    # 3. 向量（语义去重与粗排都要用）
    try:
        texts = [c.embed_text[:1200] for c in candidates]
        vectors = await deps.embedder.embed_many(texts)
        for cand, vector in zip(candidates, vectors):
            cand.embedding = vector
    except Exception as exc:  # noqa: BLE001 - 向量不可用时仅靠词面信号
        errors.append(f"embedding_failed:{exc}")

    # 4. 三层去重
    kept, dropped = deps.deduplicator.run(candidates)

    # 5. 质量阈值
    qualified = [c for c in kept if c.quality_score >= 0.1 or c.fetch_status == "fallback"]
    for cand in kept:
        if cand not in qualified:
            cand.dropped_reason = "low_quality"

    return {
        "candidates": qualified,
        "errors": errors,
        "counts": {
            **state.get("counts", {}),
            "blocked": blocked,
            "out_of_time_range": dropped_stale,
            "duplicates": len(dropped),
            "qualified": len(qualified),
        },
        **_stage(state, "clean_dedup", started),
        "funnel": [
            {
                "stage": "clean_dedup",
                "count": len(qualified),
                "blocked": blocked,
                "duplicates": len(dropped),
                "out_of_time_range": dropped_stale,
            }
        ],
    }


async def rerank(deps: Deps, state: SearchState) -> dict:
    started = time.perf_counter()
    candidates: list[Candidate] = state.get("candidates", [])
    intent: SearchIntent = state["intent"]
    if not candidates:
        return _stage(state, "rerank", started, counts={"coarse": 0, "reranked": 0})

    query_vector = await deps.embedder.embed(intent.query)
    coarse = coarse_rank(
        candidates,
        query=intent.query,
        query_embedding=query_vector,
        authority=deps.authority,
        config=deps.settings.ranking,
        query_type=intent.query_type.value,
    )
    ranked, errors = await deps.reranker.rerank(coarse, intent, query_type=intent.query_type.value)
    return {
        "ranked": ranked,
        "errors": errors,
        **_stage(state, "rerank", started, counts={"coarse": len(coarse), "reranked": len(ranked)}),
        "funnel": [{"stage": "rerank", "count": len(ranked)}],
    }


async def diversify(deps: Deps, state: SearchState) -> dict:
    started = time.perf_counter()
    ranked: list[Candidate] = state.get("ranked", [])
    intent: SearchIntent = state["intent"]
    options: SearchRequestOptions = state["options"]
    # 相关性门槛：宁可少返回，也不把明显跑题的结果凑进 Top-K（方案 4.8）
    floor = deps.settings.ranking.min_final_score
    filtered = [c for c in ranked if c.final_score >= floor]
    if not filtered and ranked:
        filtered = ranked[:1]
    for cand in ranked:
        if cand not in filtered and not cand.dropped_reason:
            cand.dropped_reason = "below_relevance_floor"
    selected = mmr_diversify(
        filtered,
        k=options.top_k,
        config=deps.settings.ranking,
        query_type=intent.query_type.value,
    )
    results = [
        ResultItem(
            rank=idx,
            candidate_id=cand.id,
            title=cand.title or cand.domain,
            url=cand.url,
            domain=cand.domain,
            source_type=cand.source_type,
            authority_tier=cand.authority_tier,
            published_at=cand.published_at,
            published_label=humanize_age(cand.published_at),
            snippet=(cand.content or cand.snippet)[:220].strip(),
            reason=cand.score_detail.reason,
            scores={
                "relevance": cand.score_detail.relevance,
                "density": cand.score_detail.density,
                "credibility": cand.score_detail.credibility,
                "recency": cand.score_detail.recency,
                "final": cand.score_detail.final,
                "unified": cand.score_detail.unified,
            },
        )
        for idx, cand in enumerate(selected, start=1)
    ]
    return {
        "selected": selected,
        "results": results,
        **_stage(state, "diversify", started, counts={"selected": len(selected)}),
        "funnel": [{"stage": "diversify", "count": len(selected)}],
    }


async def summarize(deps: Deps, state: SearchState) -> dict:
    started = time.perf_counter()
    selected: list[Candidate] = state.get("selected", [])
    options: SearchRequestOptions = state["options"]
    intent: SearchIntent = state["intent"]
    if not selected or options.mode != "answer":
        return _stage(state, "summarize", started)

    try:
        answer = await deps.summarizer.summarize(state["raw_query"], selected)
    except Exception as exc:  # noqa: BLE001 - 摘要失败降级为列表
        return {
            "summary": None,
            "errors": [f"summary_failed:{exc}"],
            "degraded": True,
            "degraded_reasons": ["摘要生成失败，已返回列表模式"],
            **_stage(state, "summarize", started),
        }

    if answer is None:
        return _stage(state, "summarize", started)
    if answer.downgraded:
        return {
            "summary": answer,
            "degraded": True,
            "degraded_reasons": ["摘要未通过引用校验，已降级"],
            **_stage(state, "summarize", started),
        }
    return {"summary": answer, **_stage(state, "summarize", started)}


async def fallback(deps: Deps, state: SearchState) -> dict:
    started = time.perf_counter()
    return {
        "candidates": [],
        "selected": [],
        "results": [],
        "status": "no_result",
        "errors": ["no_candidates"],
        "degraded": True,
        "degraded_reasons": ["未召回任何候选，请调整查询或稍后重试"],
        **_stage(state, "fallback", started),
        "funnel": [{"stage": "fallback", "count": 0}],
    }


def has_candidates(state: SearchState) -> str:
    return "yes" if state.get("candidates") else "no"


def need_summary(state: SearchState) -> str:
    options: SearchRequestOptions = state["options"]
    return "yes" if options.mode == "answer" and state.get("selected") else "no"
