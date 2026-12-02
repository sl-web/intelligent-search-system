"""编排层：LangGraph 状态机 + 结果合成 + 缓存 + 落库（方案 3.3 / 7.2）。

LangGraph 负责控制流与条件分支；SSE 需要在节点之间推送事件，
所以消费 graph.astream(stream_mode="updates") 的逐节点增量，
而不是等整图跑完。未安装 langgraph 时用等价线性执行器兜底，
节点实现完全复用，保证两条路径行为一致。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from datetime import datetime
from typing import Any

from packages.core.cache import Cache
from packages.core.models import (
    CandidateSnapshot,
    Diagnostics,
    QueryRecord,
    ResultItem,
    SearchRequestOptions,
    SearchResponse,
    StageTiming,
    stable_hash,
)
from packages.core.models import new_id, utcnow
from packages.graph import nodes
from packages.graph.nodes import Deps
from packages.graph.state import STAGE_ORDER, SearchState
from packages.rank.recency import humanize_age
from packages.storage.repository import Repository

logger = logging.getLogger(__name__)

try:  # 可选依赖：装了就用 LangGraph 编排
    from langgraph.graph import END, StateGraph

    LANGGRAPH_AVAILABLE = True
except Exception:  # noqa: BLE001
    LANGGRAPH_AVAILABLE = False
    END = "__end__"
    StateGraph = None  # type: ignore


NodeFn = Callable[[SearchState], Any]


def _initial_state(options: SearchRequestOptions, request_id: str) -> SearchState:
    return SearchState(
        request_id=request_id,
        session_id=options.session_id,
        options=options,
        raw_query=options.query,
        intent=None,
        plan=[],
        candidates=[],
        ranked=[],
        selected=[],
        results=[],
        summary=None,
        degraded=False,
        degraded_reasons=[],
        notices=[],
        errors=[],
        timings={},
        counts={},
        funnel=[],
        providers_used=[],
        providers_failed=[],
        cache_hit_intent=False,
        cache_hit_query=False,
        token_usage={},
        status="running",
    )


def _apply(state: dict, delta: dict) -> None:
    """把节点增量合进本地状态（与 TypedDict 的 reducer 语义保持一致）。"""
    for key, value in delta.items():
        if key in ("errors", "degraded_reasons", "notices", "funnel"):
            state[key] = [*state.get(key, []), *value]
        elif key == "degraded":
            state[key] = bool(state.get(key)) or bool(value)
        else:
            state[key] = value


class SearchPipeline:
    def __init__(self, deps: Deps, repository: Repository) -> None:
        self._deps = deps
        self._repo = repository
        self._graph = self._build_graph() if LANGGRAPH_AVAILABLE else None
        self.engine = "langgraph" if self._graph is not None else "linear"

    # ------------------------------------------------------------------ 编排
    def _node_map(self) -> dict[str, NodeFn]:
        deps = self._deps

        def bind(fn):
            # LangGraph 只 await 真正的协程函数，lambda 返回 coroutine 会被当成节点返回值
            async def wrapper(state: SearchState):
                return await fn(deps, state)

            wrapper.__name__ = fn.__name__
            return wrapper

        return {
            "parse_intent": bind(nodes.parse_intent),
            "plan_queries": bind(nodes.plan_queries),
            "retrieve": bind(nodes.retrieve),
            "fetch_content": bind(nodes.fetch_content),
            "clean_dedup": bind(nodes.clean_dedup),
            "rerank": bind(nodes.rerank),
            "diversify": bind(nodes.diversify),
            "summarize": bind(nodes.summarize),
            "fallback": bind(nodes.fallback),
        }

    def _build_graph(self):
        mapping = self._node_map()
        graph = StateGraph(SearchState)
        for name, fn in mapping.items():
            graph.add_node(name, fn)
        graph.set_entry_point("parse_intent")
        graph.add_edge("parse_intent", "plan_queries")
        graph.add_edge("plan_queries", "retrieve")
        graph.add_conditional_edges(
            "retrieve", nodes.has_candidates, {"yes": "fetch_content", "no": "fallback"}
        )
        graph.add_edge("fetch_content", "clean_dedup")
        graph.add_edge("clean_dedup", "rerank")
        graph.add_edge("rerank", "diversify")
        graph.add_conditional_edges(
            "diversify", nodes.need_summary, {"yes": "summarize", "no": END}
        )
        graph.add_edge("summarize", END)
        graph.add_edge("fallback", END)
        return graph.compile()

    async def _run_graph(self, state: SearchState) -> AsyncIterator[tuple[str, dict]]:
        async for chunk in self._graph.astream(state, stream_mode="updates"):
            for node_name, delta in chunk.items():
                if isinstance(delta, dict):
                    yield node_name, delta

    async def _run_linear(self, state: SearchState) -> AsyncIterator[tuple[str, dict]]:
        mapping = self._node_map()
        local: dict[str, Any] = dict(state)

        async def step(name: str) -> dict:
            delta = await mapping[name](local)
            _apply(local, delta)
            return delta

        for name in ("parse_intent", "plan_queries", "retrieve"):
            yield name, await step(name)
        if local.get("candidates"):
            yield "fetch_content", await step("fetch_content")
            for name in ("clean_dedup", "rerank", "diversify"):
                yield name, await step(name)
            if nodes.need_summary(local) == "yes":
                yield "summarize", await step("summarize")
        else:
            yield "fallback", await step("fallback")

    async def _events(self, options: SearchRequestOptions) -> AsyncIterator[tuple[str, dict]]:
        request_id = f"req_{utcnow():%Y%m%d}_{new_id()[:8]}"
        state = _initial_state(options, request_id)
        runner = self._run_graph if self._graph is not None else self._run_linear
        merged: dict[str, Any] = dict(state)

        async for node_name, delta in runner(state):
            _apply(merged, delta)
            yield node_name, delta

        merged["request_id"] = request_id
        merged["_final"] = True
        yield "__final__", {"state": merged}

    # ------------------------------------------------------------------ 对外
    def _cache_key(self, options: SearchRequestOptions) -> str:
        payload = {
            "q": options.query.strip().lower(),
            "k": options.top_k,
            "m": options.mode,
            "t": options.time_range,
            "s": sorted(options.sites),
            "l": options.locale,
        }
        return f"q:v2:{stable_hash(json.dumps(payload, ensure_ascii=False), 40)}"

    async def search(self, options: SearchRequestOptions, *, use_cache: bool = True) -> SearchResponse:
        started = time.perf_counter()
        key = self._cache_key(options)
        if use_cache and options.mode in ("list", "answer"):
            cached = await self._deps.cache.get_json(key)
            if cached:
                response = self._from_cache(cached, options)
                response.latency_ms = int((time.perf_counter() - started) * 1000)
                return response

        merged: dict[str, Any] | None = None
        async for name, delta in self._events(options):
            if name == "__final__":
                merged = delta["state"]
        if merged is None:
            raise RuntimeError("pipeline produced no state")

        latency = int((time.perf_counter() - started) * 1000)
        response = self._build_response(merged, options, latency=latency)

        if not response.results:
            response.degraded = True
            if "未召回任何候选" not in " ".join(response.degraded_reasons):
                response.degraded_reasons.append("未召回任何候选，请调整查询或稍后重试")

        if use_cache and response.results:
            await self._deps.cache.set_json(key, self._to_cache(response), self._deps.settings.cache.query_ttl_seconds)

        await self._persist(merged, response, options)
        return response

    async def stream(self, options: SearchRequestOptions) -> AsyncIterator[tuple[str, Any]]:
        """SSE 事件流：intent → plan → results → summary_delta → done。

        真正的流式：results 在 diversify 节点完成时立即推送，不等摘要；
        摘要在其后的 summarize 节点完成后再分片推送。
        """
        started = time.perf_counter()
        key = self._cache_key(options)
        cached = await self._deps.cache.get_json(key)
        if cached:
            response = self._from_cache(cached, options)
            response.latency_ms = int((time.perf_counter() - started) * 1000)
            if response.intent:
                yield "intent", response.intent.model_dump(mode="json")
            if response.plan:
                yield "plan", [p.model_dump(mode="json") for p in response.plan]
            yield "results", [r.model_dump(mode="json") for r in response.results]
            if response.summary and response.summary.answer:
                yield "summary_delta", {"text": response.summary.answer}
                yield "summary", response.summary.model_dump(mode="json")
            yield "done", self._done_payload(response)
            return

        merged: dict[str, Any] = _initial_state(options, "")
        final: dict[str, Any] | None = None
        emitted_results = False

        async for node_name, delta in self._events(options):
            if node_name == "__final__":
                final = delta["state"]
                break
            _apply(merged, delta)

            if node_name == "plan_queries":
                intent = merged.get("intent")
                if intent:
                    yield "intent", intent.model_dump(mode="json")
                yield "plan", [p.model_dump(mode="json") for p in merged.get("plan", [])]
            elif node_name == "diversify":
                selected = merged.get("selected", [])
                items = [r.model_dump(mode="json") for r in merged.get("results", [])]
                emitted_results = True
                yield "results", items
                if not selected:
                    yield "error", {"code": 50201, "message": "未召回可用结果"}

        if final is None:
            yield "error", {"code": 50001, "message": "链路异常"}
            return

        latency = int((time.perf_counter() - started) * 1000)
        response = self._build_response(final, options, latency=latency)
        if not response.results:
            response.degraded = True
            if "未召回任何候选" not in " ".join(response.degraded_reasons):
                response.degraded_reasons.append("未召回任何候选，请调整查询或稍后重试")
            if not emitted_results:
                yield "results", []

        if response.summary and response.summary.answer:
            text = response.summary.answer
            chunk_size = max(12, len(text) // 4 or 12)
            for start in range(0, len(text), chunk_size):
                yield "summary_delta", {"text": text[start : start + chunk_size]}
            yield "summary", response.summary.model_dump(mode="json")

        if response.results:
            await self._deps.cache.set_json(
                key, self._to_cache(response), self._deps.settings.cache.query_ttl_seconds
            )
        await self._persist(final, response, options)
        yield "done", self._done_payload(response)

    # ------------------------------------------------------------------ 合成
    def _done_payload(self, response: SearchResponse) -> dict:
        return {
            "request_id": response.request_id,
            "latency_ms": response.latency_ms,
            "degraded": response.degraded,
            "degraded_reasons": response.degraded_reasons,
            "notices": response.notices,
            "diagnostics": (
                response.diagnostics.model_dump(mode="json") if response.diagnostics else None
            ),
        }

    def _build_response(
        self, state: dict[str, Any], options: SearchRequestOptions, *, latency: int
    ) -> SearchResponse:
        results: list[ResultItem] = state.get("results") or []
        diagnostics = Diagnostics(
            stages=[
                StageTiming(stage=name, latency_ms=state.get("timings", {}).get(name, 0))
                for name in STAGE_ORDER
                if name in (state.get("timings") or {})
            ],
            candidate_counts=state.get("counts", {}),
            query_type=(state.get("intent").query_type.value if state.get("intent") else ""),
            providers_used=state.get("providers_used", []),
            providers_failed=state.get("providers_failed", []),
            errors=state.get("errors", [])[:20],
            cache_hit={"intent": bool(state.get("cache_hit_intent")), "query": False},
            llm_mode=self._deps.llm.mode,
            embedding_mode=self._deps.embedder.mode,
            funnel=state.get("funnel", []),
        )
        return SearchResponse(
            request_id=state.get("request_id", ""),
            session_id=options.session_id,
            query=state.get("raw_query", options.query),
            intent=state.get("intent"),
            plan=state.get("plan", []),
            results=results,
            summary=state.get("summary"),
            latency_ms=latency,
            degraded=bool(state.get("degraded")),
            degraded_reasons=list(dict.fromkeys(state.get("degraded_reasons", [])))[:5],
            notices=list(dict.fromkeys(state.get("notices", [])))[:3],
            diagnostics=diagnostics if options.debug else None,
        )

    def _to_cache(self, response: SearchResponse) -> dict:
        payload = response.model_dump(mode="json")
        payload["diagnostics"] = None  # 诊断信息不缓存，命中后重新生成
        return payload

    def _from_cache(self, payload: dict, options: SearchRequestOptions) -> SearchResponse:
        payload = dict(payload)
        payload["latency_ms"] = 0
        results = []
        for item in payload.get("results", []):
            published_at = item.get("published_at")
            published = None
            if published_at:
                try:
                    published = datetime.fromisoformat(str(published_at).replace("Z", "+00:00"))
                except ValueError:
                    published = None
            # 缓存命中也要重算「相对时间」，避免把过期的时间文案直接展示
            item = {**item, "published_label": humanize_age(published)}
            results.append(item)
        payload["results"] = results
        response = SearchResponse.model_validate(payload)
        response.query = response.query or options.query
        if options.debug:
            response.diagnostics = Diagnostics(
                cache_hit={"intent": False, "query": True},
                errors=["cached_result"],
                llm_mode=self._deps.llm.mode,
                embedding_mode=self._deps.embedder.mode,
            )
        return response

    async def _persist(
        self, state: dict[str, Any], response: SearchResponse, options: SearchRequestOptions
    ) -> None:
        try:
            intent = state.get("intent")
            candidates = state.get("candidates", [])
            ranked = state.get("ranked", [])
            selected_ids = {c.id for c in state.get("selected", [])}
            snapshots: list[CandidateSnapshot] = []
            for cand in [*ranked, *candidates]:
                if any(s.normalized_url == cand.normalized_url for s in snapshots):
                    continue
                snapshots.append(
                    CandidateSnapshot(
                        query_id=response.request_id,
                        provider=cand.provider,
                        raw_rank=cand.raw_rank,
                        title=cand.title,
                        url=cand.url,
                        normalized_url=cand.normalized_url,
                        domain=cand.domain,
                        snippet=cand.snippet[:500],
                        published_at=cand.published_at,
                        content_hash=stable_hash(cand.content or cand.snippet, 64) if (cand.content or cand.snippet) else "",
                        simhash=cand.simhash,
                        quality_score=cand.quality_score,
                        rrf_score=cand.rrf_score,
                        coarse_score=cand.coarse_score,
                        final_score=cand.final_score,
                        score_detail=cand.score_detail.model_dump(mode="json"),
                        is_selected=cand.id in selected_ids,
                        dropped_reason=cand.dropped_reason,
                    )
                )

            record = QueryRecord(
                request_id=response.request_id,
                session_id=options.session_id,
                raw_query=state.get("raw_query", options.query),
                normalized_query=options.query.strip().lower(),
                intent=intent.model_dump(mode="json") if intent else {},
                query_plan=[p.model_dump(mode="json") for p in state.get("plan", [])],
                query_type=intent.query_type.value if intent else "",
                status="ok" if response.results else "no_result",
                latency_ms=response.latency_ms,
                token_usage=self._deps.llm.usage.as_dict(),
                degraded=response.degraded,
                errors=state.get("errors", [])[:20],
                candidates=snapshots[:60],
                selected=response.results,
                summary=response.summary.model_dump(mode="json") if response.summary else None,
            )
            await self._repo.save_run(record)
        except Exception as exc:  # noqa: BLE001 - 落库失败不影响返回
            logger.warning("过程数据落库失败", extra={"extra_fields": {"error": str(exc)}})

    async def get_run(self, request_id: str) -> dict[str, Any] | None:
        return await self._repo.get_run(request_id)
