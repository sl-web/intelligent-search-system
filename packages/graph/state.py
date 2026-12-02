"""搜索状态机（方案 7.2）：状态对象贯穿全流程，节点只读自己需要的字段并返回增量。

错误不抛到顶层，而是写入 errors 列表，由条件边决定降级路径。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from packages.core.models import (
    Answer,
    Candidate,
    QuerySpec,
    ResultItem,
    SearchIntent,
    SearchRequestOptions,
)


def keep_true(left: bool, right: bool) -> bool:
    """任一阶段降级即整体降级，后续阶段的 False 不得覆盖已有 True。"""
    return bool(left or right)


class SearchState(TypedDict, total=False):
    request_id: str
    session_id: str | None
    options: SearchRequestOptions
    raw_query: str
    intent: SearchIntent | None
    plan: list[QuerySpec]
    candidates: list[Candidate]
    ranked: list[Candidate]
    selected: list[Candidate]
    results: list[ResultItem]
    summary: Answer | None
    degraded: Annotated[bool, keep_true]
    degraded_reasons: Annotated[list[str], operator.add]
    notices: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    timings: dict[str, int]
    counts: dict[str, int]
    funnel: Annotated[list[dict[str, Any]], operator.add]
    providers_used: list[str]
    providers_failed: list[str]
    cache_hit_intent: bool
    cache_hit_query: bool
    token_usage: dict[str, int]
    status: str


STAGE_ORDER = [
    "parse_intent",
    "plan_queries",
    "retrieve",
    "fetch_content",
    "clean_dedup",
    "rerank",
    "diversify",
    "summarize",
    "fallback",
]
