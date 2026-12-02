"""领域模型（方案 7.3）。模型层只做数据校验，不含业务逻辑。"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def new_id(prefix: str = "") -> str:
    raw = uuid.uuid4().hex
    return f"{prefix}{raw}" if prefix else raw


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class QueryType(str, Enum):
    FACT = "fact"
    COMPARE = "compare"
    LATEST = "latest"
    HOWTO = "howto"
    RECOMMEND = "recommend"
    NAVIGATE = "navigate"


class SearchIntent(BaseModel):
    query: str
    query_type: QueryType = QueryType.FACT
    entities: list[str] = Field(default_factory=list)
    time_range: str | None = None
    site_preference: list[str] = Field(default_factory=list)
    language: str = "zh"
    constraints: list[str] = Field(default_factory=list)
    confidence: float = 0.5
    source: str = "rule"  # rule | llm | fallback

    @field_validator("confidence")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))


class QuerySpec(BaseModel):
    query: str
    purpose: str = ""
    weight: float = 1.0
    provider_hint: str | None = None


class RawHit(BaseModel):
    provider: str
    raw_rank: int
    title: str
    url: str
    snippet: str = ""
    published_at: datetime | None = None
    source_type: str = "web"
    # 内联正文：本地语料 provider 直接带回，跳过网络抓取
    content_inline: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ScoreDetail(BaseModel):
    relevance: float = 3.0
    density: float = 3.0
    credibility: float = 3.0
    recency: float = 3.0
    final: float = 0.0
    unified: float = 0.0
    reason: str = ""
    components: dict[str, float] = Field(default_factory=dict)
    penalties: dict[str, float] = Field(default_factory=dict)


class Candidate(BaseModel):
    id: str = Field(default_factory=lambda: new_id("c_"))
    provider: str
    raw_rank: int
    title: str
    url: str
    normalized_url: str = ""
    domain: str = ""
    snippet: str = ""
    content: str = ""
    published_at: datetime | None = None
    source_type: str = "web"
    authority_tier: str = "C"
    authority_score: float = 0.5
    declared_tier: str | None = None
    query_spec: str = ""
    query_weight: float = 1.0
    content_hash: str = ""
    simhash: int | None = None
    embedding: list[float] = Field(default_factory=list)
    quality_score: float = 0.0
    rrf_score: float = 0.0
    coarse_score: float = 0.0
    final_score: float = 0.0
    kw_coverage: float = 0.0
    semantic: float = 0.0
    recency_score: float = 0.5
    score_detail: ScoreDetail = Field(default_factory=ScoreDetail)
    is_selected: bool = False
    fetch_status: str = "pending"  # fetched | inline | fallback | failed | blocked
    dropped_reason: str | None = None

    @property
    def embed_text(self) -> str:
        return (self.content or self.snippet or "")[:1500]


class Citation(BaseModel):
    id: int
    url: str
    title: str = ""
    quote: str = ""


class Answer(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: str = "low"
    caveats: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    downgraded: bool = False


class ResultItem(BaseModel):
    rank: int
    candidate_id: str
    title: str
    url: str
    domain: str
    source_type: str
    authority_tier: str
    published_at: datetime | None = None
    published_label: str | None = None
    snippet: str
    reason: str
    scores: dict[str, float] = Field(default_factory=dict)


class StageTiming(BaseModel):
    stage: str
    latency_ms: int
    note: str = ""


class Diagnostics(BaseModel):
    stages: list[StageTiming] = Field(default_factory=list)
    candidate_counts: dict[str, int] = Field(default_factory=dict)
    query_type: str = ""
    providers_used: list[str] = Field(default_factory=list)
    providers_failed: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    cache_hit: dict[str, bool] = Field(default_factory=dict)
    llm_mode: str = "heuristic"
    embedding_mode: str = "hashing"
    funnel: list[dict[str, Any]] = Field(default_factory=list)


class SearchResponse(BaseModel):
    request_id: str
    session_id: str | None = None
    query: str
    intent: SearchIntent | None = None
    plan: list[QuerySpec] = Field(default_factory=list)
    results: list[ResultItem] = Field(default_factory=list)
    summary: Answer | None = None
    latency_ms: int = 0
    degraded: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)
    notices: list[str] = Field(default_factory=list)
    diagnostics: Diagnostics | None = None


class CandidateSnapshot(BaseModel):
    """落库用的候选过程数据。"""

    query_id: str
    provider: str
    raw_rank: int
    title: str
    url: str
    normalized_url: str
    domain: str
    snippet: str
    published_at: datetime | None = None
    content_hash: str = ""
    simhash: int | None = None
    quality_score: float = 0.0
    rrf_score: float = 0.0
    coarse_score: float = 0.0
    final_score: float = 0.0
    score_detail: dict[str, Any] = Field(default_factory=dict)
    is_selected: bool = False
    dropped_reason: str | None = None


class QueryRecord(BaseModel):
    request_id: str
    session_id: str | None = None
    raw_query: str
    normalized_query: str
    intent: dict[str, Any]
    query_plan: list[dict[str, Any]]
    query_type: str
    status: str
    latency_ms: int
    token_usage: dict[str, Any] = Field(default_factory=dict)
    degraded: bool = False
    errors: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)
    candidates: list[CandidateSnapshot] = Field(default_factory=list)
    selected: list[ResultItem] = Field(default_factory=list)
    summary: dict[str, Any] | None = None


class FeedbackAction(str, Enum):
    CLICK = "click"
    COPY = "copy"
    UPVOTE = "upvote"
    DOWNVOTE = "downvote"
    REPORT = "report"
    REQUERY = "requery"
    DWELL = "dwell"


class FeedbackEvent(BaseModel):
    request_id: str
    result_id: str | None = None
    action: FeedbackAction
    position: int | None = None
    dwell_ms: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class SearchRequestOptions(BaseModel):
    query: str
    top_k: int = 5
    mode: Literal["list", "answer"] = "list"
    time_range: str | None = None
    sites: list[str] = Field(default_factory=list)
    locale: str = "zh-CN"
    session_id: str | None = None
    debug: bool = False


def stable_hash(text: str, length: int = 64) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]
