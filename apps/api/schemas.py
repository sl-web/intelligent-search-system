"""请求/响应校验（方案 6.2）。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=600)
    top_k: int = Field(default=5, ge=1, le=10)
    mode: Literal["list", "answer"] = "list"
    time_range: Literal["day", "week", "month", "year", "all"] | None = None
    sites: list[str] = Field(default_factory=list, max_length=10)
    locale: str = "zh-CN"
    session_id: str | None = Field(default=None, max_length=64)
    debug: bool = False

    @field_validator("query")
    @classmethod
    def _strip(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("query 至少 2 个字符")
        return cleaned

    @field_validator("sites")
    @classmethod
    def _normalize_sites(cls, value: list[str]) -> list[str]:
        out: list[str] = []
        for site in value:
            site = site.strip().lower().replace("https://", "").replace("http://", "").strip("/")
            if site and site not in out:
                out.append(site)
        return out[:10]


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=4, max_length=64)
    result_id: str | None = Field(default=None, max_length=64)
    action: Literal["click", "copy", "upvote", "downvote", "report", "requery", "dwell"]
    position: int | None = Field(default=None, ge=1, le=50)
    dwell_ms: int | None = Field(default=None, ge=0, le=3600_000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Envelope(BaseModel):
    code: int = 0
    message: str = "ok"
    request_id: str | None = None
    data: Any = None
