"""统一错误码（方案 6.5）。"""

from __future__ import annotations


class AppError(Exception):
    code: int = 50001
    http_status: int = 500
    message: str = "内部错误"

    def __init__(self, message: str | None = None, *, detail: str | None = None) -> None:
        self.message = message or self.message
        self.detail = detail
        super().__init__(self.message)


class InvalidParam(AppError):
    code = 40001
    http_status = 400
    message = "参数缺失或非法"


class QueryLengthError(AppError):
    code = 40002
    http_status = 400
    message = "query 过长或为空"


class Unauthorized(AppError):
    code = 40101
    http_status = 401
    message = "未认证"


class RateLimited(AppError):
    code = 42901
    http_status = 429
    message = "触发限流"


class AllProvidersFailed(AppError):
    code = 50201
    http_status = 502
    message = "所有搜索源不可用"


class UpstreamTimeout(AppError):
    code = 50401
    http_status = 504
    message = "链路超时"


class InternalError(AppError):
    code = 50001
    http_status = 500
    message = "内部错误"
