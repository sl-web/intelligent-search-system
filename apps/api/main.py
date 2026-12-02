"""FastAPI 入口（方案 6）。

接口：/api/v1/search、/api/v1/search/stream、/api/v1/feedback、
/api/v1/health、/api/v1/meta、/api/v1/runs/{request_id}，以及前端静态页。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from apps.api.deps import Container, build_container
from apps.api.schemas import FeedbackRequest, SearchRequest
from packages.core.config import PROJECT_ROOT, Settings, get_settings
from packages.core.errors import AppError, InvalidParam, RateLimited, Unauthorized
from packages.core.logging import request_id_var, setup_logging, trace_id_var
from packages.core.models import FeedbackEvent, FeedbackAction, SearchRequestOptions, new_id

STATIC_DIR = Path(__file__).parent / "static"
logger = logging.getLogger("apps.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.app.log_level)
    container = await build_container(settings)
    app.state.container = container
    yield
    await container.aclose()


app = FastAPI(
    title="智能搜索 Agent",
    version="1.0.0",
    description="基于多路召回与两阶段重排的检索增强系统",
    lifespan=lifespan,
)


def _cors_origins() -> list[str]:
    try:
        return get_settings().app.cors_origins
    except Exception:  # noqa: BLE001
        return ["*"]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def container(request: Request) -> Container:
    return request.app.state.container


async def _verify_token(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    settings: Settings = request.app.state.container.settings
    expected = settings.app.api_token or os.getenv("API_TOKEN")
    if not expected:
        return
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token != expected:
        raise Unauthorized()


async def _rate_limit(request: Request, *, debug: bool = False) -> None:
    c: Container = request.app.state.container
    forwarded = request.headers.get("x-forwarded-for", "")
    ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")
    # 方案 10.2：不保存原始 IP，只用哈希做限流键
    identity = f"ip:{abs(hash(ip)) % (10**12)}"
    allowed, wait = await c.limiter.acquire(identity, debug=debug)
    if not allowed:
        raise RateLimited(f"触发限流，请 {int(wait) + 1} 秒后重试")


def _envelope(code: int, message: str, request_id: str | None, data) -> JSONResponse:
    return JSONResponse(
        status_code=200 if code == 0 else _http_status(code),
        content={"code": code, "message": message, "request_id": request_id, "data": data},
    )


def _http_status(code: int) -> int:
    return {
        40001: 400,
        40002: 400,
        40101: 401,
        42901: 429,
        50201: 502,
        50401: 504,
        50001: 500,
    }.get(code, 500)


@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    return _envelope(exc.code, exc.message, request_id_var.get(), None)


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("未捕获异常")
    return _envelope(50001, "内部错误", request_id_var.get(), {"detail": str(exc)[:200]})


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/v1/health")
async def health(request: Request) -> dict:
    c: Container = request.app.state.container
    stats = await c.repository.stats()
    providers = list(c.providers)
    return {
        "code": 0,
        "message": "ok",
        "data": {
            "status": "ok" if providers else "degraded",
            "engine": c.pipeline.engine,
            "providers": providers,
            "llm_mode": c.llm.mode,
            "embedding_mode": c.embedder.mode,
            "storage": stats,
            "env": c.settings.app.env,
        },
    }


@app.get("/api/v1/meta")
async def meta(request: Request) -> dict:
    c: Container = request.app.state.container
    return {
        "code": 0,
        "message": "ok",
        "data": {
            "app": c.settings.app.name,
            "engine": c.pipeline.engine,
            "providers": [
                {
                    "name": name,
                    "weight": provider.weight,
                    "source_type": provider.source_type,
                }
                for name, provider in c.providers.items()
            ],
            "ranking": c.settings.ranking.model_dump(),
            "llm": {"mode": c.llm.mode, "model": c.settings.llm.model},
            "embedding": {"mode": c.embedder.mode, "dim": c.embedder.dim},
            "limits": {
                "top_k_max": c.settings.app.max_top_k,
                "query_max_chars": c.settings.app.query_max_chars,
            },
        },
    }


@app.post("/api/v1/search")
async def search(
    payload: SearchRequest,
    request: Request,
    _: None = Depends(_verify_token),
) -> JSONResponse:
    request_id = f"req_{time.strftime('%Y%m%d')}_{new_id()[:8]}"
    trace_id_var.set(new_id()[:16])
    request_id_var.set(request_id)

    await _rate_limit(request, debug=payload.debug)
    c: Container = request.app.state.container
    options = SearchRequestOptions(
        query=payload.query,
        top_k=payload.top_k,
        mode=payload.mode,
        time_range=payload.time_range,
        sites=payload.sites,
        locale=payload.locale,
        session_id=payload.session_id,
        debug=payload.debug,
    )
    response = await c.pipeline.search(options)
    return _envelope(0, "ok", response.request_id, response.model_dump(mode="json"))


@app.post("/api/v1/search/stream")
async def search_stream(
    payload: SearchRequest,
    request: Request,
    _: None = Depends(_verify_token),
) -> StreamingResponse:
    trace_id_var.set(new_id()[:16])
    await _rate_limit(request, debug=payload.debug)
    c: Container = request.app.state.container
    options = SearchRequestOptions(
        query=payload.query,
        top_k=payload.top_k,
        mode=payload.mode,
        time_range=payload.time_range,
        sites=payload.sites,
        locale=payload.locale,
        session_id=payload.session_id,
        debug=payload.debug,
    )

    async def event_source():
        started = time.perf_counter()
        try:
            async for event, data in c.pipeline.stream(options):
                if await request.is_disconnected():
                    break
                yield f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
        except asyncio.CancelledError:  # pragma: no cover - 客户端断开
            raise
        except AppError as exc:
            yield f"event: error\ndata: {json.dumps({'code': exc.code, 'message': exc.message}, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception("流式接口异常")
            payload_err = {"code": 50001, "message": f"内部错误：{str(exc)[:120]}"}
            yield f"event: error\ndata: {json.dumps(payload_err, ensure_ascii=False)}\n\n"
        finally:
            logger.info(
                "stream finished",
                extra={"extra_fields": {"elapsed_ms": int((time.perf_counter() - started) * 1000)}},
            )

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/v1/feedback")
async def feedback(payload: FeedbackRequest, request: Request) -> dict:
    c: Container = request.app.state.container
    event = FeedbackEvent(
        request_id=payload.request_id,
        result_id=payload.result_id,
        action=FeedbackAction(payload.action),
        position=payload.position,
        dwell_ms=payload.dwell_ms,
        metadata=payload.metadata,
    )
    # 异步写入，失败不阻塞前端（方案 3.4）
    asyncio.create_task(_safe_save_feedback(c, event))
    return {"code": 0, "message": "ok", "request_id": payload.request_id, "data": {"accepted": True}}


async def _safe_save_feedback(c: Container, event: FeedbackEvent) -> None:
    try:
        await c.repository.save_feedback(event)
    except Exception as exc:  # noqa: BLE001
        logger.warning("反馈写入失败", extra={"extra_fields": {"error": str(exc)}})


@app.get("/api/v1/runs/{request_id}")
async def get_run(request_id: str, request: Request, _: None = Depends(_verify_token)) -> dict:
    c: Container = request.app.state.container
    data = await c.pipeline.get_run(request_id)
    if data is None:
        raise InvalidParam("找不到该 request_id 的过程数据")
    return {"code": 0, "message": "ok", "request_id": request_id, "data": data}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
