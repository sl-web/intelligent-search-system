#!/usr/bin/env python3
"""开发环境启动入口：python run.py"""

from __future__ import annotations

import os

import uvicorn

from packages.core.config import get_settings


def main() -> None:
    settings = get_settings()
    port = int(os.getenv("APP_PORT") or settings.app.port)
    uvicorn.run(
        "apps.api.main:app",
        host=settings.app.host,
        port=port,
        reload=settings.app.env == "local",
        log_level=settings.app.log_level.lower(),
    )


if __name__ == "__main__":
    main()
