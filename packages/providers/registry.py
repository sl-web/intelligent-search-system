"""搜索源注册表：配置驱动，新增供应商不改编排层。"""

from __future__ import annotations

import logging

from packages.core.config import Settings
from packages.providers.base import SearchProvider
from packages.providers.duckduckgo import DuckDuckGoProvider
from packages.providers.local_corpus import LocalCorpusProvider
from packages.providers.tavily import TavilyProvider

logger = logging.getLogger(__name__)

_BUILDERS = {
    "tavily": TavilyProvider,
    "duckduckgo": DuckDuckGoProvider,
    "local_corpus": LocalCorpusProvider,
}


def build_providers(settings: Settings) -> dict[str, SearchProvider]:
    providers: dict[str, SearchProvider] = {}
    for name, config in settings.providers.items():
        if not config.is_active():
            continue
        builder = _BUILDERS.get(name)
        if builder is None:
            logger.warning("未注册的搜索源，已跳过", extra={"extra_fields": {"provider": name}})
            continue
        try:
            providers[name] = builder(config)
        except Exception as exc:  # noqa: BLE001 - 单源初始化失败不阻塞启动
            logger.warning(
                "搜索源初始化失败",
                extra={"extra_fields": {"provider": name, "error": str(exc)}},
            )
    if not providers:
        logger.warning(
            "没有可用搜索源，系统将以空结果运行；请配置 TAVILY_API_KEY 或启用 local_corpus"
        )
    return providers


async def close_providers(providers: dict[str, SearchProvider]) -> None:
    for provider in providers.values():
        try:
            await provider.close()
        except Exception:  # noqa: BLE001
            pass
