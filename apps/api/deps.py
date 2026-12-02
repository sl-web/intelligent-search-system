"""依赖装配：所有能力层组件在进程启动时构建一次，请求间复用连接池。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from packages.core.cache import Cache
from packages.core.config import Settings
from packages.core.ratelimit import RateLimiter
from packages.fetch.fetcher import ContentFetcher
from packages.graph.nodes import Deps
from packages.graph.pipeline import SearchPipeline
from packages.intent.parser import IntentParser
from packages.intent.planner import QueryPlanner
from packages.llm.client import LLMClient
from packages.llm.embedding import Embedder
from packages.providers.orchestrator import SearchOrchestrator
from packages.providers.registry import build_providers, close_providers
from packages.rank.authority import AuthorityResolver
from packages.rank.dedup import Deduplicator
from packages.rank.rerank import Reranker
from packages.storage.repository import Repository, build_repository
from packages.summarize.summarizer import Summarizer

logger = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    cache: Cache
    llm: LLMClient
    embedder: Embedder
    providers: dict
    repository: Repository
    pipeline: SearchPipeline
    limiter: RateLimiter
    deps: Deps
    extras: dict = field(default_factory=dict)

    async def aclose(self) -> None:
        await close_providers(self.providers)
        await self.cache.close()
        await self.llm.close()
        await self.embedder.close()
        await self.repository.close()
        await self.limiter.close()
        if self.deps.fetcher:
            await self.deps.fetcher.close()


async def build_container(settings: Settings) -> Container:
    cache = Cache(settings.cache)
    llm = LLMClient(settings.llm)
    embedder = Embedder(settings.embedding)
    providers = build_providers(settings)
    repository = await build_repository(settings.storage)

    fetcher = ContentFetcher(settings.fetch, cache, page_ttl=settings.cache.page_ttl_seconds)
    authority = AuthorityResolver(settings.authority)
    deps = Deps(
        settings=settings,
        intent_parser=IntentParser(llm, cache, settings.cache.intent_ttl_seconds),
        planner=QueryPlanner(llm),
        orchestrator=SearchOrchestrator(
            providers, settings.ranking, settings.dedup.tracking_params
        ),
        fetcher=fetcher,
        deduplicator=Deduplicator(settings.dedup),
        authority=authority,
        embedder=embedder,
        reranker=Reranker(llm, settings.ranking, settings.fetch),
        summarizer=Summarizer(llm, settings.summary),
        cache=cache,
        llm=llm,
    )
    pipeline = SearchPipeline(deps, repository)
    limiter = RateLimiter(settings.rate_limit, settings.cache.redis_url)

    logger.info(
        "服务装配完成",
        extra={
            "extra_fields": {
                "engine": pipeline.engine,
                "providers": list(providers),
                "llm": llm.mode,
                "embedding": embedder.mode,
                "storage": repository.backend,
            }
        },
    )
    return Container(
        settings=settings,
        cache=cache,
        llm=llm,
        embedder=embedder,
        providers=providers,
        repository=repository,
        pipeline=pipeline,
        limiter=limiter,
        deps=deps,
    )
