"""并行调度搜索适配器 + RRF 合并（方案 3.4 SearchOrchestrator）。

失败策略：单路超时/报错只记录，不阻塞；至少一路成功即继续；
导航类查询只走权重最高的一路，减少无意义开销。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from packages.core.config import RankingConfig
from packages.core.models import Candidate, QuerySpec, SearchIntent
from packages.providers.base import ProviderError, SearchProvider
from packages.rank.fusion import fuse_rrf

logger = logging.getLogger(__name__)


@dataclass
class RetrieveOutcome:
    candidates: list[Candidate] = field(default_factory=list)
    providers_used: list[str] = field(default_factory=list)
    providers_failed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class SearchOrchestrator:
    def __init__(
        self,
        providers: dict[str, SearchProvider],
        config: RankingConfig,
        tracking_params: list[str] | None = None,
    ) -> None:
        self._providers = providers
        self._config = config
        self._tracking_params = tracking_params

    def _select_providers(self, intent: SearchIntent) -> list[SearchProvider]:
        items = sorted(self._providers.values(), key=lambda p: p.weight, reverse=True)
        if not items:
            return []
        if intent.query_type.value == "navigate":
            return items[:1]
        if intent.query_type.value in ("compare", "recommend"):
            return items[:3]
        return items[:2]

    async def retrieve(
        self,
        plan: list[QuerySpec],
        intent: SearchIntent,
        *,
        top_k: int = 10,
        time_range: str | None = None,
        sites: list[str] | None = None,
    ) -> RetrieveOutcome:
        outcome = RetrieveOutcome()
        selected = self._select_providers(intent)
        if not selected:
            outcome.errors.append("no_provider_available")
            return outcome

        async def call(provider: SearchProvider, spec: QuerySpec) -> tuple[float, list, str | None]:
            # sites 只传用户显式限定的站点；意图推断出的「偏好站点」已经体现在检索式里，
            # 直接作为硬过滤会让候选池瞬间归零。
            try:
                hits = await asyncio.wait_for(
                    provider.search(
                        spec.query,
                        top_k=top_k,
                        time_range=time_range,
                        sites=sites or None,
                    ),
                    timeout=provider.timeout + 0.5,
                )
                return spec.weight * provider.weight, hits, None
            except (ProviderError, asyncio.TimeoutError) as exc:
                message = f"{provider.name}:{type(exc).__name__}:{exc}"
                outcome.errors.append(message)
                return spec.weight * provider.weight, [], message
            except Exception as exc:  # noqa: BLE001 - 供应商异常一律降级
                message = f"{provider.name}:unexpected:{exc}"
                outcome.errors.append(message)
                logger.warning(
                    "搜索源异常",
                    extra={"extra_fields": {"provider": provider.name, "error": str(exc)}},
                )
                return spec.weight * provider.weight, [], message

        tasks = [call(provider, spec) for provider in selected for spec in plan]
        results = await asyncio.gather(*tasks)

        ranked_lists: list[tuple[float, list]] = []
        used: set[str] = set()
        failed: set[str] = set()
        for weight, hits, error in results:
            if error:
                failed.add(error.split(":", 1)[0])
            if hits:
                ranked_lists.append((weight, hits))
                used.add(hits[0].provider)

        outcome.candidates = fuse_rrf(
            ranked_lists, k=self._config.rrf_k, tracking_params=self._tracking_params
        )[
            : self._config.retrieve_top_n
        ]
        outcome.providers_used = sorted(used)
        # 只有真正报错/超时的源才算失败，返回 0 条属于正常覆盖边界
        outcome.providers_failed = sorted(failed - used)
        return outcome
