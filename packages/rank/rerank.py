"""两阶段重排的第二阶段（方案 4.7）：LLM 四维打分 + 规则惩罚项。

- 分级策略：fact / navigate 跳过 LLM，走启发式 + Cross-Encoder 替身（词面向量分）；
- 对比 / 最新 / 推荐 / 教程 走 LLM，候选限制 rerank_top_n；
- 模型失败或输出不完整时按维度默认 3 分处理，整批失败退回启发式，绝不让请求失败。
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime, timezone

from packages.core.config import FetchConfig, RankingConfig
from packages.core.models import Candidate, ScoreDetail, SearchIntent
from packages.llm.client import LLMClient, LLMError
from packages.rank.recency import recency_to_scale

RERANK_PROMPT = """你是搜索相关性评估员。根据用户意图，对候选内容打分。
只输出 JSON 数组，不要输出解释性文字。每个元素包含 id、relevance、density、credibility、recency、reason。
四个维度均为 1 到 5 的整数，reason 不超过 40 字。无法判断时给 3 分，不要编造候选之外的信息。

用户意图：{intent}
查询类型：{query_type}
候选：
{candidates}
"""

SPAM_MARKERS = ("点击查看", "限时优惠", "扫码加微信", "广告", "推广", "免费领取", "bootcamp 招生")
PAYWALL_MARKERS = ("订阅后阅读", "付费阅读", "开通会员", "登录后查看全文", "剩余内容需付费")
AUTHOR_MARKERS = ("作者", "文 /", "文/", "by ", "责任编辑", "编辑：")

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")
_LIST_MARKERS = ("1.", "2.", "•", "- ", "步骤", "首先", "其次", "最后", "对比", "表格")


def _heuristic_detail(cand: Candidate, intent: SearchIntent) -> ScoreDetail:
    """无 LLM 时的确定性打分：语义 + 关键词 + 结构信号 + 权威 + 时效。"""
    text = f"{cand.title}\n{(cand.content or cand.snippet)[:2000]}"
    numbers = len(_NUMBER_RE.findall(text))
    list_hits = sum(1 for m in _LIST_MARKERS if m in text)
    length = len(cand.content or cand.snippet)
    entity_hits = sum(1 for e in intent.entities if e and e.lower() in text.lower())

    # 词面覆盖优先：hashing 向量的语义分只作辅助，避免专有名词无关的假相似
    relevance = 1 + 4 * (0.72 * cand.kw_coverage + 0.28 * cand.semantic)
    relevance += min(0.6, 0.25 * entity_hits)
    if cand.kw_coverage == 0 and cand.semantic < 0.12:
        relevance = min(relevance, 1.6)  # 完全不沾边的内容不因长文/数据多而虚高
    relevance = max(1.0, min(5.0, relevance))

    density = 2.0 + min(1.2, numbers / 8) + min(0.8, list_hits / 4)
    if length > 800:
        density += 0.4
    density = max(1.0, min(5.0, density))

    credibility = 1.0 + 4.0 * cand.authority_score
    if any(m in text for m in AUTHOR_MARKERS):
        credibility += 0.2
    if cand.published_at is not None:
        credibility += 0.1
    credibility = max(1.0, min(5.0, credibility))

    recency = recency_to_scale(cand.recency_score)

    reasons: list[str] = []
    if entity_hits:
        hit_names = "、".join(e for e in intent.entities if e.lower() in text.lower())[:36]
        reasons.append(f"覆盖实体 {hit_names}")
    if numbers:
        reasons.append(f"含 {numbers} 处数据")
    if list_hits:
        reasons.append("有结构化步骤/对比")
    if cand.authority_tier in ("A", "B"):
        reasons.append(f"来源属 {cand.authority_tier} 档")
    if cand.published_at is None:
        reasons.append("未标注发布时间")
    reason = "，".join(reasons[:3]) or "与意图部分匹配，需人工判断"

    return ScoreDetail(
        relevance=round(relevance, 2),
        density=round(density, 2),
        credibility=round(credibility, 2),
        recency=round(recency, 2),
        reason=reason,
    )


def compute_penalties(
    cand: Candidate, query_type: str, config: RankingConfig, relevance: float | None = None
) -> dict[str, float]:
    text = f"{cand.title} {cand.snippet} {cand.content[:500]}".lower()
    penalties: dict[str, float] = {}
    scale = config.penalties

    if cand.authority_tier in ("D", "E"):
        penalties["spam"] = scale.get("spam", 0.25)
    if any(m in text for m in SPAM_MARKERS):
        penalties["spam"] = max(penalties.get("spam", 0.0), scale.get("spam", 0.25) * 0.6)
    if any(m.lower() in text for m in PAYWALL_MARKERS):
        penalties["paywall"] = scale.get("paywall", 0.2)
    if query_type in ("latest", "fact") and cand.recency_score < 0.15:
        penalties["stale"] = scale.get("stale", 0.15)
    # 跑题惩罚：四维加权和用的是绝对分（1~5），权威度高、发布新的无关文档
    # 单靠 density/credibility/recency 也能拿到 0.5 以上，必须由惩罚项压制。
    if cand.kw_coverage < 0.12 and cand.semantic < 0.2:
        penalties["offtopic"] = scale.get("offtopic", 0.3)
    elif relevance is not None and relevance < 2.2:
        penalties["offtopic"] = round(scale.get("offtopic", 0.3) * 0.8, 3)
    return {k: round(v, 3) for k, v in penalties.items()}


def combine_final(detail: ScoreDetail, penalties: dict[str, float], weights: dict[str, float]) -> float:
    raw = (
        weights.get("relevance", 0.40) * detail.relevance
        + weights.get("density", 0.20) * detail.density
        + weights.get("credibility", 0.25) * detail.credibility
        + weights.get("recency", 0.15) * detail.recency
    ) / 5.0
    return round(max(0.0, min(1.0, raw - sum(penalties.values()))), 4)


class Reranker:
    def __init__(
        self,
        llm: LLMClient,
        config: RankingConfig,
        fetch_config: FetchConfig,
    ) -> None:
        self._llm = llm
        self._config = config
        self._fetch = fetch_config

    def _should_use_llm(self, query_type: str) -> bool:
        if not self._llm.available:
            return False
        return query_type in ("compare", "latest", "recommend", "howto")

    def _payload(self, candidates: Sequence[Candidate]) -> list[dict]:
        limit = self._fetch.rerank_content_chars
        return [
            {
                "id": c.id,
                "title": c.title[:160],
                "source": c.domain,
                "published_at": c.published_at.isoformat() if c.published_at else None,
                "content": (c.content or c.snippet)[:limit],
            }
            for c in candidates
        ]

    async def _llm_scores(
        self, candidates: Sequence[Candidate], intent: SearchIntent
    ) -> tuple[dict[str, dict], list[str]]:
        """批量打分，每批 5 条；返回 {candidate_id: detail} 与解析错误信息。"""
        results: dict[str, dict] = {}
        errors: list[str] = []
        batch_size = 5
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            prompt = RERANK_PROMPT.format(
                intent=intent.query,
                query_type=intent.query_type.value,
                candidates=json.dumps(self._payload(batch), ensure_ascii=False),
            )
            try:
                parsed = await self._llm.chat_json(prompt, model=self._llm.model, max_tokens=1400)
            except LLMError as exc:
                errors.append(f"rerank_batch_failed: {exc}")
                continue
            if isinstance(parsed, dict):
                parsed = next(
                    (v for v in parsed.values() if isinstance(v, list)),
                    [parsed],
                )
            if not isinstance(parsed, list):
                errors.append("rerank_parse_error: not a list")
                continue
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("id", "")).strip()
                if not cid:
                    continue
                results[cid] = item
        return results, errors

    async def rerank(
        self,
        candidates: Sequence[Candidate],
        intent: SearchIntent,
        *,
        query_type: str,
    ) -> tuple[list[Candidate], list[str]]:
        errors: list[str] = []
        weights = self._config.weights_for(query_type)
        targets = list(candidates[: max(self._config.rerank_top_n, 1)])

        llm_scores: dict[str, dict] = {}
        if self._should_use_llm(query_type):
            llm_scores, errors = await self._llm_scores(targets, intent)

        for cand in candidates:
            detail = _heuristic_detail(cand, intent)
            scored = llm_scores.get(cand.id)
            if scored:
                try:
                    detail.relevance = float(scored.get("relevance", detail.relevance))
                    detail.density = float(scored.get("density", detail.density))
                    detail.credibility = float(scored.get("credibility", detail.credibility))
                    detail.recency = float(scored.get("recency", detail.recency))
                    reason = str(scored.get("reason", "")).strip()
                    if reason:
                        detail.reason = reason[:80]
                except (TypeError, ValueError):
                    errors.append("rerank_value_error")
            for field in ("relevance", "density", "credibility", "recency"):
                setattr(detail, field, max(1.0, min(5.0, getattr(detail, field))))

            penalties = compute_penalties(cand, query_type, self._config, detail.relevance)
            detail.penalties = penalties
            detail.final = combine_final(detail, penalties, weights)
            cand.score_detail = detail
            cand.final_score = detail.final

        ordered = sorted(candidates, key=lambda c: c.final_score, reverse=True)
        return ordered, errors
