"""来源权威度分档（方案 4.10）。分档表放在配置里，运营可维护。"""

from __future__ import annotations

from typing import Any

from packages.rank.dedup import extract_domain

TIER_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
TIER_LABEL = {"A": "官方/权威", "B": "较权威", "C": "一般", "D": "低质", "E": "已屏蔽"}


class AuthorityResolver:
    def __init__(self, authority_config: dict[str, Any]) -> None:
        cfg = authority_config or {}
        self._tier_scores: dict[str, float] = cfg.get("tiers", {}) or {}
        self._suffix_rules: list[tuple[str, str]] = [
            (str(item[0]), str(item[1])) for item in (cfg.get("suffix_rules") or []) if len(item) == 2
        ]
        self._domain_rules: dict[str, str] = {
            str(k).lower(): str(v) for k, v in (cfg.get("domain_rules") or {}).items()
        }
        self._path_keywords: list[str] = [str(p).lower() for p in (cfg.get("official_path_keywords") or [])]
        self._blocklist: set[str] = {str(d).lower() for d in (cfg.get("blocklist") or [])}

    def is_blocked(self, url: str, domain: str | None = None) -> bool:
        host = (domain or extract_domain(url) or "").lower()
        if not host:
            return False
        if host in self._blocklist:
            return True
        return any(host.endswith("." + blocked) for blocked in self._blocklist)

    def tier_of(self, url: str, domain: str | None = None) -> str:
        host = (domain or extract_domain(url) or "").lower()
        if not host:
            return "C"
        if self.is_blocked(url, host):
            return "E"
        rule = self._domain_rules.get(host)
        if rule:
            return rule
        for suffix, tier in self._suffix_rules:
            if host.endswith(suffix):
                return tier
        # 官方文档路径加成
        lower_url = (url or "").lower()
        if any(kw in lower_url for kw in self._path_keywords) and any(
            token in host for token in ("docs", "developer", "developer")
        ):
            return "B"
        return "C"

    def score_of(self, url: str, domain: str | None = None) -> tuple[str, float]:
        tier = self.tier_of(url, domain)
        base = float(self._tier_scores.get(tier, 0.55))
        return tier, base

    def score_for_tier(self, tier: str) -> float:
        return float(self._tier_scores.get(tier, 0.55))

    def source_prior(self, tier: str) -> float:
        """粗排用的来源先验，映射到 0~1。"""
        return {
            "A": 1.0,
            "B": 0.8,
            "C": 0.5,
            "D": 0.15,
            "E": 0.0,
        }.get(tier, 0.5)
