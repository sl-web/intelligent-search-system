"""配置加载：YAML 为骨架，环境变量做覆盖。

方案 7.8：敏感信息只从环境变量读取，YAML 只放 api_key_env 占位符；
启动时用 Pydantic 校验完整性，缺必填项直接失败。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"


class AppConfig(BaseModel):
    name: str = "smart-search-agent"
    env: str = "local"
    host: str = "0.0.0.0"
    port: int = 8080
    top_k: int = 5
    max_top_k: int = 10
    request_timeout_seconds: float = 12.0
    query_min_chars: int = 2
    query_max_chars: int = 500
    log_level: str = "INFO"
    api_token: str | None = None
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


class ProviderConfig(BaseModel):
    """单个搜索源配置。新增供应商只需实现 search() 并在 YAML 注册。"""

    enabled: bool = False
    kind: str = "http"
    weight: float = 1.0
    timeout_seconds: float = 2.0
    top_k: int = 10
    base_url: str | None = None
    api_key_env: str | None = None
    auto_enable_with_key: bool = True
    source_type: str = "web"
    options: dict[str, Any] = Field(default_factory=dict)

    def resolve_api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        return os.getenv(self.api_key_env) or None

    def is_active(self) -> bool:
        if not self.enabled:
            return False
        if self.api_key_env and self.auto_enable_with_key and not self.resolve_api_key():
            return False
        return True


class RankingConfig(BaseModel):
    coarse_top_n: int = 20
    rerank_top_n: int = 15
    retrieve_top_n: int = 40
    rrf_k: int = 60
    mmr_lambda: float = 0.70
    max_per_domain: int = 2
    min_final_score: float = 0.25
    min_source_types: int = 2
    coarse_weights: dict[str, float] = Field(
        default_factory=lambda: {"bm25": 0.45, "vector": 0.35, "source": 0.20}
    )
    weights: dict[str, dict[str, float]] = Field(default_factory=dict)
    unified_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "sem": 0.35,
            "kw": 0.20,
            "auth": 0.15,
            "rec": 0.15,
            "qual": 0.10,
            "div": 0.05,
        }
    )
    half_life_days: dict[str, float] = Field(default_factory=dict)
    penalties: dict[str, float] = Field(
        default_factory=lambda: {
            "spam": 0.25,
            "stale": 0.15,
            "paywall": 0.2,
            "duplicate": 0.3,
            "offtopic": 0.3,
        }
    )

    def weights_for(self, query_type: str) -> dict[str, float]:
        default = {"relevance": 0.40, "density": 0.20, "credibility": 0.25, "recency": 0.15}
        return {**default, **self.weights.get(query_type, {})}

    def mmr_lambda_for(self, query_type: str) -> float:
        # 方案 4.8：事实核查提高 λ 保相关，学习资料降低 λ 保多样
        return {"fact": 0.85, "latest": 0.75, "recommend": 0.60, "howto": 0.65}.get(
            query_type, self.mmr_lambda
        )

    def half_life_for(self, query_type: str) -> float:
        default = {"latest": 7.0, "fact": 180.0, "compare": 365.0, "howto": 730.0}
        return float(self.half_life_days.get(query_type, default.get(query_type, 365.0)))


class FetchConfig(BaseModel):
    enabled: bool = True
    max_concurrency: int = 16
    per_domain_concurrency: int = 2
    timeout_seconds: float = 5.0
    connect_timeout_seconds: float = 2.0
    max_body_bytes: int = 2 * 1024 * 1024
    max_content_chars: int = 12000
    rerank_content_chars: int = 1500
    min_content_chars: int = 100
    low_quality_chars: int = 300
    min_paragraphs: int = 3
    max_link_density: float = 0.40
    user_agent: str = "SmartSearchBot/1.0 (+https://example.com/contact)"
    respect_robots: bool = True


class DedupConfig(BaseModel):
    simhash_hamming_threshold: int = 3
    semantic_similarity_threshold: float = 0.95
    semantic_prefix_chars: int = 1000
    tracking_params: list[str] = Field(
        default_factory=lambda: [
            "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
            "fbclid", "gclid", "spm", "from", "ref", "share_token",
        ]
    )


class SummaryConfig(BaseModel):
    enabled: bool = True
    max_chars: int = 220
    citation_overlap_threshold: float = 0.35
    evidence_chars: int = 900
    min_sentences: int = 1


class LLMConfig(BaseModel):
    provider: str = "deepseek"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    cheap_model: str = "deepseek-chat"
    api_key_env: str = "DEEPSEEK_API_KEY"
    timeout_seconds: float = 25.0
    temperature: float = 0.0
    max_retries: int = 2
    # 无可用 key 时是否使用内置启发式实现（保证系统可离线跑通全链路）
    allow_heuristic_fallback: bool = True

    def resolve_api_key(self) -> str | None:
        return os.getenv(self.api_key_env) or None


class EmbeddingConfig(BaseModel):
    base_url: str | None = None
    model: str = "BAAI/bge-m3"
    api_key_env: str = "EMBEDDING_API_KEY"
    dim: int = 1024
    timeout_seconds: float = 8.0
    # 未配置服务时使用确定性 hashing 向量，保证语义分数可用
    allow_hashing_fallback: bool = True

    def resolve_api_key(self) -> str | None:
        return os.getenv(self.api_key_env) or None


class StorageConfig(BaseModel):
    driver: str = "sqlite"  # sqlite | postgres | none
    sqlite_path: str = "data/smart_search.db"
    database_url: str | None = None
    keep_runs_in_memory: int = 200


class CacheConfig(BaseModel):
    driver: str = "memory"  # memory | redis
    redis_url: str | None = None
    query_ttl_seconds: int = 900
    intent_ttl_seconds: int = 86400
    page_ttl_seconds: int = 21600
    ttl_jitter_ratio: float = 0.1


class RateLimitConfig(BaseModel):
    enabled: bool = True
    per_minute: int = 20
    burst: int = 5
    debug_per_minute: int = 60


class Settings(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    ranking: RankingConfig = Field(default_factory=RankingConfig)
    fetch: FetchConfig = Field(default_factory=FetchConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    summary: SummaryConfig = Field(default_factory=SummaryConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    authority: dict[str, Any] = Field(default_factory=dict)

    @field_validator("providers")
    @classmethod
    def _need_one_provider(cls, value: dict[str, ProviderConfig]) -> dict[str, ProviderConfig]:
        if not value:
            raise ValueError("至少需要配置一个搜索源")
        return value

    def active_providers(self) -> dict[str, ProviderConfig]:
        return {name: cfg for name, cfg in self.providers.items() if cfg.is_active()}


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在：{path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _apply_env(raw: dict[str, Any]) -> dict[str, Any]:
    app = raw.setdefault("app", {})
    storage = raw.setdefault("storage", {})
    cache = raw.setdefault("cache", {})

    def pick(env: str) -> str | None:
        value = os.getenv(env)
        return value if value else None

    if v := pick("APP_ENV"):
        app["env"] = v
    if v := pick("APP_PORT"):
        app["port"] = int(v)
    if v := pick("LOG_LEVEL"):
        app["log_level"] = v.upper()
    if v := pick("API_TOKEN"):
        app["api_token"] = v
    if v := pick("DATABASE_URL"):
        storage["database_url"] = v
        storage["driver"] = "postgres"
    if v := pick("STORAGE_DRIVER"):
        storage["driver"] = v
    if v := pick("REDIS_URL"):
        cache["redis_url"] = v
        cache["driver"] = "redis"
    if v := pick("DEEPSEEK_BASE_URL"):
        raw.setdefault("llm", {})["base_url"] = v
    if v := pick("DEEPSEEK_MODEL"):
        raw.setdefault("llm", {})["model"] = v
    if v := pick("EMBEDDING_BASE_URL"):
        raw.setdefault("embedding", {})["base_url"] = v
    return raw


@lru_cache(maxsize=1)
def get_settings(config_path: str | None = None) -> Settings:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    raw = _apply_env(_read_yaml(path))
    return Settings.model_validate(raw)


def reload_settings(config_path: str | None = None) -> Settings:
    get_settings.cache_clear()
    return get_settings(config_path)
