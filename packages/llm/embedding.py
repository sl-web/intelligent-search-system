"""向量化：优先 BGE-M3（OpenAI 兼容 /embeddings），否则确定性 hashing 向量。

hashing 向量不是语义模型，但能提供稳定的词面相似度基线，
让去重、MMR、粗排在没有 GPU / 没有 embedding 服务时依然可运行、可单测。
"""

from __future__ import annotations

import hashlib
import math

import httpx

from packages.core.config import EmbeddingConfig
from packages.rank.tokenize import tokenize


def hashing_embedding(text: str, dim: int = 1024) -> list[float]:
    vector = [0.0] * dim
    tokens = tokenize(text or "")
    if not tokens:
        return vector
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    for token, freq in counts.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[idx] += sign * (1.0 + math.log(1 + freq))
    norm = math.sqrt(sum(v * v for v in vector))
    if norm > 0:
        vector = [v / norm for v in vector]
    return vector


class Embedder:
    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        self._client: httpx.AsyncClient | None = None
        self._remote_ok = bool(config.base_url)

    @property
    def mode(self) -> str:
        return f"remote:{self._config.model}" if self._remote_ok else "hashing"

    @property
    def dim(self) -> int:
        return self._config.dim

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {}
            if key := self._config.resolve_api_key():
                headers["Authorization"] = f"Bearer {key}"
            self._client = httpx.AsyncClient(
                base_url=(self._config.base_url or "").rstrip("/"),
                timeout=httpx.Timeout(self._config.timeout_seconds, connect=3.0),
                headers=headers,
            )
        return self._client

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self._remote_ok:
            return [hashing_embedding(t, self.dim) for t in texts]
        try:
            resp = await self._http().post(
                "/embeddings", json={"model": self._config.model, "input": texts}
            )
            resp.raise_for_status()
            data = resp.json().get("data", [])
            vectors = [item["embedding"] for item in sorted(data, key=lambda d: d.get("index", 0))]
            if len(vectors) != len(texts):
                raise ValueError("embedding 数量不匹配")
            return vectors
        except Exception:  # noqa: BLE001 - 远端不可用时回退，不阻塞搜索
            self._remote_ok = False
            return [hashing_embedding(t, self.dim) for t in texts]

    async def embed(self, text: str) -> list[float]:
        vectors = await self.embed_many([text])
        return vectors[0] if vectors else [0.0] * self.dim

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
