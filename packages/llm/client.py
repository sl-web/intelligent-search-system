"""LLM 客户端：OpenAI 兼容协议（DeepSeek / 自建网关）。

没有可用 API Key 时 available=False，上层自动走启发式实现，
保证整条链路在离线环境仍可跑通、可评测。
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from packages.core.config import LLMConfig


class LLMError(RuntimeError):
    pass


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    def merge(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.calls += other.calls

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "calls": self.calls,
        }


def extract_json(text: str) -> Any:
    """模型偶尔会包一层 ```json 或加解释；做保守剥离。"""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"```\s*$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = cleaned.find(opener)
        end = cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise LLMError("JSON 解析失败")


@dataclass
class LLMClient:
    config: LLMConfig
    _client: httpx.AsyncClient | None = None
    usage: Usage = field(default_factory=Usage)

    @property
    def model(self) -> str:
        return self.config.model

    @property
    def cheap_model(self) -> str:
        return self.config.cheap_model or self.config.model

    @property
    def available(self) -> bool:
        return bool(self.config.resolve_api_key())

    @property
    def mode(self) -> str:
        return f"llm:{self.config.model}" if self.available else "heuristic"

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.config.base_url.rstrip("/"),
                timeout=httpx.Timeout(self.config.timeout_seconds, connect=5.0),
            )
        return self._client

    async def chat(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> str:
        if not self.available:
            raise LLMError("LLM 未配置 API Key")
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": [],
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if system:
            payload["messages"].append({"role": "system", "content": system})
        payload["messages"].append({"role": "user", "content": prompt})
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                resp = await self._http().post(
                    "/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {self.config.resolve_api_key()}"},
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"upstream {resp.status_code}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                data = resp.json()
                usage = data.get("usage") or {}
                self.usage.merge(
                    Usage(
                        prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                        completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                        calls=1,
                    )
                )
                return (data["choices"][0]["message"]["content"] or "").strip()
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_error = exc
                if attempt >= self.config.max_retries:
                    break
                await asyncio.sleep((2**attempt) * 0.4 + random.uniform(0, 0.2))
        raise LLMError(f"LLM 调用失败：{last_error}")

    async def chat_json(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str | None = None,
        max_tokens: int = 1200,
    ) -> Any:
        text = await self.chat(
            prompt, model=model, system=system, max_tokens=max_tokens, json_mode=True
        )
        return extract_json(text)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
