from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx


class ProviderError(Exception):
    """Raised when an upstream model provider fails or times out."""


@dataclass(frozen=True)
class ProviderResponse:
    content: str
    model: str
    input_tokens: int
    output_tokens: int


class ModelProvider(ABC):
    """Unified interface for LLM model providers."""

    @abstractmethod
    async def chat(self, model: str, prompt: str, *, timeout: float = 45.0) -> ProviderResponse:
        """Send a prompt to the specified model and return text + token usage."""


class SarvamProvider(ModelProvider):
    """Sarvam Token Factory (OpenAI-compatible v2 API) provider."""

    BASE_URL = "https://api.sarvam.ai/v2"

    def __init__(self, api_key: str | None = None, base_url: str = BASE_URL) -> None:
        self._api_key = api_key if api_key is not None else os.environ.get("SARVAM_API_KEY", "")
        self.base_url = base_url.rstrip("/")

    async def chat(self, model: str, prompt: str, *, timeout: float = 45.0) -> ProviderResponse:
        api_key = self._api_key or os.environ.get("SARVAM_API_KEY", "")
        if not api_key:
            raise ProviderError("SARVAM_API_KEY environment variable is not set")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8192,
        }

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(f"{model} timed out after {timeout}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"{model} request failed: {exc}") from exc

        if resp.status_code >= 400:
            raise ProviderError(f"{model} returned HTTP {resp.status_code}: {resp.text[:200]}")

        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            input_tokens = int(usage.get("prompt_tokens", 0))
            output_tokens = int(usage.get("completion_tokens", 0))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError(f"{model} returned malformed response payload") from exc

        if not isinstance(content, str) or not content.strip():
            raise ProviderError(f"{model} returned empty or null content")

        return ProviderResponse(
            content=content,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


class FakeProvider(ModelProvider):
    """Offline deterministic provider for evals and tests without an API key."""

    def __init__(
        self,
        fail_models: set[str] | None = None,
        timeout_models: set[str] | None = None,
    ) -> None:
        self.fail_models = fail_models or set()
        self.timeout_models = timeout_models or set()
        self.calls: list[tuple[str, str]] = []

    async def chat(self, model: str, prompt: str, *, timeout: float = 45.0) -> ProviderResponse:
        self.calls.append((model, prompt))
        if model in self.timeout_models:
            raise ProviderError(f"{model} timed out (simulated)")
        if model in self.fail_models:
            raise ProviderError(f"{model} failed (simulated)")

        words = max(1, len(prompt.split()))
        input_tokens = words * 2 + 12
        output_tokens = 32 if model == "sarvam-105b" else 96
        return ProviderResponse(
            content=f"[{model}] Simulated answer for: {prompt[:80]}",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
