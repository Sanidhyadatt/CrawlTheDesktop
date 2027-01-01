"""Local Ollama HTTP client built on Python stdlib urllib.request."""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from typing import Any

from spidy.core.config import LLMConfig
from spidy.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse


class OllamaClient(LLMProvider):
    """Async Ollama chat client using stdlib urllib.request in a worker thread.

    Gracefully handles connection errors, timeouts, and malformed payloads
    without crashing Spidy if Ollama is not running.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "llama3.2:3b",
        *,
        timeout_seconds: float = 30.0,
        temperature: float = 0.7,
        num_ctx: int = 2048,
        num_gpu: int = 0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature
        self._num_ctx = num_ctx
        self._num_gpu = num_gpu

    @classmethod
    def from_config(cls, config: LLMConfig) -> OllamaClient:
        """Construct an OllamaClient from a validated LLMConfig."""
        return cls(
            base_url=config.ollama_base_url,
            model=config.ollama_model,
            timeout_seconds=config.timeout_seconds,
            temperature=config.temperature,
            num_ctx=config.num_ctx,
            num_gpu=config.num_gpu,
        )

    @property
    def name(self) -> str:
        return "ollama"

    @property
    def is_local(self) -> bool:
        return True

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def model(self) -> str:
        return self._model

    def _post_json(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base_url}{endpoint}"
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_seconds) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise LLMProviderError(
                f"Ollama HTTP {exc.code} at {url}: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMProviderError(
                f"Could not reach Ollama at {self._base_url}. Is Ollama running? ({exc})"
            ) from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise LLMProviderError(f"Ollama returned invalid JSON: {exc}") from exc

        if not isinstance(parsed, dict):
            raise LLMProviderError("Ollama response payload must be a JSON object")
        return parsed

    def _get_status(self, endpoint: str) -> bool:
        url = f"{self._base_url}{endpoint}"
        request = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=min(self._timeout_seconds, 5.0)) as resp:
                return 200 <= getattr(resp, "status", 200) < 300
        except Exception:  # noqa: BLE001
            return False

    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        image_jpeg_bytes: bytes | None = None,
    ) -> LLMResponse:
        """Send a chat completion request to Ollama's /api/chat endpoint."""
        target_model = model or self._model
        target_temp = self._temperature if temperature is None else temperature

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": target_temp,
                "num_ctx": self._num_ctx,
                "num_gpu": self._num_gpu,
            },
        }

        start = time.perf_counter()
        raw = await asyncio.to_thread(self._post_json, "/api/chat", payload)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        message_obj = raw.get("message")
        if not isinstance(message_obj, dict) or "content" not in message_obj:
            raise LLMProviderError(f"Unexpected Ollama response structure: {raw!r}")

        return LLMResponse(
            content=str(message_obj["content"]),
            model=str(raw.get("model", target_model)),
            provider=self.name,
            latency_ms=latency_ms,
            raw=raw,
        )

    async def health_check(self) -> bool:
        """Check whether the local Ollama server is responding."""
        return await asyncio.to_thread(self._get_status, "/api/tags")
