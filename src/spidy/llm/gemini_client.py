"""Gemini client using google-genai v3 Interactions API with multimodal JPEG support."""

from __future__ import annotations

import asyncio
import base64
import importlib
import os
import time
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from spidy.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse

DEFAULT_GEMINI_MODELS: tuple[str, ...] = ("gemini-helium", "gemini-3.5-flash-lite")


def _resolve_gemini_api_key(explicit_key: str = "", env_path: Path | None = Path(".env")) -> str:
    if explicit_key.strip():
        return explicit_key.strip()
    env_val = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_val:
        return env_val
    if env_path is not None and env_path.exists():
        vals = dotenv_values(env_path)
        dotenv_key = str(vals.get("GEMINI_API_KEY") or "").strip()
        if dotenv_key:
            return dotenv_key
    return ""


def _format_messages_as_prompt(messages: list[LLMMessage]) -> str:
    """Flatten system/user/assistant turns into a clean prompt for Interactions API."""
    parts: list[str] = []
    for msg in messages:
        if msg.role == "system":
            parts.append(f"[System]\n{msg.content}")
        elif msg.role == "assistant":
            parts.append(f"Assistant: {msg.content}")
        else:
            parts.append(f"User: {msg.content}")
    return "\n\n".join(parts)


class GeminiClient(LLMProvider):
    """Cloud Gemini provider built on google-genai v3 `client.interactions.create(...)`.

    - Uses `store=False` and `generation_config={"thinking_level": "minimal"}`.
    - Never passes deprecated `thinking_budget` or `top_k`.
    - Supports multimodal base64 JPEG input.
    - Fails fast on 429/503/timeout/network errors without tight retry loops so
      `LLMRouter` immediately falls back to the next provider.
    """

    def __init__(
        self,
        *,
        model: str = "gemini-helium",
        provider_name: str | None = None,
        api_key: str = "",
        timeout_seconds: float = 30.0,
        env_path: Path | None = Path(".env"),
    ) -> None:
        self._model = model
        self._provider_name = provider_name or self._default_provider_name(model)
        self._api_key = _resolve_gemini_api_key(api_key, env_path=env_path)
        self._timeout_seconds = timeout_seconds
        self._client: Any = None

    @staticmethod
    def _default_provider_name(model: str) -> str:
        lower = model.lower()
        if "helium" in lower:
            return "gemini_helium"
        if "flash-lite" in lower or "flash_lite" in lower:
            return "gemini_flash_lite"
        return f"gemini_{lower.replace('-', '_').replace('.', '_')}"

    @property
    def name(self) -> str:
        return self._provider_name

    @property
    def is_local(self) -> bool:
        return False

    @property
    def model(self) -> str:
        return self._model

    @property
    def has_api_key(self) -> bool:
        return bool(self._api_key)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise LLMProviderError("GEMINI_API_KEY is not configured.")
        try:
            genai = importlib.import_module("google.genai")
            self._client = genai.Client(api_key=self._api_key)
            return self._client
        except ImportError as exc:
            raise LLMProviderError(
                "google-genai package is not installed (install with `pip install google-genai`)."
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise LLMProviderError(f"Failed to initialize Gemini client: {exc}") from exc

    def _create_interaction_sync(
        self,
        *,
        target_model: str,
        prompt: str,
        image_jpeg_bytes: bytes | None,
    ) -> Any:
        client = self._get_client()

        interaction_input: Any
        if image_jpeg_bytes is not None:
            b64_jpeg = base64.b64encode(image_jpeg_bytes).decode("ascii")
            interaction_input = [
                {"type": "text", "text": prompt},
                {"type": "image", "data": b64_jpeg, "mime_type": "image/jpeg"},
            ]
        else:
            interaction_input = prompt

        try:
            return client.interactions.create(
                model=target_model,
                input=interaction_input,
                store=False,
                generation_config={"thinking_level": "minimal"},
            )
        except TimeoutError as exc:
            raise LLMProviderError(f"Gemini request timed out: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            msg = str(exc)
            if status == 429 or "429" in msg or "RESOURCE_EXHAUSTED" in msg.upper():
                raise LLMProviderError(f"Gemini rate limited (429): {msg}") from exc
            if status == 503 or "503" in msg or "UNAVAILABLE" in msg.upper():
                raise LLMProviderError(f"Gemini overloaded (503): {msg}") from exc
            raise LLMProviderError(f"Gemini API error ({self._provider_name}): {msg}") from exc

    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        image_jpeg_bytes: bytes | None = None,
    ) -> LLMResponse:
        """Send a text or multimodal JPEG interaction to Gemini without retries."""
        target_model = model or self._model
        prompt = _format_messages_as_prompt(messages)

        start = time.perf_counter()
        try:
            interaction = await asyncio.wait_for(
                asyncio.to_thread(
                    self._create_interaction_sync,
                    target_model=target_model,
                    prompt=prompt,
                    image_jpeg_bytes=image_jpeg_bytes,
                ),
                timeout=self._timeout_seconds,
            )
        except TimeoutError as exc:
            raise LLMProviderError(
                f"Gemini request timed out after {self._timeout_seconds}s"
            ) from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        output_text = getattr(interaction, "output_text", None)
        if not output_text or not str(output_text).strip():
            raise LLMProviderError(
                f"Gemini ({target_model}) returned empty output_text."
            )

        return LLMResponse(
            content=str(output_text).strip(),
            model=target_model,
            provider=self.name,
            latency_ms=latency_ms,
        )

    async def health_check(self) -> bool:
        return bool(self._api_key)
