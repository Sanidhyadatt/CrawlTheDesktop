"""LLMRouter with Gemini primary, Ollama local fallback, and sensitive-window privacy guard."""

from __future__ import annotations

from collections.abc import Callable

from loguru import logger

from spidy.core.config import LLMConfig, PrivacyConfig, VisionConfig
from spidy.core.event_bus import EventBus
from spidy.core.events import LLMResponseEvent
from spidy.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse
from spidy.llm.gemini_client import GeminiClient
from spidy.llm.ollama_client import OllamaClient


class LLMRouter:
    """Routes chat completions across prioritized LLMProviders with privacy & sensitivity guards.

    When external calls are enabled (`allow_external_calls=True` and `local_only=False`),
    defaults to `llm.provider_order` (Gemini Helium -> Gemini 3.5 Flash-Lite -> local Ollama).
    If `local_only=True`, `allow_external_calls=False`, or the active external window title
    matches `vision.sensitive_window_keywords`, bypasses Gemini completely and routes
    directly to local Ollama.
    """

    def __init__(
        self,
        *,
        providers: list[LLMProvider] | None = None,
        llm_config: LLMConfig | None = None,
        privacy_config: PrivacyConfig | None = None,
        vision_config: VisionConfig | None = None,
        event_bus: EventBus | None = None,
        active_window_title_fn: Callable[[], str] | None = None,
    ) -> None:
        self._llm_config = llm_config or LLMConfig()
        self._privacy_config = privacy_config or PrivacyConfig()
        self._vision_config = vision_config or VisionConfig()
        self._event_bus = event_bus
        self._active_window_title_fn = active_window_title_fn

        if providers is not None:
            self._providers: list[LLMProvider] = list(providers)
        elif self._privacy_config.allow_external_calls:
            self._providers = self._build_providers_from_config()
        else:
            self._providers = [OllamaClient.from_config(self._llm_config)]

    def _build_providers_from_config(self) -> list[LLMProvider]:
        gemini_models = list(self._llm_config.gemini_models) or [
            "gemini-helium",
            "gemini-3.5-flash-lite",
        ]
        primary_gemini = gemini_models[0]
        secondary_gemini = gemini_models[1] if len(gemini_models) > 1 else "gemini-3.5-flash-lite"

        providers: list[LLMProvider] = []
        for entry in self._llm_config.provider_order:
            key = entry.strip().lower()
            if key == "ollama":
                providers.append(OllamaClient.from_config(self._llm_config))
            elif key == "gemini_helium":
                providers.append(
                    GeminiClient(
                        model=primary_gemini,
                        provider_name="gemini_helium",
                        api_key=self._llm_config.gemini_api_key,
                        timeout_seconds=self._llm_config.timeout_seconds,
                    )
                )
            elif key in {"gemini_flash_lite", "gemini_3_5_flash_lite"}:
                providers.append(
                    GeminiClient(
                        model=secondary_gemini,
                        provider_name="gemini_flash_lite",
                        api_key=self._llm_config.gemini_api_key,
                        timeout_seconds=self._llm_config.timeout_seconds,
                    )
                )
            elif key.startswith("gemini"):
                providers.append(
                    GeminiClient(
                        model=entry,
                        provider_name=key,
                        api_key=self._llm_config.gemini_api_key,
                        timeout_seconds=self._llm_config.timeout_seconds,
                    )
                )

        if not any(p.is_local for p in providers):
            providers.append(OllamaClient.from_config(self._llm_config))
        return providers

    @property
    def providers(self) -> tuple[LLMProvider, ...]:
        return tuple(self._providers)

    @property
    def is_local_only(self) -> bool:
        return bool(self._privacy_config.local_only or not self._privacy_config.allow_external_calls)

    def set_local_only(self, local_only: bool) -> None:
        """Toggle runtime local_only privacy mode without restarting Spidy."""
        self._privacy_config = self._privacy_config.model_copy(
            update={"local_only": bool(local_only)}
        )

    def register_provider(self, provider: LLMProvider, *, primary: bool = False) -> None:
        """Add an LLMProvider to the router (as failover by default, or primary)."""
        if primary:
            self._providers.insert(0, provider)
        else:
            self._providers.append(provider)

    def is_sensitive_window(self, window_title: str | None) -> bool:
        """Return True if the active window title matches any sensitive keyword."""
        if not window_title:
            return False
        lower = window_title.lower()
        return any(
            kw.lower() in lower
            for kw in self._vision_config.sensitive_window_keywords
            if kw.strip()
        )

    def can_use_cloud(self, active_window_title: str | None = None) -> tuple[bool, str]:
        """Determine whether cloud providers are permitted for this turn and why."""
        if self._privacy_config.local_only or not self._privacy_config.allow_external_calls:
            return False, "local_only"
        title = active_window_title
        if title is None and self._active_window_title_fn is not None:
            try:
                title = self._active_window_title_fn()
            except Exception:  # noqa: BLE001
                title = ""
        if self.is_sensitive_window(title):
            return False, "sensitive_window"
        if not any(not p.is_local for p in self._providers):
            return False, "local_only"
        return True, "primary"

    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        session_id: str = "default",
        model: str | None = None,
        temperature: float | None = None,
        image_jpeg_bytes: bytes | None = None,
        active_window_title: str | None = None,
    ) -> LLMResponse:
        """Attempt chat completion across eligible providers in priority order."""
        allow_cloud, base_reason = self.can_use_cloud(active_window_title)

        errors: list[str] = []
        eligible_count = 0
        had_prior_failure = False

        for provider in self._providers:
            if not provider.is_local and not allow_cloud:
                logger.bind(module="llm_router").debug(
                    "Bypassing external LLM provider '{}' (reason={}).",
                    provider.name,
                    base_reason,
                )
                continue

            eligible_count += 1
            try:
                if image_jpeg_bytes is not None:
                    response = await provider.chat(
                        messages,
                        model=model,
                        temperature=temperature,
                        image_jpeg_bytes=image_jpeg_bytes,
                    )
                else:
                    response = await provider.chat(
                        messages,
                        model=model,
                        temperature=temperature,
                    )

                reason = "fallback_error" if had_prior_failure else base_reason
                logger.bind(module="llm_router").info(
                    "[ROUTER] provider={} reason={}",
                    response.provider,
                    reason,
                )

                if self._event_bus is not None:
                    await self._event_bus.publish(
                        LLMResponseEvent(
                            source="llm_router",
                            session_id=session_id,
                            provider=response.provider,
                            model=response.model,
                            content=response.content,
                            latency_ms=response.latency_ms,
                        )
                    )
                return response
            except LLMProviderError as exc:
                had_prior_failure = True
                errors.append(f"{provider.name}: {exc}")
                logger.bind(module="llm_router").warning(
                    "LLM provider '{}' failed; trying next provider if available: {}",
                    provider.name,
                    exc,
                )

        if eligible_count == 0:
            raise LLMProviderError(
                "No eligible LLM providers available under current privacy configuration."
            )

        raise LLMProviderError("All LLM providers failed: " + " | ".join(errors))
