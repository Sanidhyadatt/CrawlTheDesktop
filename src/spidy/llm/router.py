"""LLMRouter with local Ollama primary default and privacy-gated failover."""

from __future__ import annotations

from loguru import logger

from spidy.core.config import LLMConfig, PrivacyConfig
from spidy.core.event_bus import EventBus
from spidy.core.events import LLMResponseEvent
from spidy.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse
from spidy.llm.ollama_client import OllamaClient


class LLMRouter:
    """Routes chat completions across a prioritized list of LLMProviders.

    Defaults to local OllamaClient as the primary provider. Optional cloud
    providers can be registered via `register_provider(...)` and are only
    invoked if `privacy.allow_external_calls` is explicitly True.
    """

    def __init__(
        self,
        *,
        providers: list[LLMProvider] | None = None,
        llm_config: LLMConfig | None = None,
        privacy_config: PrivacyConfig | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self._llm_config = llm_config or LLMConfig()
        self._privacy_config = privacy_config or PrivacyConfig()
        self._event_bus = event_bus
        if providers is not None:
            self._providers: list[LLMProvider] = list(providers)
        else:
            self._providers = [OllamaClient.from_config(self._llm_config)]

    @property
    def providers(self) -> tuple[LLMProvider, ...]:
        return tuple(self._providers)

    def register_provider(self, provider: LLMProvider, *, primary: bool = False) -> None:
        """Add an LLMProvider to the router (as failover by default, or primary)."""
        if primary:
            self._providers.insert(0, provider)
        else:
            self._providers.append(provider)

    def _is_provider_allowed(self, provider: LLMProvider) -> bool:
        if provider.is_local:
            return True
        return bool(self._privacy_config.allow_external_calls and not self._privacy_config.local_only)

    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        session_id: str = "default",
        model: str | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Attempt chat completion across eligible providers in priority order."""
        errors: list[str] = []
        eligible_count = 0

        for provider in self._providers:
            if not self._is_provider_allowed(provider):
                logger.bind(module="llm_router").debug(
                    "Skipping external LLM provider '{}' because local-first privacy is active.",
                    provider.name,
                )
                continue

            eligible_count += 1
            try:
                response = await provider.chat(
                    messages,
                    model=model,
                    temperature=temperature,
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
