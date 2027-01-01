"""Abstract provider interface and data models for Spidy's LLM layer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider is unreachable or returns an invalid response."""


@dataclass(frozen=True)
class LLMMessage:
    """A single chat message in an LLM conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class LLMResponse:
    """Structured completion returned by an LLMProvider."""

    content: str
    model: str
    provider: str
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    """Interface-first contract for local and optional cloud LLM providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique provider name (e.g., 'ollama', 'openrouter', 'gemini')."""

    @property
    @abstractmethod
    def is_local(self) -> bool:
        """True if this provider executes locally without external network calls."""

    @abstractmethod
    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        image_jpeg_bytes: bytes | None = None,
    ) -> LLMResponse:
        """Generate a chat completion from a sequence of messages (with optional JPEG image)."""

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if the provider is currently reachable."""
