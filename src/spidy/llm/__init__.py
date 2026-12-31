"""Multi-LLM abstraction layer with local Ollama as the primary default provider."""

from spidy.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse
from spidy.llm.ollama_client import OllamaClient
from spidy.llm.router import LLMRouter

__all__ = [
    "LLMMessage",
    "LLMProvider",
    "LLMProviderError",
    "LLMResponse",
    "LLMRouter",
    "OllamaClient",
]
