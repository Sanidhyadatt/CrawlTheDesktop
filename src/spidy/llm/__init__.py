"""Multi-LLM abstraction layer with Gemini primary and local Ollama fallback."""

from spidy.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse
from spidy.llm.gemini_client import DEFAULT_GEMINI_MODELS, GeminiClient
from spidy.llm.ollama_client import OllamaClient
from spidy.llm.router import LLMRouter

__all__ = [
    "DEFAULT_GEMINI_MODELS",
    "GeminiClient",
    "LLMMessage",
    "LLMProvider",
    "LLMProviderError",
    "LLMResponse",
    "LLMRouter",
    "OllamaClient",
]
