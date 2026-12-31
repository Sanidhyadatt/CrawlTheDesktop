"""Abstract Base Classes for Spidy cognitive/brain subsystems.

Rule 3 (Interface-first): Concrete implementations must implement these ABCs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class MemoryInterface(ABC):
    """Contract for short-term and long-term memory backends."""

    @abstractmethod
    async def store(self, key: str, value: Any, *, metadata: dict[str, Any] | None = None) -> None:
        """Persist a memory entry."""

    @abstractmethod
    async def retrieve(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """Retrieve relevant memory entries for a query."""

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete a memory entry by key. Returns True if removed."""

    @abstractmethod
    async def clear(self) -> None:
        """Clear all stored memories in this backend."""


class VisionInterface(ABC):
    """Contract for screen capture, OCR, and visual understanding backends."""

    @abstractmethod
    async def capture_screen(self, *, region: tuple[int, int, int, int] | None = None) -> bytes:
        """Capture the screen (or region) and return encoded image bytes."""

    @abstractmethod
    async def extract_text(self, image_bytes: bytes) -> str:
        """Extract text (OCR) from image bytes."""

    @abstractmethod
    async def analyze_image(self, image_bytes: bytes, prompt: str) -> dict[str, Any]:
        """Analyze image contents according to a prompt."""


class KnowledgeInterface(ABC):
    """Contract for local knowledge bases and retrieval-augmented indexing."""

    @abstractmethod
    async def index_document(
        self,
        doc_id: str,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Index a document for future retrieval."""

    @abstractmethod
    async def query(self, question: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Query indexed knowledge and return ranked results."""

    @abstractmethod
    async def remove_document(self, doc_id: str) -> bool:
        """Remove an indexed document by ID. Returns True if removed."""


class LearningInterface(ABC):
    """Contract for preference learning and adaptive feedback loops."""

    @abstractmethod
    async def record_feedback(
        self,
        action_id: str,
        rating: float,
        *,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Record user or system feedback for an action."""

    @abstractmethod
    async def adapt(self) -> dict[str, Any]:
        """Run an adaptation step and return a summary of updates."""

    @abstractmethod
    async def get_preferences(self) -> dict[str, Any]:
        """Return currently learned user preferences."""
