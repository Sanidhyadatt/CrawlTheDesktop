"""VisionManager implementing VisionInterface + describe_screen() for text-only LLMs."""

from __future__ import annotations

import asyncio
from typing import Any

from spidy.brain.interfaces import VisionInterface
from spidy.core.config import VisionConfig
from spidy.core.device import DeviceManager
from spidy.core.event_bus import EventBus
from spidy.core.events import ScreenCapturedEvent
from spidy.observers.active_window import ActiveWindowObserver
from spidy.vision.ocr import OCREngine
from spidy.vision.screenshot import ScreenshotEngine


class VisionManager(VisionInterface):
    """Combines ScreenshotEngine, OCREngine, and ActiveWindowObserver into VisionInterface."""

    def __init__(
        self,
        *,
        config: VisionConfig | None = None,
        event_bus: EventBus | None = None,
        screenshot_engine: ScreenshotEngine | None = None,
        ocr_engine: OCREngine | None = None,
        window_observer: ActiveWindowObserver | None = None,
        device_manager: DeviceManager | None = None,
    ) -> None:
        self._config = config or VisionConfig()
        self._event_bus = event_bus
        self._screenshot = screenshot_engine or ScreenshotEngine()
        self._ocr = ocr_engine or OCREngine(
            languages=self._config.ocr_languages,
            device_manager=device_manager,
        )
        self._window_observer = window_observer or ActiveWindowObserver()

    async def capture_screen(
        self,
        *,
        region: tuple[int, int, int, int] | None = None,
        monitor_index: int = 1,
    ) -> bytes:
        """Capture screen (or active window / region) as PNG bytes."""
        return await self._screenshot.capture(region=region, monitor_index=monitor_index)

    async def extract_text(self, image_bytes: bytes) -> str:
        """Extract on-screen text from PNG bytes via EasyOCR."""
        text = await self._ocr.extract_text(image_bytes)
        if len(text) > self._config.max_ocr_chars:
            return text[: self._config.max_ocr_chars] + "..."
        return text

    async def analyze_image(self, image_bytes: bytes, prompt: str) -> dict[str, Any]:
        """Analyze an image locally using OCR text extraction."""
        text = await self.extract_text(image_bytes)
        return {
            "prompt": prompt,
            "ocr_text": text,
            "char_count": len(text),
        }

    async def describe_screen(
        self,
        *,
        active_window_only: bool = False,
        live_mode: bool = False,
    ) -> dict[str, Any]:
        """Describe the current screen using active window metadata + OCR text.

        Allows text-only local models (e.g., qwen2.5:1.5b, llama3.2:3b) to answer
        'What is on my screen?' accurately and privately.
        """
        window = await asyncio.to_thread(self._window_observer.observe)
        region = window.rect if (active_window_only and window.rect is not None) else None
        image_bytes = await self.capture_screen(region=region)
        ocr_text = await self.extract_text(image_bytes) if image_bytes else ""

        parts: list[str] = []
        if window.title or window.process_name:
            win_label = window.title or "Untitled Window"
            proc_label = f" ({window.process_name})" if window.process_name else ""
            parts.append(f"Active Window: {win_label}{proc_label}")
        else:
            parts.append("Active Window: Unknown")

        if ocr_text:
            parts.append(f"Visible Text:\n{ocr_text}")
        elif not image_bytes:
            parts.append("Visible Text: (screen capture unavailable — install `mss` and `easyocr`)")
        else:
            parts.append("Visible Text: (no readable text detected or `easyocr` not installed)")

        summary = "\n".join(parts)

        if self._event_bus is not None:
            await self._event_bus.publish(
                ScreenCapturedEvent(
                    source="vision_manager",
                    window_title=window.title,
                    ocr_char_count=len(ocr_text),
                    live_mode=live_mode,
                )
            )

        return {
            "window_title": window.title,
            "process_name": window.process_name,
            "ocr_text": ocr_text,
            "summary": summary,
            "captured_bytes": len(image_bytes),
        }
