"""VisionManager implementing VisionInterface with fresh uncached screen captures and [VISION] logs."""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any

from loguru import logger

from spidy.brain.interfaces import VisionInterface
from spidy.core.config import VisionConfig
from spidy.core.device import DeviceManager
from spidy.core.event_bus import EventBus
from spidy.core.events import ScreenCapturedEvent
from spidy.observers.active_window import ActiveWindowObserver
from spidy.vision.ocr import OCREngine
from spidy.vision.screenshot import ScreenshotEngine


def format_current_screen_block(
    *,
    window_title: str,
    process_name: str,
    ocr_text: str,
) -> str:
    """Wrap fresh screen text in a strict block instructing the LLM to ignore stale history."""
    win_label = window_title or "Unknown"
    proc_label = f" ({process_name})" if process_name else ""
    body = ocr_text if ocr_text else "(no readable text detected)"
    return (
        "[CURRENT SCREEN CAPTURE - TRUST ONLY THIS]\n"
        f"Active Window: {win_label}{proc_label}\n"
        f"Visible Text:\n{body}\n"
        "[/CURRENT SCREEN CAPTURE]\n"
        "Instruction: Answer strictly using ONLY the [CURRENT SCREEN CAPTURE - TRUST ONLY THIS] block above. "
        "Ignore any earlier screen descriptions, window titles, or OCR text from previous chat history or memory."
    )


class VisionManager(VisionInterface):
    """Combines fresh ScreenshotEngine, single-instance OCREngine, and ActiveWindowObserver."""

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
        """Capture a fresh uncached screen PNG."""
        return await self._screenshot.capture(region=region, monitor_index=monitor_index)

    async def extract_text(self, image_bytes: bytes) -> str:
        """Extract on-screen text from fresh PNG bytes via EasyOCR."""
        text = await self._ocr.extract_text(image_bytes)
        if len(text) > self._config.max_ocr_chars:
            return text[: self._config.max_ocr_chars] + "..."
        return text

    async def analyze_image(self, image_bytes: bytes, prompt: str) -> dict[str, Any]:
        """Analyze an image locally using fresh OCR text extraction."""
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
        """Force a fresh foreground poll (ignoring Spidy windows), fresh mss capture, and fresh OCR.

        Logs `[VISION] window='<title>' hash=<8-char md5> ocr_s=<sec> chars=<len> sample='<first 120 chars>'`
        at INFO level on every call.
        """
        # Always force a fresh win32gui poll ignoring Spidy's own windows
        try:
            window = await asyncio.to_thread(self._window_observer.observe, ignore_self=True)
        except TypeError:
            # Support mocked observers whose observe() takes no kwargs
            window = await asyncio.to_thread(self._window_observer.observe)

        region = window.rect if (active_window_only and window.rect is not None) else None
        image_bytes = await self.capture_screen(region=region)
        img_hash = hashlib.md5(image_bytes).hexdigest()[:8] if image_bytes else "00000000"

        ocr_start = time.perf_counter()
        ocr_text = await self.extract_text(image_bytes) if image_bytes else ""
        ocr_seconds = round(time.perf_counter() - ocr_start, 3)

        sample = ocr_text.replace("\r", " ").replace("\n", " ")[:120]
        logger.bind(module="vision").info(
            "[VISION] window={!r} hash={} ocr_s={:.2f} chars={} sample={!r}",
            window.title,
            img_hash,
            ocr_seconds,
            len(ocr_text),
            sample,
        )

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
        llm_block = format_current_screen_block(
            window_title=window.title,
            process_name=window.process_name,
            ocr_text=ocr_text,
        )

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
            "hash": img_hash,
            "ocr_seconds": ocr_seconds,
            "chars": len(ocr_text),
            "sample": sample,
            "summary": summary,
            "llm_block": llm_block,
            "captured_bytes": len(image_bytes),
        }
