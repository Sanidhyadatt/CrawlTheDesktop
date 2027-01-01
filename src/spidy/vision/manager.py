"""VisionManager implementing VisionInterface with fresh uncached screen captures and [VISION] logs."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import io
import time
from typing import TYPE_CHECKING, Any

from loguru import logger

from spidy.brain.interfaces import VisionInterface
from spidy.core.config import VisionConfig
from spidy.core.device import DeviceManager
from spidy.core.event_bus import EventBus
from spidy.core.events import ScreenCapturedEvent
from spidy.llm.base import LLMMessage, LLMProviderError
from spidy.observers.active_window import ActiveWindowObserver
from spidy.vision.ocr import OCREngine
from spidy.vision.screenshot import ScreenshotEngine

if TYPE_CHECKING:
    from spidy.llm.router import LLMRouter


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

    @staticmethod
    def encode_jpeg_resized(image_bytes: bytes, *, max_width: int = 1280, quality: int = 82) -> bytes:
        """Resize image bytes to at most `max_width` px wide and encode as JPEG (no OCR load)."""
        if not image_bytes:
            return b""
        try:
            pil_image = importlib.import_module("PIL.Image")
            with pil_image.open(io.BytesIO(image_bytes)) as img:
                rgb = img.convert("RGB")
                if rgb.width > max_width:
                    scale = max_width / float(rgb.width)
                    new_h = max(1, int(round(rgb.height * scale)))
                    resample = getattr(pil_image, "Resampling", pil_image).LANCZOS
                    rgb = rgb.resize((max_width, new_h), resample)
                out = io.BytesIO()
                rgb.save(out, format="JPEG", quality=quality)
                return out.getvalue()
        except Exception:  # noqa: BLE001
            return image_bytes

    async def capture_screen_jpeg(
        self,
        *,
        max_width: int | None = None,
        quality: int = 82,
        region: tuple[int, int, int, int] | None = None,
        monitor_index: int = 1,
    ) -> bytes:
        """Capture a fresh mss screenshot resized to max 1280px wide JPEG (skips EasyOCR)."""
        raw_png = await self.capture_screen(region=region, monitor_index=monitor_index)
        if not raw_png:
            return b""
        limit = max_width if max_width is not None else self._config.gemini_max_width
        return await asyncio.to_thread(
            self.encode_jpeg_resized, raw_png, max_width=limit, quality=quality
        )

    async def describe_screen_with_llm(
        self,
        llm_router: LLMRouter,
        *,
        prompt: str = "What is on my screen right now? Be concise and accurate.",
        active_window_only: bool = False,
        session_id: str = "default",
    ) -> dict[str, Any]:
        """Describe the screen using Gemini Vision (1280px JPEG, skipping EasyOCR) when allowed,
        falling back cleanly to local EasyOCR + Ollama when local_only, sensitive, or Gemini fails.
        """
        try:
            window = await asyncio.to_thread(self._window_observer.observe, ignore_self=True)
        except TypeError:
            window = await asyncio.to_thread(self._window_observer.observe)

        can_cloud, route_reason = llm_router.can_use_cloud(window.title)
        use_gemini_vision = can_cloud and self._config.mode != "local"

        if use_gemini_vision:
            region = window.rect if (active_window_only and window.rect is not None) else None
            jpeg_bytes = await self.capture_screen_jpeg(region=region)
            if jpeg_bytes:
                img_hash = hashlib.md5(jpeg_bytes).hexdigest()[:8]
                vision_prompt = (
                    "[CURRENT SCREEN CAPTURE - TRUST ONLY THIS]\n"
                    f"Active Window: {window.title or 'Unknown'}"
                    + (f" ({window.process_name})" if window.process_name else "")
                    + "\n"
                    f"User question: {prompt}\n"
                    "Instruction: Describe strictly what is visible in the attached fresh screenshot. "
                    "Ignore any earlier screen descriptions from chat history or memory."
                )
                try:
                    resp = await llm_router.chat(
                        [LLMMessage(role="user", content=vision_prompt)],
                        session_id=session_id,
                        image_jpeg_bytes=jpeg_bytes,
                        active_window_title=window.title,
                    )
                    logger.bind(module="vision").info(
                        "[VISION] window={!r} hash={} ocr_s=0.00 chars={} sample={!r}",
                        window.title,
                        img_hash,
                        len(resp.content),
                        resp.content.replace("\n", " ")[:120],
                    )
                    if self._event_bus is not None:
                        await self._event_bus.publish(
                            ScreenCapturedEvent(
                                source="vision_manager",
                                window_title=window.title,
                                ocr_char_count=len(resp.content),
                                live_mode=False,
                            )
                        )
                    return {
                        "window_title": window.title,
                        "process_name": window.process_name,
                        "ocr_text": "",
                        "hash": img_hash,
                        "provider": resp.provider,
                        "mode": "gemini_vision",
                        "summary": resp.content,
                        "captured_bytes": len(jpeg_bytes),
                    }
                except LLMProviderError as exc:
                    logger.bind(module="vision").warning(
                        "[VISION] Gemini Vision failed ({}); falling back to local OCR + Ollama.",
                        exc,
                    )

        # Local fallback: EasyOCR + local Ollama (or raw local summary if Ollama offline)
        local_info = await self.describe_screen(active_window_only=active_window_only)
        try:
            resp = await llm_router.chat(
                [
                    LLMMessage(role="system", content=str(local_info["llm_block"])),
                    LLMMessage(role="user", content=prompt),
                ],
                session_id=session_id,
                active_window_title=window.title,
            )
            local_info["summary"] = resp.content
            local_info["provider"] = resp.provider
            local_info["mode"] = f"local_ocr_{route_reason}"
        except LLMProviderError:
            local_info["mode"] = f"local_ocr_only_{route_reason}"
        return local_info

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
