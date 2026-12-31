"""Lazy-loaded local OCR engine using EasyOCR with graceful degradation."""

from __future__ import annotations

import asyncio
import importlib
from collections.abc import Sequence
from typing import Any

from loguru import logger

from spidy.core.device import DeviceManager


class OCREngine:
    """Extracts on-screen text from image bytes via lazy EasyOCR."""

    def __init__(
        self,
        *,
        languages: Sequence[str] = ("en",),
        device_manager: DeviceManager | None = None,
    ) -> None:
        self._languages = list(languages)
        self._device_manager = device_manager or DeviceManager()
        self._reader: Any = None
        self._available = False
        self._load_attempted = False

    @property
    def is_available(self) -> bool:
        return self._available

    def load(self) -> bool:
        """Lazily construct easyocr.Reader. Returns False gracefully if absent."""
        if self._available and self._reader is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True

        try:
            easyocr = importlib.import_module("easyocr")
            use_gpu = self._device_manager.detect().device_type == "cuda"
            self._reader = easyocr.Reader(self._languages, gpu=use_gpu)
            self._available = True
            return True
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="vision").debug(
                "EasyOCR unavailable; on-screen OCR disabled gracefully: {}", exc
            )
            self._reader = None
            self._available = False
            return False

    def extract_text_sync(self, image_bytes: bytes) -> str:
        if not image_bytes:
            return ""
        if not self.load() or self._reader is None:
            return ""
        try:
            results = self._reader.readtext(image_bytes, detail=0)
            lines = [str(item).strip() for item in results if str(item).strip()]
            return "\n".join(lines)
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="vision").debug("OCR extraction error: {}", exc)
            return ""

    async def extract_text(self, image_bytes: bytes) -> str:
        """Run EasyOCR off the event loop and return extracted text."""
        return await asyncio.to_thread(self.extract_text_sync, image_bytes)
