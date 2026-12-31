"""Single lazy-loaded EasyOCR reader with wide-screenshot downscaling for fast CPU reads."""

from __future__ import annotations

import asyncio
import importlib
import io
import threading
from collections.abc import Sequence
from typing import Any

from loguru import logger

from spidy.core.device import DeviceManager


class OCREngine:
    """Extracts on-screen text from fresh image bytes using a single lazy EasyOCR Reader.

    Never caches OCR outputs across calls and downscales wide screenshots before
    CPU OCR so reads stay fast and responsive.
    """

    def __init__(
        self,
        *,
        languages: Sequence[str] = ("en",),
        device_manager: DeviceManager | None = None,
        max_width: int = 1600,
    ) -> None:
        self._languages = list(languages) or ["en"]
        self._device_manager = device_manager or DeviceManager()
        self._max_width = max(320, int(max_width))
        self._reader: Any = None
        self._available = False
        self._load_attempted = False
        self._lock = threading.Lock()

    @property
    def is_available(self) -> bool:
        return self._available

    @property
    def max_width(self) -> int:
        return self._max_width

    def load(self) -> bool:
        """Lazily initialize a single easyocr.Reader(['en'], gpu=False, verbose=False) instance."""
        if self._available and self._reader is not None:
            return True

        with self._lock:
            if self._available and self._reader is not None:
                return True
            if self._load_attempted:
                return False
            self._load_attempted = True

            try:
                easyocr = importlib.import_module("easyocr")
                self._reader = easyocr.Reader(self._languages, gpu=False, verbose=False)
                self._available = True
                return True
            except Exception as exc:  # noqa: BLE001
                logger.bind(module="vision").debug(
                    "EasyOCR unavailable; on-screen OCR disabled gracefully: {}", exc
                )
                self._reader = None
                self._available = False
                return False

    def downscale_if_wide(self, image_bytes: bytes) -> bytes:
        """Downscale very wide screenshots (> max_width) before OCR to keep CPU reads fast."""
        if not image_bytes:
            return image_bytes
        try:
            pil_image = importlib.import_module("PIL.Image")
            with pil_image.open(io.BytesIO(image_bytes)) as img:
                if img.width <= self._max_width:
                    return image_bytes
                scale = self._max_width / float(img.width)
                new_h = max(1, int(round(img.height * scale)))
                resample = getattr(pil_image, "Resampling", pil_image).LANCZOS
                resized = img.resize((self._max_width, new_h), resample)
                out = io.BytesIO()
                resized.save(out, format="PNG")
                return out.getvalue()
        except Exception:  # noqa: BLE001
            return image_bytes

    def extract_text_sync(self, image_bytes: bytes) -> str:
        """Run fresh OCR on `image_bytes` using the single cached Reader instance."""
        if not image_bytes:
            return ""
        if not self.load() or self._reader is None:
            return ""
        try:
            prepared = self.downscale_if_wide(image_bytes)
            results = self._reader.readtext(prepared, detail=0)
            lines = [str(item).strip() for item in results if str(item).strip()]
            return "\n".join(lines)
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="vision").debug("OCR extraction error: {}", exc)
            return ""

    async def extract_text(self, image_bytes: bytes) -> str:
        """Run EasyOCR off the event loop and return extracted text."""
        return await asyncio.to_thread(self.extract_text_sync, image_bytes)
