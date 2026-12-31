"""Fast local screen capture using lazy mss created fresh per worker call (no stale cache)."""

from __future__ import annotations

import asyncio
import importlib
from typing import Any

from loguru import logger


class ScreenshotEngine:
    """Captures fresh full-screen, multi-monitor, or active-window PNG screenshots via lazy mss.

    Creates and closes `mss.mss()` inside each synchronous worker call so older
    `mss` versions never stall or error across threads, and never caches frames.
    """

    def capture_sync(
        self,
        *,
        region: tuple[int, int, int, int] | None = None,
        monitor_index: int = 1,
    ) -> bytes:
        """Capture a fresh screenshot as PNG bytes. Degrades gracefully to b'' if mss is absent."""
        try:
            mss_mod = importlib.import_module("mss")
            mss_tools = importlib.import_module("mss.tools")

            with mss_mod.mss() as sct:
                if region is not None:
                    left, top, width, height = region
                    target: dict[str, int] = {
                        "left": int(left),
                        "top": int(top),
                        "width": max(1, int(width)),
                        "height": max(1, int(height)),
                    }
                else:
                    monitors = list(getattr(sct, "monitors", []))
                    if not monitors:
                        return b""
                    idx = (
                        monitor_index
                        if 0 <= monitor_index < len(monitors)
                        else min(1, len(monitors) - 1)
                    )
                    target = monitors[idx]

                shot: Any = sct.grab(target)
                png_bytes = mss_tools.to_png(shot.rgb, shot.size)
                return bytes(png_bytes) if png_bytes else b""
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="vision").debug(
                "ScreenshotEngine (mss) unavailable; degrading gracefully: {}", exc
            )
            return b""

    def list_monitors_sync(self) -> list[dict[str, int]]:
        """Return available monitor geometries via fresh mss handle, or [] if unavailable."""
        try:
            mss_mod = importlib.import_module("mss")
            with mss_mod.mss() as sct:
                return [dict(m) for m in getattr(sct, "monitors", [])]
        except Exception:  # noqa: BLE001
            return []

    async def capture(
        self,
        *,
        region: tuple[int, int, int, int] | None = None,
        monitor_index: int = 1,
    ) -> bytes:
        """Capture a fresh screenshot off the event loop (mss handle stays thread-local)."""
        return await asyncio.to_thread(
            self.capture_sync,
            region=region,
            monitor_index=monitor_index,
        )
