"""Global hotkey listener (Ctrl+Space) with graceful degradation when pynput is unavailable."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from loguru import logger


class GlobalHotkeyManager:
    """Registers a global Ctrl+Space hotkey using lazy pynput import.

    Never crashes startup if pynput is not installed or if running in a headless
    environment (e.g., QT_QPA_PLATFORM=offscreen).
    """

    def __init__(
        self,
        callback: Callable[[], None],
        *,
        hotkey: str = "<ctrl>+<space>",
    ) -> None:
        self._callback = callback
        self._hotkey = hotkey
        self._listener: Any = None
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    def start(self) -> bool:
        """Attempt to start the global hotkey listener. Returns True on success."""
        if self._active:
            return True

        try:
            keyboard_mod = importlib.import_module("pynput.keyboard")
            hotkeys_cls = getattr(keyboard_mod, "GlobalHotKeys")
            self._listener = hotkeys_cls({self._hotkey: self._on_trigger})
            self._listener.start()
            self._active = True
            logger.bind(module="hotkey").info("Global hotkey '{}' registered.", self._hotkey)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="hotkey").debug(
                "Global hotkey '{}' unavailable; continuing gracefully: {}",
                self._hotkey,
                exc,
            )
            self._listener = None
            self._active = False
            return False

    def _on_trigger(self) -> None:
        try:
            self._callback()
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="hotkey").warning("Hotkey callback error: {}", exc)

    def stop(self) -> None:
        """Stop the global hotkey listener if active."""
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:  # noqa: BLE001
                pass
        self._listener = None
        self._active = False
