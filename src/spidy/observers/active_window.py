"""Foreground window observer using lazy win32gui/win32process with graceful fallback."""

from __future__ import annotations

import importlib

from loguru import logger

from spidy.observers.snapshot import WindowInfo


class ActiveWindowObserver:
    """Tracks foreground window title, process name, PID, and bounding rectangle."""

    def observe(self) -> WindowInfo:
        """Inspect the active foreground window, degrading cleanly if pywin32 is absent."""
        try:
            win32gui = importlib.import_module("win32gui")
            hwnd = win32gui.GetForegroundWindow()
            if not hwnd:
                return WindowInfo()

            title = str(win32gui.GetWindowText(hwnd) or "").strip()

            rect: tuple[int, int, int, int] | None = None
            try:
                left, top, right, bottom = win32gui.GetWindowRect(hwnd)
                width = max(0, int(right - left))
                height = max(0, int(bottom - top))
                if width > 0 and height > 0:
                    rect = (int(left), int(top), width, height)
            except Exception:  # noqa: BLE001
                rect = None

            pid: int | None = None
            process_name = ""
            try:
                win32process = importlib.import_module("win32process")
                _, raw_pid = win32process.GetWindowThreadProcessId(hwnd)
                if raw_pid:
                    pid = int(raw_pid)
                    try:
                        psutil = importlib.import_module("psutil")
                        process_name = str(psutil.Process(pid).name())
                    except Exception:  # noqa: BLE001
                        process_name = ""
            except Exception:  # noqa: BLE001
                pass

            return WindowInfo(
                title=title,
                process_name=process_name,
                pid=pid,
                rect=rect,
            )
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="observers").debug(
                "ActiveWindowObserver unavailable; degrading gracefully: {}", exc
            )
            return WindowInfo()
