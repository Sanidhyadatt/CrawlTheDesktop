"""Foreground window observer using lazy win32gui/win32process with Spidy-window filtering."""

from __future__ import annotations

import importlib
import os

from loguru import logger

from spidy.observers.snapshot import WindowInfo

SPIDY_TITLE_PREFIXES: tuple[str, ...] = (
    "spidy",
    "spidy dashboard",
    "spidy —",
)


class ActiveWindowObserver:
    """Tracks foreground window title, process name, PID, and bounding rectangle.

    Always performs a fresh OS poll and can skip Spidy's own windows so screen
    reads inspect the user's actual target application behind Spidy.
    """

    def __init__(self, *, ignore_titles: tuple[str, ...] = SPIDY_TITLE_PREFIXES) -> None:
        self._ignore_titles = tuple(t.lower() for t in ignore_titles)
        self._last_external_window: WindowInfo = WindowInfo()

    @property
    def last_external_window(self) -> WindowInfo:
        """Most recently observed non-Spidy foreground window."""
        return self._last_external_window

    def _is_spidy_window(self, title: str, pid: int | None, self_pid: int) -> bool:
        if pid is not None and pid == self_pid:
            return True
        lower = title.strip().lower()
        return any(lower == p or lower.startswith(p) for p in self._ignore_titles)

    def _inspect_hwnd(
        self,
        hwnd: int,
        win32gui: object,
        win32process: object | None,
        psutil: object | None,
    ) -> WindowInfo:
        title = str(getattr(win32gui, "GetWindowText")(hwnd) or "").strip()

        rect: tuple[int, int, int, int] | None = None
        try:
            left, top, right, bottom = getattr(win32gui, "GetWindowRect")(hwnd)
            width = max(0, int(right - left))
            height = max(0, int(bottom - top))
            if width > 0 and height > 0:
                rect = (int(left), int(top), width, height)
        except Exception:  # noqa: BLE001
            rect = None

        pid: int | None = None
        process_name = ""
        if win32process is not None:
            try:
                _, raw_pid = getattr(win32process, "GetWindowThreadProcessId")(hwnd)
                if raw_pid:
                    pid = int(raw_pid)
                    if psutil is not None:
                        try:
                            process_name = str(getattr(psutil, "Process")(pid).name())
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

    def observe(self, *, ignore_self: bool = True) -> WindowInfo:
        """Perform a fresh foreground window poll, optionally skipping Spidy's own windows."""
        try:
            win32gui = importlib.import_module("win32gui")
            try:
                win32process = importlib.import_module("win32process")
            except Exception:  # noqa: BLE001
                win32process = None
            try:
                psutil = importlib.import_module("psutil")
            except Exception:  # noqa: BLE001
                psutil = None

            self_pid = os.getpid()
            hwnd = win32gui.GetForegroundWindow()
            if hwnd:
                fg_info = self._inspect_hwnd(hwnd, win32gui, win32process, psutil)
                if not ignore_self or not self._is_spidy_window(fg_info.title, fg_info.pid, self_pid):
                    if fg_info.title or fg_info.process_name:
                        self._last_external_window = fg_info
                    return fg_info

            # Foreground window is Spidy itself: preserve last external window if already tracked
            if ignore_self and (
                self._last_external_window.title or self._last_external_window.process_name
            ):
                return self._last_external_window

            # Otherwise walk visible Z-order windows behind Spidy
            enum_fn = getattr(win32gui, "EnumWindows", None)
            is_visible = getattr(win32gui, "IsWindowVisible", lambda _h: True)
            is_iconic = getattr(win32gui, "IsIconic", lambda _h: False)

            if callable(enum_fn):
                candidates: list[WindowInfo] = []

                def _cb(candidate_hwnd: int, _extra: object) -> bool:
                    if not is_visible(candidate_hwnd) or is_iconic(candidate_hwnd):
                        return True
                    info = self._inspect_hwnd(candidate_hwnd, win32gui, win32process, psutil)
                    if not info.title:
                        return True
                    if ignore_self and self._is_spidy_window(info.title, info.pid, self_pid):
                        return True
                    candidates.append(info)
                    return False  # Stop at first visible non-Spidy window in Z-order

                try:
                    enum_fn(_cb, None)
                except Exception:  # noqa: BLE001
                    pass

                if candidates:
                    self._last_external_window = candidates[0]
                    return candidates[0]

            return self._last_external_window
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="observers").debug(
                "ActiveWindowObserver unavailable; degrading gracefully: {}", exc
            )
            return WindowInfo()
