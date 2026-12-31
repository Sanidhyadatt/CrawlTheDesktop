"""Desktop UI package (PySide6 / Qt6) with graceful degradation when Qt is absent."""

from __future__ import annotations

import importlib.util


def is_qt_available() -> bool:
    """Return True if PySide6 is importable in the current environment."""
    return importlib.util.find_spec("PySide6") is not None


__all__ = ["is_qt_available"]
