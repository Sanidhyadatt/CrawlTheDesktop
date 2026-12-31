"""Context observer layer (M2)."""

from spidy.observers.active_window import ActiveWindowObserver
from spidy.observers.manager import ObserverManager
from spidy.observers.snapshot import DesktopStateSnapshot, ProcessInfo, SystemMetrics, WindowInfo
from spidy.observers.system_resources import ProcessObserver, SystemResourceObserver

__all__ = [
    "ActiveWindowObserver",
    "DesktopStateSnapshot",
    "ObserverManager",
    "ProcessInfo",
    "ProcessObserver",
    "SystemMetrics",
    "SystemResourceObserver",
    "WindowInfo",
]
