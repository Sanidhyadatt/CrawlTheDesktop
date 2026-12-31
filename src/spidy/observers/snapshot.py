"""Immutable DesktopStateSnapshot and observer data models (M2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class WindowInfo:
    """Foreground window metadata."""

    title: str = ""
    process_name: str = ""
    pid: int | None = None
    rect: tuple[int, int, int, int] | None = None  # (left, top, width, height)


@dataclass(frozen=True)
class ProcessInfo:
    """Summary of a running OS process."""

    pid: int
    name: str
    cpu_percent: float = 0.0
    memory_percent: float = 0.0


@dataclass(frozen=True)
class SystemMetrics:
    """Snapshot of local system resource utilization."""

    cpu_percent: float = 0.0
    ram_percent: float = 0.0
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    disk_percent: float = 0.0
    battery_percent: float | None = None
    battery_plugged: bool | None = None


@dataclass(frozen=True)
class DesktopStateSnapshot:
    """Immutable snapshot of desktop context injected into Brain prompts."""

    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    active_window: WindowInfo = field(default_factory=WindowInfo)
    resources: SystemMetrics = field(default_factory=SystemMetrics)
    top_processes: tuple[ProcessInfo, ...] = ()

    def to_context_summary(self) -> str:
        """Format a compact, token-efficient summary suitable for LLM system context."""
        parts: list[str] = []
        if self.active_window.title or self.active_window.process_name:
            win_desc = self.active_window.title or "Untitled"
            proc = f" ({self.active_window.process_name})" if self.active_window.process_name else ""
            parts.append(f"Active window: {win_desc}{proc}")

        res = self.resources
        metrics = f"CPU {res.cpu_percent:.0f}%, RAM {res.ram_percent:.0f}%, Disk {res.disk_percent:.0f}%"
        if res.battery_percent is not None:
            plug = "charging" if res.battery_plugged else "on battery"
            metrics += f", Battery {res.battery_percent:.0f}% ({plug})"
        parts.append(f"System: {metrics}")

        if self.top_processes:
            names = ", ".join(p.name for p in self.top_processes[:5])
            parts.append(f"Top apps: {names}")

        return " | ".join(parts)
