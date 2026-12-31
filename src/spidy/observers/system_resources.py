"""Process and system resource observers using lazy psutil with graceful fallback."""

from __future__ import annotations

import importlib
import os

from loguru import logger

from spidy.observers.snapshot import ProcessInfo, SystemMetrics


class ProcessObserver:
    """Monitors top running processes via lazy psutil."""

    def __init__(self, *, top_n: int = 5) -> None:
        self._top_n = max(1, top_n)

    def observe(self) -> tuple[ProcessInfo, ...]:
        try:
            psutil = importlib.import_module("psutil")
            procs: list[ProcessInfo] = []
            for proc in psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]):
                info = getattr(proc, "info", {}) or {}
                name = str(info.get("name") or "").strip()
                if not name:
                    continue
                procs.append(
                    ProcessInfo(
                        pid=int(info.get("pid") or 0),
                        name=name,
                        cpu_percent=float(info.get("cpu_percent") or 0.0),
                        memory_percent=round(float(info.get("memory_percent") or 0.0), 2),
                    )
                )
            procs.sort(key=lambda p: (p.memory_percent, p.cpu_percent), reverse=True)
            return tuple(procs[: self._top_n])
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="observers").debug(
                "ProcessObserver unavailable; degrading gracefully: {}", exc
            )
            return ()


class SystemResourceObserver:
    """Monitors CPU, RAM, battery, and disk utilization via lazy psutil."""

    def __init__(self, *, disk_path: str | None = None) -> None:
        self._disk_path = disk_path or (os.environ.get("SystemDrive", "C:") + "\\")

    def observe(self) -> SystemMetrics:
        try:
            psutil = importlib.import_module("psutil")
            cpu_pct = float(psutil.cpu_percent(interval=None))
            vm = psutil.virtual_memory()
            ram_pct = float(getattr(vm, "percent", 0.0))
            ram_used_gb = round(float(getattr(vm, "used", 0)) / (1024**3), 2)
            ram_total_gb = round(float(getattr(vm, "total", 0)) / (1024**3), 2)

            disk_pct = 0.0
            try:
                disk = psutil.disk_usage(self._disk_path)
                disk_pct = float(getattr(disk, "percent", 0.0))
            except Exception:  # noqa: BLE001
                pass

            battery_pct: float | None = None
            battery_plugged: bool | None = None
            try:
                batt = psutil.sensors_battery()
                if batt is not None:
                    battery_pct = round(float(batt.percent), 1)
                    battery_plugged = bool(batt.power_plugged)
            except Exception:  # noqa: BLE001
                pass

            return SystemMetrics(
                cpu_percent=round(cpu_pct, 1),
                ram_percent=round(ram_pct, 1),
                ram_used_gb=ram_used_gb,
                ram_total_gb=ram_total_gb,
                disk_percent=round(disk_pct, 1),
                battery_percent=battery_pct,
                battery_plugged=battery_plugged,
            )
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="observers").debug(
                "SystemResourceObserver unavailable; degrading gracefully: {}", exc
            )
            return SystemMetrics()
