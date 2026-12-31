"""Mocked headless unit tests for M2 Context Observers and ObserverManager."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from spidy.core.config import ObserversConfig
from spidy.core.core import SpidyCore
from spidy.core.device import DeviceInfo, DeviceManager
from spidy.core.event_bus import EventBus
from spidy.core.events import DesktopContextUpdatedEvent
from spidy.observers.active_window import ActiveWindowObserver
from spidy.observers.manager import ObserverManager
from spidy.observers.snapshot import DesktopStateSnapshot, ProcessInfo, SystemMetrics, WindowInfo
from spidy.observers.system_resources import ProcessObserver, SystemResourceObserver


def test_active_window_observer_mocked_win32_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_win32gui = SimpleNamespace(
        GetForegroundWindow=lambda: 12345,
        GetWindowText=lambda hwnd: "main.py - Visual Studio Code",
        GetWindowRect=lambda hwnd: (10, 20, 1010, 720),
    )
    mock_win32process = SimpleNamespace(GetWindowThreadProcessId=lambda hwnd: (1, 999))
    mock_psutil = SimpleNamespace(Process=lambda pid: SimpleNamespace(name=lambda: "Code.exe"))

    def _fake_import(name: str) -> object:
        return {
            "win32gui": mock_win32gui,
            "win32process": mock_win32process,
            "psutil": mock_psutil,
        }[name]

    monkeypatch.setattr("spidy.observers.active_window.importlib.import_module", _fake_import)
    info = ActiveWindowObserver().observe()
    assert info.title == "main.py - Visual Studio Code"
    assert info.process_name == "Code.exe"
    assert info.pid == 999
    assert info.rect == (10, 20, 1000, 700)

    # Graceful fallback when pywin32 is missing
    def _fail_import(name: str) -> object:
        raise ImportError(f"Missing {name}")

    monkeypatch.setattr("spidy.observers.active_window.importlib.import_module", _fail_import)
    fallback = ActiveWindowObserver().observe()
    assert fallback.title == ""
    assert fallback.process_name == ""


def test_process_and_system_resource_observers_mocked_psutil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_procs = [
        SimpleNamespace(info={"pid": 1, "name": "python.exe", "cpu_percent": 5.0, "memory_percent": 2.5}),
        SimpleNamespace(info={"pid": 2, "name": "chrome.exe", "cpu_percent": 12.0, "memory_percent": 18.4}),
    ]
    mock_psutil = SimpleNamespace(
        process_iter=lambda attrs: fake_procs,
        cpu_percent=lambda interval=None: 23.4,
        virtual_memory=lambda: SimpleNamespace(
            percent=61.5, used=10 * (1024**3), total=16 * (1024**3)
        ),
        disk_usage=lambda path: SimpleNamespace(percent=48.2),
        sensors_battery=lambda: SimpleNamespace(percent=82.0, power_plugged=True),
    )

    monkeypatch.setattr("spidy.observers.system_resources.importlib.import_module", lambda name: mock_psutil)

    procs = ProcessObserver(top_n=2).observe()
    assert [p.name for p in procs] == ["chrome.exe", "python.exe"]

    metrics = SystemResourceObserver().observe()
    assert metrics.cpu_percent == 23.4
    assert metrics.ram_percent == 61.5
    assert metrics.disk_percent == 48.2
    assert metrics.battery_percent == 82.0
    assert metrics.battery_plugged is True

    # Graceful fallback when psutil is missing
    def _fail(name: str) -> object:
        raise ImportError(name)

    monkeypatch.setattr("spidy.observers.system_resources.importlib.import_module", _fail)
    assert ProcessObserver().observe() == ()
    assert SystemResourceObserver().observe().cpu_percent == 0.0


async def test_observer_manager_poll_immutable_snapshot_and_spidy_core_wiring(
    event_bus: EventBus, tmp_path
) -> None:
    events: list[DesktopContextUpdatedEvent] = []
    event_bus.subscribe(DesktopContextUpdatedEvent, lambda e: events.append(e))

    win_obs = MagicMock(spec=ActiveWindowObserver)
    win_obs.observe.return_value = WindowInfo(title="Terminal", process_name="wt.exe", pid=42)

    proc_obs = MagicMock(spec=ProcessObserver)
    proc_obs.observe.return_value = (ProcessInfo(pid=42, name="wt.exe", memory_percent=3.1),)

    res_obs = MagicMock(spec=SystemResourceObserver)
    res_obs.observe.return_value = SystemMetrics(cpu_percent=15.0, ram_percent=50.0, disk_percent=40.0)

    mgr = ObserverManager(
        event_bus=event_bus,
        config=ObserversConfig(enabled=True, poll_interval_seconds=60.0),
        window_observer=win_obs,
        process_observer=proc_obs,
        resource_observer=res_obs,
    )

    from spidy.core.config import ConfigManager

    dm = MagicMock(spec=DeviceManager)
    dm.detect.return_value = DeviceInfo("cpu", "Mock", 4, "AMD64", False, 0, None, False)

    core = SpidyCore(
        config_manager=ConfigManager(config_path=tmp_path / "missing.yaml", env_path=None, use_os_environ=False),
        event_bus=event_bus,
        device_manager=dm,
        observer_manager=mgr,
    )
    await core.start()
    try:
        snap = mgr.latest_snapshot
        assert isinstance(snap, DesktopStateSnapshot)
        assert snap.active_window.title == "Terminal"
        assert "Terminal (wt.exe)" in snap.to_context_summary()
        assert len(events) >= 1
        assert events[0].active_process == "wt.exe"
    finally:
        await core.stop()
        assert mgr.is_running is False


def test_active_window_observer_skips_spidy_own_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    self_pid = os.getpid()
    windows = {
        100: ("Spidy Dashboard", self_pid, (0, 0, 440, 560)),
        200: ("YouTube - Google Chrome", 4321, (0, 0, 1920, 1080)),
    }

    def _enum_windows(cb, _extra) -> None:
        for hwnd in (100, 200):
            if cb(hwnd, None) is False:
                break

    mock_win32gui = SimpleNamespace(
        GetForegroundWindow=lambda: 100,
        GetWindowText=lambda h: windows[h][0],
        GetWindowRect=lambda h: windows[h][2],
        EnumWindows=_enum_windows,
        IsWindowVisible=lambda h: True,
        IsIconic=lambda h: False,
    )
    mock_win32process = SimpleNamespace(GetWindowThreadProcessId=lambda h: (1, windows[h][1]))
    mock_psutil = SimpleNamespace(
        Process=lambda pid: SimpleNamespace(name=lambda: "chrome.exe" if pid == 4321 else "python.exe")
    )

    monkeypatch.setattr(
        "spidy.observers.active_window.importlib.import_module",
        lambda name: {
            "win32gui": mock_win32gui,
            "win32process": mock_win32process,
            "psutil": mock_psutil,
        }[name],
    )

    info = ActiveWindowObserver().observe(ignore_self=True)
    assert info.title == "YouTube - Google Chrome"
    assert info.process_name == "chrome.exe"
    assert info.pid == 4321
