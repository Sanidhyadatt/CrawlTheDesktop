"""Unit tests for SpidyCore lifecycle (CREATED -> RUNNING -> STOPPED)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from spidy.core.config import ConfigManager
from spidy.core.core import InvalidStateTransitionError, SpidyCore
from spidy.core.device import DeviceInfo, DeviceManager
from spidy.core.event_bus import EventBus
from spidy.core.events import ConfigLoadedEvent, CoreState, LifecycleEvent
from spidy.core.logging import LoggingManager


def _make_mock_device_manager() -> DeviceManager:
    dm = MagicMock(spec=DeviceManager)
    dm.detect.return_value = DeviceInfo(
        device_type="cpu",
        device_name="Mock CPU",
        cpu_count=4,
        architecture="AMD64",
        cuda_available=False,
        gpu_count=0,
        vram_gb=None,
        torch_installed=False,
    )
    return dm


async def test_lifecycle_created_running_stopped_and_events(
    tmp_path: Path, event_bus: EventBus, logging_manager: LoggingManager
) -> None:
    lifecycle_events: list[LifecycleEvent] = []
    config_events: list[ConfigLoadedEvent] = []

    async def on_lifecycle(event: LifecycleEvent) -> None:
        lifecycle_events.append(event)

    async def on_config(event: ConfigLoadedEvent) -> None:
        config_events.append(event)

    event_bus.subscribe(LifecycleEvent, on_lifecycle)
    event_bus.subscribe(ConfigLoadedEvent, on_config)

    cfg_mgr = ConfigManager(
        config_path=tmp_path / "nonexistent.yaml",
        env_path=None,
        use_os_environ=False,
    )
    core = SpidyCore(
        config_manager=cfg_mgr,
        logging_manager=logging_manager,
        event_bus=event_bus,
        device_manager=_make_mock_device_manager(),
    )

    assert core.state is CoreState.CREATED

    await core.start()
    assert core.state is CoreState.RUNNING
    assert core.config is not None
    assert core.device_info is not None
    assert core.device_info.device_type == "cpu"
    assert len(config_events) == 1
    assert len(lifecycle_events) == 1
    assert lifecycle_events[0].previous_state is CoreState.CREATED
    assert lifecycle_events[0].current_state is CoreState.RUNNING

    await core.stop()
    assert core.state is CoreState.STOPPED
    assert len(lifecycle_events) == 2
    assert lifecycle_events[1].previous_state is CoreState.RUNNING
    assert lifecycle_events[1].current_state is CoreState.STOPPED


async def test_invalid_state_transitions_raise(
    tmp_path: Path, event_bus: EventBus, logging_manager: LoggingManager
) -> None:
    cfg_mgr = ConfigManager(
        config_path=tmp_path / "nonexistent.yaml",
        env_path=None,
        use_os_environ=False,
    )
    core = SpidyCore(
        config_manager=cfg_mgr,
        logging_manager=logging_manager,
        event_bus=event_bus,
        device_manager=_make_mock_device_manager(),
    )

    with pytest.raises(InvalidStateTransitionError):
        await core.stop()

    await core.start()
    with pytest.raises(InvalidStateTransitionError):
        await core.start()

    await core.stop()
    with pytest.raises(InvalidStateTransitionError):
        await core.start()
    with pytest.raises(InvalidStateTransitionError):
        await core.stop()


async def test_async_context_manager(
    tmp_path: Path, event_bus: EventBus, logging_manager: LoggingManager
) -> None:
    cfg_mgr = ConfigManager(
        config_path=tmp_path / "nonexistent.yaml",
        env_path=None,
        use_os_environ=False,
    )
    core = SpidyCore(
        config_manager=cfg_mgr,
        logging_manager=logging_manager,
        event_bus=event_bus,
        device_manager=_make_mock_device_manager(),
    )

    async with core as running_core:
        assert running_core.state is CoreState.RUNNING

    assert core.state is CoreState.STOPPED
