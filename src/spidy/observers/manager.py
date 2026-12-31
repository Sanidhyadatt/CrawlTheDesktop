"""ObserverManager orchestrating background polling and immutable DesktopStateSnapshots."""

from __future__ import annotations

import asyncio

from spidy.core.config import ObserversConfig
from spidy.core.event_bus import EventBus
from spidy.core.events import DesktopContextUpdatedEvent
from spidy.observers.active_window import ActiveWindowObserver
from spidy.observers.snapshot import DesktopStateSnapshot
from spidy.observers.system_resources import ProcessObserver, SystemResourceObserver


class ObserverManager:
    """Polls context observers asynchronously and maintains the latest DesktopStateSnapshot."""

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        config: ObserversConfig | None = None,
        window_observer: ActiveWindowObserver | None = None,
        process_observer: ProcessObserver | None = None,
        resource_observer: SystemResourceObserver | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._config = config or ObserversConfig()
        self._window_observer = window_observer or ActiveWindowObserver()
        self._process_observer = process_observer or ProcessObserver(
            top_n=self._config.top_process_count
        )
        self._resource_observer = resource_observer or SystemResourceObserver()
        self._latest_snapshot: DesktopStateSnapshot = DesktopStateSnapshot()
        self._poll_task: asyncio.Task[None] | None = None
        self._running = False

    @property
    def latest_snapshot(self) -> DesktopStateSnapshot:
        return self._latest_snapshot

    @property
    def is_running(self) -> bool:
        return self._running

    def _capture_sync(self) -> DesktopStateSnapshot:
        window = self._window_observer.observe()
        resources = self._resource_observer.observe()
        processes = self._process_observer.observe()
        return DesktopStateSnapshot(
            active_window=window,
            resources=resources,
            top_processes=processes,
        )

    async def poll_once(self) -> DesktopStateSnapshot:
        """Capture a fresh immutable DesktopStateSnapshot and publish DesktopContextUpdatedEvent."""
        snapshot = await asyncio.to_thread(self._capture_sync)
        self._latest_snapshot = snapshot

        if self._event_bus is not None:
            await self._event_bus.publish(
                DesktopContextUpdatedEvent(
                    source="observer_manager",
                    active_window_title=snapshot.active_window.title,
                    active_process=snapshot.active_window.process_name,
                    cpu_percent=snapshot.resources.cpu_percent,
                    ram_percent=snapshot.resources.ram_percent,
                    battery_percent=snapshot.resources.battery_percent,
                    disk_percent=snapshot.resources.disk_percent,
                )
            )
        return snapshot

    async def start(self) -> None:
        """Start periodic background polling."""
        if self._running or not self._config.enabled:
            return
        self._running = True
        await self.poll_once()
        self._poll_task = asyncio.create_task(self._poll_loop())

    async def _poll_loop(self) -> None:
        try:
            while self._running:
                await asyncio.sleep(self._config.poll_interval_seconds)
                if not self._running:
                    break
                await self.poll_once()
        except asyncio.CancelledError:
            pass

    async def stop(self) -> None:
        """Stop background polling cleanly."""
        self._running = False
        if self._poll_task is not None and not self._poll_task.done():
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        self._poll_task = None
