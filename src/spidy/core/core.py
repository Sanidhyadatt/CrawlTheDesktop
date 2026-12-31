"""SpidyCore lifecycle orchestrator (CREATED -> RUNNING -> STOPPED)."""

from __future__ import annotations

from types import TracebackType
from typing import TYPE_CHECKING

from spidy.core.config import ConfigManager, SpidyConfig
from spidy.core.device import DeviceInfo, DeviceManager
from spidy.core.event_bus import EventBus
from spidy.core.events import ConfigLoadedEvent, CoreState, LifecycleEvent
from spidy.core.logging import LoggingManager

if TYPE_CHECKING:
    from spidy.observers.manager import ObserverManager


class InvalidStateTransitionError(RuntimeError):
    """Raised when SpidyCore is asked to perform an invalid lifecycle transition."""


class SpidyCore:
    """Central lifecycle coordinator for Spidy foundation services."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager | None = None,
        logging_manager: LoggingManager | None = None,
        event_bus: EventBus | None = None,
        device_manager: DeviceManager | None = None,
        observer_manager: ObserverManager | None = None,
    ) -> None:
        self._config_manager = config_manager or ConfigManager()
        self._logging_manager = logging_manager or LoggingManager()
        self._event_bus = event_bus or EventBus()
        self._device_manager = device_manager
        self._observer_manager = observer_manager
        self._state: CoreState = CoreState.CREATED
        self._config: SpidyConfig | None = None
        self._device_info: DeviceInfo | None = None

    @property
    def state(self) -> CoreState:
        return self._state

    @property
    def config_manager(self) -> ConfigManager:
        return self._config_manager

    @property
    def config(self) -> SpidyConfig | None:
        return self._config

    @property
    def logging_manager(self) -> LoggingManager:
        return self._logging_manager

    @property
    def event_bus(self) -> EventBus:
        return self._event_bus

    @property
    def device_info(self) -> DeviceInfo | None:
        return self._device_info

    @property
    def observer_manager(self) -> ObserverManager | None:
        return self._observer_manager

    async def start(self) -> None:
        """Transition SpidyCore from CREATED -> RUNNING."""
        if self._state is not CoreState.CREATED:
            raise InvalidStateTransitionError(
                f"Cannot start SpidyCore from state {self._state.value}; expected CREATED."
            )

        self._config = self._config_manager.load()
        self._logging_manager.configure(self._config.logging)
        log = self._logging_manager.get_logger("core")

        if self._device_manager is None:
            self._device_manager = DeviceManager(
                prefer_gpu=self._config.device.prefer_gpu,
                force_cpu=self._config.device.force_cpu,
            )
        self._device_info = self._device_manager.detect()

        previous = self._state
        self._state = CoreState.RUNNING

        if self._observer_manager is not None:
            await self._observer_manager.start()

        log.info(
            "SpidyCore started (env={}, device={}, local_only={})",
            self._config.app.environment,
            self._device_info.device_type,
            self._config.privacy.local_only,
        )

        await self._event_bus.publish(
            ConfigLoadedEvent(
                source="core",
                config_path=str(self._config_manager.config_path),
                environment=self._config.app.environment,
            )
        )
        await self._event_bus.publish(
            LifecycleEvent(
                source="core",
                previous_state=previous,
                current_state=self._state,
            )
        )

    async def stop(self) -> None:
        """Transition SpidyCore from RUNNING -> STOPPED."""
        if self._state is not CoreState.RUNNING:
            raise InvalidStateTransitionError(
                f"Cannot stop SpidyCore from state {self._state.value}; expected RUNNING."
            )

        log = self._logging_manager.get_logger("core")
        if self._observer_manager is not None:
            await self._observer_manager.stop()
        previous = self._state
        self._state = CoreState.STOPPED

        log.info("SpidyCore stopping...")
        await self._event_bus.publish(
            LifecycleEvent(
                source="core",
                previous_state=previous,
                current_state=self._state,
            )
        )
        self._logging_manager.shutdown()

    async def __aenter__(self) -> SpidyCore:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._state is CoreState.RUNNING:
            await self.stop()
