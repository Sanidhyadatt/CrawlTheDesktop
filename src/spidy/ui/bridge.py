"""Thread-safe bridge between Spidy's async EventBus and the Qt6 GUI thread."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine
from concurrent.futures import Future
from typing import Any

from PySide6.QtCore import QObject, Signal

from spidy.core.event_bus import EventBus
from spidy.core.events import (
    BaseEvent,
    BrainResponseReadyEvent,
    DashboardToggleEvent,
    LiveScreenToggledEvent,
    LocalOnlyToggledEvent,
    PermissionRequestEvent,
    PetReactionEvent,
    TimerCompletedEvent,
    TranscriptReadyEvent,
    UserInputEvent,
    VoiceStateChangedEvent,
)


class AsyncEventBridge(QObject):
    """Runs an asyncio loop in a background thread and forwards EventBus events to Qt Signals.

    This keeps Ollama completions, skills, and timers completely off the Qt main thread
    so animations and user interactions never freeze.
    """

    brain_response_ready = Signal(object)
    permission_requested = Signal(object)
    timer_completed = Signal(object)
    pet_reaction = Signal(object)
    dashboard_toggled = Signal(object)
    brain_thinking = Signal(bool)
    voice_state_changed = Signal(object)
    transcript_ready = Signal(object)
    live_screen_toggled = Signal(object)
    local_only_toggled = Signal(object)

    def __init__(self, event_bus: EventBus, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._event_bus = event_bus
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = threading.Event()
        self._attached = False

    @property
    def event_bus(self) -> EventBus:
        return self._event_bus

    @property
    def is_running(self) -> bool:
        return self._loop is not None and self._loop.is_running()

    def start(self) -> None:
        """Start the background asyncio thread and subscribe to UI-relevant events."""
        if self.is_running:
            return

        self._started.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="spidy-async-bridge",
            daemon=True,
        )
        self._thread.start()
        self._started.wait(timeout=5.0)
        self._attach_subscribers()

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._started.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    def _attach_subscribers(self) -> None:
        if self._attached:
            return
        self._event_bus.subscribe(UserInputEvent, self._on_user_input)
        self._event_bus.subscribe(BrainResponseReadyEvent, self._on_brain_response)
        self._event_bus.subscribe(PermissionRequestEvent, self._on_permission_request)
        self._event_bus.subscribe(TimerCompletedEvent, self._on_timer_completed)
        self._event_bus.subscribe(PetReactionEvent, self._on_pet_reaction)
        self._event_bus.subscribe(DashboardToggleEvent, self._on_dashboard_toggle)
        self._event_bus.subscribe(VoiceStateChangedEvent, self._on_voice_state_changed)
        self._event_bus.subscribe(TranscriptReadyEvent, self._on_transcript_ready)
        self._event_bus.subscribe(LiveScreenToggledEvent, self._on_live_screen_toggled)
        self._event_bus.subscribe(LocalOnlyToggledEvent, self._on_local_only_toggled)
        self._attached = True

    def _detach_subscribers(self) -> None:
        if not self._attached:
            return
        self._event_bus.unsubscribe(UserInputEvent, self._on_user_input)
        self._event_bus.unsubscribe(BrainResponseReadyEvent, self._on_brain_response)
        self._event_bus.unsubscribe(PermissionRequestEvent, self._on_permission_request)
        self._event_bus.unsubscribe(TimerCompletedEvent, self._on_timer_completed)
        self._event_bus.unsubscribe(PetReactionEvent, self._on_pet_reaction)
        self._event_bus.unsubscribe(DashboardToggleEvent, self._on_dashboard_toggle)
        self._event_bus.unsubscribe(VoiceStateChangedEvent, self._on_voice_state_changed)
        self._event_bus.unsubscribe(TranscriptReadyEvent, self._on_transcript_ready)
        self._event_bus.unsubscribe(LiveScreenToggledEvent, self._on_live_screen_toggled)
        self._event_bus.unsubscribe(LocalOnlyToggledEvent, self._on_local_only_toggled)
        self._attached = False

    def _on_user_input(self, event: UserInputEvent) -> None:
        self.brain_thinking.emit(True)

    def _on_brain_response(self, event: BrainResponseReadyEvent) -> None:
        self.brain_thinking.emit(False)
        self.brain_response_ready.emit(event)

    def _on_permission_request(self, event: PermissionRequestEvent) -> None:
        self.permission_requested.emit(event)

    def _on_timer_completed(self, event: TimerCompletedEvent) -> None:
        self.timer_completed.emit(event)

    def _on_pet_reaction(self, event: PetReactionEvent) -> None:
        self.pet_reaction.emit(event)

    def _on_dashboard_toggle(self, event: DashboardToggleEvent) -> None:
        self.dashboard_toggled.emit(event)

    def _on_voice_state_changed(self, event: VoiceStateChangedEvent) -> None:
        self.voice_state_changed.emit(event)

    def _on_transcript_ready(self, event: TranscriptReadyEvent) -> None:
        self.transcript_ready.emit(event)

    def _on_live_screen_toggled(self, event: LiveScreenToggledEvent) -> None:
        self.live_screen_toggled.emit(event)

    def _on_local_only_toggled(self, event: LocalOnlyToggledEvent) -> None:
        self.local_only_toggled.emit(event)

    def submit_coro(self, coro: Coroutine[Any, Any, Any]) -> Future[Any]:
        """Schedule a coroutine on the background asyncio loop."""
        if self._loop is None or not self._loop.is_running():
            coro.close()
            raise RuntimeError("AsyncEventBridge is not running.")
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def publish(self, event: BaseEvent) -> Future[Any]:
        """Publish an EventBus event safely from the Qt thread."""
        return self.submit_coro(self._event_bus.publish(event))

    def stop(self) -> None:
        """Detach subscribers and cleanly shut down the background event loop."""
        self._detach_subscribers()
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._loop = None
        self._thread = None
