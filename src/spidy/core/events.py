"""Typed async event definitions for the Spidy EventBus."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class CoreState(str, Enum):
    """Lifecycle states of SpidyCore."""

    CREATED = "CREATED"
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"


class BaseEvent(BaseModel):
    """Immutable base class for all typed events flowing through EventBus."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(default_factory=lambda: uuid4().hex)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: str = "spidy"


class LifecycleEvent(BaseEvent):
    """Emitted whenever SpidyCore transitions between lifecycle states."""

    previous_state: CoreState
    current_state: CoreState


class ConfigLoadedEvent(BaseEvent):
    """Emitted after configuration is loaded and validated."""

    config_path: str | None = None
    environment: str = "development"


class SystemErrorEvent(BaseEvent):
    """Emitted when an unhandled exception occurs inside an event handler."""

    error_type: str
    message: str
    origin_event_id: str | None = None


class UserInputEvent(BaseEvent):
    """Emitted when a user submits a message to Spidy."""

    text: str
    session_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class IntentClassifiedEvent(BaseEvent):
    """Emitted after IntentClassifier analyzes user input."""

    session_id: str
    intent: str
    confidence: float
    entities: dict[str, Any] = Field(default_factory=dict)


class DecisionMadeEvent(BaseEvent):
    """Emitted after DecisionEngine routes a user turn."""

    session_id: str
    route: str
    intent: str
    reason: str = ""


class PermissionRequestEvent(BaseEvent):
    """Emitted when a Tier 1+ skill requires user confirmation."""

    request_id: str = Field(default_factory=lambda: uuid4().hex)
    session_id: str = "default"
    skill_name: str
    tier: str
    description: str = ""
    params: dict[str, Any] = Field(default_factory=dict)


class PermissionDecisionEvent(BaseEvent):
    """Emitted in response to a PermissionRequestEvent."""

    request_id: str
    approved: bool
    remember_for_session: bool = True


class SkillExecutedEvent(BaseEvent):
    """Emitted after a skill execution attempt completes."""

    session_id: str = "default"
    skill_name: str
    tier: str
    success: bool
    output: str = ""
    error: str | None = None


class LLMResponseEvent(BaseEvent):
    """Emitted after an LLM provider returns a completion."""

    session_id: str = "default"
    provider: str
    model: str
    content: str
    latency_ms: float = 0.0


class AssistantResponseEvent(BaseEvent):
    """Emitted when Brain produces a final reply for the user."""

    text: str
    session_id: str = "default"
    route: str = ""
    intent: str = ""
    skill_used: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TimerCompletedEvent(BaseEvent):
    """Emitted when a scheduled timer finishes counting down."""

    timer_id: str
    label: str
    duration_seconds: float


class BrainResponseReadyEvent(BaseEvent):
    """Emitted when Brain finishes generating a response for the UI overlay."""

    text: str
    session_id: str = "default"
    route: str = ""
    intent: str = ""
    skill_used: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PetReactionEvent(BaseEvent):
    """Emitted by mini-games or skills to trigger an animation reaction on DesktopPet."""

    reaction: str
    source_game: str = ""
    message: str = ""


class DashboardToggleEvent(BaseEvent):
    """Emitted to show, hide, or toggle the floating Dashboard overlay."""

    show: bool | None = None


class VoiceState(str, Enum):
    """Lifecycle states of the local VoiceEngine."""

    SLEEPING = "sleeping"
    DETECTING = "detecting"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"


class VoiceStateChangedEvent(BaseEvent):
    """Emitted whenever VoiceEngine transitions between voice states."""

    previous_state: VoiceState
    current_state: VoiceState
    reason: str = ""


class WakeWordDetectedEvent(BaseEvent):
    """Emitted when the local wake-word detector triggers."""

    wake_word: str
    confidence: float = 1.0


class TranscriptReadyEvent(BaseEvent):
    """Emitted after local STT produces a transcription."""

    text: str
    session_id: str = "ui-session"
    language: str = "en"
    confidence: float = 1.0


class VoiceControlEvent(BaseEvent):
    """Emitted by UI controls to start/stop listening, mute, or interrupt voice."""

    action: str
    muted: bool | None = None
    session_id: str = "ui-session"


class DesktopContextUpdatedEvent(BaseEvent):
    """Emitted when ObserverManager refreshes the immutable DesktopStateSnapshot."""

    active_window_title: str = ""
    active_process: str = ""
    cpu_percent: float = 0.0
    ram_percent: float = 0.0
    battery_percent: float | None = None
    disk_percent: float = 0.0


class MemoryRecalledEvent(BaseEvent):
    """Emitted when Brain recalls relevant memories for a user turn."""

    session_id: str = "default"
    query: str
    result_count: int = 0


class ScreenCapturedEvent(BaseEvent):
    """Emitted after VisionManager captures and describes the current screen."""

    window_title: str = ""
    ocr_char_count: int = 0
    live_mode: bool = False


class LiveScreenToggledEvent(BaseEvent):
    """Emitted when the user toggles Live Screen context on or off."""

    enabled: bool


class LocalOnlyToggledEvent(BaseEvent):
    """Emitted when the user toggles runtime local_only privacy mode."""

    local_only: bool
