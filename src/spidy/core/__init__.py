"""Core foundation modules for Spidy."""

from spidy.core.config import (
    AppConfig,
    ConfigManager,
    DeviceConfig,
    LLMConfig,
    LoggingConfig,
    PrivacyConfig,
    SpidyConfig,
)
from spidy.core.core import InvalidStateTransitionError, SpidyCore
from spidy.core.device import DeviceInfo, DeviceManager
from spidy.core.event_bus import EventBus
from spidy.core.events import (
    AssistantResponseEvent,
    BaseEvent,
    BrainResponseReadyEvent,
    ConfigLoadedEvent,
    CoreState,
    DashboardToggleEvent,
    DecisionMadeEvent,
    IntentClassifiedEvent,
    LifecycleEvent,
    LLMResponseEvent,
    PermissionDecisionEvent,
    PermissionRequestEvent,
    PetReactionEvent,
    SkillExecutedEvent,
    SystemErrorEvent,
    TimerCompletedEvent,
    UserInputEvent,
)
from spidy.core.logging import LoggingManager

__all__ = [
    "AppConfig",
    "AssistantResponseEvent",
    "BaseEvent",
    "BrainResponseReadyEvent",
    "ConfigLoadedEvent",
    "ConfigManager",
    "CoreState",
    "DashboardToggleEvent",
    "DecisionMadeEvent",
    "DeviceConfig",
    "DeviceInfo",
    "DeviceManager",
    "EventBus",
    "IntentClassifiedEvent",
    "InvalidStateTransitionError",
    "LifecycleEvent",
    "LLMConfig",
    "LLMResponseEvent",
    "LoggingConfig",
    "LoggingManager",
    "PermissionDecisionEvent",
    "PermissionRequestEvent",
    "PetReactionEvent",
    "PrivacyConfig",
    "SkillExecutedEvent",
    "SpidyConfig",
    "SpidyCore",
    "SystemErrorEvent",
    "TimerCompletedEvent",
    "UserInputEvent",
]
