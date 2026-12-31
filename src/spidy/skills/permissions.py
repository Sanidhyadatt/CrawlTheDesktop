"""Permission tiers, PermissionGate enforcement, and base skill contract (Rule 6)."""

from __future__ import annotations

import asyncio
import inspect
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from spidy.core.event_bus import EventBus
from spidy.core.events import PermissionDecisionEvent, PermissionRequestEvent


class PermissionTier(str, Enum):
    """Required permission tier declared by every Spidy skill."""

    T0 = "T0"  # Safe read (no side effects)
    T1 = "T1"  # One-time confirm
    T2 = "T2"  # Always confirm
    T3 = "T3"  # Explicit unlock

    @property
    def description(self) -> str:
        descriptions = {
            PermissionTier.T0: "Safe read (no side effects)",
            PermissionTier.T1: "One-time confirmation required",
            PermissionTier.T2: "Always require user confirmation",
            PermissionTier.T3: "Requires explicit unlock",
        }
        return descriptions[self]


class PermissionDeniedError(PermissionError):
    """Raised when a skill execution is blocked by its PermissionTier policy."""

    def __init__(self, skill_name: str, tier: PermissionTier, reason: str = "") -> None:
        self.skill_name = skill_name
        self.tier = tier
        self.reason = reason or f"Permission denied for skill '{skill_name}' (tier {tier.value})."
        super().__init__(self.reason)


@dataclass(frozen=True)
class SkillResult:
    """Normalized return object from skill execution."""

    success: bool
    output: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class BaseSkill(ABC):
    """Base contract for all executable skills."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique skill identifier."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description of what the skill does."""

    @property
    @abstractmethod
    def permission_tier(self) -> PermissionTier:
        """Security permission tier (T0, T1, T2, or T3)."""

    @abstractmethod
    async def execute(self, **kwargs: Any) -> SkillResult | str:
        """Execute the skill action asynchronously."""


ConfirmCallback = Callable[[PermissionRequestEvent], Awaitable[bool] | bool]


class PermissionGate:
    """Enforces T0/T1/T2/T3 permission policies before executing skills."""

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        confirm_callback: ConfirmCallback | None = None,
        confirm_timeout_seconds: float = 30.0,
    ) -> None:
        self._event_bus = event_bus
        self._confirm_callback = confirm_callback
        self._confirm_timeout_seconds = confirm_timeout_seconds
        self._t1_approved: dict[str, set[str]] = defaultdict(set)
        self._t3_unlocked: set[str] = set()

    def unlock_t3(self, skill_name: str) -> None:
        """Explicitly unlock a Tier 3 skill."""
        self._t3_unlocked.add(skill_name)

    def lock_t3(self, skill_name: str) -> None:
        """Re-lock a Tier 3 skill."""
        self._t3_unlocked.discard(skill_name)

    def reset_session(self, session_id: str) -> None:
        """Clear one-time Tier 1 approvals for a session."""
        self._t1_approved.pop(session_id, None)

    async def authorize(
        self,
        skill: BaseSkill,
        *,
        session_id: str = "default",
        params: dict[str, Any] | None = None,
    ) -> None:
        """Verify permission for executing `skill`; raise PermissionDeniedError if denied."""
        tier = skill.permission_tier

        if tier is PermissionTier.T0:
            return

        if tier is PermissionTier.T3:
            if skill.name in self._t3_unlocked:
                return
            raise PermissionDeniedError(
                skill.name,
                tier,
                f"Skill '{skill.name}' is Tier 3 and requires explicit unlock.",
            )

        if tier is PermissionTier.T1 and skill.name in self._t1_approved[session_id]:
            return

        request = PermissionRequestEvent(
            source="permission_gate",
            session_id=session_id,
            skill_name=skill.name,
            tier=tier.value,
            description=skill.description,
            params=dict(params or {}),
        )

        approved, remember = await self._request_confirmation(request)
        if not approved:
            raise PermissionDeniedError(
                skill.name,
                tier,
                f"User denied execution of '{skill.name}' (tier {tier.value}).",
            )

        if tier is PermissionTier.T1 and remember:
            self._t1_approved[session_id].add(skill.name)

    async def _request_confirmation(self, request: PermissionRequestEvent) -> tuple[bool, bool]:
        if self._confirm_callback is not None:
            result = self._confirm_callback(request)
            if inspect.isawaitable(result):
                result = await result
            return bool(result), True

        if self._event_bus is None or self._event_bus.subscriber_count(PermissionRequestEvent) == 0:
            return False, False

        loop = asyncio.get_running_loop()
        decision_future: asyncio.Future[PermissionDecisionEvent] = loop.create_future()

        def _on_decision(event: PermissionDecisionEvent) -> None:
            if event.request_id == request.request_id and not decision_future.done():
                decision_future.set_result(event)

        self._event_bus.subscribe(PermissionDecisionEvent, _on_decision)
        try:
            await self._event_bus.publish(request)
            decision = await asyncio.wait_for(
                decision_future,
                timeout=self._confirm_timeout_seconds,
            )
            return decision.approved, decision.remember_for_session
        except TimeoutError:
            return False, False
        finally:
            self._event_bus.unsubscribe(PermissionDecisionEvent, _on_decision)
