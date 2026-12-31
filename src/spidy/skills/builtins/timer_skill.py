"""Tier 1 TimerSkill — schedules async countdown timers emitting TimerCompletedEvent."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

from spidy.core.event_bus import EventBus
from spidy.core.events import TimerCompletedEvent
from spidy.skills.permissions import BaseSkill, PermissionTier, SkillResult


class TimerSkill(BaseSkill):
    """Schedules local async countdown timers."""

    def __init__(self, event_bus: EventBus | None = None) -> None:
        self._event_bus = event_bus
        self._active_tasks: dict[str, asyncio.Task[None]] = {}

    @property
    def name(self) -> str:
        return "timer"

    @property
    def description(self) -> str:
        return "Set a countdown timer and notify when it completes."

    @property
    def permission_tier(self) -> PermissionTier:
        return PermissionTier.T1

    @property
    def active_timer_count(self) -> int:
        return len(self._active_tasks)

    async def execute(self, **kwargs: Any) -> SkillResult:
        raw_duration = kwargs.get("duration_seconds")
        try:
            duration = float(raw_duration)
        except (TypeError, ValueError):
            return SkillResult(
                success=False,
                output="Please provide a valid positive timer duration in seconds.",
                error="INVALID_DURATION",
            )

        if duration <= 0:
            return SkillResult(
                success=False,
                output="Timer duration must be greater than zero.",
                error="INVALID_DURATION",
            )

        label = str(kwargs.get("label") or "Timer").strip()
        timer_id = uuid4().hex[:8]

        async def _countdown() -> None:
            try:
                await asyncio.sleep(duration)
                if self._event_bus is not None:
                    await self._event_bus.publish(
                        TimerCompletedEvent(
                            source="timer_skill",
                            timer_id=timer_id,
                            label=label,
                            duration_seconds=duration,
                        )
                    )
            finally:
                self._active_tasks.pop(timer_id, None)

        task = asyncio.create_task(_countdown())
        self._active_tasks[timer_id] = task

        human_duration = (
            f"{int(duration)} second(s)" if duration.is_integer() else f"{duration:.1f} second(s)"
        )
        return SkillResult(
            success=True,
            output=f"Timer '{label}' set for {human_duration}.",
            data={"timer_id": timer_id, "label": label, "duration_seconds": duration},
        )

    def cancel_all(self) -> int:
        """Cancel all active timer tasks and return how many were cancelled."""
        count = 0
        for task in list(self._active_tasks.values()):
            if not task.done():
                task.cancel()
                count += 1
        self._active_tasks.clear()
        return count
