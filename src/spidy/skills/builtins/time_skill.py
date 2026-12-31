"""Tier 0 TimeSkill — returns local time and/or date."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from spidy.skills.permissions import BaseSkill, PermissionTier, SkillResult


class TimeSkill(BaseSkill):
    """Reports the current local time and/or date."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or datetime.now

    @property
    def name(self) -> str:
        return "time"

    @property
    def description(self) -> str:
        return "Show the current local time or date."

    @property
    def permission_tier(self) -> PermissionTier:
        return PermissionTier.T0

    async def execute(self, **kwargs: Any) -> SkillResult:
        mode = str(kwargs.get("mode", "time")).lower()
        now = self._clock()

        if mode == "date":
            formatted = now.strftime("%A, %B %d, %Y")
            output = f"Today is {formatted}."
        elif mode == "both":
            formatted = now.strftime("%A, %B %d, %Y at %I:%M %p")
            output = f"It is {formatted}."
        else:
            formatted = now.strftime("%I:%M %p")
            output = f"The current time is {formatted}."

        return SkillResult(
            success=True,
            output=output,
            data={"iso": now.isoformat(), "mode": mode},
        )
