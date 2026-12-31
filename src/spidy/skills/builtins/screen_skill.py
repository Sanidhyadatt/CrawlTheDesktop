"""Tier 0 ScreenSkill — describes the current screen via VisionManager."""

from __future__ import annotations

from typing import Any

from spidy.skills.permissions import BaseSkill, PermissionTier, SkillResult
from spidy.vision.manager import VisionManager


class ScreenSkill(BaseSkill):
    """Reads and describes what is currently visible on the user's screen (Tier 0)."""

    def __init__(self, vision_manager: VisionManager | None = None) -> None:
        self._vision = vision_manager or VisionManager()

    @property
    def name(self) -> str:
        return "screen"

    @property
    def description(self) -> str:
        return "Describe the active window and visible text on your screen."

    @property
    def permission_tier(self) -> PermissionTier:
        return PermissionTier.T0

    async def execute(self, **kwargs: Any) -> SkillResult:
        active_window_only = bool(kwargs.get("active_window_only", False))
        info = await self._vision.describe_screen(active_window_only=active_window_only)
        return SkillResult(
            success=True,
            output=str(info["summary"]),
            data=info,
        )
