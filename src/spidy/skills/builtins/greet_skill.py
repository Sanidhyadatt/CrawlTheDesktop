"""Tier 0 GreetSkill — local greeting with no side effects."""

from __future__ import annotations

from typing import Any

from spidy.skills.permissions import BaseSkill, PermissionTier, SkillResult


class GreetSkill(BaseSkill):
    """Responds to user greetings locally."""

    @property
    def name(self) -> str:
        return "greet"

    @property
    def description(self) -> str:
        return "Greet the user locally."

    @property
    def permission_tier(self) -> PermissionTier:
        return PermissionTier.T0

    async def execute(self, **kwargs: Any) -> SkillResult:
        user_name = kwargs.get("user_name")
        if user_name:
            text = f"Hello, {user_name}! I'm Spidy. How can I help you today?"
        else:
            text = "Hello! I'm Spidy, your local desktop assistant. Type 'help' to see what I can do."
        return SkillResult(success=True, output=text)
