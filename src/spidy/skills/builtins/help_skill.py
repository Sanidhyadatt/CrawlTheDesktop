"""Tier 0 HelpSkill — lists available skills and their permission tiers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from spidy.skills.permissions import BaseSkill, PermissionTier, SkillResult

if TYPE_CHECKING:
    from spidy.skills.registry import SkillRegistry


class HelpSkill(BaseSkill):
    """Displays all registered Spidy skills and their permission tiers."""

    def __init__(self, registry: SkillRegistry) -> None:
        self._registry = registry

    @property
    def name(self) -> str:
        return "help"

    @property
    def description(self) -> str:
        return "List available commands and built-in skills."

    @property
    def permission_tier(self) -> PermissionTier:
        return PermissionTier.T0

    async def execute(self, **kwargs: Any) -> SkillResult:
        skills = self._registry.list_skills()
        if not skills:
            return SkillResult(success=True, output="No skills are currently registered.")

        lines = ["Available Spidy skills:"]
        for skill in skills:
            lines.append(
                f"  - {skill.name} [{skill.permission_tier.value}]: {skill.description}"
            )
        return SkillResult(
            success=True,
            output="\n".join(lines),
            data={"skills": [s.name for s in skills]},
        )
