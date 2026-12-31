"""SkillRegistry with permission-tier enforcement and EventBus notifications."""

from __future__ import annotations

from typing import Any

from spidy.core.event_bus import EventBus
from spidy.core.events import SkillExecutedEvent
from spidy.skills.permissions import (
    BaseSkill,
    PermissionDeniedError,
    PermissionGate,
    SkillResult,
)


class SkillRegistry:
    """Central registry and permission-enforcing executor for Spidy skills."""

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        permission_gate: PermissionGate | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._permission_gate = permission_gate or PermissionGate(event_bus=event_bus)
        self._skills: dict[str, BaseSkill] = {}

    @property
    def permission_gate(self) -> PermissionGate:
        return self._permission_gate

    def register(self, skill: BaseSkill) -> None:
        """Register a BaseSkill instance by its unique name."""
        self._skills[skill.name] = skill

    def unregister(self, name: str) -> bool:
        """Remove a registered skill by name."""
        return self._skills.pop(name, None) is not None

    def get(self, name: str) -> BaseSkill | None:
        """Return a registered skill or None."""
        return self._skills.get(name)

    def has_skill(self, name: str) -> bool:
        return name in self._skills

    def list_skills(self) -> list[BaseSkill]:
        """Return all registered skills sorted by name."""
        return [self._skills[k] for k in sorted(self._skills)]

    async def execute(
        self,
        skill_name: str,
        *,
        session_id: str = "default",
        **kwargs: Any,
    ) -> SkillResult:
        """Enforce permission tier, execute the skill, and emit SkillExecutedEvent."""
        skill = self._skills.get(skill_name)
        if skill is None:
            return SkillResult(
                success=False,
                output=f"Skill '{skill_name}' is not registered.",
                error="SKILL_NOT_FOUND",
            )

        try:
            await self._permission_gate.authorize(
                skill,
                session_id=session_id,
                params=kwargs,
            )
        except PermissionDeniedError as exc:
            await self._emit_executed(
                session_id=session_id,
                skill=skill,
                success=False,
                output="",
                error=str(exc),
            )
            raise

        try:
            raw_result = await skill.execute(**kwargs)
            if isinstance(raw_result, SkillResult):
                result = raw_result
            else:
                result = SkillResult(success=True, output=str(raw_result))
        except Exception as exc:  # noqa: BLE001
            result = SkillResult(
                success=False,
                output=f"Skill '{skill.name}' failed: {exc}",
                error=str(exc),
            )

        await self._emit_executed(
            session_id=session_id,
            skill=skill,
            success=result.success,
            output=result.output,
            error=result.error,
        )
        return result

    async def _emit_executed(
        self,
        *,
        session_id: str,
        skill: BaseSkill,
        success: bool,
        output: str,
        error: str | None,
    ) -> None:
        if self._event_bus is None:
            return
        await self._event_bus.publish(
            SkillExecutedEvent(
                source="skill_registry",
                session_id=session_id,
                skill_name=skill.name,
                tier=skill.permission_tier.value,
                success=success,
                output=output,
                error=error,
            )
        )
