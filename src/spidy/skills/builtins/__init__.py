"""Built-in Tier 0 and Tier 1 skills for Spidy."""

from __future__ import annotations

from pathlib import Path

from spidy.core.event_bus import EventBus
from spidy.skills.builtins.app_launch import AppLaunchSkill
from spidy.skills.builtins.clipboard_skill import ClipboardSkill
from spidy.skills.builtins.greet_skill import GreetSkill
from spidy.skills.builtins.help_skill import HelpSkill
from spidy.skills.builtins.note_skill import NoteSkill
from spidy.skills.builtins.screen_skill import ScreenSkill
from spidy.skills.builtins.time_skill import TimeSkill
from spidy.skills.builtins.timer_skill import TimerSkill
from spidy.skills.registry import SkillRegistry
from spidy.vision.manager import VisionManager


def register_builtin_skills(
    registry: SkillRegistry,
    *,
    event_bus: EventBus | None = None,
    notes_dir: Path | str = Path("data/notes"),
    vision_manager: VisionManager | None = None,
    llm_router: object | None = None,
) -> dict[str, object]:
    """Register all built-in Tier 0 and Tier 1 skills into `registry`."""
    skills = [
        # Tier 0 (no confirmation)
        HelpSkill(registry),
        TimeSkill(),
        GreetSkill(),
        ScreenSkill(vision_manager=vision_manager, llm_router=llm_router),  # type: ignore[arg-type]
        # Tier 1 (one-time confirmation)
        AppLaunchSkill(),
        TimerSkill(event_bus=event_bus),
        NoteSkill(notes_dir=notes_dir),
        ClipboardSkill(),
    ]
    for skill in skills:
        registry.register(skill)
    return {skill.name: skill for skill in skills}


__all__ = [
    "AppLaunchSkill",
    "ClipboardSkill",
    "GreetSkill",
    "HelpSkill",
    "NoteSkill",
    "ScreenSkill",
    "TimeSkill",
    "TimerSkill",
    "register_builtin_skills",
]
