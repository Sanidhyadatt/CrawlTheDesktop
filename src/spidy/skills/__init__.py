"""Skills framework: permissions, registry, and built-in skills."""

from spidy.skills.permissions import (
    BaseSkill,
    PermissionDeniedError,
    PermissionGate,
    PermissionTier,
    SkillResult,
)
from spidy.skills.registry import SkillRegistry

__all__ = [
    "BaseSkill",
    "PermissionDeniedError",
    "PermissionGate",
    "PermissionTier",
    "SkillRegistry",
    "SkillResult",
]
