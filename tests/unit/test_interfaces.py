"""Unit tests for Brain ABCs (Rule 3) and Skill PermissionTiers (Rule 6)."""

from __future__ import annotations

import os
from typing import Any

import pytest

from spidy.brain.interfaces import (
    KnowledgeInterface,
    LearningInterface,
    MemoryInterface,
    VisionInterface,
)
from spidy.skills.permissions import BaseSkill, PermissionTier


@pytest.mark.parametrize(
    "abc_cls",
    [
        MemoryInterface,
        VisionInterface,
        KnowledgeInterface,
        LearningInterface,
        BaseSkill,
    ],
)
def test_interfaces_cannot_be_instantiated_directly(abc_cls: type) -> None:
    with pytest.raises(TypeError):
        abc_cls()


def test_permission_tiers_cover_t0_through_t3() -> None:
    assert [t.value for t in PermissionTier] == ["T0", "T1", "T2", "T3"]
    for tier in PermissionTier:
        assert isinstance(tier.description, str)
        assert len(tier.description) > 0


async def test_concrete_skill_declares_permission_tier() -> None:
    class ReadClockSkill(BaseSkill):
        @property
        def name(self) -> str:
            return "read_clock"

        @property
        def description(self) -> str:
            return "Reads the local system clock."

        @property
        def permission_tier(self) -> PermissionTier:
            return PermissionTier.T0

        async def execute(self, **kwargs: Any) -> str:
            return "12:00:00"

    skill = ReadClockSkill()
    assert skill.permission_tier is PermissionTier.T0
    assert await skill.execute() == "12:00:00"


def test_headless_qt_platform_env_is_set() -> None:
    assert os.environ.get("QT_QPA_PLATFORM") == "offscreen"
