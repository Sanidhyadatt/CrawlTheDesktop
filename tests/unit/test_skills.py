"""Unit tests for PermissionGate, SkillRegistry, and all 7 built-in skills."""

from __future__ import annotations

import asyncio
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from spidy.core.event_bus import EventBus
from spidy.core.events import (
    PermissionDecisionEvent,
    PermissionRequestEvent,
    SkillExecutedEvent,
    TimerCompletedEvent,
)
from spidy.skills.builtins import (
    AppLaunchSkill,
    ClipboardSkill,
    GreetSkill,
    HelpSkill,
    NoteSkill,
    TimeSkill,
    TimerSkill,
    register_builtin_skills,
)
from spidy.skills.permissions import (
    BaseSkill,
    PermissionDeniedError,
    PermissionGate,
    PermissionTier,
    SkillResult,
)
from spidy.skills.registry import SkillRegistry


class _TieredDummySkill(BaseSkill):
    def __init__(self, name: str, tier: PermissionTier) -> None:
        self._name = name
        self._tier = tier
        self.invocations = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Dummy {self._tier.value} skill"

    @property
    def permission_tier(self) -> PermissionTier:
        return self._tier

    async def execute(self, **kwargs: Any) -> SkillResult:
        self.invocations += 1
        return SkillResult(success=True, output=f"ran-{self._name}")


async def test_permission_tiers_t0_t1_t2_t3_enforcement(event_bus: EventBus) -> None:
    prompts: list[str] = []

    def _approve(req: PermissionRequestEvent) -> bool:
        prompts.append(req.skill_name)
        return True

    gate = PermissionGate(event_bus=event_bus, confirm_callback=_approve)
    registry = SkillRegistry(event_bus=event_bus, permission_gate=gate)

    s0 = _TieredDummySkill("s0", PermissionTier.T0)
    s1 = _TieredDummySkill("s1", PermissionTier.T1)
    s2 = _TieredDummySkill("s2", PermissionTier.T2)
    s3 = _TieredDummySkill("s3", PermissionTier.T3)
    for s in (s0, s1, s2, s3):
        registry.register(s)

    # T0: never prompts
    await registry.execute("s0")
    await registry.execute("s0")
    assert prompts == []

    # T1: prompts once per session
    await registry.execute("s1", session_id="sess")
    await registry.execute("s1", session_id="sess")
    assert prompts == ["s1"]

    # T2: prompts every single time
    await registry.execute("s2", session_id="sess")
    await registry.execute("s2", session_id="sess")
    assert prompts == ["s1", "s2", "s2"]

    # T3: denied until explicitly unlocked
    with pytest.raises(PermissionDeniedError):
        await registry.execute("s3", session_id="sess")
    gate.unlock_t3("s3")
    res = await registry.execute("s3", session_id="sess")
    assert res.success is True


async def test_permission_gate_denies_via_event_bus_and_emits_event(event_bus: EventBus) -> None:
    executed_events: list[SkillExecutedEvent] = []
    event_bus.subscribe(SkillExecutedEvent, lambda e: executed_events.append(e))

    async def _deny_handler(req: PermissionRequestEvent) -> None:
        await event_bus.publish(
            PermissionDecisionEvent(request_id=req.request_id, approved=False)
        )

    event_bus.subscribe(PermissionRequestEvent, _deny_handler)

    registry = SkillRegistry(event_bus=event_bus)
    registry.register(_TieredDummySkill("guarded", PermissionTier.T1))

    with pytest.raises(PermissionDeniedError):
        await registry.execute("guarded")

    assert len(executed_events) == 1
    assert executed_events[0].success is False


async def test_tier0_builtin_skills_help_time_greet() -> None:
    registry = SkillRegistry()
    register_builtin_skills(registry)

    greet_res = await registry.execute("greet")
    assert greet_res.success is True
    assert "Spidy" in greet_res.output

    help_res = await registry.execute("help")
    assert help_res.success is True
    assert "app_launch [T1]" in help_res.output
    assert "time [T0]" in help_res.output

    fixed_time = TimeSkill(clock=lambda: datetime(2026, 12, 31, 14, 30))
    registry.register(fixed_time)
    time_res = await registry.execute("time", mode="time")
    date_res = await registry.execute("time", mode="date")
    assert "02:30 PM" in time_res.output
    assert "December 31, 2026" in date_res.output


async def test_app_launch_skill_mocked_popen(monkeypatch: pytest.MonkeyPatch) -> None:
    popen_mock = MagicMock(return_value=SimpleNamespace(pid=1234))
    monkeypatch.setattr("spidy.skills.builtins.app_launch.subprocess.Popen", popen_mock)

    skill = AppLaunchSkill()
    assert skill.permission_tier is PermissionTier.T1

    res = await skill.execute(app_name="notepad")
    assert res.success is True
    assert res.data["pid"] == 1234
    popen_mock.assert_called_once_with(["notepad.exe"])

    missing = await skill.execute(app_name="")
    assert missing.success is False


async def test_timer_skill_emits_timer_completed_event(event_bus: EventBus) -> None:
    completed: list[TimerCompletedEvent] = []
    done = asyncio.Event()

    def _on_done(event: TimerCompletedEvent) -> None:
        completed.append(event)
        done.set()

    event_bus.subscribe(TimerCompletedEvent, _on_done)

    skill = TimerSkill(event_bus=event_bus)
    assert skill.permission_tier is PermissionTier.T1

    res = await skill.execute(duration_seconds=0.02, label="Coffee")
    assert res.success is True
    assert "Coffee" in res.output

    await asyncio.wait_for(done.wait(), timeout=2.0)
    assert len(completed) == 1
    assert completed[0].label == "Coffee"


async def test_note_skill_creates_and_lists_notes(tmp_path: Path) -> None:
    skill = NoteSkill(notes_dir=tmp_path / "notes")
    assert skill.permission_tier is PermissionTier.T1

    empty_list = await skill.execute(action="list")
    assert "no saved notes" in empty_list.output.lower()

    created = await skill.execute(action="create", content="Finish M4 tests")
    assert created.success is True

    listed = await skill.execute(action="list")
    assert "Finish M4 tests" in listed.output
    assert len(listed.data["notes"]) == 1


async def test_clipboard_skill_read_and_write_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append({"cmd": cmd, "input": kwargs.get("input")})
        stdout = "mocked clipboard text\r\n" if "Get-Clipboard" in cmd[-1] else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr("spidy.skills.builtins.clipboard_skill.subprocess.run", _fake_run)

    skill = ClipboardSkill()
    assert skill.permission_tier is PermissionTier.T1

    read_res = await skill.execute(action="read")
    assert read_res.success is True
    assert read_res.data["content"] == "mocked clipboard text"

    write_res = await skill.execute(action="write", text="hello clip")
    assert write_res.success is True
    assert calls[-1]["input"] == "hello clip"
