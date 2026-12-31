"""Tier 1 AppLaunchSkill — launches desktop applications on Windows."""

from __future__ import annotations

import subprocess
from typing import Any

from spidy.skills.permissions import BaseSkill, PermissionTier, SkillResult

WINDOWS_APP_ALIASES: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "paint": ["mspaint.exe"],
    "mspaint": ["mspaint.exe"],
    "explorer": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "cmd": ["cmd.exe"],
    "command prompt": ["cmd.exe"],
    "powershell": ["powershell.exe"],
    "terminal": ["wt.exe"],
    "edge": ["msedge.exe"],
    "chrome": ["chrome.exe"],
    "code": ["code"],
    "vscode": ["code"],
}


class AppLaunchSkill(BaseSkill):
    """Launches a local Windows application (confirmation-gated Tier 1)."""

    @property
    def name(self) -> str:
        return "app_launch"

    @property
    def description(self) -> str:
        return "Launch a local desktop application."

    @property
    def permission_tier(self) -> PermissionTier:
        return PermissionTier.T1

    async def execute(self, **kwargs: Any) -> SkillResult:
        app_name = str(kwargs.get("app_name", "")).strip()
        if not app_name:
            return SkillResult(
                success=False,
                output="Please specify an application name to launch.",
                error="MISSING_APP_NAME",
            )

        normalized = app_name.lower()
        command = WINDOWS_APP_ALIASES.get(normalized, [app_name])

        try:
            proc = subprocess.Popen(command)  # noqa: S603
        except FileNotFoundError:
            return SkillResult(
                success=False,
                output=f"Could not find application '{app_name}'.",
                error="APP_NOT_FOUND",
            )
        except OSError as exc:
            return SkillResult(
                success=False,
                output=f"Failed to launch '{app_name}': {exc}",
                error=str(exc),
            )

        return SkillResult(
            success=True,
            output=f"Launched {app_name}.",
            data={"app_name": app_name, "command": command, "pid": getattr(proc, "pid", None)},
        )
