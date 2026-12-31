"""Tier 1 ClipboardSkill — reads and writes the local Windows clipboard."""

from __future__ import annotations

import asyncio
import subprocess
from typing import Any

from spidy.skills.permissions import BaseSkill, PermissionTier, SkillResult


class ClipboardSkill(BaseSkill):
    """Reads or writes clipboard text via Windows PowerShell with graceful error handling."""

    @property
    def name(self) -> str:
        return "clipboard"

    @property
    def description(self) -> str:
        return "Read from or write text to the local clipboard."

    @property
    def permission_tier(self) -> PermissionTier:
        return PermissionTier.T1

    def _read_clipboard(self) -> str:
        completed = subprocess.run(  # noqa: S603, S607
            ["powershell", "-NoProfile", "-Command", "Get-Clipboard"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return completed.stdout.rstrip("\r\n")

    def _write_clipboard(self, text: str) -> None:
        subprocess.run(  # noqa: S603, S607
            ["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
            input=text,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )

    async def execute(self, **kwargs: Any) -> SkillResult:
        action = str(kwargs.get("action", "read")).lower()

        if action == "write":
            text = str(kwargs.get("text", ""))
            if not text:
                return SkillResult(
                    success=False,
                    output="Please provide text to copy to the clipboard.",
                    error="EMPTY_CLIPBOARD_TEXT",
                )
            try:
                await asyncio.to_thread(self._write_clipboard, text)
            except Exception as exc:  # noqa: BLE001
                return SkillResult(
                    success=False,
                    output=f"Could not write to clipboard: {exc}",
                    error=str(exc),
                )
            return SkillResult(
                success=True,
                output=f"Copied to clipboard: {text}",
                data={"action": "write", "text": text},
            )

        try:
            content = await asyncio.to_thread(self._read_clipboard)
        except Exception as exc:  # noqa: BLE001
            return SkillResult(
                success=False,
                output=f"Could not read clipboard: {exc}",
                error=str(exc),
            )

        if not content:
            return SkillResult(
                success=True,
                output="Your clipboard is currently empty.",
                data={"action": "read", "content": ""},
            )

        return SkillResult(
            success=True,
            output=f"Clipboard content: {content}",
            data={"action": "read", "content": content},
        )
