"""Tier 1 NoteSkill — stores and lists local notes on disk."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from spidy.skills.permissions import BaseSkill, PermissionTier, SkillResult


class NoteSkill(BaseSkill):
    """Creates and lists local plain-JSON notes without any external services."""

    def __init__(self, notes_dir: Path | str = Path("data/notes")) -> None:
        self._notes_dir = Path(notes_dir)

    @property
    def name(self) -> str:
        return "note"

    @property
    def description(self) -> str:
        return "Create and list local notes."

    @property
    def permission_tier(self) -> PermissionTier:
        return PermissionTier.T1

    @property
    def notes_file(self) -> Path:
        return self._notes_dir / "notes.json"

    def _load_notes(self) -> list[dict[str, Any]]:
        if not self.notes_file.exists():
            return []
        try:
            data = json.loads(self.notes_file.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _save_notes(self, notes: list[dict[str, Any]]) -> None:
        self._notes_dir.mkdir(parents=True, exist_ok=True)
        self.notes_file.write_text(json.dumps(notes, indent=2), encoding="utf-8")

    async def execute(self, **kwargs: Any) -> SkillResult:
        action = str(kwargs.get("action", "create")).lower()

        if action == "list":
            notes = self._load_notes()
            if not notes:
                return SkillResult(
                    success=True,
                    output="You have no saved notes yet.",
                    data={"notes": []},
                )
            lines = ["Your notes:"]
            for idx, note in enumerate(notes, start=1):
                lines.append(f"  {idx}. {note.get('content', '')}")
            return SkillResult(
                success=True,
                output="\n".join(lines),
                data={"notes": notes},
            )

        content = str(kwargs.get("content", "")).strip()
        if not content:
            return SkillResult(
                success=False,
                output="Please provide note content to save.",
                error="EMPTY_NOTE",
            )

        notes = self._load_notes()
        entry = {
            "id": uuid4().hex[:8],
            "content": content,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        notes.append(entry)
        self._save_notes(notes)

        return SkillResult(
            success=True,
            output=f"Saved note: {content}",
            data={"note": entry, "total_notes": len(notes)},
        )
