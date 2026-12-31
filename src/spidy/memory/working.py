"""Tier 1: Fast in-memory rolling session buffer (WorkingMemory)."""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any


class WorkingMemory:
    """Fast in-memory rolling buffer for active session context and recent items."""

    def __init__(self, *, max_items: int = 20) -> None:
        self._max_items = max(1, max_items)
        self._sessions: dict[str, deque[dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=self._max_items)
        )
        self._kv: dict[str, dict[str, Any]] = {}

    def put(self, key: str, value: Any, *, metadata: dict[str, Any] | None = None) -> None:
        entry = {
            "key": key,
            "content": str(value),
            "metadata": dict(metadata or {}),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tier": "working",
        }
        self._kv[key] = entry
        session_id = str((metadata or {}).get("session_id", "default"))
        self._sessions[session_id].append(entry)

    def add_turn(
        self,
        session_id: str,
        *,
        user_utterance: str,
        response: str,
        intent: str = "",
    ) -> None:
        self._sessions[session_id].append(
            {
                "key": f"turn:{session_id}:{len(self._sessions[session_id])}",
                "content": f"User: {user_utterance} | Spidy: {response}",
                "metadata": {"session_id": session_id, "intent": intent},
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "tier": "working",
            }
        )

    def recent(self, session_id: str = "default", *, limit: int = 5) -> list[dict[str, Any]]:
        items = list(self._sessions.get(session_id, ()))
        return items[-limit:] if limit > 0 else []

    def search(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        tokens = [t.lower() for t in query.split() if len(t) >= 2]
        if not tokens:
            return []
        matches: list[dict[str, Any]] = []
        for entry in self._kv.values():
            text = entry["content"].lower()
            if any(tok in text for tok in tokens):
                matches.append(entry)
        return matches[:limit]

    def delete(self, key: str) -> bool:
        return self._kv.pop(key, None) is not None

    def clear(self) -> None:
        self._sessions.clear()
        self._kv.clear()
