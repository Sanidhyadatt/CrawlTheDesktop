"""ConversationManager maintaining a rolling context window and session lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from spidy.llm.base import LLMMessage

DEFAULT_SYSTEM_PROMPT = (
    "You are Spidy, a helpful, concise, local-first desktop assistant running on the user's machine."
)


@dataclass(frozen=True)
class ConversationTurn:
    """Single user or assistant turn in a conversation session."""

    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class SessionState:
    """Lifecycle and rolling turn history for a single session."""

    session_id: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    ended_at: datetime | None = None
    active: bool = True
    turns: list[ConversationTurn] = field(default_factory=list)


class ConversationManager:
    """Manages conversation sessions with a bounded rolling context window."""

    def __init__(
        self,
        *,
        max_turns: int = 20,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self._max_turns = max_turns
        self._system_prompt = system_prompt
        self._sessions: dict[str, SessionState] = {}

    @property
    def max_turns(self) -> int:
        return self._max_turns

    def start_session(self, session_id: str | None = None) -> str:
        """Create and activate a new conversation session."""
        sid = session_id or uuid4().hex[:12]
        self._sessions[sid] = SessionState(session_id=sid)
        return sid

    def end_session(self, session_id: str) -> bool:
        """Mark a session as ended. Returns False if session did not exist."""
        session = self._sessions.get(session_id)
        if session is None:
            return False
        session.active = False
        session.ended_at = datetime.now(timezone.utc)
        return True

    def is_active(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        return bool(session and session.active)

    def get_session(self, session_id: str) -> SessionState | None:
        return self._sessions.get(session_id)

    def add_turn(
        self,
        session_id: str,
        role: Literal["user", "assistant"],
        content: str,
    ) -> ConversationTurn:
        """Append a turn to the session, enforcing the rolling window size."""
        session = self._sessions.get(session_id)
        if session is None or not session.active:
            self.start_session(session_id)
            session = self._sessions[session_id]

        turn = ConversationTurn(role=role, content=content)
        session.turns.append(turn)
        if len(session.turns) > self._max_turns:
            session.turns = session.turns[-self._max_turns :]
        return turn

    def get_turns(self, session_id: str) -> list[ConversationTurn]:
        session = self._sessions.get(session_id)
        if session is None:
            return []
        return list(session.turns)

    def get_llm_messages(self, session_id: str) -> list[LLMMessage]:
        """Build the LLM message list (system prompt + rolling window turns)."""
        messages: list[LLMMessage] = [LLMMessage(role="system", content=self._system_prompt)]
        for turn in self.get_turns(session_id):
            messages.append(LLMMessage(role=turn.role, content=turn.content))
        return messages

    def clear_session(self, session_id: str) -> None:
        """Clear stored turns for an active session while keeping it open."""
        session = self._sessions.get(session_id)
        if session is not None:
            session.turns.clear()
