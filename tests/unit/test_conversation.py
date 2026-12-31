"""Unit tests for ConversationManager rolling window and session lifecycle."""

from __future__ import annotations

import pytest

from spidy.brain.conversation import ConversationManager


def test_session_lifecycle() -> None:
    mgr = ConversationManager(max_turns=10)
    sid = mgr.start_session("sess-1")
    assert sid == "sess-1"
    assert mgr.is_active("sess-1") is True

    mgr.add_turn("sess-1", "user", "hi")
    mgr.add_turn("sess-1", "assistant", "hello!")
    assert len(mgr.get_turns("sess-1")) == 2

    mgr.clear_session("sess-1")
    assert mgr.get_turns("sess-1") == []
    assert mgr.is_active("sess-1") is True

    assert mgr.end_session("sess-1") is True
    assert mgr.is_active("sess-1") is False
    assert mgr.end_session("nonexistent") is False


def test_rolling_window_truncates_oldest_turns() -> None:
    mgr = ConversationManager(max_turns=3, system_prompt="SYS")
    mgr.start_session("s")
    for idx in range(5):
        mgr.add_turn("s", "user", f"msg-{idx}")

    turns = mgr.get_turns("s")
    assert [t.content for t in turns] == ["msg-2", "msg-3", "msg-4"]

    messages = mgr.get_llm_messages("s")
    assert messages[0].role == "system"
    assert messages[0].content == "SYS"
    assert [m.content for m in messages[1:]] == ["msg-2", "msg-3", "msg-4"]


def test_invalid_max_turns_raises() -> None:
    with pytest.raises(ValueError):
        ConversationManager(max_turns=0)
