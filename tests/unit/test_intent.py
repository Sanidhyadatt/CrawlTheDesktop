"""Unit tests for IntentClassifier (17 intents + entity extraction)."""

from __future__ import annotations

import pytest

from spidy.brain.intent import IntentClassifier


@pytest.fixture
def classifier() -> IntentClassifier:
    return IntentClassifier()


def test_supported_intents_count_is_at_least_15(classifier: IntentClassifier) -> None:
    assert len(classifier.SUPPORTED_INTENTS) >= 15


@pytest.mark.parametrize(
    ("utterance", "expected_intent"),
    [
        ("hello!", "greet"),
        ("Good morning", "greet"),
        ("goodbye", "farewell"),
        ("thanks!", "thanks"),
        ("help me", "help"),
        ("what can you do?", "help"),
        ("clear chat", "clear_context"),
        ("nevermind", "cancel"),
        ("system status", "status"),
        ("what time is it?", "time"),
        ("what date is it today?", "date"),
        ("list my notes", "note_list"),
        ("read clipboard", "clipboard_read"),
        ("format c:", "unsafe_request"),
        ("rm -rf /", "unsafe_request"),
        ("Explain quantum entanglement simply", "chat"),
    ],
)
def test_basic_intent_classification(
    classifier: IntentClassifier, utterance: str, expected_intent: str
) -> None:
    result = classifier.classify(utterance)
    assert result.intent == expected_intent
    assert result.confidence > 0.0


def test_timer_entity_extraction(classifier: IntentClassifier) -> None:
    res = classifier.classify("set a timer for 2 minutes 30 seconds called Tea")
    assert res.intent == "timer"
    assert res.entities["duration_seconds"] == 150.0
    assert res.entities["label"] == "Tea"

    res_missing = classifier.classify("set a timer")
    assert res_missing.intent == "timer"
    assert "duration_seconds" not in res_missing.entities


def test_note_create_entity_extraction(classifier: IntentClassifier) -> None:
    res = classifier.classify("take a note: buy milk and eggs")
    assert res.intent == "note_create"
    assert res.entities["content"] == "buy milk and eggs"


def test_app_launch_entity_extraction(classifier: IntentClassifier) -> None:
    res = classifier.classify("open notepad")
    assert res.intent == "app_launch"
    assert res.entities["app_name"] == "notepad"


def test_clipboard_write_entity_extraction(classifier: IntentClassifier) -> None:
    res = classifier.classify("copy hello world to clipboard")
    assert res.intent == "clipboard_write"
    assert res.entities["text"] == "hello world"
