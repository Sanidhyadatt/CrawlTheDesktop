"""DecisionEngine routing each user turn to SKILL, LLM_DIRECT, CLARIFY, or REJECT."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from spidy.brain.intent import IntentResult


class DecisionRoute(str, Enum):
    """Possible routing outcomes for a user turn."""

    SKILL = "SKILL"
    LLM_DIRECT = "LLM_DIRECT"
    CLARIFY = "CLARIFY"
    REJECT = "REJECT"


@dataclass(frozen=True)
class Decision:
    """Structured routing decision emitted by DecisionEngine."""

    route: DecisionRoute
    intent: str
    skill_name: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    message: str | None = None
    reason: str = ""


class DecisionEngine:
    """Maps classified intents and entities into explicit execution routes."""

    def decide(self, intent_result: IntentResult) -> Decision:
        """Route an IntentResult to SKILL, LLM_DIRECT, CLARIFY, or REJECT."""
        intent = intent_result.intent
        entities = dict(intent_result.entities)

        if intent == "unsafe_request":
            return Decision(
                route=DecisionRoute.REJECT,
                intent=intent,
                message="I cannot execute potentially destructive system commands.",
                reason="Unsafe system command detected.",
            )

        if intent == "empty":
            return Decision(
                route=DecisionRoute.CLARIFY,
                intent=intent,
                message="I didn't catch that. Could you type a question or command?",
                reason="Empty user input.",
            )

        if intent == "greet":
            return Decision(
                route=DecisionRoute.SKILL,
                intent=intent,
                skill_name="greet",
                reason="Direct greeting skill.",
            )

        if intent == "help":
            return Decision(
                route=DecisionRoute.SKILL,
                intent=intent,
                skill_name="help",
                reason="List registered skills.",
            )

        if intent == "time":
            return Decision(
                route=DecisionRoute.SKILL,
                intent=intent,
                skill_name="time",
                params={"mode": "time"},
                reason="Local time query.",
            )

        if intent == "date":
            return Decision(
                route=DecisionRoute.SKILL,
                intent=intent,
                skill_name="time",
                params={"mode": "date"},
                reason="Local date query.",
            )

        if intent == "timer":
            if "duration_seconds" not in entities:
                return Decision(
                    route=DecisionRoute.CLARIFY,
                    intent=intent,
                    message="How long should I set the timer for? (e.g., '5 minutes' or '30 seconds')",
                    reason="Missing required timer duration.",
                )
            return Decision(
                route=DecisionRoute.SKILL,
                intent=intent,
                skill_name="timer",
                params=entities,
                reason="Schedule countdown timer.",
            )

        if intent == "note_create":
            if not entities.get("content"):
                return Decision(
                    route=DecisionRoute.CLARIFY,
                    intent=intent,
                    message="What would you like me to save in your note?",
                    reason="Missing note content.",
                )
            return Decision(
                route=DecisionRoute.SKILL,
                intent=intent,
                skill_name="note",
                params={"action": "create", "content": entities["content"]},
                reason="Create local note.",
            )

        if intent == "note_list":
            return Decision(
                route=DecisionRoute.SKILL,
                intent=intent,
                skill_name="note",
                params={"action": "list"},
                reason="List local notes.",
            )

        if intent == "app_launch":
            if not entities.get("app_name"):
                return Decision(
                    route=DecisionRoute.CLARIFY,
                    intent=intent,
                    message="Which application would you like me to open?",
                    reason="Missing application name.",
                )
            return Decision(
                route=DecisionRoute.SKILL,
                intent=intent,
                skill_name="app_launch",
                params={"app_name": entities["app_name"]},
                reason="Launch desktop application.",
            )

        if intent == "clipboard_read":
            return Decision(
                route=DecisionRoute.SKILL,
                intent=intent,
                skill_name="clipboard",
                params={"action": "read"},
                reason="Read local clipboard.",
            )

        if intent == "clipboard_write":
            if not entities.get("text"):
                return Decision(
                    route=DecisionRoute.CLARIFY,
                    intent=intent,
                    message="What text should I copy to your clipboard?",
                    reason="Missing clipboard text.",
                )
            return Decision(
                route=DecisionRoute.SKILL,
                intent=intent,
                skill_name="clipboard",
                params={"action": "write", "text": entities["text"]},
                reason="Write text to local clipboard.",
            )

        if intent == "screen_read":
            return Decision(
                route=DecisionRoute.SKILL,
                intent=intent,
                skill_name="screen",
                params={"prompt": intent_result.raw_text},
                reason="Describe active window and visible on-screen text.",
            )

        # General conversation, thanks, farewell, status, remember, etc. -> LLM_DIRECT
        return Decision(
            route=DecisionRoute.LLM_DIRECT,
            intent=intent,
            reason=f"Routing '{intent}' directly to local LLM.",
        )
