"""Heuristic IntentClassifier with entity extraction (17 intents)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

DURATION_PATTERN = re.compile(
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b",
    re.IGNORECASE,
)

UNIT_MULTIPLIERS: dict[str, float] = {
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
}

UNSAFE_PATTERNS = (
    re.compile(r"\brm\s+-rf\s+/", re.IGNORECASE),
    re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\bdelete\s+system32\b", re.IGNORECASE),
    re.compile(r"\bwipe\s+(?:the\s+)?(?:hard\s+)?(?:drive|disk)\b", re.IGNORECASE),
    re.compile(r"\bshutdown\s+/[sf]\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class IntentResult:
    """Output of heuristic intent classification and entity extraction."""

    intent: str
    confidence: float
    entities: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""


class IntentClassifier:
    """Fast, local, zero-dependency heuristic intent classifier and entity extractor."""

    SUPPORTED_INTENTS: tuple[str, ...] = (
        "unsafe_request",
        "greet",
        "farewell",
        "thanks",
        "help",
        "clear_context",
        "cancel",
        "status",
        "time",
        "date",
        "timer",
        "note_list",
        "note_create",
        "clipboard_write",
        "clipboard_read",
        "app_launch",
        "screen_read",
        "remember",
        "chat",
    )

    def classify(self, text: str) -> IntentResult:
        """Classify raw user input into an intent with extracted entities."""
        cleaned = text.strip()
        lower = cleaned.lower()

        if not cleaned:
            return IntentResult(intent="empty", confidence=1.0, raw_text=text)

        # 1. Safety guardrails first
        for pattern in UNSAFE_PATTERNS:
            if pattern.search(cleaned):
                return IntentResult(
                    intent="unsafe_request",
                    confidence=0.99,
                    entities={"matched": pattern.pattern},
                    raw_text=text,
                )

        # 2. Greetings
        if re.fullmatch(
            r"(?:hi|hello|hey|howdy|yo|good\s+(?:morning|afternoon|evening))[\s!.,?]*",
            lower,
        ):
            return IntentResult(intent="greet", confidence=0.95, raw_text=text)

        # 3. Farewell
        if re.fullmatch(r"(?:bye|goodbye|see\s+ya|see\s+you|exit|quit)[\s!.,?]*", lower):
            return IntentResult(intent="farewell", confidence=0.95, raw_text=text)

        # 4. Thanks
        if re.fullmatch(r"(?:thanks|thank\s+you|thx|ty|appreciate\s+it)[\s!.,?]*", lower):
            return IntentResult(intent="thanks", confidence=0.95, raw_text=text)

        # 5. Help
        if re.search(
            r"\b(?:help|what\s+can\s+you\s+do|list\s+(?:commands|skills)|capabilities)\b",
            lower,
        ):
            return IntentResult(intent="help", confidence=0.92, raw_text=text)

        # 6. Clear conversation / reset session
        if re.search(
            r"\b(?:clear\s+(?:chat|context|conversation|history)|reset\s+(?:chat|context|session)|new\s+session)\b",
            lower,
        ):
            return IntentResult(intent="clear_context", confidence=0.92, raw_text=text)

        # 7. Cancel
        if re.fullmatch(r"(?:cancel|abort|nevermind|never\s+mind|stop)[\s!.,?]*", lower):
            return IntentResult(intent="cancel", confidence=0.90, raw_text=text)

        # 8. System status
        if re.search(r"\b(?:system\s+status|spidy\s+status|device\s+info)\b", lower):
            return IntentResult(intent="status", confidence=0.90, raw_text=text)

        # 9. Timer (extract duration + optional label)
        if re.search(r"\b(?:timer|countdown)\b", lower) or re.search(
            r"\bremind\s+me\s+in\b", lower
        ):
            entities = self._extract_timer_entities(cleaned)
            return IntentResult(
                intent="timer",
                confidence=0.93,
                entities=entities,
                raw_text=text,
            )

        # 10. Notes (list vs create)
        if re.search(
            r"\b(?:list|show|view|read|get)\s+(?:my\s+)?notes\b",
            lower,
        ):
            return IntentResult(intent="note_list", confidence=0.93, raw_text=text)

        note_match = re.match(
            r"^(?:take\s+a\s+note|save\s+(?:a\s+)?note|add\s+(?:a\s+)?note|write\s+down|note)(?:\s*[:\-]|\s+that|\s+to)?\s*(?P<content>.*)$",
            cleaned,
            re.IGNORECASE,
        )
        if note_match:
            content = note_match.group("content").strip()
            entities = {"content": content} if content else {}
            return IntentResult(
                intent="note_create",
                confidence=0.92,
                entities=entities,
                raw_text=text,
            )

        # 11. Clipboard write vs read
        clip_write = re.match(
            r"^(?:copy|set\s+clipboard(?:\s+to)?|clipboard\s+write)\s+(?P<text>.+?)(?:\s+to\s+(?:the\s+)?clipboard)?$",
            cleaned,
            re.IGNORECASE,
        )
        if clip_write and ("clipboard" in lower or lower.startswith("copy ")):
            extracted = clip_write.group("text").strip().strip("\"'")
            entities = {"text": extracted} if extracted else {}
            return IntentResult(
                intent="clipboard_write",
                confidence=0.91,
                entities=entities,
                raw_text=text,
            )

        if re.search(
            r"\b(?:read|show|get|paste|what(?:'s|\s+is)\s+(?:in|on)\s+(?:my\s+)?)\s*clipboard\b",
            lower,
        ) or lower == "clipboard":
            return IntentResult(intent="clipboard_read", confidence=0.92, raw_text=text)

        # 12. App launch
        app_match = re.match(
            r"^(?:open|launch|start|run)\b(?:\s+(?:the\s+)?(?:app|application))?\s*(?P<app>.*)$",
            cleaned,
            re.IGNORECASE,
        )
        if app_match:
            app_name = app_match.group("app").strip().strip("\"'.,!?")
            entities = {"app_name": app_name} if app_name else {}
            return IntentResult(
                intent="app_launch",
                confidence=0.90,
                entities=entities,
                raw_text=text,
            )

        # 13. Date
        if re.search(
            r"\b(?:what\s+date\s+is\s+it|what(?:'s|\s+is)\s+(?:today(?:'s)?\s+|the\s+)?date|current\s+date|what\s+day\s+is\s+it)\b",
            lower,
        ):
            return IntentResult(intent="date", confidence=0.93, raw_text=text)

        # 14. Time
        if re.search(
            r"\b(?:what\s+time\s+is\s+it|what(?:'s|\s+is)\s+(?:the\s+)?time|current\s+time|tell\s+me\s+the\s+time)\b",
            lower,
        ) or lower == "time":
            return IntentResult(intent="time", confidence=0.93, raw_text=text)

        # 15. Screen reading / vision (including follow-ups like "what about now", "look again", etc.)
        if re.search(
            r"\b(?:"
            r"what(?:'s|\s+is)\s+on\s+(?:my\s+)?screen"
            r"|read\s+(?:my\s+)?screen"
            r"|look\s+at\s+this"
            r"|describe\s+(?:my\s+)?screen"
            r"|what\s+am\s+i\s+looking\s+at"
            r"|what\s+about\s+now"
            r"|read\s+again"
            r"|new\s+screen"
            r"|look\s+again"
            r"|what\s+changed"
            r"|check\s+(?:my\s+)?screen"
            r")\b",
            lower,
        ):
            return IntentResult(intent="screen_read", confidence=0.94, raw_text=text)

        # 16. Explicit memory / preference storage
        rem_match = re.match(
            r"^(?:remember(?:\s+that)?|please\s+remember(?:\s+that)?|don'?t\s+forget(?:\s+that)?)(?:\s*[:\-])?\s+(?P<fact>.+)$",
            cleaned,
            re.IGNORECASE,
        )
        if rem_match:
            fact = rem_match.group("fact").strip()
            if fact:
                return IntentResult(
                    intent="remember",
                    confidence=0.93,
                    entities={"fact": fact},
                    raw_text=text,
                )

        # 17. Fallback general chat
        return IntentResult(intent="chat", confidence=0.60, raw_text=text)

    def _extract_timer_entities(self, text: str) -> dict[str, Any]:
        total_seconds = 0.0
        for match in DURATION_PATTERN.finditer(text):
            value = float(match.group("value"))
            unit = match.group("unit").lower()
            total_seconds += value * UNIT_MULTIPLIERS[unit]

        entities: dict[str, Any] = {}
        if total_seconds > 0:
            entities["duration_seconds"] = total_seconds

        label_match = re.search(
            r"\b(?:called|named|labeled|for)\s+['\"]?(?P<label>[a-zA-Z][a-zA-Z0-9\s_-]{1,40})['\"]?$",
            text.strip(),
            re.IGNORECASE,
        )
        if label_match:
            candidate = label_match.group("label").strip()
            # Avoid capturing the duration phrase itself as a label
            if not DURATION_PATTERN.fullmatch(candidate):
                entities["label"] = candidate

        return entities
