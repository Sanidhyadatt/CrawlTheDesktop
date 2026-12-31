"""Unit tests for Brain EventBus orchestration, companion ABC slots, and CLI text-mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spidy.brain.brain import Brain
from spidy.brain.interfaces import MemoryInterface
from spidy.core.event_bus import EventBus
from spidy.core.events import AssistantResponseEvent, UserInputEvent
from spidy.llm.base import LLMMessage, LLMProvider, LLMResponse
from spidy.llm.router import LLMRouter
from spidy.main import parse_args, run_text_mode
from spidy.skills.builtins import register_builtin_skills
from spidy.skills.permissions import PermissionGate
from spidy.skills.registry import SkillRegistry


class _MockLocalLLM(LLMProvider):
    @property
    def name(self) -> str:
        return "mock_ollama"

    @property
    def is_local(self) -> bool:
        return True

    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        last_user = messages[-1].content if messages else ""
        return LLMResponse(
            content=f"EchoLLM: {last_user}",
            model="llama3.2:3b",
            provider=self.name,
        )

    async def health_check(self) -> bool:
        return True


class _StubMemory(MemoryInterface):
    async def store(self, key: str, value: Any, *, metadata: dict[str, Any] | None = None) -> None:
        return None

    async def retrieve(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        return []

    async def delete(self, key: str) -> bool:
        return False

    async def clear(self) -> None:
        return None


async def test_brain_event_bus_flow_and_companion_abc_slots(
    event_bus: EventBus, tmp_path: Path
) -> None:
    responses: list[AssistantResponseEvent] = []
    event_bus.subscribe(AssistantResponseEvent, lambda e: responses.append(e))

    registry = SkillRegistry(
        event_bus=event_bus,
        permission_gate=PermissionGate(confirm_callback=lambda req: True),
    )
    register_builtin_skills(registry, event_bus=event_bus, notes_dir=tmp_path / "notes")
    llm_router = LLMRouter(providers=[_MockLocalLLM()], event_bus=event_bus)

    brain = Brain(event_bus=event_bus, llm_router=llm_router, skill_registry=registry)

    # Companion ABC slots default to None
    assert brain.memory is None
    assert brain.vision is None
    assert brain.knowledge is None
    assert brain.learning is None

    # Accepts concrete ABC implementations
    brain.memory = _StubMemory()
    assert isinstance(brain.memory, MemoryInterface)

    brain.attach()
    assert brain.is_attached is True

    await event_bus.publish(UserInputEvent(text="hello", session_id="s1"))
    await event_bus.publish(UserInputEvent(text="Explain gravity", session_id="s1"))
    await event_bus.publish(UserInputEvent(text="format c:", session_id="s1"))
    await event_bus.publish(UserInputEvent(text="clear chat", session_id="s1"))

    assert len(responses) == 4
    assert responses[0].route == "SKILL"
    assert responses[0].skill_used == "greet"
    assert responses[1].route == "LLM_DIRECT"
    assert responses[1].text == "EchoLLM: Explain gravity"
    assert responses[2].route == "REJECT"
    assert responses[3].text == "Conversation context cleared."

    brain.detach()
    assert brain.is_attached is False


async def test_cli_parse_args_and_text_mode_loop(tmp_path: Path) -> None:
    args = parse_args(["--text-mode"])
    assert args.text_mode is True

    inputs = iter(["hello", "what is python?", "exit"])
    outputs: list[str] = []

    await run_text_mode(
        config_path=tmp_path / "nonexistent.yaml",
        input_fn=lambda prompt: next(inputs),
        output_fn=outputs.append,
        llm_router=LLMRouter(providers=[_MockLocalLLM()]),
    )

    joined = "\n".join(outputs)
    assert "Spidy text mode ready" in joined
    assert "Spidy> Hello! I'm Spidy" in joined
    assert "Spidy> EchoLLM: what is python?" in joined
    assert "Goodbye!" in joined
