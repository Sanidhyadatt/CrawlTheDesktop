"""Mocked headless unit tests for M8 3-Tier Memory Engine and Brain prompt injection."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from spidy.brain.brain import Brain
from spidy.brain.interfaces import MemoryInterface
from spidy.core.config import MemoryConfig
from spidy.core.event_bus import EventBus
from spidy.core.events import MemoryRecalledEvent, UserInputEvent
from spidy.llm.base import LLMMessage, LLMProvider, LLMResponse
from spidy.llm.router import LLMRouter
from spidy.memory.manager import MemoryManager
from spidy.memory.semantic import SemanticMemory
from spidy.skills.registry import SkillRegistry


class _CapturingLLM(LLMProvider):
    def __init__(self) -> None:
        self.received_messages: list[list[LLMMessage]] = []

    @property
    def name(self) -> str:
        return "capturing_ollama"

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
        self.received_messages.append(list(messages))
        return LLMResponse(content="Got it! Concise reply.", model="llama3.2:3b", provider=self.name)

    async def health_check(self) -> bool:
        return True


async def test_memory_manager_sqlite_fallback_working_and_episodic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Force ChromaDB/sentence-transformers unavailable -> graceful SQLite keyword fallback
    def _fail_import(name: str) -> object:
        raise ImportError(f"Missing {name}")

    monkeypatch.setattr("spidy.memory.semantic.importlib.import_module", _fail_import)

    cfg = MemoryConfig(
        db_path=str(tmp_path / "spidy_memory.db"),
        chroma_dir=str(tmp_path / "chroma"),
        semantic_enabled=True,
    )
    mem = MemoryManager(config=cfg)
    assert isinstance(mem, MemoryInterface)

    await mem.store("pref:style", "I prefer concise replies with bullet points")
    await mem.record_episode(
        session_id="s1",
        user_utterance="Remember I prefer concise replies",
        intent="remember",
        entities={"fact": "I prefer concise replies"},
        response="Noted!",
    )

    recalled = await mem.recall("concise replies", top_k=5)
    assert len(recalled) >= 1
    assert any("concise replies" in item["content"] for item in recalled)

    episodes = mem.episodic.list_recent_episodes(session_id="s1")
    assert len(episodes) == 1
    assert episodes[0]["intent"] == "remember"

    assert await mem.delete("pref:style") is True
    await mem.clear()
    assert mem.episodic.list_recent_episodes() == []


def test_semantic_memory_with_mocked_chromadb_and_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_collection = MagicMock()
    mock_collection.query.return_value = {
        "ids": [["pref:1"]],
        "documents": [["User prefers dark mode and concise answers"]],
        "metadatas": [[{"kind": "preference"}]],
        "distances": [[0.12]],
    }
    mock_client = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_collection
    mock_chromadb = SimpleNamespace(PersistentClient=MagicMock(return_value=mock_client))

    mock_embedder = MagicMock()
    mock_embedder.encode.return_value = [[0.1, 0.2, 0.3]]
    mock_st = SimpleNamespace(SentenceTransformer=MagicMock(return_value=mock_embedder))

    def _fake_import(name: str) -> object:
        return {"chromadb": mock_chromadb, "sentence_transformers": mock_st}[name]

    monkeypatch.setattr("spidy.memory.semantic.importlib.import_module", _fake_import)

    sem = SemanticMemory(chroma_dir=tmp_path / "chroma", embedding_model="all-MiniLM-L6-v2")
    assert sem.upsert("pref:1", "User prefers dark mode and concise answers") is True
    hits = sem.query("concise answers", top_k=3)
    assert len(hits) == 1
    assert hits[0]["tier"] == "semantic"
    assert "concise" in hits[0]["content"]


async def test_brain_recalls_past_preferences_into_ollama_prompt(
    event_bus: EventBus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "spidy.memory.semantic.importlib.import_module",
        lambda name: (_ for _ in ()).throw(ImportError(name)),
    )

    recalled_events: list[MemoryRecalledEvent] = []
    event_bus.subscribe(MemoryRecalledEvent, lambda e: recalled_events.append(e))

    mem = MemoryManager(
        config=MemoryConfig(db_path=str(tmp_path / "brain_mem.db"), semantic_enabled=False)
    )
    llm = _CapturingLLM()
    brain = Brain(
        event_bus=event_bus,
        llm_router=LLMRouter(providers=[llm], event_bus=event_bus),
        skill_registry=SkillRegistry(event_bus=event_bus),
        memory=mem,
    )
    brain.attach()

    # Turn 1: User states a preference
    await event_bus.publish(
        UserInputEvent(text="Remember that I prefer concise replies", session_id="s1")
    )
    # Turn 2: Later question should inject that preference into the system prompt
    await event_bus.publish(
        UserInputEvent(text="Give me concise replies about Python", session_id="s1")
    )

    assert len(llm.received_messages) == 2
    system_prompt = llm.received_messages[1][0].content
    assert "prefer concise replies" in system_prompt
    assert len(recalled_events) >= 1

    brain.detach()
