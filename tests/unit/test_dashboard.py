"""Headless PySide6 unit tests for DashboardOverlay EventBus wiring, Tray, and Hotkey."""

from __future__ import annotations

import time

import pytest
from PySide6.QtWidgets import QApplication

from spidy.brain.brain import Brain
from spidy.core.event_bus import EventBus
from spidy.llm.base import LLMMessage, LLMProvider, LLMResponse
from spidy.llm.router import LLMRouter
from spidy.skills.builtins import GreetSkill, TimeSkill
from spidy.skills.permissions import PermissionGate
from spidy.skills.registry import SkillRegistry
from spidy.ui.bridge import AsyncEventBridge
from spidy.ui.dashboard import DashboardOverlay
from spidy.ui.hotkey import GlobalHotkeyManager
from spidy.ui.tray import SystemTrayManager


class _MockLLM(LLMProvider):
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
        return LLMResponse(content="Local mock reply!", model="llama3.2:3b", provider=self.name)

    async def health_check(self) -> bool:
        return True


def test_dashboard_event_bus_wiring_with_brain(qapp: object) -> None:
    bus = EventBus()
    registry = SkillRegistry(event_bus=bus, permission_gate=PermissionGate())
    registry.register(GreetSkill())
    registry.register(TimeSkill())
    router = LLMRouter(providers=[_MockLLM()], event_bus=bus)
    brain = Brain(event_bus=bus, llm_router=router, skill_registry=registry)
    brain.attach()

    bridge = AsyncEventBridge(bus)
    bridge.start()
    dash = DashboardOverlay(bridge=bridge, session_id="dash-test")

    try:
        assert dash.send_text("hello") is True
        deadline = time.monotonic() + 3.0
        while len(dash.messages) < 2 and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)

        assert len(dash.messages) == 2
        assert dash.messages[0] == ("user", "hello")
        assert dash.messages[1][0] == "assistant"
        assert "Spidy" in dash.messages[1][1]
        assert dash.status_eyes.mode == "ready"

        # Test LLM_DIRECT turn through EventBus
        assert dash.send_text("tell me a quick fact") is True
        deadline = time.monotonic() + 3.0
        while len(dash.messages) < 4 and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)

        assert dash.messages[3] == ("assistant", "Local mock reply!")

        # Test Settings tab apply
        emitted: list[dict[str, object]] = []
        dash.settings_updated.connect(emitted.append)
        payload = dash.apply_settings()
        assert emitted == [payload]
        assert "ollama_model" in payload

        # Visibility toggle
        assert dash.toggle_visibility(True) is True
        assert dash.toggle_visibility(False) is False
    finally:
        dash.close()
        brain.detach()
        bridge.stop()


def test_system_tray_manager_actions(qapp: object) -> None:
    tray = SystemTrayManager()
    action_texts = [a.text() for a in tray.menu.actions() if a.text()]
    assert "Hide Pet" in action_texts
    assert "Open Dashboard" in action_texts
    assert "Quit" in action_texts

    tray.set_pet_visible(False)
    updated_texts = [a.text() for a in tray.menu.actions() if a.text()]
    assert "Show Pet" in updated_texts
    tray.hide()


def test_global_hotkey_graceful_degradation_when_pynput_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_import(name: str) -> object:
        raise ImportError(f"No module named '{name}'")

    monkeypatch.setattr("spidy.ui.hotkey.importlib.import_module", _fail_import)

    mgr = GlobalHotkeyManager(callback=lambda: None)
    assert mgr.start() is False
    assert mgr.is_active is False
    mgr.stop()
