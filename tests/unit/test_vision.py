"""Mocked headless unit tests for M9 Vision, ScreenSkill, and Live Screen UI toggles."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QApplication

from spidy.brain.brain import Brain
from spidy.brain.interfaces import VisionInterface
from spidy.core.config import VisionConfig
from spidy.core.device import DeviceInfo, DeviceManager
from spidy.core.event_bus import EventBus
from spidy.core.events import AssistantResponseEvent, ScreenCapturedEvent, UserInputEvent
from spidy.llm.base import LLMMessage, LLMProvider, LLMResponse
from spidy.llm.router import LLMRouter
from spidy.observers.active_window import ActiveWindowObserver
from spidy.observers.snapshot import WindowInfo
from spidy.skills.builtins import ScreenSkill, register_builtin_skills
from spidy.skills.permissions import PermissionTier
from spidy.skills.registry import SkillRegistry
from spidy.ui.bridge import AsyncEventBridge
from spidy.ui.dashboard import DashboardOverlay
from spidy.ui.pet import DesktopPet
from spidy.vision.manager import VisionManager
from spidy.vision.ocr import OCREngine
from spidy.vision.screenshot import ScreenshotEngine


def test_screenshot_and_ocr_mocked_and_graceful_degradation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Mocked mss capture
    fake_shot = SimpleNamespace(rgb=b"\x00\x00\x00", size=(1, 1))

    class _FakeMSS:
        monitors = [
            {"left": 0, "top": 0, "width": 3840, "height": 1080},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 1920, "top": 0, "width": 1920, "height": 1080},
        ]

        def __enter__(self) -> _FakeMSS:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def grab(self, target: dict[str, int]) -> SimpleNamespace:
            return fake_shot

    mock_mss = SimpleNamespace(mss=lambda: _FakeMSS())
    mock_mss_tools = SimpleNamespace(to_png=lambda rgb, size: b"\x89PNG_MOCK")

    monkeypatch.setattr(
        "spidy.vision.screenshot.importlib.import_module",
        lambda name: {"mss": mock_mss, "mss.tools": mock_mss_tools}[name],
    )

    shot_engine = ScreenshotEngine()
    assert shot_engine.capture_sync(monitor_index=2) == b"\x89PNG_MOCK"
    assert shot_engine.capture_sync(region=(10, 10, 400, 300)) == b"\x89PNG_MOCK"
    assert len(shot_engine.list_monitors_sync()) == 3

    # 2. Mocked EasyOCR extraction
    mock_reader = MagicMock()
    mock_reader.readtext.return_value = ["Spidy Desktop", "All tests passing"]
    mock_easyocr = SimpleNamespace(Reader=MagicMock(return_value=mock_reader))
    monkeypatch.setattr("spidy.vision.ocr.importlib.import_module", lambda name: mock_easyocr)

    dm = MagicMock(spec=DeviceManager)
    dm.detect.return_value = DeviceInfo("cpu", "Mock", 4, "AMD64", False, 0, None, False)
    ocr = OCREngine(device_manager=dm)
    assert ocr.extract_text_sync(b"\x89PNG_MOCK") == "Spidy Desktop\nAll tests passing"

    # 3. Graceful degradation when mss & easyocr are missing
    def _fail(name: str) -> object:
        raise ImportError(name)

    monkeypatch.setattr("spidy.vision.screenshot.importlib.import_module", _fail)
    monkeypatch.setattr("spidy.vision.ocr.importlib.import_module", _fail)
    assert ScreenshotEngine().capture_sync() == b""
    assert OCREngine(device_manager=dm).extract_text_sync(b"\x89PNG_MOCK") == ""


class _DummyLLM(LLMProvider):
    @property
    def name(self) -> str:
        return "dummy"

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
        return LLMResponse(content="ok", model="qwen2.5:1.5b", provider="dummy")

    async def health_check(self) -> bool:
        return True


async def test_vision_manager_describe_screen_and_screen_skill_via_brain(
    event_bus: EventBus, tmp_path: Path
) -> None:
    captured_events: list[ScreenCapturedEvent] = []
    responses: list[AssistantResponseEvent] = []
    event_bus.subscribe(ScreenCapturedEvent, lambda e: captured_events.append(e))
    event_bus.subscribe(AssistantResponseEvent, lambda e: responses.append(e))

    mock_shot = MagicMock(spec=ScreenshotEngine)

    async def _fake_capture(*, region=None, monitor_index=1) -> bytes:
        return b"\x89PNG_MOCK"

    mock_shot.capture = _fake_capture

    mock_ocr = MagicMock(spec=OCREngine)

    async def _fake_ocr(image_bytes: bytes) -> str:
        return "pytest: 89 passed"

    mock_ocr.extract_text = _fake_ocr

    mock_win = MagicMock(spec=ActiveWindowObserver)
    mock_win.observe.return_value = WindowInfo(title="PowerShell", process_name="pwsh.exe")

    vision = VisionManager(
        config=VisionConfig(),
        event_bus=event_bus,
        screenshot_engine=mock_shot,
        ocr_engine=mock_ocr,
        window_observer=mock_win,
    )
    assert isinstance(vision, VisionInterface)

    skill = ScreenSkill(vision_manager=vision)
    assert skill.permission_tier is PermissionTier.T0

    registry = SkillRegistry(event_bus=event_bus)
    register_builtin_skills(
        registry, event_bus=event_bus, notes_dir=tmp_path / "notes", vision_manager=vision
    )

    brain = Brain(
        event_bus=event_bus,
        llm_router=LLMRouter(providers=[_DummyLLM()], event_bus=event_bus),
        skill_registry=registry,
        vision=vision,
    )
    brain.attach()

    await event_bus.publish(UserInputEvent(text="What's on my screen?", session_id="v1"))

    assert len(responses) == 1
    assert responses[0].skill_used == "screen"
    assert "PowerShell (pwsh.exe)" in responses[0].text
    assert "pytest: 89 passed" in responses[0].text
    assert len(captured_events) == 1

    brain.detach()


def test_live_screen_toggle_in_dashboard_and_pet_menu(qapp: object, tmp_path: Path) -> None:
    bus = EventBus()
    bridge = AsyncEventBridge(bus)
    bridge.start()

    dash = DashboardOverlay(bridge=bridge, session_id="live-test")
    pet = DesktopPet(sprite_dir=tmp_path / "no_sprites")
    bridge.live_screen_toggled.connect(lambda ev: pet.set_live_screen_enabled(ev.enabled))

    try:
        assert dash.is_live_screen_enabled is False
        assert dash.toggle_live_screen() is True
        assert dash.is_live_screen_enabled is True

        deadline = time.monotonic() + 2.0
        while not pet.is_live_screen_enabled and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)

        assert pet.is_live_screen_enabled is True
        menu = pet.build_context_menu()
        labels = [a.text() for a in menu.actions() if a.text()]
        assert "Live Screen: On" in labels
    finally:
        pet.close()
        dash.close()
        bridge.stop()
