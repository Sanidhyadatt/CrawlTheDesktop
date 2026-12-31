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


def test_ocr_engine_single_lazy_reader_and_wide_image_downscaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_reader = MagicMock()
    mock_reader.readtext.side_effect = [["First frame"], ["Second frame"]]
    reader_ctor = MagicMock(return_value=mock_reader)
    mock_easyocr = SimpleNamespace(Reader=reader_ctor)

    monkeypatch.setattr("spidy.vision.ocr.importlib.import_module", lambda name: mock_easyocr)

    ocr = OCREngine(languages=("en",), max_width=1280)
    assert ocr.extract_text_sync(b"\x89PNG_1") == "First frame"
    assert ocr.extract_text_sync(b"\x89PNG_2") == "Second frame"

    # EasyOCR Reader must be instantiated ONLY ONCE with gpu=False, verbose=False
    reader_ctor.assert_called_once_with(["en"], gpu=False, verbose=False)


@pytest.mark.parametrize(
    "phrase",
    [
        "what's on my screen",
        "read my screen",
        "look at this",
        "what about now",
        "read again",
        "new screen",
        "look again",
        "what changed",
        "what am i looking at",
    ],
)
def test_broadened_screen_skill_trigger_phrases(phrase: str) -> None:
    from spidy.brain.decision import DecisionEngine, DecisionRoute
    from spidy.brain.intent import IntentClassifier

    intent = IntentClassifier().classify(phrase)
    assert intent.intent == "screen_read"
    decision = DecisionEngine().decide(intent)
    assert decision.route is DecisionRoute.SKILL
    assert decision.skill_name == "screen"


async def test_vision_manager_fresh_uncached_capture_logging_and_trust_only_this_prompt(
    event_bus: EventBus,
) -> None:
    from io import StringIO

    from loguru import logger

    log_stream = StringIO()
    sink_id = logger.add(log_stream, level="INFO", format="{message}")

    frames = iter([b"\x89PNG_FRAME_A", b"\x89PNG_FRAME_B"])
    texts = iter(["Screen A: Calculator", "Screen B: Spotify Playlist"])
    titles = iter(
        [
            WindowInfo(title="Calculator", process_name="calc.exe"),
            WindowInfo(title="Spotify", process_name="Spotify.exe"),
        ]
    )

    mock_shot = MagicMock(spec=ScreenshotEngine)

    async def _fresh_capture(*, region=None, monitor_index=1) -> bytes:
        return next(frames)

    mock_shot.capture = _fresh_capture

    mock_ocr = MagicMock(spec=OCREngine)

    async def _fresh_ocr(image_bytes: bytes) -> str:
        return next(texts)

    mock_ocr.extract_text = _fresh_ocr

    mock_win = MagicMock(spec=ActiveWindowObserver)
    mock_win.observe.side_effect = lambda ignore_self=True: next(titles)

    vision = VisionManager(
        config=VisionConfig(),
        event_bus=event_bus,
        screenshot_engine=mock_shot,
        ocr_engine=mock_ocr,
        window_observer=mock_win,
    )

    try:
        first = await vision.describe_screen()
        second = await vision.describe_screen()

        assert first["hash"] != second["hash"]
        assert first["window_title"] == "Calculator"
        assert second["window_title"] == "Spotify"
        assert "[CURRENT SCREEN CAPTURE - TRUST ONLY THIS]" in second["llm_block"]
        assert "Ignore any earlier screen descriptions" in second["llm_block"]

        log_output = log_stream.getvalue()
        assert "[VISION] window='Calculator'" in log_output
        assert "[VISION] window='Spotify'" in log_output
        assert "hash=" in log_output
        assert "ocr_s=" in log_output
        assert "chars=" in log_output
        assert "sample=" in log_output
    finally:
        logger.remove(sink_id)


async def test_brain_live_screen_wraps_prompt_with_trust_only_this(
    event_bus: EventBus,
) -> None:
    captured_prompts: list[str] = []

    class _CaptureLLM(LLMProvider):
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
            captured_prompts.append(messages[0].content)
            return LLMResponse(content="You are viewing VS Code.", model="qwen2.5:1.5b", provider="mock")

        async def health_check(self) -> bool:
            return True

    mock_vision = MagicMock(spec=VisionManager)

    async def _fake_describe(*, active_window_only=False, live_mode=False) -> dict[str, object]:
        from spidy.vision.manager import format_current_screen_block

        return {
            "window_title": "VS Code",
            "summary": "Active Window: VS Code",
            "llm_block": format_current_screen_block(
                window_title="VS Code",
                process_name="Code.exe",
                ocr_text="def hello(): pass",
            ),
        }

    mock_vision.describe_screen = _fake_describe

    brain = Brain(
        event_bus=event_bus,
        llm_router=LLMRouter(providers=[_CaptureLLM()], event_bus=event_bus),
        skill_registry=SkillRegistry(event_bus=event_bus),
        vision=mock_vision,
        live_screen_enabled=True,
    )
    brain.attach()

    await event_bus.publish(UserInputEvent(text="Explain the function I have open", session_id="s-live"))

    assert len(captured_prompts) == 1
    assert "[CURRENT SCREEN CAPTURE - TRUST ONLY THIS]" in captured_prompts[0]
    assert "def hello(): pass" in captured_prompts[0]
    assert "Ignore any earlier screen descriptions" in captured_prompts[0]

    brain.detach()
