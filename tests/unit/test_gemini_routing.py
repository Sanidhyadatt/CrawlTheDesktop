"""Mocked headless unit tests for GeminiClient (Interactions API), router fallback, and Gemini Vision."""

from __future__ import annotations

import base64
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from loguru import logger

from spidy.core.config import LLMConfig, PrivacyConfig, VisionConfig
from spidy.core.event_bus import EventBus
from spidy.core.events import LocalOnlyToggledEvent
from spidy.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse
from spidy.llm.gemini_client import GeminiClient
from spidy.llm.router import LLMRouter
from spidy.observers.active_window import ActiveWindowObserver
from spidy.observers.snapshot import WindowInfo
from spidy.skills.builtins.screen_skill import ScreenSkill
from spidy.ui.pet import DesktopPet
from spidy.ui.tray import SystemTrayManager
from spidy.vision.manager import VisionManager
from spidy.vision.ocr import OCREngine
from spidy.vision.screenshot import ScreenshotEngine


async def test_gemini_client_interactions_api_text_and_multimodal_jpeg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def _fake_create(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(output_text="Gemini says hello!")

    fake_client = SimpleNamespace(interactions=SimpleNamespace(create=_fake_create))
    fake_genai = SimpleNamespace(Client=MagicMock(return_value=fake_client))
    monkeypatch.setattr("spidy.llm.gemini_client.importlib.import_module", lambda name: fake_genai)

    client = GeminiClient(model="gemini-helium", api_key="test-key")
    resp = await client.chat([LLMMessage(role="user", content="Hi Gemini")])

    assert resp.content == "Gemini says hello!"
    assert resp.provider == "gemini_helium"
    assert resp.model == "gemini-helium"
    assert len(calls) == 1
    assert calls[0]["store"] is False
    assert calls[0]["generation_config"] == {"thinking_level": "minimal"}
    assert "thinking_budget" not in calls[0]["generation_config"]
    assert "top_k" not in calls[0]["generation_config"]

    # Multimodal base64 JPEG payload
    fake_jpeg = b"\xff\xd8\xffMOCK_JPEG"
    resp_img = await client.chat(
        [LLMMessage(role="user", content="What is on my screen?")],
        image_jpeg_bytes=fake_jpeg,
    )
    assert resp_img.content == "Gemini says hello!"
    img_input = calls[1]["input"]
    assert isinstance(img_input, list)
    assert img_input[0]["type"] == "text"
    assert img_input[1]["type"] == "image"
    assert img_input[1]["mime_type"] == "image/jpeg"
    assert img_input[1]["data"] == base64.b64encode(fake_jpeg).decode("ascii")


@pytest.mark.parametrize("err_msg", ["HTTP 429 RESOURCE_EXHAUSTED", "HTTP 503 UNAVAILABLE", "Connection reset"])
async def test_gemini_client_fails_fast_without_retries_on_429_503_errors(
    monkeypatch: pytest.MonkeyPatch, err_msg: str
) -> None:
    create_mock = MagicMock(side_effect=RuntimeError(err_msg))
    fake_client = SimpleNamespace(interactions=SimpleNamespace(create=create_mock))
    fake_genai = SimpleNamespace(Client=MagicMock(return_value=fake_client))
    monkeypatch.setattr("spidy.llm.gemini_client.importlib.import_module", lambda name: fake_genai)

    client = GeminiClient(model="gemini-helium", api_key="test-key")
    with pytest.raises(LLMProviderError):
        await client.chat([LLMMessage(role="user", content="Hi")])

    # Must fail fast (exactly 1 attempt, no tight retry loop)
    assert create_mock.call_count == 1


class _StubLLM(LLMProvider):
    def __init__(self, name: str, *, is_local: bool, reply: str = "", fail: str | None = None) -> None:
        self._name = name
        self._is_local = is_local
        self._reply = reply
        self._fail = fail
        self.calls = 0
        self.last_image: bytes | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_local(self) -> bool:
        return self._is_local

    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        image_jpeg_bytes: bytes | None = None,
    ) -> LLMResponse:
        self.calls += 1
        self.last_image = image_jpeg_bytes
        if self._fail:
            raise LLMProviderError(self._fail)
        return LLMResponse(content=self._reply, model=self._name, provider=self._name)

    async def health_check(self) -> bool:
        return self._fail is None


async def test_router_gemini_primary_fallback_local_only_and_sensitive_window_logging() -> None:
    log_stream = StringIO()
    sink_id = logger.add(log_stream, level="INFO", format="{message}")

    try:
        helium = _StubLLM("gemini_helium", is_local=False, reply="From Helium")
        flash = _StubLLM("gemini_flash_lite", is_local=False, reply="From Flash-Lite")
        ollama = _StubLLM("ollama", is_local=True, reply="From Ollama")

        router = LLMRouter(
            providers=[helium, flash, ollama],
            privacy_config=PrivacyConfig(local_only=False, allow_external_calls=True),
            vision_config=VisionConfig(),
        )

        # 1. Normal window -> Gemini Helium primary
        r1 = await router.chat(
            [LLMMessage(role="user", content="Hi")],
            active_window_title="main.py - Visual Studio Code",
        )
        assert r1.provider == "gemini_helium"
        assert "[ROUTER] provider=gemini_helium reason=primary" in log_stream.getvalue()

        # 2. Sensitive window -> bypasses Gemini completely -> local Ollama
        r2 = await router.chat(
            [LLMMessage(role="user", content="Hi")],
            active_window_title="Bitwarden Password Manager",
        )
        assert r2.provider == "ollama"
        assert helium.calls == 1
        assert "[ROUTER] provider=ollama reason=sensitive_window" in log_stream.getvalue()

        # 3. Runtime local_only toggle -> bypasses Gemini -> local Ollama
        router.set_local_only(True)
        r3 = await router.chat(
            [LLMMessage(role="user", content="Hi")],
            active_window_title="Notepad",
        )
        assert r3.provider == "ollama"
        assert "[ROUTER] provider=ollama reason=local_only" in log_stream.getvalue()

        # 4. Re-enable cloud; Helium 429 + Flash-Lite 503 -> falls back to Ollama
        router.set_local_only(False)
        helium._fail = "429 rate limited"
        flash._fail = "503 overloaded"
        r4 = await router.chat(
            [LLMMessage(role="user", content="Hi")],
            active_window_title="Notepad",
        )
        assert r4.provider == "ollama"
        assert "[ROUTER] provider=ollama reason=fallback_error" in log_stream.getvalue()
    finally:
        logger.remove(sink_id)


def test_active_window_observer_preserves_last_external_window_when_spidy_clicked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    self_pid = os.getpid()
    current_fg = {"hwnd": 200}
    windows = {
        100: ("Spidy Dashboard", self_pid, (0, 0, 440, 560)),
        200: ("GitHub - Google Chrome", 5555, (0, 0, 1920, 1080)),
    }

    mock_win32gui = SimpleNamespace(
        GetForegroundWindow=lambda: current_fg["hwnd"],
        GetWindowText=lambda h: windows[h][0],
        GetWindowRect=lambda h: windows[h][2],
    )
    mock_win32process = SimpleNamespace(GetWindowThreadProcessId=lambda h: (1, windows[h][1]))
    mock_psutil = SimpleNamespace(
        Process=lambda pid: SimpleNamespace(name=lambda: "chrome.exe" if pid == 5555 else "python.exe")
    )
    monkeypatch.setattr(
        "spidy.observers.active_window.importlib.import_module",
        lambda name: {
            "win32gui": mock_win32gui,
            "win32process": mock_win32process,
            "psutil": mock_psutil,
        }[name],
    )

    obs = ActiveWindowObserver()
    w1 = obs.observe(ignore_self=True)
    assert w1.title == "GitHub - Google Chrome"

    # User clicks Spidy Dashboard -> foreground becomes Spidy, but observer preserves GitHub!
    current_fg["hwnd"] = 100
    w2 = obs.observe(ignore_self=True)
    assert w2.title == "GitHub - Google Chrome"
    assert obs.last_external_window.title == "GitHub - Google Chrome"


async def test_screen_skill_uses_gemini_vision_skipping_ocr_and_falls_back_on_sensitive_window(
    event_bus: EventBus,
) -> None:
    mock_shot = MagicMock(spec=ScreenshotEngine)

    async def _fake_capture(*, region=None, monitor_index=1) -> bytes:
        return b"\x89PNG_MOCK"

    mock_shot.capture = _fake_capture

    mock_ocr = MagicMock(spec=OCREngine)
    ocr_calls = 0

    async def _fake_ocr(image_bytes: bytes) -> str:
        nonlocal ocr_calls
        ocr_calls += 1
        return "Local OCR text: secret .env"

    mock_ocr.extract_text = _fake_ocr

    active_title = {"title": "YouTube - Chrome"}
    mock_win = MagicMock(spec=ActiveWindowObserver)
    mock_win.observe.side_effect = lambda ignore_self=True: WindowInfo(
        title=active_title["title"], process_name="chrome.exe"
    )

    vision = VisionManager(
        config=VisionConfig(mode="auto"),
        event_bus=event_bus,
        screenshot_engine=mock_shot,
        ocr_engine=mock_ocr,
        window_observer=mock_win,
    )

    gemini = _StubLLM("gemini_helium", is_local=False, reply="You are watching a coding video on YouTube.")
    ollama = _StubLLM("ollama", is_local=True, reply="Local Ollama sees your .env file.")
    router = LLMRouter(
        providers=[gemini, ollama],
        privacy_config=PrivacyConfig(local_only=False, allow_external_calls=True),
        vision_config=VisionConfig(),
        event_bus=event_bus,
    )
    skill = ScreenSkill(vision_manager=vision, llm_router=router)

    # 1. Normal window -> Gemini Vision receives JPEG and EasyOCR is SKIPPED!
    res_cloud = await skill.execute(prompt="What's on my screen?")
    assert res_cloud.success is True
    assert res_cloud.output == "You are watching a coding video on YouTube."
    assert gemini.calls == 1
    assert gemini.last_image is not None
    assert ocr_calls == 0

    # 2. Sensitive window (.env) -> bypasses Gemini, runs local EasyOCR + Ollama!
    active_title["title"] = ".env - Visual Studio Code"
    res_local = await skill.execute(prompt="What's on my screen?")
    assert res_local.success is True
    assert res_local.output == "Local Ollama sees your .env file."
    assert gemini.calls == 1  # untouched
    assert ollama.calls == 1
    assert ocr_calls == 1


def test_runtime_local_only_toggle_in_tray_and_pet_menu(qapp: object, tmp_path: Path) -> None:
    tray = SystemTrayManager(local_only=False)
    tray_texts = [a.text() for a in tray.menu.actions() if a.text()]
    assert "Local-Only Mode: Off" in tray_texts
    tray.set_local_only(True)
    assert "Local-Only Mode: On" in [a.text() for a in tray.menu.actions() if a.text()]
    tray.hide()

    pet = DesktopPet(sprite_dir=tmp_path / "no_sprites")
    pet.set_local_only(False)
    assert "Local-Only Mode: Off" in [a.text() for a in pet.build_context_menu().actions() if a.text()]
    pet.set_local_only(True)
    assert "Local-Only Mode: On" in [a.text() for a in pet.build_context_menu().actions() if a.text()]
    pet.close()
