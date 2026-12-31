"""Headless mocked unit tests for M1 Local Voice Pipeline, setup_models.py, and UI integration."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QApplication

from spidy.core.config import VoiceConfig, default_models_dir
from spidy.core.device import DeviceInfo, DeviceManager
from spidy.core.event_bus import EventBus
from spidy.core.events import (
    BrainResponseReadyEvent,
    TranscriptReadyEvent,
    UserInputEvent,
    VoiceControlEvent,
    VoiceState,
    VoiceStateChangedEvent,
)
from spidy.ui.bridge import AsyncEventBridge
from spidy.ui.dashboard import DashboardOverlay
from spidy.ui.pet import DesktopPet
from spidy.voice.audio_capture import AudioCaptureEngine
from spidy.voice.engine import VoiceEngine
from spidy.voice.stt import STTEngine, TranscriptionResult
from spidy.voice.tts import TTSEngine
from spidy.voice.wake_word import WakeWordDetector, WakeWordResult


def _load_setup_models_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "setup_models.py"
    spec = importlib.util.spec_from_file_location("setup_models", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["setup_models"] = mod
    spec.loader.exec_module(mod)
    return mod


def _mock_device_manager(device_type: str) -> DeviceManager:
    dm = MagicMock(spec=DeviceManager)
    dm.detect.return_value = DeviceInfo(
        device_type=device_type,  # type: ignore[arg-type]
        device_name="Mock GPU" if device_type == "cuda" else "Mock CPU",
        cpu_count=8,
        architecture="AMD64",
        cuda_available=(device_type == "cuda"),
        gpu_count=1 if device_type == "cuda" else 0,
        vram_gb=12.0 if device_type == "cuda" else None,
        torch_installed=(device_type == "cuda"),
    )
    return dm


def test_setup_models_cli_args_and_cuda_cpu_compute_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_mod = _load_setup_models_module()

    args = setup_mod.parse_args(["--all", "--models-dir", str(tmp_path)])
    assert args.all is True
    assert args.voice == "en_US-lessac-high"
    assert args.stt_model == "base.en"

    assert setup_mod.resolve_stt_compute(_mock_device_manager("cuda")) == ("cuda", "float16")
    assert setup_mod.resolve_stt_compute(_mock_device_manager("cpu")) == ("cpu", "int8")

    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData"))
    assert default_models_dir() == tmp_path / "AppData" / "Spidy" / "models"


def test_audio_capture_graceful_degradation_and_sounddevice_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Both pyaudio and sounddevice missing -> degrades cleanly
    def _fail_all(name: str) -> object:
        raise ImportError(f"Missing {name}")

    monkeypatch.setattr("spidy.voice.audio_capture.importlib.import_module", _fail_all)
    cap = AudioCaptureEngine()
    assert cap.start() is False
    assert cap.is_running is False
    assert cap.backend is None

    # Dispatching synthetic frames still works cleanly for tests/PTT
    frames: list[bytes] = []
    cap.add_callback(frames.append)
    cap.dispatch_frame(b"\x01\x02")
    assert frames == [b"\x01\x02"]

    # 2. Missing pyaudio falls back cleanly to mocked sounddevice
    mock_stream = MagicMock()
    mock_sd = SimpleNamespace(InputStream=MagicMock(return_value=mock_stream))

    def _only_sd(name: str) -> object:
        if name == "sounddevice":
            return mock_sd
        raise ImportError(f"Missing {name}")

    monkeypatch.setattr("spidy.voice.audio_capture.importlib.import_module", _only_sd)
    cap2 = AudioCaptureEngine()
    assert cap2.start() is True
    assert cap2.backend == "sounddevice"
    mock_stream.start.assert_called_once()
    cap2.stop()
    mock_stream.stop.assert_called_once()


async def test_voice_components_graceful_degradation_without_libs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_import(name: str) -> object:
        raise ImportError(f"No module named '{name}'")

    monkeypatch.setattr("spidy.voice.wake_word.importlib.import_module", _fail_import)
    monkeypatch.setattr("spidy.voice.stt.importlib.import_module", _fail_import)
    monkeypatch.setattr("spidy.voice.tts.importlib.import_module", _fail_import)

    ww = WakeWordDetector(models_dir=tmp_path)
    assert ww.load() is False
    assert ww.process_frame(b"\x00\x00").detected is False

    stt = STTEngine(models_dir=tmp_path, device_manager=_mock_device_manager("cuda"))
    assert stt.resolve_compute_target() == ("cuda", "float16")
    assert stt.load() is False
    tr = await stt.transcribe(b"\x00\x01\x02\x03")
    assert tr.text == ""

    tts = TTSEngine(models_dir=tmp_path)
    assert tts.load() is False
    assert await tts.speak("Hello") is False


async def test_voice_engine_state_machine_and_event_bus_wiring(event_bus: EventBus) -> None:
    state_history: list[VoiceState] = []
    transcripts: list[TranscriptReadyEvent] = []
    user_inputs: list[UserInputEvent] = []

    event_bus.subscribe(VoiceStateChangedEvent, lambda e: state_history.append(e.current_state))
    event_bus.subscribe(TranscriptReadyEvent, lambda e: transcripts.append(e))
    event_bus.subscribe(UserInputEvent, lambda e: user_inputs.append(e))

    mock_audio = MagicMock(spec=AudioCaptureEngine)
    mock_audio.start.return_value = True
    mock_audio.is_running = True

    mock_ww = MagicMock(spec=WakeWordDetector)
    mock_ww.load.return_value = True
    mock_ww.is_available = True
    mock_ww.process_frame.return_value = WakeWordResult(False)

    mock_stt = MagicMock(spec=STTEngine)

    async def _fake_transcribe(pcm: bytes, *, sample_rate: int = 16000) -> TranscriptionResult:
        return TranscriptionResult(text="what time is it?", language="en", confidence=0.98)

    mock_stt.transcribe = _fake_transcribe

    spoken_texts: list[str] = []
    mock_tts = MagicMock(spec=TTSEngine)

    async def _fake_speak(text: str) -> bool:
        spoken_texts.append(text)
        return True

    mock_tts.speak = _fake_speak

    engine = VoiceEngine(
        event_bus=event_bus,
        config=VoiceConfig(enabled=True, allow_interruptions=True),
        audio_capture=mock_audio,
        wake_word=mock_ww,
        stt=mock_stt,
        tts=mock_tts,
    )

    assert engine.state is VoiceState.SLEEPING
    assert await engine.start() is True
    assert engine.state is VoiceState.DETECTING

    # Push-to-talk start -> LISTENING -> finish -> PROCESSING -> emits TranscriptReady + UserInput
    assert await engine.begin_listening(session_id="s1") is True
    assert engine.state is VoiceState.LISTENING

    text = await engine.finish_listening(b"\x01\x02\x03\x04", session_id="s1")
    assert text == "what time is it?"
    assert len(transcripts) == 1
    assert len(user_inputs) == 1
    assert user_inputs[0].text == "what time is it?"

    # Brain reply triggers SPEAKING -> returns to DETECTING
    await event_bus.publish(
        BrainResponseReadyEvent(text="It is 6:00 PM.", session_id="s1", route="SKILL")
    )
    assert spoken_texts == ["It is 6:00 PM."]
    assert engine.state is VoiceState.DETECTING

    assert state_history == [
        VoiceState.DETECTING,
        VoiceState.LISTENING,
        VoiceState.PROCESSING,
        VoiceState.SPEAKING,
        VoiceState.DETECTING,
    ]

    # Mute toggle suppresses speech
    await event_bus.publish(VoiceControlEvent(action="toggle_mute", muted=True))
    assert engine.is_muted is True
    await event_bus.publish(BrainResponseReadyEvent(text="Silent reply", session_id="s1"))
    assert spoken_texts == ["It is 6:00 PM."]

    await engine.stop()
    assert engine.state is VoiceState.SLEEPING


def test_dashboard_and_pet_react_to_voice_events(qapp: object, tmp_path: Path) -> None:
    bus = EventBus()
    bridge = AsyncEventBridge(bus)
    bridge.start()

    dash = DashboardOverlay(bridge=bridge, session_id="voice-ui")
    pet = DesktopPet(sprite_dir=tmp_path / "no_sprites")
    bridge.voice_state_changed.connect(lambda e: pet.set_voice_state(e.current_state))

    try:
        # Mic & Mute toggles
        assert dash.is_voice_muted is False
        assert dash.toggle_mute() is True
        assert dash.is_voice_muted is True
        assert dash.toggle_mic() is True

        # Publish VoiceStateChangedEvent(LISTENING) -> Dashboard eyes & Pet halo update
        bridge.publish(
            VoiceStateChangedEvent(
                previous_state=VoiceState.SLEEPING,
                current_state=VoiceState.LISTENING,
            )
        ).result(timeout=2.0)

        deadline = time.monotonic() + 2.0
        while dash.status_eyes.mode != "listening" and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)

        assert dash.status_eyes.mode == "listening"
        assert pet.voice_state == "listening"
        pet.repaint()
    finally:
        pet.close()
        dash.close()
        bridge.stop()
