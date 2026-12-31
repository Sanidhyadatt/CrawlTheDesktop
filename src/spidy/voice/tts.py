"""Local offline Text-to-Speech engine using lazy piper-tts with non-blocking playback."""

from __future__ import annotations

import asyncio
import importlib
import io
import sys
import wave
from pathlib import Path
from typing import Any

from loguru import logger


class TTSEngine:
    """Synthesizes speech locally with piper-tts and plays audio off the Qt UI thread."""

    def __init__(
        self,
        *,
        voice_name: str = "en_US-lessac-high",
        models_dir: Path | str | None = None,
    ) -> None:
        self._voice_name = voice_name
        self._models_dir = Path(models_dir) if models_dir is not None else None
        self._voice: Any = None
        self._available = False
        self._speaking = False
        self._stop_requested = False

    @property
    def voice_name(self) -> str:
        return self._voice_name

    @property
    def is_available(self) -> bool:
        return self._available

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def _resolve_onnx_path(self) -> Path | None:
        if self._models_dir is None:
            return None
        candidate = self._models_dir / "tts" / f"{self._voice_name}.onnx"
        return candidate if candidate.exists() else None

    def load(self) -> bool:
        """Lazily load PiperVoice from cached ONNX model. Returns False gracefully if absent."""
        if self._available and self._voice is not None:
            return True

        onnx_path = self._resolve_onnx_path()
        if onnx_path is None:
            logger.bind(module="tts").debug(
                "Piper ONNX model '{}' not found; TTS disabled gracefully.",
                self._voice_name,
            )
            self._available = False
            return False

        try:
            piper_mod = importlib.import_module("piper")
            voice_cls = getattr(piper_mod, "PiperVoice")
            self._voice = voice_cls.load(str(onnx_path))
            self._available = True
            return True
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="tts").debug(
                "piper-tts unavailable; local TTS disabled gracefully: {}",
                exc,
            )
            self._voice = None
            self._available = False
            return False

    def _synthesize_wav(self, text: str) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            self._voice.synthesize(text, wf)
        return buf.getvalue()

    def _play_wav_bytes(self, wav_bytes: bytes) -> None:
        if not wav_bytes or self._stop_requested:
            return
        if sys.platform == "win32":
            winsound = importlib.import_module("winsound")
            winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
            return

        # Cross-platform fallback via optional sounddevice
        try:
            sd = importlib.import_module("sounddevice")
            np = importlib.import_module("numpy")
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            sd.play(pcm, samplerate=sr, blocking=True)
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="tts").debug("Audio playback unavailable: {}", exc)

    def _speak_sync(self, text: str) -> bool:
        if not text.strip():
            return False
        if not self._available and not self.load():
            return False

        self._stop_requested = False
        self._speaking = True
        try:
            wav_bytes = self._synthesize_wav(text)
            if not self._stop_requested:
                self._play_wav_bytes(wav_bytes)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="tts").warning("TTS synthesis/playback error: {}", exc)
            return False
        finally:
            self._speaking = False

    async def speak(self, text: str) -> bool:
        """Synthesize and play `text` asynchronously without blocking the UI thread."""
        return await asyncio.to_thread(self._speak_sync, text)

    def stop(self) -> None:
        """Interrupt active speech playback cleanly."""
        self._stop_requested = True
        self._speaking = False
        if sys.platform == "win32":
            try:
                winsound = importlib.import_module("winsound")
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:  # noqa: BLE001
                pass
