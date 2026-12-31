"""Local Speech-to-Text engine using lazy faster-whisper with CUDA/CPU auto-selection."""

from __future__ import annotations

import asyncio
import importlib
import io
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from spidy.core.device import DeviceManager


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured output from local STT transcription."""

    text: str
    language: str = "en"
    confidence: float = 1.0
    device: str = "cpu"
    compute_type: str = "int8"


class STTEngine:
    """Local faster-whisper transcription engine with DeviceManager auto-tuning."""

    def __init__(
        self,
        *,
        model_name: str = "base.en",
        models_dir: Path | str | None = None,
        device_manager: DeviceManager | None = None,
    ) -> None:
        self._model_name = model_name
        self._models_dir = Path(models_dir) if models_dir is not None else None
        self._device_manager = device_manager or DeviceManager()
        self._model: Any = None
        self._available = False
        self._device = "cpu"
        self._compute_type = "int8"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return self._device

    @property
    def compute_type(self) -> str:
        return self._compute_type

    @property
    def is_available(self) -> bool:
        return self._available

    def resolve_compute_target(self) -> tuple[str, str]:
        """Choose (cuda, float16) on NVIDIA GPUs and (cpu, int8) on CPU."""
        info = self._device_manager.detect()
        if info.device_type == "cuda":
            return "cuda", "float16"
        return "cpu", "int8"

    def load(self) -> bool:
        """Lazily load faster-whisper WhisperModel. Returns False gracefully if unavailable."""
        if self._available and self._model is not None:
            return True

        self._device, self._compute_type = self.resolve_compute_target()
        try:
            fw_mod = importlib.import_module("faster_whisper")
            whisper_cls = getattr(fw_mod, "WhisperModel")
            kwargs: dict[str, Any] = {
                "device": self._device,
                "compute_type": self._compute_type,
            }
            if self._models_dir is not None:
                stt_dir = self._models_dir / "stt"
                stt_dir.mkdir(parents=True, exist_ok=True)
                kwargs["download_root"] = str(stt_dir)

            self._model = whisper_cls(self._model_name, **kwargs)
            self._available = True
            return True
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="stt").debug(
                "faster-whisper unavailable; local STT disabled gracefully: {}",
                exc,
            )
            self._model = None
            self._available = False
            return False

    def _transcribe_sync(self, audio_pcm: bytes, sample_rate: int) -> TranscriptionResult:
        if not audio_pcm:
            return TranscriptionResult(
                text="",
                device=self._device,
                compute_type=self._compute_type,
            )
        if not self._available and not self.load():
            return TranscriptionResult(
                text="",
                device=self._device,
                compute_type=self._compute_type,
            )

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(sample_rate)
            wf.writeframes(audio_pcm)
        wav_buf.seek(0)

        segments, info = self._model.transcribe(wav_buf, beam_size=1)
        text = " ".join(str(getattr(seg, "text", "")).strip() for seg in segments).strip()
        language = str(getattr(info, "language", "en"))
        confidence = float(getattr(info, "language_probability", 1.0))
        return TranscriptionResult(
            text=text,
            language=language,
            confidence=confidence,
            device=self._device,
            compute_type=self._compute_type,
        )

    async def transcribe(self, audio_pcm: bytes, *, sample_rate: int = 16000) -> TranscriptionResult:
        """Transcribe 16-bit mono PCM audio asynchronously without blocking the event loop."""
        return await asyncio.to_thread(self._transcribe_sync, audio_pcm, sample_rate)
