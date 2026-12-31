"""Local wake-word detector with configurable RMS/VAD speech gate and diagnostic [MIC] logging."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from spidy.voice.audio_capture import compute_rms_float32, float32_bytes_to_pcm16

DEFAULT_VAD_RMS_THRESHOLD = 0.008


@dataclass(frozen=True)
class WakeWordResult:
    """Detection outcome for a single 16 kHz mono float32 audio frame."""

    detected: bool
    wake_word: str = ""
    confidence: float = 0.0
    rms: float = 0.0
    speech_active: bool = False


class WakeWordDetector:
    """Detects local wake words via openWakeWord with RMS speech gating and [MIC] diagnostics.

    Degrades gracefully to Push-to-Talk / hotkey-only if openWakeWord or models are missing.
    """

    def __init__(
        self,
        *,
        models_dir: Path | str | None = None,
        sensitivity: float = 0.5,
        vad_rms_threshold: float = DEFAULT_VAD_RMS_THRESHOLD,
        wake_phrases: tuple[str, ...] = ("spidy", "hey spidy", "ok spidy"),
    ) -> None:
        self._models_dir = Path(models_dir) if models_dir is not None else None
        self._sensitivity = max(0.0, min(1.0, sensitivity))
        self._vad_rms_threshold = max(0.0, float(vad_rms_threshold))
        self._wake_phrases = tuple(p.lower() for p in wake_phrases)
        self._model: Any = None
        self._np: Any = None
        self._available = False

    @property
    def sensitivity(self) -> float:
        return self._sensitivity

    @property
    def vad_rms_threshold(self) -> float:
        return self._vad_rms_threshold

    @property
    def is_available(self) -> bool:
        return self._available

    def load(self) -> bool:
        """Lazily load openWakeWord model. Returns False gracefully if missing."""
        if self._available and self._model is not None:
            return True

        try:
            self._np = importlib.import_module("numpy")
            oww_mod = importlib.import_module("openwakeword.model")
            model_cls = getattr(oww_mod, "Model")

            kwargs: dict[str, Any] = {}
            if self._models_dir is not None:
                ww_dir = self._models_dir / "wake_word"
                if ww_dir.exists():
                    onnx_files = [str(p) for p in ww_dir.glob("*.onnx")]
                    if onnx_files:
                        kwargs["wakeword_models"] = onnx_files

            self._model = model_cls(**kwargs)
            self._available = True
            return True
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="wake_word").debug(
                "[MIC] openWakeWord unavailable; degrading to hotkey/Push-to-Talk mode: {}",
                exc,
            )
            self._model = None
            self._available = False
            return False

    def is_speech(self, float32_bytes: bytes) -> tuple[bool, float]:
        """Compute frame RMS and check against `vad_rms_threshold`, logging [MIC] diagnostics."""
        rms = compute_rms_float32(float32_bytes)
        speech_active = rms >= self._vad_rms_threshold
        log = logger.bind(module="wake_word")
        if speech_active:
            log.info(
                "[MIC] Speech detected (RMS={:.4f} >= threshold={:.4f})",
                rms,
                self._vad_rms_threshold,
            )
        else:
            log.debug(
                "[MIC] RMS={:.4f} (below threshold={:.4f})",
                rms,
                self._vad_rms_threshold,
            )
        return speech_active, rms

    def check_whisper_transcript(self, raw_transcript: str) -> WakeWordResult:
        """Log raw Whisper wake-word transcript at INFO level and match configured wake phrases."""
        cleaned = raw_transcript.strip()
        logger.bind(module="wake_word").info(
            "[MIC] Raw Whisper wake-word transcript: {!r}", cleaned
        )
        lower = cleaned.lower()
        for phrase in self._wake_phrases:
            if phrase in lower:
                return WakeWordResult(
                    detected=True,
                    wake_word=phrase,
                    confidence=1.0,
                    speech_active=True,
                )
        return WakeWordResult(detected=False, speech_active=bool(cleaned))

    def process_frame(self, float32_bytes: bytes) -> WakeWordResult:
        """Evaluate a 16 kHz mono float32 frame with RMS gating and openWakeWord."""
        if not float32_bytes:
            return WakeWordResult(detected=False)

        speech_active, rms = self.is_speech(float32_bytes)
        if not speech_active:
            return WakeWordResult(detected=False, rms=rms, speech_active=False)

        if not self._available or self._model is None:
            return WakeWordResult(detected=False, rms=rms, speech_active=True)

        try:
            pcm16 = float32_bytes_to_pcm16(float32_bytes)
            audio = self._np.frombuffer(pcm16, dtype=self._np.int16)
            scores: dict[str, float] = self._model.predict(audio)
            if not scores:
                return WakeWordResult(detected=False, rms=rms, speech_active=True)
            best_word, best_score = max(scores.items(), key=lambda kv: float(kv[1]))
            score_val = float(best_score)
            logger.bind(module="wake_word").debug(
                "[MIC] openWakeWord top='{}' score={:.3f} (sensitivity={:.2f})",
                best_word,
                score_val,
                self._sensitivity,
            )
            if score_val >= self._sensitivity:
                return WakeWordResult(
                    detected=True,
                    wake_word=best_word,
                    confidence=score_val,
                    rms=rms,
                    speech_active=True,
                )
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="wake_word").debug("[MIC] Wake-word frame error: {}", exc)

        return WakeWordResult(detected=False, rms=rms, speech_active=True)
