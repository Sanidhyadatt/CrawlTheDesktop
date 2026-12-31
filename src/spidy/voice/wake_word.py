"""Local wake-word detector using lazy openWakeWord with graceful degradation."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass(frozen=True)
class WakeWordResult:
    """Detection outcome for a single PCM audio frame."""

    detected: bool
    wake_word: str = ""
    confidence: float = 0.0


class WakeWordDetector:
    """Detects local wake words via openWakeWord; degrades to hotkey/PTT if unavailable."""

    def __init__(
        self,
        *,
        models_dir: Path | str | None = None,
        sensitivity: float = 0.5,
    ) -> None:
        self._models_dir = Path(models_dir) if models_dir is not None else None
        self._sensitivity = max(0.0, min(1.0, sensitivity))
        self._model: Any = None
        self._np: Any = None
        self._available = False

    @property
    def sensitivity(self) -> float:
        return self._sensitivity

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
                "openWakeWord unavailable; degrading to hotkey/Push-to-Talk mode: {}",
                exc,
            )
            self._model = None
            self._available = False
            return False

    def process_frame(self, pcm_bytes: bytes) -> WakeWordResult:
        """Evaluate a 16-bit PCM frame and return WakeWordResult."""
        if not self._available or self._model is None or not pcm_bytes:
            return WakeWordResult(detected=False)

        try:
            audio = self._np.frombuffer(pcm_bytes, dtype=self._np.int16)
            scores: dict[str, float] = self._model.predict(audio)
            if not scores:
                return WakeWordResult(detected=False)
            best_word, best_score = max(scores.items(), key=lambda kv: float(kv[1]))
            score_val = float(best_score)
            if score_val >= self._sensitivity:
                return WakeWordResult(detected=True, wake_word=best_word, confidence=score_val)
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="wake_word").debug("Wake-word frame error: {}", exc)

        return WakeWordResult(detected=False)
