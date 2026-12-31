"""Local offline voice pipeline for Spidy (M1)."""

from spidy.voice.audio_capture import AudioCaptureEngine
from spidy.voice.engine import VoiceEngine
from spidy.voice.stt import STTEngine, TranscriptionResult
from spidy.voice.tts import TTSEngine
from spidy.voice.wake_word import WakeWordDetector, WakeWordResult

__all__ = [
    "AudioCaptureEngine",
    "STTEngine",
    "TTSEngine",
    "TranscriptionResult",
    "VoiceEngine",
    "WakeWordDetector",
    "WakeWordResult",
]
