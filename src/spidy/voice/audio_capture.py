"""Microphone audio capture with lazy pyaudio -> sounddevice fallback and graceful degradation."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from loguru import logger

AudioFrameCallback = Callable[[bytes], None]


class AudioCaptureEngine:
    """Captures 16 kHz mono 16-bit PCM microphone frames and dispatches to callbacks.

    Tries `pyaudio` first, falls back to `sounddevice` if `pyaudio` is missing,
    and degrades cleanly without crashing if neither library or a mic is available.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_frames: int = 1280,
    ) -> None:
        self._sample_rate = sample_rate
        self._channels = channels
        self._chunk_frames = chunk_frames
        self._callbacks: list[AudioFrameCallback] = []
        self._backend: str | None = None
        self._pa_instance: Any = None
        self._stream: Any = None
        self._running = False

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def backend(self) -> str | None:
        return self._backend

    @property
    def is_running(self) -> bool:
        return self._running

    def add_callback(self, callback: AudioFrameCallback) -> None:
        if callback not in self._callbacks:
            self._callbacks.append(callback)

    def remove_callback(self, callback: AudioFrameCallback) -> None:
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def dispatch_frame(self, pcm_bytes: bytes) -> None:
        """Deliver a raw PCM frame to all registered callbacks."""
        for cb in list(self._callbacks):
            try:
                cb(pcm_bytes)
            except Exception as exc:  # noqa: BLE001
                logger.bind(module="audio_capture").warning("Audio callback error: {}", exc)

    def start(self) -> bool:
        """Start capturing microphone audio. Returns False gracefully if unavailable."""
        if self._running:
            return True

        if self._try_start_pyaudio():
            self._backend = "pyaudio"
            self._running = True
            return True

        if self._try_start_sounddevice():
            self._backend = "sounddevice"
            self._running = True
            return True

        logger.bind(module="audio_capture").debug(
            "No microphone capture backend (pyaudio/sounddevice) available; continuing in headless/PTT mode."
        )
        self._backend = None
        self._running = False
        return False

    def _try_start_pyaudio(self) -> bool:
        try:
            pyaudio_mod = importlib.import_module("pyaudio")
            pa = pyaudio_mod.PyAudio()

            def _pa_callback(
                in_data: bytes,
                _frame_count: int,
                _time_info: Any,
                _status: int,
            ) -> tuple[None, int]:
                self.dispatch_frame(in_data)
                return (None, pyaudio_mod.paContinue)

            stream = pa.open(
                format=pyaudio_mod.paInt16,
                channels=self._channels,
                rate=self._sample_rate,
                input=True,
                frames_per_buffer=self._chunk_frames,
                stream_callback=_pa_callback,
            )
            stream.start_stream()
            self._pa_instance = pa
            self._stream = stream
            return True
        except Exception:  # noqa: BLE001
            return False

    def _try_start_sounddevice(self) -> bool:
        try:
            sd_mod = importlib.import_module("sounddevice")

            def _sd_callback(indata: Any, _frames: int, _time_info: Any, _status: Any) -> None:
                raw = indata.tobytes() if hasattr(indata, "tobytes") else bytes(indata)
                self.dispatch_frame(raw)

            stream = sd_mod.InputStream(
                samplerate=self._sample_rate,
                channels=self._channels,
                dtype="int16",
                blocksize=self._chunk_frames,
                callback=_sd_callback,
            )
            stream.start()
            self._stream = stream
            return True
        except Exception:  # noqa: BLE001
            return False

    def stop(self) -> None:
        """Stop capturing audio and release hardware handles cleanly."""
        if self._stream is not None:
            try:
                if self._backend == "pyaudio" and hasattr(self._stream, "stop_stream"):
                    self._stream.stop_stream()
                elif hasattr(self._stream, "stop"):
                    self._stream.stop()
                if hasattr(self._stream, "close"):
                    self._stream.close()
            except Exception:  # noqa: BLE001
                pass
        if self._pa_instance is not None:
            try:
                self._pa_instance.terminate()
            except Exception:  # noqa: BLE001
                pass
        self._stream = None
        self._pa_instance = None
        self._running = False
