"""Microphone audio capture with Windows native sample-rate fallback and 16 kHz mono float32 resampling."""

from __future__ import annotations

import importlib
import math
import struct
from collections.abc import Callable
from typing import Any

from loguru import logger

AudioFrameCallback = Callable[[bytes], None]
TARGET_SAMPLE_RATE = 16000


def pcm16_to_float32_samples(pcm_bytes: bytes, channels: int = 1) -> list[float]:
    """Decode signed 16-bit little-endian PCM bytes into mono float32 samples in [-1.0, 1.0]."""
    sample_count = len(pcm_bytes) // 2
    if sample_count == 0:
        return []
    ints = struct.unpack(f"<{sample_count}h", pcm_bytes[: sample_count * 2])
    if channels <= 1:
        return [s / 32768.0 for s in ints]
    mono: list[float] = []
    for idx in range(0, len(ints) - channels + 1, channels):
        mono.append(sum(ints[idx : idx + channels]) / (channels * 32768.0))
    return mono


def float32_bytes_to_samples(float_bytes: bytes) -> list[float]:
    """Decode IEEE 754 little-endian float32 bytes into a Python list of floats."""
    count = len(float_bytes) // 4
    if count == 0:
        return []
    return list(struct.unpack(f"<{count}f", float_bytes[: count * 4]))


def samples_to_float32_bytes(samples: list[float]) -> bytes:
    """Encode float samples in [-1.0, 1.0] as little-endian float32 bytes."""
    if not samples:
        return b""
    clamped = [max(-1.0, min(1.0, float(x))) for x in samples]
    return struct.pack(f"<{len(clamped)}f", *clamped)


def float32_bytes_to_pcm16(float_bytes: bytes) -> bytes:
    """Convert little-endian float32 bytes in [-1.0, 1.0] into 16-bit little-endian PCM bytes."""
    samples = float32_bytes_to_samples(float_bytes)
    if not samples:
        return b""
    ints = [max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples]
    return struct.pack(f"<{len(ints)}h", *ints)


def compute_rms_float32(float_bytes: bytes) -> float:
    """Compute root-mean-square (RMS) energy of little-endian mono float32 audio bytes."""
    samples = float32_bytes_to_samples(float_bytes)
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return math.sqrt(mean_sq)


def resample_to_16k_float32(
    raw_bytes: bytes,
    src_rate: int,
    *,
    target_rate: int = TARGET_SAMPLE_RATE,
    channels: int = 1,
    input_format: str = "int16",
) -> bytes:
    """Convert raw audio to mono float32 and resample from `src_rate` to `target_rate` Hz.

    Uses NumPy linear interpolation when installed, falling back to pure Python
    so optional dependencies never break execution or headless tests.
    """
    if not raw_bytes:
        return b""

    try:
        np = importlib.import_module("numpy")
        if input_format == "float32":
            arr = np.frombuffer(raw_bytes, dtype=np.float32)
        else:
            arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        if channels > 1 and arr.size >= channels:
            arr = arr[: (arr.size // channels) * channels].reshape(-1, channels).mean(axis=1)

        if src_rate != target_rate and arr.size > 1:
            out_len = max(1, int(round(arr.size * (target_rate / float(src_rate)))))
            src_positions = np.linspace(0.0, arr.size - 1, num=out_len, dtype=np.float64)
            arr = np.interp(src_positions, np.arange(arr.size, dtype=np.float64), arr).astype(
                np.float32
            )
        else:
            arr = arr.astype(np.float32, copy=False)

        return arr.tobytes()
    except ImportError:
        pass

    # Pure-Python fallback (zero external deps)
    if input_format == "float32":
        samples = float32_bytes_to_samples(raw_bytes)
        if channels > 1:
            samples = [
                sum(samples[i : i + channels]) / channels
                for i in range(0, len(samples) - channels + 1, channels)
            ]
    else:
        samples = pcm16_to_float32_samples(raw_bytes, channels=channels)

    if not samples:
        return b""

    if src_rate == target_rate or len(samples) == 1:
        return samples_to_float32_bytes(samples)

    out_len = max(1, int(round(len(samples) * (target_rate / float(src_rate)))))
    if out_len == 1:
        return samples_to_float32_bytes([samples[0]])

    scale = (len(samples) - 1) / float(out_len - 1)
    resampled: list[float] = []
    for i in range(out_len):
        pos = i * scale
        lo = int(pos)
        hi = min(lo + 1, len(samples) - 1)
        frac = pos - lo
        resampled.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
    return samples_to_float32_bytes(resampled)


class AudioCaptureEngine:
    """Captures microphone audio, falls back to device's native default_samplerate on Windows,
    and resamples frames to 16 kHz mono float32 before dispatching to callbacks.
    """

    def __init__(
        self,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        channels: int = 1,
        chunk_frames: int = 1280,
        input_device: int | str | None = None,
    ) -> None:
        self._target_sample_rate = sample_rate
        self._actual_sample_rate = sample_rate
        self._channels = channels
        self._chunk_frames = chunk_frames
        self._input_device = input_device
        self._active_device_name: str = "unknown"
        self._active_device_index: int | None = None
        self._callbacks: list[AudioFrameCallback] = []
        self._backend: str | None = None
        self._pa_instance: Any = None
        self._stream: Any = None
        self._running = False

    @property
    def sample_rate(self) -> int:
        return self._target_sample_rate

    @property
    def actual_sample_rate(self) -> int:
        return self._actual_sample_rate

    @property
    def active_device_name(self) -> str:
        return self._active_device_name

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

    def dispatch_frame(
        self,
        audio_bytes: bytes,
        *,
        src_rate: int | None = None,
        input_format: str = "float32",
    ) -> bytes:
        """Normalize/resample audio to 16 kHz mono float32 and deliver to all callbacks."""
        effective_rate = src_rate if src_rate is not None else self._target_sample_rate
        if input_format == "float32" and effective_rate == self._target_sample_rate:
            normalized = audio_bytes
        else:
            normalized = resample_to_16k_float32(
                audio_bytes,
                effective_rate,
                target_rate=self._target_sample_rate,
                channels=self._channels,
                input_format=input_format,
            )

        for cb in list(self._callbacks):
            try:
                cb(normalized)
            except Exception as exc:  # noqa: BLE001
                logger.bind(module="audio_capture").warning("Audio callback error: {}", exc)
        return normalized

    def start(self) -> bool:
        """Start capturing microphone audio. Returns False gracefully if unavailable."""
        if self._running:
            return True

        if self._try_start_pyaudio():
            self._backend = "pyaudio"
            self._running = True
            logger.bind(module="audio_capture").info(
                "[MIC] Active microphone '{}' (index={}, native={} Hz -> target={} Hz, backend=pyaudio)",
                self._active_device_name,
                self._active_device_index,
                self._actual_sample_rate,
                self._target_sample_rate,
            )
            return True

        if self._try_start_sounddevice():
            self._backend = "sounddevice"
            self._running = True
            logger.bind(module="audio_capture").info(
                "[MIC] Active microphone '{}' (index={}, native={} Hz -> target={} Hz, backend=sounddevice)",
                self._active_device_name,
                self._active_device_index,
                self._actual_sample_rate,
                self._target_sample_rate,
            )
            return True

        logger.bind(module="audio_capture").warning(
            "[MIC] No microphone capture backend (pyaudio/sounddevice) available; continuing in headless/PTT mode."
        )
        self._backend = None
        self._running = False
        return False

    def _resolve_pyaudio_device(self, pa: Any) -> tuple[int | None, str, int]:
        default_rate = self._target_sample_rate
        dev_index: int | None = None
        dev_name = "Default Input Device"

        try:
            count = int(pa.get_device_count())
            if isinstance(self._input_device, int):
                info = pa.get_device_info_by_index(self._input_device)
                dev_index = self._input_device
                dev_name = str(info.get("name", dev_name))
                default_rate = int(round(float(info.get("defaultSampleRate", default_rate))))
                return dev_index, dev_name, default_rate
            if isinstance(self._input_device, str) and self._input_device.strip():
                needle = self._input_device.strip()
                if needle.isdigit():
                    idx = int(needle)
                    info = pa.get_device_info_by_index(idx)
                    return idx, str(info.get("name", dev_name)), int(
                        round(float(info.get("defaultSampleRate", default_rate)))
                    )
                needle_lower = needle.lower()
                for idx in range(count):
                    info = pa.get_device_info_by_index(idx)
                    if int(info.get("maxInputChannels", 0)) > 0 and needle_lower in str(
                        info.get("name", "")
                    ).lower():
                        return idx, str(info.get("name", dev_name)), int(
                            round(float(info.get("defaultSampleRate", default_rate)))
                        )
            info = pa.get_default_input_device_info()
            dev_index = int(info.get("index", 0))
            dev_name = str(info.get("name", dev_name))
            default_rate = int(round(float(info.get("defaultSampleRate", default_rate))))
        except Exception:  # noqa: BLE001
            pass

        return dev_index, dev_name, default_rate

    def _try_start_pyaudio(self) -> bool:
        try:
            pyaudio_mod = importlib.import_module("pyaudio")
            pa = pyaudio_mod.PyAudio()
            dev_index, dev_name, native_rate = self._resolve_pyaudio_device(pa)

            candidate_rates = [self._target_sample_rate]
            if native_rate not in candidate_rates and native_rate > 0:
                candidate_rates.append(native_rate)

            last_err: Exception | None = None
            for rate in candidate_rates:
                scaled_chunk = max(
                    256, int(round(self._chunk_frames * (rate / float(self._target_sample_rate))))
                )

                def _pa_callback(
                    in_data: bytes,
                    _frame_count: int,
                    _time_info: Any,
                    _status: int,
                    capture_rate: int = rate,
                ) -> tuple[None, int]:
                    self.dispatch_frame(in_data, src_rate=capture_rate, input_format="int16")
                    return (None, pyaudio_mod.paContinue)

                try:
                    open_kwargs: dict[str, Any] = {
                        "format": pyaudio_mod.paInt16,
                        "channels": self._channels,
                        "rate": rate,
                        "input": True,
                        "frames_per_buffer": scaled_chunk,
                        "stream_callback": _pa_callback,
                    }
                    if dev_index is not None:
                        open_kwargs["input_device_index"] = dev_index
                    stream = pa.open(**open_kwargs)
                    stream.start_stream()
                    self._pa_instance = pa
                    self._stream = stream
                    self._actual_sample_rate = rate
                    self._active_device_name = dev_name
                    self._active_device_index = dev_index
                    return True
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    logger.bind(module="audio_capture").debug(
                        "[MIC] PyAudio failed at {} Hz on '{}': {}", rate, dev_name, exc
                    )

            try:
                pa.terminate()
            except Exception:  # noqa: BLE001
                pass
            if last_err is not None:
                logger.bind(module="audio_capture").debug("[MIC] PyAudio unavailable: {}", last_err)
            return False
        except Exception:  # noqa: BLE001
            return False

    def _resolve_sounddevice(self, sd_mod: Any) -> tuple[int | str | None, str, int]:
        default_rate = self._target_sample_rate
        dev_selector: int | str | None = self._input_device
        dev_name = "Default Input Device"

        try:
            query_devices = getattr(sd_mod, "query_devices", None)
            if callable(query_devices):
                if isinstance(dev_selector, str) and dev_selector.strip().isdigit():
                    dev_selector = int(dev_selector.strip())

                if isinstance(dev_selector, str) and dev_selector.strip():
                    needle = dev_selector.strip().lower()
                    all_devs = query_devices()
                    for idx, info in enumerate(all_devs):
                        if int(info.get("max_input_channels", 0)) > 0 and needle in str(
                            info.get("name", "")
                        ).lower():
                            return (
                                idx,
                                str(info.get("name", dev_name)),
                                int(round(float(info.get("default_samplerate", default_rate)))),
                            )

                info = (
                    query_devices(dev_selector, kind="input")
                    if dev_selector is not None
                    else query_devices(kind="input")
                )
                if isinstance(info, dict):
                    dev_name = str(info.get("name", dev_name))
                    default_rate = int(round(float(info.get("default_samplerate", default_rate))))
                    if dev_selector is None and "index" in info:
                        dev_selector = int(info["index"])
        except Exception:  # noqa: BLE001
            pass

        return dev_selector, dev_name, default_rate

    def _try_start_sounddevice(self) -> bool:
        try:
            sd_mod = importlib.import_module("sounddevice")
            dev_selector, dev_name, native_rate = self._resolve_sounddevice(sd_mod)

            candidate_rates = [self._target_sample_rate]
            if native_rate not in candidate_rates and native_rate > 0:
                candidate_rates.append(native_rate)

            for rate in candidate_rates:
                scaled_chunk = max(
                    256, int(round(self._chunk_frames * (rate / float(self._target_sample_rate))))
                )

                def _sd_callback(
                    indata: Any,
                    _frames: int,
                    _time_info: Any,
                    _status: Any,
                    capture_rate: int = rate,
                ) -> None:
                    raw = indata.tobytes() if hasattr(indata, "tobytes") else bytes(indata)
                    self.dispatch_frame(raw, src_rate=capture_rate, input_format="float32")

                try:
                    kwargs: dict[str, Any] = {
                        "samplerate": rate,
                        "channels": self._channels,
                        "dtype": "float32",
                        "blocksize": scaled_chunk,
                        "callback": _sd_callback,
                    }
                    if dev_selector is not None:
                        kwargs["device"] = dev_selector
                    stream = sd_mod.InputStream(**kwargs)
                    stream.start()
                    self._stream = stream
                    self._actual_sample_rate = rate
                    self._active_device_name = dev_name
                    self._active_device_index = (
                        dev_selector if isinstance(dev_selector, int) else None
                    )
                    return True
                except Exception as exc:  # noqa: BLE001
                    logger.bind(module="audio_capture").debug(
                        "[MIC] sounddevice failed at {} Hz on '{}': {}", rate, dev_name, exc
                    )
            return False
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
