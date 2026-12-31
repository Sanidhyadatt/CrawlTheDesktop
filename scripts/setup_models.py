"""CLI utility to download and cache local voice models for Spidy.

Usage:
    python scripts/setup_models.py --all
    python scripts/setup_models.py --wake-word --stt --tts --voice en_US-lessac-high
"""

from __future__ import annotations

import argparse
import importlib
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spidy.core.config import default_models_dir
from spidy.core.device import DeviceManager

PIPER_VOICE_BASE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main"
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="setup_models",
        description="Download and cache local wake-word, STT, and TTS models for Spidy.",
    )
    parser.add_argument("--wake-word", action="store_true", help="Download openWakeWord models.")
    parser.add_argument("--stt", action="store_true", help="Download faster-whisper STT model.")
    parser.add_argument("--tts", action="store_true", help="Download Piper TTS voice model.")
    parser.add_argument("--all", action="store_true", help="Download all voice models.")
    parser.add_argument(
        "--stt-model",
        default="base.en",
        help="faster-whisper model size/name (default: base.en).",
    )
    parser.add_argument(
        "--voice",
        default="en_US-lessac-high",
        help="Piper TTS voice name (default: en_US-lessac-high).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Target cache directory (defaults to %%APPDATA%%\\Spidy\\models).",
    )
    return parser.parse_args(argv)


def resolve_stt_compute(device_manager: DeviceManager | None = None) -> tuple[str, str]:
    """Select (device, compute_type) for faster-whisper using DeviceManager."""
    dm = device_manager or DeviceManager()
    info = dm.detect()
    if info.device_type == "cuda":
        return "cuda", "float16"
    return "cpu", "int8"


def _piper_voice_urls(voice_name: str) -> tuple[str, str]:
    """Build Hugging Face download URLs for a Piper voice like `en_US-lessac-high`."""
    parts = voice_name.split("-")
    if len(parts) < 3:
        raise ValueError(
            f"Expected Piper voice name in format '<locale>-<speaker>-<quality>', got '{voice_name}'"
        )
    locale = parts[0]
    lang = locale.split("_")[0]
    quality = parts[-1]
    speaker = "-".join(parts[1:-1])
    prefix = f"{PIPER_VOICE_BASE_URL}/{lang}/{locale}/{speaker}/{quality}/{voice_name}"
    return f"{prefix}.onnx", f"{prefix}.onnx.json"


def setup_wake_word_models(models_dir: Path) -> bool:
    """Download/cache openWakeWord models into <models_dir>/wake_word."""
    target = models_dir / "wake_word"
    target.mkdir(parents=True, exist_ok=True)
    try:
        oww_utils = importlib.import_module("openwakeword.utils")
        download_fn = getattr(oww_utils, "download_models")
        download_fn(target_directory=str(target))
        print(f"[OK] Wake-word models cached in {target}")
        return True
    except ImportError:
        print("[SKIP] openwakeword is not installed. Install with: pip install openwakeword")
        return False
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Failed to download wake-word models: {exc}")
        return False


def setup_stt_model(
    models_dir: Path,
    *,
    model_name: str = "base.en",
    device_manager: DeviceManager | None = None,
) -> bool:
    """Download/cache faster-whisper model with auto-detected CUDA float16 / CPU int8."""
    target = models_dir / "stt"
    target.mkdir(parents=True, exist_ok=True)
    device, compute_type = resolve_stt_compute(device_manager)
    print(f"[INFO] Preparing faster-whisper '{model_name}' (device={device}, compute_type={compute_type})")
    try:
        fw_mod = importlib.import_module("faster_whisper")
        whisper_cls = getattr(fw_mod, "WhisperModel")
        whisper_cls(
            model_name,
            device=device,
            compute_type=compute_type,
            download_root=str(target),
        )
        print(f"[OK] STT model '{model_name}' cached in {target}")
        return True
    except ImportError:
        print("[SKIP] faster-whisper is not installed. Install with: pip install faster-whisper")
        return False
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Failed to download STT model '{model_name}': {exc}")
        return False


def setup_tts_voice(models_dir: Path, *, voice_name: str = "en_US-lessac-high") -> bool:
    """Download/cache Piper ONNX voice + JSON config into <models_dir>/tts."""
    target = models_dir / "tts"
    target.mkdir(parents=True, exist_ok=True)
    onnx_url, json_url = _piper_voice_urls(voice_name)
    onnx_path = target / f"{voice_name}.onnx"
    json_path = target / f"{voice_name}.onnx.json"

    try:
        for url, dest in ((onnx_url, onnx_path), (json_url, json_path)):
            if not dest.exists():
                print(f"[INFO] Downloading {dest.name}...")
                urllib.request.urlretrieve(url, dest)  # noqa: S310
        print(f"[OK] Piper TTS voice '{voice_name}' cached in {target}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Failed to download Piper voice '{voice_name}': {exc}")
        return False


def run_setup(
    args: argparse.Namespace,
    *,
    device_manager: DeviceManager | None = None,
) -> dict[str, Any]:
    """Execute requested model downloads and return a summary dictionary."""
    models_dir = args.models_dir or default_models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)

    want_wake = bool(args.all or args.wake_word)
    want_stt = bool(args.all or args.stt)
    want_tts = bool(args.all or args.tts)

    if not (want_wake or want_stt or want_tts):
        print("Nothing selected. Pass --wake-word, --stt, --tts, or --all.")
        return {"models_dir": str(models_dir), "results": {}}

    results: dict[str, bool] = {}
    if want_wake:
        results["wake_word"] = setup_wake_word_models(models_dir)
    if want_stt:
        results["stt"] = setup_stt_model(
            models_dir,
            model_name=args.stt_model,
            device_manager=device_manager,
        )
    if want_tts:
        results["tts"] = setup_tts_voice(models_dir, voice_name=args.voice)

    return {"models_dir": str(models_dir), "results": results}


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_setup(args)
    results = summary.get("results", {})
    if results and not any(results.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
