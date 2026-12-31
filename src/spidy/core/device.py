"""Hardware and compute device detection with graceful degradation."""

from __future__ import annotations

import importlib
import os
import platform
from dataclasses import dataclass
from typing import Literal

from loguru import logger


@dataclass(frozen=True)
class DeviceInfo:
    """Snapshot of detected compute hardware capabilities."""

    device_type: Literal["cpu", "cuda"]
    device_name: str
    cpu_count: int
    architecture: str
    cuda_available: bool
    gpu_count: int
    vram_gb: float | None
    torch_installed: bool


class DeviceManager:
    """Detects CPU and optional CUDA GPU capabilities without crashing if torch is absent."""

    def __init__(self, *, prefer_gpu: bool = True, force_cpu: bool = False) -> None:
        self._prefer_gpu = prefer_gpu
        self._force_cpu = force_cpu
        self._info: DeviceInfo | None = None

    @property
    def info(self) -> DeviceInfo:
        if self._info is None:
            return self.detect()
        return self._info

    def detect(self) -> DeviceInfo:
        """Probe system hardware and lazily inspect PyTorch CUDA availability."""
        cpu_count = os.cpu_count() or 1
        architecture = platform.machine() or "unknown"
        cpu_name = platform.processor() or f"CPU ({architecture})"

        torch_installed = False
        cuda_available = False
        gpu_count = 0
        vram_gb: float | None = None
        gpu_name: str | None = None

        try:
            torch_mod = importlib.import_module("torch")
            torch_installed = True
            cuda_mod = getattr(torch_mod, "cuda", None)
            if cuda_mod is not None and cuda_mod.is_available():
                cuda_available = True
                gpu_count = int(cuda_mod.device_count())
                if gpu_count > 0:
                    gpu_name = str(cuda_mod.get_device_name(0))
                    props = cuda_mod.get_device_properties(0)
                    total_mem = getattr(props, "total_memory", None)
                    if isinstance(total_mem, (int, float)) and total_mem > 0:
                        vram_gb = round(total_mem / (1024**3), 2)
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="device").debug(
                "Optional torch/CUDA probe unavailable; degrading gracefully to CPU: {}",
                exc,
            )

        use_cuda = cuda_available and self._prefer_gpu and not self._force_cpu
        device_type: Literal["cpu", "cuda"] = "cuda" if use_cuda else "cpu"
        device_name = (gpu_name or "CUDA GPU") if use_cuda else cpu_name

        self._info = DeviceInfo(
            device_type=device_type,
            device_name=device_name,
            cpu_count=cpu_count,
            architecture=architecture,
            cuda_available=cuda_available,
            gpu_count=gpu_count,
            vram_gb=vram_gb,
            torch_installed=torch_installed,
        )
        return self._info
