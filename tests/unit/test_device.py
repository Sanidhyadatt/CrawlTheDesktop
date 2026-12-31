"""Unit tests for DeviceManager (CPU/CUDA detection with graceful degradation)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from spidy.core.device import DeviceManager


def _mock_cpu_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("spidy.core.device.os.cpu_count", lambda: 8)
    monkeypatch.setattr("spidy.core.device.platform.machine", lambda: "AMD64")
    monkeypatch.setattr("spidy.core.device.platform.processor", lambda: "Mock CPU")


def test_graceful_degradation_when_torch_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_cpu_platform(monkeypatch)

    def _raise_import_error(name: str) -> object:
        raise ImportError(f"No module named '{name}'")

    monkeypatch.setattr("spidy.core.device.importlib.import_module", _raise_import_error)

    info = DeviceManager(prefer_gpu=True).detect()

    assert info.device_type == "cpu"
    assert info.device_name == "Mock CPU"
    assert info.cpu_count == 8
    assert info.architecture == "AMD64"
    assert info.torch_installed is False
    assert info.cuda_available is False
    assert info.gpu_count == 0
    assert info.vram_gb is None


def test_detects_cuda_when_torch_and_gpu_available(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_cpu_platform(monkeypatch)

    mock_cuda = MagicMock()
    mock_cuda.is_available.return_value = True
    mock_cuda.device_count.return_value = 1
    mock_cuda.get_device_name.return_value = "NVIDIA Mock RTX 4090"
    mock_cuda.get_device_properties.return_value = SimpleNamespace(
        total_memory=24 * (1024**3)
    )
    mock_torch = SimpleNamespace(cuda=mock_cuda)

    monkeypatch.setattr("spidy.core.device.importlib.import_module", lambda name: mock_torch)

    info = DeviceManager(prefer_gpu=True, force_cpu=False).detect()

    assert info.device_type == "cuda"
    assert info.device_name == "NVIDIA Mock RTX 4090"
    assert info.torch_installed is True
    assert info.cuda_available is True
    assert info.gpu_count == 1
    assert info.vram_gb == 24.0


def test_force_cpu_overrides_available_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_cpu_platform(monkeypatch)

    mock_cuda = MagicMock()
    mock_cuda.is_available.return_value = True
    mock_cuda.device_count.return_value = 1
    mock_cuda.get_device_name.return_value = "NVIDIA Mock GPU"
    mock_cuda.get_device_properties.return_value = SimpleNamespace(
        total_memory=8 * (1024**3)
    )
    mock_torch = SimpleNamespace(cuda=mock_cuda)

    monkeypatch.setattr("spidy.core.device.importlib.import_module", lambda name: mock_torch)

    info = DeviceManager(prefer_gpu=True, force_cpu=True).detect()

    assert info.device_type == "cpu"
    assert info.device_name == "Mock CPU"
    assert info.cuda_available is True
    assert info.torch_installed is True


def test_cpu_selected_when_torch_installed_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cpu_platform(monkeypatch)

    mock_cuda = MagicMock()
    mock_cuda.is_available.return_value = False
    mock_torch = SimpleNamespace(cuda=mock_cuda)

    monkeypatch.setattr("spidy.core.device.importlib.import_module", lambda name: mock_torch)

    info = DeviceManager().detect()

    assert info.device_type == "cpu"
    assert info.torch_installed is True
    assert info.cuda_available is False
    assert info.gpu_count == 0
