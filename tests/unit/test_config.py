"""Unit tests for ConfigManager (YAML + Pydantic + .env)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from spidy.core.config import ConfigManager


def test_loads_defaults_when_files_missing(tmp_path: Path) -> None:
    mgr = ConfigManager(
        config_path=tmp_path / "missing.yaml",
        env_path=tmp_path / "missing.env",
        strict=False,
        use_os_environ=False,
    )
    cfg = mgr.load()

    assert cfg.app.name == "spidy"
    assert cfg.privacy.local_only is True
    assert cfg.privacy.allow_external_calls is False
    assert cfg.logging.level == "INFO"
    assert cfg.device.prefer_gpu is True


def test_strict_mode_raises_if_yaml_missing(tmp_path: Path) -> None:
    mgr = ConfigManager(
        config_path=tmp_path / "missing.yaml",
        env_path=None,
        strict=True,
        use_os_environ=False,
    )
    with pytest.raises(FileNotFoundError):
        mgr.load()


def test_yaml_dotenv_and_os_environ_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_file = tmp_path / "spidy_config.yaml"
    yaml_file.write_text(
        """
app:
  name: spidy-yaml
  debug: false
logging:
  level: WARNING
device:
  force_cpu: false
""",
        encoding="utf-8",
    )

    env_file = tmp_path / ".env"
    env_file.write_text(
        "SPIDY_APP__DEBUG=true\n"
        "SPIDY_LOGGING__LEVEL=DEBUG\n"
        "SPIDY_DEVICE__FORCE_CPU=true\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("SPIDY_LOGGING__LEVEL", "ERROR")

    mgr = ConfigManager(config_path=yaml_file, env_path=env_file, use_os_environ=True)
    cfg = mgr.load()

    assert cfg.app.name == "spidy-yaml"
    assert cfg.app.debug is True  # overridden by .env
    assert cfg.device.force_cpu is True  # overridden by .env
    assert cfg.logging.level == "ERROR"  # os.environ beats .env and YAML


def test_invalid_pydantic_value_raises_validation_error(tmp_path: Path) -> None:
    yaml_file = tmp_path / "bad.yaml"
    yaml_file.write_text("logging:\n  level: NOT_A_LEVEL\n", encoding="utf-8")

    mgr = ConfigManager(config_path=yaml_file, env_path=None, use_os_environ=False)
    with pytest.raises(ValidationError):
        mgr.load()


def test_reload_picks_up_updated_yaml(tmp_path: Path) -> None:
    yaml_file = tmp_path / "spidy_config.yaml"
    yaml_file.write_text("app:\n  debug: false\n", encoding="utf-8")

    mgr = ConfigManager(config_path=yaml_file, env_path=None, use_os_environ=False)
    assert mgr.config.app.debug is False

    yaml_file.write_text("app:\n  debug: true\n", encoding="utf-8")
    reloaded = mgr.reload()
    assert reloaded.app.debug is True
