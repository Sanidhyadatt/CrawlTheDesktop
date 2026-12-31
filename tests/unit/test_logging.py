"""Unit tests for LoggingManager (Loguru wrapper)."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

from spidy.core.config import LoggingConfig
from spidy.core.logging import LoggingManager


def test_configure_console_sink_and_module_binding(logging_manager: LoggingManager) -> None:
    stream = StringIO()
    sink_ids = logging_manager.configure(
        LoggingConfig(level="INFO", file_enabled=False),
        console_sink=stream,
    )

    assert logging_manager.is_configured is True
    assert len(sink_ids) == 1

    log = logging_manager.get_logger("unit_test")
    log.debug("should not appear")
    log.info("hello loguru")

    output = stream.getvalue()
    assert "should not appear" not in output
    assert "unit_test" in output
    assert "hello loguru" in output


def test_configure_with_file_sink_writes_log_file(
    logging_manager: LoggingManager, tmp_path: Path
) -> None:
    stream = StringIO()
    cfg = LoggingConfig(
        level="DEBUG",
        log_dir=str(tmp_path / "logs"),
        file_enabled=True,
        rotation="1 MB",
        retention="1 day",
    )
    sink_ids = logging_manager.configure(cfg, console_sink=stream)
    assert len(sink_ids) == 2

    log = logging_manager.get_logger("file_test")
    log.warning("persisted warning")
    logging_manager.shutdown()

    log_file = tmp_path / "logs" / "spidy.log"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "persisted warning" in content
    assert logging_manager.is_configured is False
    assert logging_manager.sink_ids == ()
