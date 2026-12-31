"""Centralized logging management built on Loguru."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from loguru import logger

from spidy.core.config import LoggingConfig

DEFAULT_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{extra[module]}</cyan> - <level>{message}</level>"
)


class LoggingManager:
    """Configures and manages Loguru sinks for Spidy."""

    def __init__(self) -> None:
        self._sink_ids: list[int] = []
        self._configured: bool = False

    @property
    def is_configured(self) -> bool:
        return self._configured

    @property
    def sink_ids(self) -> tuple[int, ...]:
        return tuple(self._sink_ids)

    def configure(
        self,
        config: LoggingConfig | None = None,
        *,
        console_sink: Any = None,
        reset_all: bool = True,
    ) -> list[int]:
        """Configure console and optional rotating file sinks.

        Args:
            config: LoggingConfig instance (uses defaults if omitted).
            console_sink: Optional sink target (defaults to `sys.stderr`).
            reset_all: If True, clears all existing Loguru sinks before adding new ones.
        """
        cfg = config or LoggingConfig()

        if reset_all:
            logger.remove()
            self._sink_ids.clear()
        else:
            self.shutdown()

        logger.configure(extra={"module": "spidy"})

        target_console = console_sink if console_sink is not None else sys.stderr
        console_id = logger.add(
            target_console,
            level=cfg.level,
            format=DEFAULT_FORMAT,
            serialize=cfg.serialize,
            backtrace=False,
            diagnose=False,
        )
        self._sink_ids.append(console_id)

        if cfg.file_enabled:
            log_dir = Path(cfg.log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / "spidy.log"
            file_id = logger.add(
                log_file,
                level=cfg.level,
                format=DEFAULT_FORMAT,
                rotation=cfg.rotation,
                retention=cfg.retention,
                serialize=cfg.serialize,
                encoding="utf-8",
            )
            self._sink_ids.append(file_id)

        self._configured = True
        return list(self._sink_ids)

    def get_logger(self, module_name: str) -> Any:
        """Return a Loguru logger bound with the given module name."""
        return logger.bind(module=module_name)

    def shutdown(self) -> None:
        """Remove all sinks managed by this LoggingManager."""
        for sink_id in self._sink_ids:
            try:
                logger.remove(sink_id)
            except ValueError:
                pass
        self._sink_ids.clear()
        self._configured = False
