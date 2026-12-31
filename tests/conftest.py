"""Shared pytest configuration and headless fixtures."""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest
from loguru import logger

from spidy.core.event_bus import EventBus
from spidy.core.logging import LoggingManager

# Enforce headless execution for all unit tests (Rule 5)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def event_bus() -> EventBus:
    """Provide a clean EventBus instance per test."""
    return EventBus()


@pytest.fixture
def logging_manager() -> Generator[LoggingManager, None, None]:
    """Provide an isolated LoggingManager and clean up sinks after each test."""
    mgr = LoggingManager()
    yield mgr
    mgr.shutdown()
    logger.remove()


@pytest.fixture(scope="session")
def qapp() -> Generator[object, None, None]:
    """Provide a single headless QApplication for all PySide6 widget tests."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
