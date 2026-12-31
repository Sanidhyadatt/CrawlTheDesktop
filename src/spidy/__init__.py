"""Spidy — local-first, event-driven modular desktop assistant."""

from spidy.core.core import CoreState, InvalidStateTransitionError, SpidyCore

__version__ = "0.1.0"

__all__ = [
    "CoreState",
    "InvalidStateTransitionError",
    "SpidyCore",
    "__version__",
]
