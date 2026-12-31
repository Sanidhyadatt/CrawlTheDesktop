"""Async EventBus for decoupled, typed inter-module communication."""

from __future__ import annotations

import asyncio
import inspect
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from loguru import logger

from spidy.core.events import BaseEvent, SystemErrorEvent

EventT = TypeVar("EventT", bound=BaseEvent)
EventHandler = Callable[[EventT], Awaitable[Any] | Any]


class EventBus:
    """Typed asynchronous publish/subscribe event bus.

    Handlers may be coroutines or synchronous callables. Exceptions raised by
    individual handlers are isolated so they never prevent other subscribers
    from receiving the event.
    """

    def __init__(self) -> None:
        self._subscribers: dict[type[BaseEvent], list[EventHandler[Any]]] = defaultdict(list)

    def subscribe(self, event_type: type[EventT], handler: EventHandler[EventT]) -> None:
        """Register a handler for a specific event type (or BaseEvent for all events)."""
        if not issubclass(event_type, BaseEvent):
            raise TypeError(f"event_type must be a subclass of BaseEvent, got {event_type!r}")
        handlers = self._subscribers[event_type]
        if handler not in handlers:
            handlers.append(handler)

    def unsubscribe(self, event_type: type[EventT], handler: EventHandler[EventT]) -> bool:
        """Remove a previously registered handler. Returns True if removed."""
        handlers = self._subscribers.get(event_type)
        if not handlers or handler not in handlers:
            return False
        handlers.remove(handler)
        if not handlers:
            self._subscribers.pop(event_type, None)
        return True

    async def publish(self, event: BaseEvent) -> list[Exception]:
        """Publish an event to all matching subscribers.

        Returns a list of any exceptions raised by handlers (empty on full success).
        """
        if not isinstance(event, BaseEvent):
            raise TypeError(f"event must be an instance of BaseEvent, got {type(event)!r}")

        event_cls = type(event)
        handlers: list[EventHandler[Any]] = list(self._subscribers.get(event_cls, ()))
        if event_cls is not BaseEvent:
            for wildcard_handler in self._subscribers.get(BaseEvent, ()):
                if wildcard_handler not in handlers:
                    handlers.append(wildcard_handler)

        if not handlers:
            return []

        errors: list[Exception] = []

        async def _invoke(handler: EventHandler[Any]) -> None:
            try:
                result = handler(event)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
                logger.bind(module="event_bus").error(
                    "Handler {} failed for {}: {}",
                    getattr(handler, "__qualname__", repr(handler)),
                    event_cls.__name__,
                    exc,
                )

        await asyncio.gather(*(_invoke(h) for h in handlers))

        if errors and not isinstance(event, SystemErrorEvent):
            for exc in errors:
                await self.publish(
                    SystemErrorEvent(
                        source="event_bus",
                        error_type=type(exc).__name__,
                        message=str(exc),
                        origin_event_id=event.event_id,
                    )
                )

        return errors

    def subscriber_count(self, event_type: type[BaseEvent] | None = None) -> int:
        """Return total subscriber count, or count for a specific event type."""
        if event_type is not None:
            return len(self._subscribers.get(event_type, ()))
        return sum(len(handlers) for handlers in self._subscribers.values())

    def clear(self) -> None:
        """Remove all subscribers from the bus."""
        self._subscribers.clear()
