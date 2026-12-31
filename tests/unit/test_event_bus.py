"""Unit tests for EventBus and typed events."""

from __future__ import annotations

import pytest

from spidy.core.event_bus import EventBus
from spidy.core.events import BaseEvent, CoreState, LifecycleEvent, SystemErrorEvent


class SampleEvent(BaseEvent):
    payload: str


async def test_publish_delivers_to_async_and_sync_handlers(event_bus: EventBus) -> None:
    received: list[str] = []

    async def async_handler(event: SampleEvent) -> None:
        received.append(f"async:{event.payload}")

    def sync_handler(event: SampleEvent) -> None:
        received.append(f"sync:{event.payload}")

    event_bus.subscribe(SampleEvent, async_handler)
    event_bus.subscribe(SampleEvent, sync_handler)

    errors = await event_bus.publish(SampleEvent(payload="hello"))

    assert errors == []
    assert sorted(received) == ["async:hello", "sync:hello"]
    assert event_bus.subscriber_count(SampleEvent) == 2


async def test_wildcard_base_event_subscriber_receives_all_events(event_bus: EventBus) -> None:
    seen: list[BaseEvent] = []

    async def audit_handler(event: BaseEvent) -> None:
        seen.append(event)

    event_bus.subscribe(BaseEvent, audit_handler)

    e1 = SampleEvent(payload="one")
    e2 = LifecycleEvent(previous_state=CoreState.CREATED, current_state=CoreState.RUNNING)
    await event_bus.publish(e1)
    await event_bus.publish(e2)

    assert seen == [e1, e2]


async def test_unsubscribe_stops_delivery(event_bus: EventBus) -> None:
    called = 0

    async def handler(event: SampleEvent) -> None:
        nonlocal called
        called += 1

    event_bus.subscribe(SampleEvent, handler)
    assert event_bus.unsubscribe(SampleEvent, handler) is True
    assert event_bus.unsubscribe(SampleEvent, handler) is False

    await event_bus.publish(SampleEvent(payload="ignored"))
    assert called == 0
    assert event_bus.subscriber_count() == 0


async def test_handler_exception_is_isolated_and_emits_system_error(event_bus: EventBus) -> None:
    healthy_called = False
    system_errors: list[SystemErrorEvent] = []

    async def failing_handler(event: SampleEvent) -> None:
        raise ValueError("boom")

    async def healthy_handler(event: SampleEvent) -> None:
        nonlocal healthy_called
        healthy_called = True

    async def error_listener(event: SystemErrorEvent) -> None:
        system_errors.append(event)

    event_bus.subscribe(SampleEvent, failing_handler)
    event_bus.subscribe(SampleEvent, healthy_handler)
    event_bus.subscribe(SystemErrorEvent, error_listener)

    event = SampleEvent(payload="test")
    errors = await event_bus.publish(event)

    assert healthy_called is True
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert len(system_errors) == 1
    assert system_errors[0].error_type == "ValueError"
    assert system_errors[0].message == "boom"
    assert system_errors[0].origin_event_id == event.event_id


async def test_type_validation_and_clear(event_bus: EventBus) -> None:
    with pytest.raises(TypeError):
        event_bus.subscribe(str, lambda e: None)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        await event_bus.publish("not-an-event")  # type: ignore[arg-type]

    event_bus.subscribe(SampleEvent, lambda e: None)
    assert event_bus.subscriber_count() == 1
    event_bus.clear()
    assert event_bus.subscriber_count() == 0
