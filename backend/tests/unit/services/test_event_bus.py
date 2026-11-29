from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.events import LogEvent, LogPayload, StepProgressPayload
from tentaikansoku.storage.db import ProjectDB


@pytest.fixture
def bus(tmp_path: Path) -> EventBus:
    bus = EventBus()
    bus.attach("p1", ProjectDB(tmp_path / "project.db"))
    return bus


def test_publish_assigns_increasing_seq_and_persists(bus: EventBus) -> None:
    first = bus.publish("p1", LogPayload(level="info", msg="a"), step="s")
    second = bus.publish("p1", StepProgressPayload(current=1, total=2), step="s")
    assert second.seq == first.seq + 1
    assert isinstance(first, LogEvent)

    history = bus.history("p1")
    assert [e.seq for e in history] == [first.seq, second.seq]
    assert [e.seq for e in bus.history("p1", since=first.seq)] == [second.seq]


def test_subscriber_receives_events_from_other_threads_in_order(bus: EventBus) -> None:
    async def scenario() -> list[int]:
        with bus.subscribe("p1") as sub:

            def produce() -> None:
                for i in range(50):
                    bus.publish("p1", LogPayload(level="info", msg=f"m{i}"))

            threads = [threading.Thread(target=produce) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            return [(await asyncio.wait_for(sub.queue.get(), 2)).seq for _ in range(200)]

    seqs = asyncio.run(scenario())
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == 200


def test_unsubscribed_queue_gets_nothing(bus: EventBus) -> None:
    async def scenario() -> bool:
        sub = bus.subscribe("p1")
        sub.close()
        bus.publish("p1", LogPayload(level="info", msg="x"))
        await asyncio.sleep(0.01)
        return sub.queue.empty()

    assert asyncio.run(scenario())
