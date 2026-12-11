"""Each process records once that it is serving: AC-14 requires the record."""

from __future__ import annotations

import os
import threading
import uuid

import pytest

from therapy.observability import inference_loads


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    seen: list[dict[str, object]] = []

    def record(name: str, **fields: object) -> None:
        seen.append({"name": name, **fields})

    monkeypatch.setattr(inference_loads, "_serving", threading.Event())
    monkeypatch.setattr(inference_loads, "emit_event", record)
    return seen


def test_serving_is_recorded_once_and_labels_later_builds(
    events: list[dict[str, object]],
) -> None:
    """One record however often it is called, and every build after it is live.

    Mutation: emit on every `announce_serving` call -> two records -> RED.
    """
    assert inference_loads.build_operation() == "startup"

    inference_loads.announce_serving(component="inference")
    inference_loads.announce_serving(component="inference")

    assert [(e["name"], e["component"], e["pid"]) for e in events] == [
        (inference_loads.SERVING_EVENT, "inference", os.getpid())
    ]
    assert inference_loads.build_operation() == "connection"


def test_a_worker_records_its_slot_and_incarnation_when_it_starts_serving(
    events: list[dict[str, object]],
) -> None:
    """The record names which worker, so the carrier can match it to `worker.warm`.

    Mutation: the worker's `_declare_serving` calls `declare_serving()` -> no
    record -> RED.
    """
    from therapy.voice.workers import service

    incarnation = uuid.uuid4().hex
    service._declare_serving(2, incarnation)  # pyright: ignore[reportPrivateUsage]

    assert [
        (e["name"], e["component"], e["index"], e["incarnation"]) for e in events
    ] == [(inference_loads.SERVING_EVENT, "worker", 2, incarnation)]
