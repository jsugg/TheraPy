from __future__ import annotations

import pytest
from pipecat.frames.frames import Frame, OutputTransportMessageUrgentFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

DOWN = FrameDirection.DOWNSTREAM


type Pushed = list[tuple[Frame, FrameDirection]]


def capture(monkeypatch: pytest.MonkeyPatch, processor: FrameProcessor) -> Pushed:
    """Replace `push_frame` with a collector so `process_frame` can be driven
    in isolation (the base processor's own `process_frame` stays real)."""
    pushed: Pushed = []

    async def _push(frame: Frame, direction: FrameDirection = DOWN) -> None:
        pushed.append((frame, direction))

    monkeypatch.setattr(processor, "push_frame", _push)
    return pushed


def of_type[T: Frame](pushed: Pushed, cls: type[T]) -> list[T]:
    return [frame for frame, _ in pushed if isinstance(frame, cls)]


def messages(pushed: Pushed) -> list[object]:
    """`.message` payload of every urgent data-channel frame pushed."""
    return [frame.message for frame in of_type(pushed, OutputTransportMessageUrgentFrame)]


class Clock:
    """Deterministic monotonic clock for the 4 s dedupe window."""

    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


type MetricCall = tuple[str, float, dict[str, str]]


@pytest.fixture
def metrics(monkeypatch: pytest.MonkeyPatch) -> list[MetricCall]:
    """Spy every `record_metric` call. Processors import it lazily inside the
    call, so patching the telemetry attribute is observed."""
    calls: list[MetricCall] = []

    def _spy(name: str, value: float, attributes: dict[str, str] | None = None) -> None:
        calls.append((name, value, attributes or {}))

    monkeypatch.setattr("therapy.observability.telemetry.record_metric", _spy)
    return calls


def named(calls: list[MetricCall], name: str) -> list[dict[str, str]]:
    return [attributes for metric_name, _, attributes in calls if metric_name == name]
