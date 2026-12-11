"""A worker's first beat is owed from when workers can exist, not from the server's start.

The server starts its workers only once the inference service is warm, which
can take most of the supervisor's first-beat grace on its own. So the grace for
each worker role runs from the inference loop's first beat: before it, no worker
is reported missing; after it, a worker that never beats still is.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from therapy.observability.loop_heartbeat import LoopHeartbeatWriter
from therapy.observability.stall_dump import (
    MISSING_BEAT_EVENT,
    DumpMode,
    DumpOutcome,
    StallDumpMonitors,
    StallDumpSettings,
    StallEvent,
)

pytestmark = pytest.mark.unit

_S = 1_000_000_000
_GRACE_S = 5.0
_CHILD_PID = 20
_SERVER_PID = 30
_INFERENCE_PID = 40


class _Clock:
    def __init__(self) -> None:
        self.now = 10 * _S

    def __call__(self) -> int:
        return self.now


class _Tree:
    """Watchdog child 20 -> server 30 -> inference 40."""

    starttimes = {_CHILD_PID: 1, _SERVER_PID: 2, _INFERENCE_PID: 3}
    parents = {_SERVER_PID: _CHILD_PID, _INFERENCE_PID: _SERVER_PID, _CHILD_PID: 1}

    def starttime(self, pid: int) -> int | None:
        return self.starttimes.get(pid)

    def parent(self, pid: int) -> int | None:
        return self.parents.get(pid)


class _Runner:
    pid = 900

    def dump(
        self,
        pid: int,
        *,
        mode: DumpMode,
        deadline_ns: int,
        cancel: threading.Event | None = None,
    ) -> DumpOutcome:
        del pid, mode, deadline_ns, cancel
        return DumpOutcome(threads=())

    def close(self) -> None:
        return None


@dataclass
class _Rig:
    monitors: StallDumpMonitors
    clock: _Clock
    events: list[StallEvent] = field(default_factory=list[StallEvent])

    def poll(self, at_s: float, beating: LoopHeartbeatWriter | None = None) -> None:
        """Every monitor's look, `at_s` after the server started; `beating` beats first."""
        self.clock.now = int(10 * _S + at_s * _S)
        if beating is not None:
            beating.beat(self.clock.now)
        for monitor in self.monitors.monitors:
            monitor.poll_once()

    def missing(self) -> list[tuple[object, float | None]]:
        """Missing first beats of the loops the server starts; its own is untagged."""
        return [
            (event.fields.get("role"), event.duration_ms)
            for event in self.events
            if event.name == MISSING_BEAT_EVENT and "role" in event.fields
        ]


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[_Rig]:
    clock = _Clock()
    events: list[StallEvent] = []
    monitors = StallDumpMonitors.for_each_loop(
        StallDumpSettings(heartbeat_dir=tmp_path, poll_s=3600.0),
        emit=events.append,
        first_beat_s=_GRACE_S,
        runner_factory=lambda _settings: _Runner(),
        worker_count=1,
        inspector=_Tree(),
        clock_ns=clock,
    )
    monitors.start()
    monitors.child_env()
    monitors.child_started(_CHILD_PID)
    built = _Rig(monitors, clock, events)
    try:
        yield built
    finally:
        monitors.stop()


def _inference_beats(rig: _Rig) -> LoopHeartbeatWriter:
    _, inference, _ = rig.monitors.monitors
    writer = LoopHeartbeatWriter.publish(
        inference.heartbeat_path, pid=_INFERENCE_PID, starttime=3
    )
    writer.beat(rig.clock.now)
    return writer


def test_no_worker_is_missing_before_the_inference_loop_has_beaten(rig: _Rig) -> None:
    rig.poll(_GRACE_S + 30)

    print(f"[first-beat] missing={rig.missing()}")
    assert [role for role, _ in rig.missing()] == ["inference"], (
        "a worker was reported missing before any worker could exist"
    )


def test_a_worker_that_never_beats_is_reported_a_grace_after_the_inference_loop(
    rig: _Rig,
) -> None:
    rig.clock.now = int(10 * _S + 3 * _S)
    writer = _inference_beats(rig)
    try:
        rig.poll(3, writer)
        rig.poll(3 + _GRACE_S - 1, writer)
        before = rig.missing()
        rig.poll(3 + _GRACE_S, writer)
        after = rig.missing()
    finally:
        writer.close()

    print(f"[first-beat] before={before} after={after}")
    assert before == []
    assert after == [("worker-1", _GRACE_S * 1000)]
