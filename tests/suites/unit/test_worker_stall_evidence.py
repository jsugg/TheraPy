import asyncio
import os
from pathlib import Path
from typing import Any

import pytest

from tests.utils.worker_stall_evidence import qualifies_worker_dump
from therapy.server import stall_fault as native_fault
from therapy.voice.workers import stall_fault

_START = 8_000_000_000
_END = 11_000_000_000


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, True),
        ({"role": "worker-2"}, False),
        ({"pid": 20}, False),
        ({"outcome": "error"}, False),
        (
            {
                "threads": [
                    {
                        "last_gil_holder": False,
                        "frames": ["held_in_c_sleeping (stall_fault.py:1)"],
                    }
                ]
            },
            False,
        ),
        (
            {
                "threads": [
                    {
                        "last_gil_holder": True,
                        "frames": ["_watch_this_loop (service.py:1)"],
                    }
                ]
            },
            False,
        ),
        ({"frames_attempt": 1}, False),
        (
            {
                "attempts": [
                    {
                        "outcome": "success",
                        "launched_monotonic_ns": _END,
                        "completed_monotonic_ns": _END + 1,
                    }
                ]
            },
            False,
        ),
        ({"stall_started_monotonic_ns": _START + 1}, False),
    ],
)
def test_worker_dump_requires_the_actual_gil_hold(
    change: dict[str, Any], expected: bool
) -> None:
    dump = {
        "event.name": "event_loop.stall_dump",
        "role": "worker-1",
        "pid": 10,
        "outcome": "success",
        "frames_attempt": 0,
        "attempts": [
            {
                "outcome": "success",
                "launched_monotonic_ns": 9_000_000_000,
                "completed_monotonic_ns": 11_500_000_000,
            },
            {
                "outcome": "success",
                "launched_monotonic_ns": 12_000_000_000,
                "completed_monotonic_ns": 12_500_000_000,
            },
        ],
        "threads": [
            {
                "last_gil_holder": True,
                "frames": ["held_in_c_sleeping (stall_fault.py:1)"],
            }
        ],
        "requested_monotonic_ns": 9_000_000_000,
        "stall_started_monotonic_ns": 7_900_000_000,
    } | change
    assert (
        qualifies_worker_dump(
            dump, role="worker-1", pid=10, start_ns=_START, end_ns=_END
        )
        is expected
    )


def test_worker_consumes_only_its_own_fault_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = tmp_path / f"{stall_fault.TRIGGER_PREFIX}{os.getpid()}"
    other = tmp_path / f"{stall_fault.TRIGGER_PREFIX}{os.getpid() + 1}"
    request.touch()
    other.touch()
    events: list[tuple[str, dict[str, object]]] = []
    calls: list[float] = []

    def emit(event: str, **fields: object) -> None:
        events.append((event, fields))

    def native_hold(seconds: float) -> int:
        assert not request.exists()
        calls.append(seconds)
        return 1

    monkeypatch.setattr(stall_fault, "emit_event", emit)
    monkeypatch.setattr(native_fault, "held_in_c_sleeping", native_hold)
    asyncio.run(stall_fault.hold_when_requested(tmp_path, 2))

    assert other.exists()
    assert calls == [stall_fault.HOLD_SECONDS]
    assert [named for named, _ in events] == [stall_fault.HOLD_EVENT] * 2
    assert [fields["outcome"] for _, fields in events] == ["started", "ended"]
    assert all(fields["index"] == 2 for _, fields in events)
    assert all(fields["pid"] == os.getpid() for _, fields in events)
