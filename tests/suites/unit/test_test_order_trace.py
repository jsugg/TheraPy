"""Exercise the opt-in order trace through real, isolated pytest processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast

_REPO = Path(__file__).resolve().parents[3]
_TESTS = """
import pytest


def test_passes():
    pass


def test_fails():
    assert False, "private failure detail must not enter the trace"


@pytest.fixture
def broken_setup():
    raise RuntimeError("private setup detail must not enter the trace")


def test_setup_error(broken_setup):
    pass


@pytest.mark.skip(reason="private skip detail must not enter the trace")
def test_skips():
    pass
"""


def _run(
    tmp_path: Path, *args: str, source: str = _TESTS
) -> subprocess.CompletedProcess[str]:
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_sample.py").write_text(textwrap.dedent(source), encoding="utf-8")
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "PYTEST_ADDOPTS" and not key.startswith("PYTEST_XDIST_")
    }
    env.update(
        PYTHONPATH=str(_REPO),
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tests.scripts.trace_test_order",
            "-p",
            "no:cacheprovider",
            "-q",
            *args,
            "test_sample.py",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _events(trace: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]


def _assert_session(
    events: list[dict[str, object]], *, role: str, worker_id: str
) -> None:
    assert events[0]["event"] == "session_start"
    assert events[-1]["event"] == "session_finish"
    assert events[-1]["exitstatus"] == 1
    assert datetime.fromisoformat(
        str(events[0]["utc_anchor"])
    ).utcoffset() == timedelta(0)
    clocks = [cast(int, event["monotonic_ns"]) for event in events]
    assert clocks == sorted(clocks)
    assert all(isinstance(value, int) and value > 0 for value in clocks)
    assert {event["role"] for event in events} == {role}
    assert {event["worker_id"] for event in events} == {worker_id}
    assert len({event["pid"] for event in events}) == 1


def test_test_order_trace_records_lifecycle_without_changing_failures(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "trace"
    result = _run(tmp_path, f"--test-order-trace={trace_dir}")

    assert result.returncode == 1, result.stdout + result.stderr
    traces = list(trace_dir.glob("*.jsonl"))
    assert len(traces) == 1
    events = _events(traces[0])
    _assert_session(events, role="controller", worker_id="controller")
    names = ["test_passes", "test_fails", "test_setup_error", "test_skips"]
    nodeids = [f"test_sample.py::{name}" for name in names]
    assert [
        event["nodeid"] for event in events if event["event"] == "test_start"
    ] == nodeids
    assert [
        event["nodeid"] for event in events if event["event"] == "test_finish"
    ] == nodeids
    reports = [event for event in events if event["event"] == "test_report"]
    assert [
        (event["nodeid"], event["phase"], event["outcome"]) for event in reports
    ] == [
        (nodeids[0], "setup", "passed"),
        (nodeids[0], "call", "passed"),
        (nodeids[0], "teardown", "passed"),
        (nodeids[1], "setup", "passed"),
        (nodeids[1], "call", "failed"),
        (nodeids[1], "teardown", "passed"),
        (nodeids[2], "setup", "failed"),
        (nodeids[2], "teardown", "passed"),
        (nodeids[3], "setup", "skipped"),
        (nodeids[3], "teardown", "passed"),
    ]
    for nodeid in nodeids:
        lifecycle = [
            event["event"] for event in events if event.get("nodeid") == nodeid
        ]
        assert lifecycle[0] == "test_start"
        assert lifecycle[-1] == "test_finish"
    assert "private" not in traces[0].read_text(encoding="utf-8")
    assert str(events[0]["pid"]) in traces[0].name


def test_test_order_trace_is_inactive_without_the_option(tmp_path: Path) -> None:
    result = _run(tmp_path, source="def test_passes(): pass\n")

    assert result.returncode == 0, result.stdout + result.stderr
    assert {entry.name for entry in tmp_path.iterdir()} == {
        "pytest.ini",
        "test_sample.py",
    }


def test_test_order_trace_separates_xdist_processes(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    result = _run(
        tmp_path, "-p", "xdist.plugin", "-n", "2", f"--test-order-trace={trace_dir}"
    )

    assert result.returncode == 1, result.stdout + result.stderr
    traces = list(trace_dir.glob("*.jsonl"))
    assert len(traces) == 3
    streams = {_events(trace)[0]["worker_id"]: _events(trace) for trace in traces}
    assert set(streams) == {"controller", "gw0", "gw1"}
    assert len({events[0]["pid"] for events in streams.values()}) == 3
    for worker_id, events in streams.items():
        _assert_session(
            events,
            role="controller" if worker_id == "controller" else "worker",
            worker_id=str(worker_id),
        )
    starts = [
        cast(str, event["nodeid"])
        for worker_id, events in streams.items()
        if worker_id != "controller"
        for event in events
        if event["event"] == "test_start"
    ]
    assert sorted(starts) == sorted(
        f"test_sample.py::{name}"
        for name in ["test_passes", "test_fails", "test_setup_error", "test_skips"]
    )


def test_test_order_trace_io_failure_preserves_the_pytest_exit(tmp_path: Path) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    result = _run(
        tmp_path, f"--test-order-trace={blocked}", source="def test_passes(): pass\n"
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "TEST_ORDER_TRACE_UNAVAILABLE" in result.stderr
    assert blocked.read_text(encoding="utf-8") == "not a directory"
