"""The supervisor's out-of-process stall dump, decision by decision (AC-15).

The monitor is driven one poll at a time against a scripted clock, a scripted
process tree and a scripted dumper, so every decision — when to dump, in which
mode, how often, about which process, within what deadline, and what the
record carries — is pinned without waiting on a real stall.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from therapy.observability import stall_dump, stall_evidence
from therapy.observability.loop_heartbeat import (
    HEARTBEAT_PATH_ENV,
    INFERENCE_LOOP,
    SERVER_LOOP,
    LoopHeartbeatReader,
    LoopHeartbeatWriter,
)
from therapy.observability.stall_dump import (
    CANARY_EVENT,
    INVALID_BEAT_EVENT,
    MISSING_BEAT_EVENT,
    STALL_DUMP_EVENT,
    UNACKNOWLEDGED_EVENT,
    UNAVAILABLE_EVENT,
    UNREADABLE_BEAT_EVENT,
    DumpMode,
    DumpOutcome,
    StallDumpMonitor,
    StallDumpMonitors,
    StallDumpSettings,
    StallEvent,
    SupervisorChannel,
    ThreadStack,
    TracerDeclaration,
    bounded_threads,
    declare_stall_dumper,
    parse_dump,
)
from therapy.observability.stall_evidence import GuestPulse, read_guest_pulse

pytestmark = pytest.mark.unit

_DUMPER_PID = 900
_CHILD_PID = 20
_SERVER_PID = 30
_STARTTIME = 777
_S = 1_000_000_000
_MS = 1_000_000
_SEQ_AT = 24
_DECLARED = 1


def _thread(
    thread_id: int, *, holder: bool = False, frames: int = 3, label: str = "f"
) -> ThreadStack:
    return ThreadStack(
        thread_id=thread_id,
        os_thread_id=thread_id + 1,
        name=f"t{thread_id}",
        active=holder,
        last_gil_holder=holder,
        frames=tuple(f"{label}{index} (x.py:{index + 1})" for index in range(frames)),
    )


_HOLDER = _thread(1, holder=True, label="held_in_c_sleeping")
_IDLE = _thread(2)


class _Clock:
    def __init__(self) -> None:
        self.now = 10 * _S

    def __call__(self) -> int:
        return self.now


class _Tree:
    def __init__(self) -> None:
        self.starttimes: dict[int, int] = {_SERVER_PID: _STARTTIME, _CHILD_PID: 1}
        self.parents: dict[int, int] = {_SERVER_PID: _CHILD_PID, _CHILD_PID: 10}

    def starttime(self, pid: int) -> int | None:
        return self.starttimes.get(pid)

    def parent(self, pid: int) -> int | None:
        return self.parents.get(pid)


class _Runner:
    """A dumper that takes `costs[mode]` of the scripted clock per attempt and,
    like the real one, never runs past the deadline it is given."""

    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.pid = _DUMPER_PID
        self.calls: list[tuple[int, DumpMode]] = []
        self.costs: dict[DumpMode, int] = {"nonblocking": 0, "locked": 0, "native": 0}
        self.outcomes: dict[DumpMode, DumpOutcome] = {
            "nonblocking": DumpOutcome(threads=(_IDLE, _HOLDER)),
            "locked": DumpOutcome(threads=(_HOLDER, _IDLE)),
            "native": DumpOutcome(threads=(_HOLDER, _IDLE)),
        }
        self.closed = False
        #: Runs inside each call, before the dump "happens": a test's way to
        #: act while a dump is in flight.
        self.before_dump: Callable[[DumpMode], None] | None = None

    def dump(
        self,
        pid: int,
        *,
        mode: DumpMode,
        deadline_ns: int,
        cancel: threading.Event | None = None,
    ) -> DumpOutcome:
        self.calls.append((pid, mode))
        launched = self.clock.now
        if self.before_dump is not None:
            self.before_dump(mode)
        if cancel is not None and cancel.is_set():
            return DumpOutcome(
                error_type="Cancelled", launched_ns=launched, completed_ns=launched
            )
        if launched + self.costs[mode] > deadline_ns:
            self.clock.now = deadline_ns
            return DumpOutcome(
                error_type="TimeoutExpired",
                launched_ns=launched,
                completed_ns=deadline_ns,
            )
        self.clock.now += self.costs[mode]
        scripted = self.outcomes[mode]
        return DumpOutcome(
            threads=scripted.threads,
            error_type=scripted.error_type,
            stderr=scripted.stderr,
            launched_ns=launched,
            completed_ns=self.clock.now,
            cpu_ms=scripted.cpu_ms,
        )

    def close(self) -> None:
        self.closed = True


class _Deferred:
    """An executor that holds every job until the test runs it."""

    def __init__(self) -> None:
        self.jobs: list[Callable[[], None]] = []

    def __call__(self, job: Callable[[], None]) -> None:
        self.jobs.append(job)

    def run_all(self) -> None:
        jobs, self.jobs = self.jobs, []
        for job in jobs:
            job()


def _inline(job: Callable[[], None]) -> None:
    job()


class _Rig:
    """One monitor, its child, and the server's side of the channel.

    Jobs run inline by default, so each poll's dumps finish before it returns;
    a `_Deferred` executor lets a test act while they are still in flight.
    """

    def __init__(
        self,
        tmp_path: Path,
        *,
        max_dumps_per_episode: int = 5,
        poll_s: float = 3600.0,
        native_cpu_budget_s: float = 10.0,
        native_cpu_share: float = 0.1,
        executor: Callable[[Callable[[], None]], None] = _inline,
    ) -> None:
        self.clock = _Clock()
        self.tree = _Tree()
        self.runner = _Runner(self.clock)
        self.events: list[StallEvent] = []
        self.monitor = StallDumpMonitor(
            StallDumpSettings(
                heartbeat_dir=tmp_path,
                # The watching thread never polls on its own when `poll_s` is
                # an hour; the test calls `poll_once` itself.
                poll_s=poll_s,
                max_dumps_per_episode=max_dumps_per_episode,
                native_cpu_budget_s=native_cpu_budget_s,
                native_cpu_share=native_cpu_share,
            ),
            emit=self.events.append,
            first_beat_s=5.0,
            runner_factory=lambda _settings: self.runner,
            inspector=self.tree,
            clock_ns=self.clock,
            executor=executor,
        )
        self.monitor.start()
        self.env = self.monitor.child_env()
        self.monitor.child_started(_CHILD_PID)
        self.writer = LoopHeartbeatWriter(
            Path(self.env[HEARTBEAT_PATH_ENV]), pid=_SERVER_PID, starttime=_STARTTIME
        )

    def beat(self) -> int:
        self.writer.beat(self.clock.now)
        return self.clock.now

    def acknowledge(self) -> None:
        """What the server's channel does once it has declared the dumper."""
        requested = self.writer.requested_tracer()
        assert requested is not None
        self.writer.acknowledge_tracer(requested, _DECLARED)

    def at(self, offset_ns: int, since: int) -> None:
        self.clock.now = since + offset_ns
        self.monitor.poll_once()

    def named(self, name: str) -> list[StallEvent]:
        return [event for event in self.events if event.name == name]

    def close(self) -> None:
        self.writer.close()
        self.monitor.stop()


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[_Rig]:
    created = _Rig(tmp_path)
    yield created
    created.close()


def _settled(rig: _Rig) -> int:
    """A validated server, its dumper declared and proven; returns its beat."""
    rig.acknowledge()
    beat = rig.beat()
    rig.monitor.poll_once()
    assert [event.name for event in rig.events] == [CANARY_EVENT]
    rig.events.clear()
    rig.runner.calls.clear()
    return beat


def _attempted(event: StallEvent) -> list[tuple[object, object]]:
    """Each attempt's (mode, outcome), in the order they were made."""
    attempts = cast("list[dict[str, object]]", event.fields["attempts"])
    return [(attempt["mode"], attempt["outcome"]) for attempt in attempts]


# --- server side -----------------------------------------------------------------


@pytest.mark.parametrize("pid", [1, 0, -4])
def test_the_tracer_is_never_pid_1_or_nonsense(pid: int) -> None:
    assert declare_stall_dumper(pid) == TracerDeclaration("refused", "InvalidPid")


class _Ancestry:
    def starttime(self, pid: int) -> int | None:
        return 1

    def parent(self, pid: int) -> int | None:
        return {500: 1}.get(pid, 500)


def test_the_tracer_is_never_an_ancestor_of_the_server() -> None:
    assert declare_stall_dumper(500, inspector=_Ancestry()) == TracerDeclaration(
        "refused", "TracerIsAncestor"
    )


class _Orphan:
    def starttime(self, pid: int) -> int | None:
        return None

    def parent(self, pid: int) -> int | None:
        return None


def test_off_linux_the_declaration_is_unsupported_not_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stall_dump.sys, "platform", "darwin")

    assert declare_stall_dumper(500, inspector=_Orphan()) == TracerDeclaration(
        "unsupported", "NotLinux"
    )


def test_the_server_declares_each_dumper_the_supervisor_names_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replaced dumper's new pid reaches the running server and is declared."""
    monkeypatch.setattr(stall_dump.sys, "platform", "darwin")
    reader = LoopHeartbeatReader(tmp_path / "heartbeat")
    reader.recreate()
    writer = LoopHeartbeatWriter(reader.path, pid=_SERVER_PID, starttime=_STARTTIME)
    declared: list[tuple[int, TracerDeclaration]] = []
    channel = SupervisorChannel(
        writer, lambda pid, outcome: declared.append((pid, outcome)), _Orphan()
    )
    try:
        reader.request_tracer(900)
        channel.beat(1 * _S)
        channel.beat(2 * _S)
        reader.request_tracer(901)
        channel.beat(3 * _S)
        record = reader.read()
    finally:
        channel.close()
        reader.remove()

    unsupported = TracerDeclaration("unsupported", "NotLinux")
    assert declared == [(900, unsupported), (901, unsupported)]
    assert record is not None
    assert (record.beat_ns, record.declared_tracer_pid, record.declaration_outcome) == (
        3 * _S,
        901,
        2,
    )


# --- py-spy output ---------------------------------------------------------------


def test_a_py_spy_dump_is_read_into_labelled_frames() -> None:
    document: list[dict[str, object]] = [
        {
            "pid": 30,
            "thread_id": 140,
            "thread_name": "MainThread",
            "os_thread_id": 30,
            "active": True,
            "owns_gil": True,
            "frames": [
                {
                    "name": "held_in_c_sleeping",
                    "filename": "/app/src/therapy/server/stall_fault.py",
                    "short_filename": "therapy/server/stall_fault.py",
                    "line": 62,
                    "module": None,
                    "locals": None,
                    "is_entry": True,
                },
                {"name": "usleep", "filename": "libc.so.6", "line": 0},
            ],
        },
        {"thread_id": 141, "frames": [], "owns_gil": False, "thread_name": "x" * 500},
    ]

    threads = parse_dump(json.dumps(document))

    assert threads == (
        ThreadStack(
            thread_id=140,
            os_thread_id=30,
            name="MainThread",
            active=True,
            last_gil_holder=True,
            frames=(
                "held_in_c_sleeping (therapy/server/stall_fault.py:62)",
                "usleep (libc.so.6)",
            ),
        ),
        ThreadStack(
            thread_id=141,
            os_thread_id=None,
            name="x" * 64,
            active=False,
            last_gil_holder=False,
            frames=(),
        ),
    )


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "Process 30: python",
        '{"thread_id": 1}',
        '[{"frames": []}]',
        '[{"thread_id": 1, "frames": [3]}]',
    ],
)
def test_anything_but_a_py_spy_json_dump_is_refused(stdout: str) -> None:
    with pytest.raises(ValueError, match="py-spy"):
        parse_dump(stdout)


def test_the_gil_holder_leads_and_keeps_the_deepest_stack() -> None:
    threads = [_thread(2, frames=20), _thread(1, holder=True, frames=100)]

    entries, truncated = bounded_threads(threads)

    assert [entry["thread_id"] for entry in entries] == [1, 2]
    assert entries[0]["last_gil_holder"] is True
    assert len(cast("list[str]", entries[0]["frames"])) == 64
    assert len(cast("list[str]", entries[1]["frames"])) == 8
    assert entries[1]["frames_total"] == 20
    assert truncated


def test_a_small_dump_is_reported_whole() -> None:
    entries, truncated = bounded_threads([_HOLDER, _IDLE])

    assert [len(cast("list[str]", entry["frames"])) for entry in entries] == [3, 3]
    assert not truncated


def test_a_huge_dump_stays_under_its_budget_and_keeps_the_holder() -> None:
    wide = "x" * 250
    threads = [_thread(1, holder=True, frames=64, label=wide)] + [
        _thread(index, frames=8, label=wide) for index in range(2, 200)
    ]

    entries, truncated = bounded_threads(threads, 20_000)

    assert truncated
    assert len(json.dumps(entries).encode()) <= 20_000
    assert entries[0]["thread_id"] == 1
    assert entries[0]["frames"]


# --- settings ----------------------------------------------------------------------


def test_the_supervisor_dumps_by_default_and_can_be_switched_off() -> None:
    assert StallDumpSettings.from_env({}) == StallDumpSettings()
    assert StallDumpSettings.from_env({"THERAPY_STALL_DUMP": "0"}) is None


def test_settings_are_read_from_the_environment(tmp_path: Path) -> None:
    settings = StallDumpSettings.from_env(
        {
            "THERAPY_STALL_DUMP_AFTER_S": "0.5",
            "THERAPY_STALL_DUMP_NATIVE_AFTER_S": "2",
            "THERAPY_STALL_DUMP_EVERY_S": "4",
            "THERAPY_STALL_DUMP_MAX": "3",
            "THERAPY_STALL_DUMP_TIMEOUT_S": "6",
            "THERAPY_STALL_DUMP_RESTART_BUDGET_S": "2.5",
            "THERAPY_STALL_DUMP_POLL_S": "0.1",
            "THERAPY_LOOP_HEARTBEAT_DIR": str(tmp_path),
        }
    )

    assert settings == StallDumpSettings(
        dump_after_s=0.5,
        native_after_s=2.0,
        repeat_every_s=4.0,
        max_dumps_per_episode=3,
        dump_timeout_s=6.0,
        restart_budget_s=2.5,
        poll_s=0.1,
        heartbeat_dir=tmp_path,
    )


@pytest.mark.parametrize(
    ("environ", "reason"),
    [
        ({"THERAPY_STALL_DUMP_AFTER_S": "soon"}, "must be a float"),
        ({"THERAPY_STALL_DUMP_MAX": "0"}, "at least one dump"),
        (
            {
                "THERAPY_STALL_DUMP_AFTER_S": "4",
                "THERAPY_STALL_DUMP_NATIVE_AFTER_S": "3",
            },
            "native dump cannot come before",
        ),
        ({"THERAPY_STALL_DUMP_POLL_S": "0"}, "poll interval"),
        ({"THERAPY_STALL_DUMP_RESTART_BUDGET_S": "5.5"}, "restart dump budget"),
    ],
)
def test_nonsense_settings_are_refused(environ: dict[str, str], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        StallDumpSettings.from_env(environ)


def test_the_effective_threshold_is_the_threshold_plus_one_poll() -> None:
    assert StallDumpSettings().effective_threshold_s == 1.25


# --- the monitor -------------------------------------------------------------------


def test_the_child_is_told_the_channel_and_the_channel_names_the_dumper(
    rig: _Rig,
) -> None:
    assert rig.env == {HEARTBEAT_PATH_ENV: str(rig.monitor.heartbeat_path)}
    assert rig.writer.requested_tracer() == _DUMPER_PID


def test_a_server_that_never_beats_is_an_error_not_silence(rig: _Rig) -> None:
    started = rig.clock.now
    rig.at(4 * _S, started)
    assert rig.events == []

    rig.at(5 * _S, started)
    rig.at(9 * _S, started)

    assert [(event.name, event.error_type) for event in rig.events] == [
        (MISSING_BEAT_EVENT, "NoFirstBeat")
    ]
    assert rig.runner.calls == []


@pytest.mark.parametrize(
    ("breakage", "problem"),
    [("reused", "PidReused"), ("stranger", "NotDescendant"), ("gone", "ProcessGone")],
)
def test_a_heartbeat_from_the_wrong_process_is_never_dumped(
    rig: _Rig, breakage: str, problem: str
) -> None:
    if breakage == "reused":
        rig.tree.starttimes[_SERVER_PID] = _STARTTIME + 1
    elif breakage == "stranger":
        rig.tree.parents[_SERVER_PID] = 10
    else:
        del rig.tree.starttimes[_SERVER_PID]
    rig.acknowledge()
    beat = rig.beat()

    rig.at(0, beat)
    rig.at(30 * _S, beat)

    assert [(event.name, event.error_type) for event in rig.events] == [
        (INVALID_BEAT_EVENT, problem)
    ]
    assert rig.runner.calls == []


def test_the_canary_waits_for_the_server_to_declare_the_dumper(rig: _Rig) -> None:
    beat = rig.beat()
    rig.at(0, beat)
    assert rig.runner.calls == []

    rig.acknowledge()
    rig.at(100 * _MS, rig.beat())
    rig.at(200 * _MS, rig.beat())

    # Locked: it proves ptrace attach as well as the memory read, the superset
    # the native dump and every fallback rely on, and it cannot race a boot.
    assert rig.runner.calls == [(_SERVER_PID, "locked")]
    (canary,) = rig.events
    assert (canary.name, canary.outcome) == (CANARY_EVENT, "success")
    assert canary.fields["pid"] == _SERVER_PID
    assert canary.fields["tracer_pid"] == _DUMPER_PID
    assert canary.fields["tracer_declaration"] == "declared"
    assert canary.fields["mode"] == "locked"
    assert canary.fields["frames_attempt"] == 0
    assert canary.fields["threads_total"] == 2


def test_a_dumper_the_server_never_declares_is_reported(rig: _Rig) -> None:
    first = rig.beat()
    rig.at(0, first)
    for seconds in (1, 3):
        # A loop beating on time: only the missing declaration is wrong.
        rig.clock.now = first + seconds * _S
        rig.at(0, rig.beat())

    assert [(event.name, event.error_type) for event in rig.events] == [
        (UNACKNOWLEDGED_EVENT, "TracerNotDeclared")
    ]
    assert rig.runner.calls == []


def test_a_replaced_dumper_is_named_to_the_server_and_proven_again(rig: _Rig) -> None:
    _settled(rig)
    rig.runner.pid = 901  # the helper was replaced

    rig.at(100 * _MS, rig.beat())
    assert rig.writer.requested_tracer() == 901
    assert rig.runner.calls == [], "no canary before the server declared the new pid"

    rig.acknowledge()
    rig.at(200 * _MS, rig.beat())

    (canary,) = rig.named(CANARY_EVENT)
    assert canary.fields["tracer_pid"] == 901
    assert rig.runner.calls == [(_SERVER_PID, "locked")]


def test_a_canary_that_cannot_read_the_server_says_why(rig: _Rig) -> None:
    rig.runner.outcomes["locked"] = DumpOutcome(
        error_type="PySpyFailed", stderr="Permission Denied"
    )
    rig.acknowledge()
    rig.at(0, rig.beat())

    (canary,) = rig.events
    assert (canary.name, canary.outcome, canary.error_type) == (
        CANARY_EVENT,
        "error",
        "PySpyFailed",
    )
    (attempt,) = cast("list[dict[str, object]]", canary.fields["attempts"])
    assert attempt["stderr"] == "Permission Denied"
    assert canary.fields["frames_attempt"] is None


def test_a_stall_is_dumped_without_pausing_once_it_reaches_the_threshold(
    rig: _Rig,
) -> None:
    beat = _settled(rig)
    rig.runner.costs["nonblocking"] = 40 * _MS

    rig.at(900 * _MS, beat)
    assert rig.events == []

    rig.at(1 * _S, beat)

    assert rig.runner.calls == [(_SERVER_PID, "nonblocking")]
    (dump,) = rig.events
    assert (dump.name, dump.outcome, dump.severity) == (
        STALL_DUMP_EVENT,
        "success",
        "WARNING",
    )
    assert dump.duration_ms == 40.0
    assert dump.fields["reason"] == "threshold"
    assert (dump.fields["requested_mode"], dump.fields["mode"]) == (
        "nonblocking",
        "nonblocking",
    )
    assert dump.fields["frames_attempt"] == 0
    assert dump.fields["pid"] == _SERVER_PID
    assert dump.fields["stall_started_monotonic_ns"] == beat
    assert dump.fields["requested_monotonic_ns"] == beat + _S
    assert dump.fields["launched_monotonic_ns"] == beat + _S
    assert dump.fields["completed_monotonic_ns"] == beat + _S + 40 * _MS
    assert dump.fields["stalled_for_ms"] == 1000.0
    assert dump.fields["threshold_crossed_monotonic_ns"] == beat + _S
    assert dump.fields["evidence"] == "valid"
    assert dump.fields["last_stale_seen_monotonic_ns"] == beat + _S + 40 * _MS
    assert dump.fields["loop_idle_in_sample"] is None
    threads = cast("list[dict[str, object]]", dump.fields["threads"])
    assert threads[0] == {
        "thread_id": 1,
        "os_thread_id": 2,
        "name": "t1",
        "active": True,
        "last_gil_holder": True,
        "frames": list(_HOLDER.frames),
        "frames_total": 3,
    }


def test_a_stall_shorter_than_threshold_plus_poll_can_fall_between_polls(
    tmp_path: Path,
) -> None:
    """The documented blind phase: 1.05 s, starting just after a poll."""
    rig = _Rig(tmp_path, poll_s=0.25)
    try:
        beat = _settled(rig)
        # Polls at +0.24 s and +0.99 s see under a second; the loop beats again
        # at +1.05 s, before the poll at +1.24 s.
        rig.at(240 * _MS, beat)
        rig.at(990 * _MS, beat)
        rig.clock.now = beat + 1050 * _MS
        recovered = rig.beat()
        rig.at(190 * _MS, recovered)
    finally:
        rig.close()

    assert rig.named(STALL_DUMP_EVENT) == []


@pytest.mark.parametrize("phase_ms", [0, 60, 125, 190, 249])
def test_a_stall_of_threshold_plus_poll_is_dumped_whatever_the_phase(
    tmp_path: Path, phase_ms: int
) -> None:
    rig = _Rig(tmp_path, poll_s=0.25)
    try:
        beat = _settled(rig)
        hold_ns = int(StallDumpSettings().effective_threshold_s * _S)
        poll_ns = 250 * _MS
        offset = phase_ms * _MS
        while offset <= hold_ns:
            rig.at(offset, beat)
            offset += poll_ns
    finally:
        rig.close()

    assert [event.fields["reason"] for event in rig.named(STALL_DUMP_EVENT)] == [
        "threshold"
    ]


def test_a_long_stall_gets_one_native_dump_then_capped_repeats(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, max_dumps_per_episode=4)
    try:
        beat = _settled(rig)
        for seconds in (1, 2, 3, 4, 12, 13, 22, 32, 42):
            rig.at(seconds * _S, beat)
    finally:
        rig.close()

    assert [event.fields["reason"] for event in rig.events] == [
        "threshold",
        "native",
        "repeat",
        "repeat",
    ]
    assert rig.runner.calls == [
        (_SERVER_PID, "nonblocking"),
        (_SERVER_PID, "native"),
        (_SERVER_PID, "nonblocking"),
        (_SERVER_PID, "nonblocking"),
    ]
    assert [event.fields["launched_monotonic_ns"] for event in rig.events] == [
        beat + _S,
        beat + 3 * _S,
        beat + 13 * _S,
        beat + 32 * _S,
    ]


def test_a_raced_nonblocking_read_falls_back_to_one_locked_dump(rig: _Rig) -> None:
    rig.runner.outcomes["nonblocking"] = DumpOutcome(
        error_type="PySpyFailed", stderr="Failed to copy PyCodeObject"
    )
    rig.runner.costs["nonblocking"] = 30 * _MS
    rig.runner.costs["locked"] = 50 * _MS
    beat = _settled(rig)

    rig.at(1 * _S, beat)

    assert rig.runner.calls == [(_SERVER_PID, "nonblocking"), (_SERVER_PID, "locked")]
    (dump,) = rig.events
    assert (dump.outcome, dump.error_type, dump.severity) == (
        "success",
        None,
        "WARNING",
    )
    assert (dump.fields["requested_mode"], dump.fields["mode"]) == (
        "nonblocking",
        "locked",
    )
    assert dump.fields["frames_attempt"] == 1
    assert dump.fields["attempts"] == [
        {
            "mode": "nonblocking",
            "outcome": "error",
            "error_type": "PySpyFailed",
            "launched_monotonic_ns": beat + _S,
            "completed_monotonic_ns": beat + _S + 30 * _MS,
            "stderr": "Failed to copy PyCodeObject",
        },
        {
            "mode": "locked",
            "outcome": "success",
            "error_type": None,
            "launched_monotonic_ns": beat + _S + 30 * _MS,
            "completed_monotonic_ns": beat + _S + 80 * _MS,
        },
    ]
    # Judged by the attempt whose frames these are, not by the first request.
    assert dump.fields["launched_monotonic_ns"] == beat + _S + 30 * _MS
    assert dump.fields["stalled_for_ms"] == 1030.0
    assert dump.fields["threads_total"] == 2


def test_a_failed_native_dump_falls_back_without_pausing_first(rig: _Rig) -> None:
    rig.runner.outcomes["native"] = DumpOutcome(
        error_type="TimeoutExpired", stderr="slow"
    )
    beat = _settled(rig)

    rig.at(1 * _S, beat)
    rig.at(3 * _S, beat)

    native = rig.events[1]
    assert rig.runner.calls[1:] == [
        (_SERVER_PID, "native"),
        (_SERVER_PID, "nonblocking"),
    ]
    assert (native.fields["requested_mode"], native.fields["mode"]) == (
        "native",
        "nonblocking",
    )
    assert native.outcome == "success"
    assert _attempted(native) == [("native", "timeout"), ("nonblocking", "success")]


def test_a_dump_every_mode_failed_is_an_error_naming_the_last_reason(
    rig: _Rig,
) -> None:
    rig.runner.outcomes["nonblocking"] = DumpOutcome(error_type="PySpyFailed")
    rig.runner.outcomes["locked"] = DumpOutcome(error_type="UnreadableDump")
    beat = _settled(rig)

    rig.at(1 * _S, beat)

    (dump,) = rig.events
    assert (dump.outcome, dump.error_type, dump.severity) == (
        "error",
        "UnreadableDump",
        "ERROR",
    )
    assert dump.fields["mode"] == "locked"
    assert dump.fields["frames_attempt"] is None
    assert dump.fields["threads"] == []


def test_a_beat_ends_the_episode_and_the_next_stall_starts_a_new_one(
    rig: _Rig,
) -> None:
    first = _settled(rig)
    rig.at(1 * _S, first)

    rig.clock.now = first + 2 * _S
    second = rig.beat()
    rig.at(500 * _MS, second)
    rig.at(1 * _S, second)

    assert [
        (event.fields["reason"], event.fields["stall_started_monotonic_ns"])
        for event in rig.events
    ] == [("threshold", first), ("threshold", second)]


def test_a_server_that_died_since_validation_is_not_dumped(rig: _Rig) -> None:
    beat = _settled(rig)
    del rig.tree.starttimes[_SERVER_PID]

    rig.at(1 * _S, beat)

    assert rig.runner.calls == []
    (dump,) = rig.events
    assert (dump.name, dump.outcome, dump.error_type) == (
        STALL_DUMP_EVENT,
        "error",
        "ProcessGone",
    )


def test_a_hang_restart_takes_one_native_dump_and_says_how_stale_the_beat_was(
    rig: _Rig,
) -> None:
    beat = _settled(rig)
    rig.clock.now = beat + 40 * _S

    rig.monitor.dump_before_restart()

    assert rig.runner.calls == [(_SERVER_PID, "native")]
    (dump,) = rig.events
    assert dump.fields["reason"] == "before_restart"
    assert dump.fields["mode"] == "native"
    assert dump.fields["heartbeat_age_ms"] == 40_000.0
    assert dump.fields["heartbeat_fresh"] is False


def test_a_hang_restart_never_waits_on_diagnostics_past_its_budget(rig: _Rig) -> None:
    """Every mode would run long; the whole chain still ends inside 5 s."""
    beat = _settled(rig)
    rig.runner.outcomes["native"] = DumpOutcome(error_type="PySpyFailed")
    modes: tuple[DumpMode, ...] = ("native", "nonblocking", "locked")
    for mode in modes:
        rig.runner.costs[mode] = 4 * _S
    rig.clock.now = started = beat + 40 * _S

    rig.monitor.dump_before_restart()

    assert rig.clock.now - started <= 5 * _S
    (dump,) = rig.events
    assert (dump.outcome, dump.error_type) == ("timeout", "DeadlineExceeded")
    assert _attempted(dump) == [
        ("native", "error"),
        ("nonblocking", "timeout"),
        ("locked", "timeout"),
    ]


def test_a_hang_restart_with_a_fresh_beat_says_the_loop_was_running(
    rig: _Rig,
) -> None:
    beat = _settled(rig)
    rig.clock.now = beat + 100 * _MS

    rig.monitor.dump_before_restart()

    (dump,) = rig.events
    assert dump.fields["heartbeat_fresh"] is True


def test_a_hang_restart_without_a_validated_heartbeat_is_reported(rig: _Rig) -> None:
    rig.monitor.dump_before_restart()

    assert rig.runner.calls == []
    (dump,) = rig.events
    assert (dump.name, dump.outcome, dump.error_type) == (
        STALL_DUMP_EVENT,
        "error",
        "NoValidatedHeartbeat",
    )
    assert dump.fields == {"reason": "before_restart"}


def test_a_stopped_child_is_not_watched(rig: _Rig) -> None:
    beat = _settled(rig)
    rig.monitor.child_stopped()

    rig.at(30 * _S, beat)

    assert rig.events == []
    assert rig.runner.calls == []


def test_stopping_the_monitor_retires_the_dumper_and_the_channel(
    tmp_path: Path,
) -> None:
    rig = _Rig(tmp_path)
    path = rig.monitor.heartbeat_path

    rig.close()

    assert rig.runner.closed
    assert not path.exists()


def test_a_beat_stuck_mid_write_is_aged_not_mistaken_for_no_heartbeat(
    rig: _Rig,
) -> None:
    """A writer frozen between its two sequence stores is a stall, not silence.

    The loop thread can lose the GIL right after making the sequence odd; the
    record is then unreadable for as long as the stall lasts, and the last
    consistent beat is still the right age to judge it by.
    """
    beat = _settled(rig)
    path = rig.monitor.heartbeat_path
    with path.open("r+b") as handle, mmap.mmap(handle.fileno(), 0) as raw:
        (seq,) = struct.unpack_from("<Q", raw, _SEQ_AT)
        struct.pack_into("<Q", raw, _SEQ_AT, seq + 1)

    rig.at(1 * _S, beat)
    rig.at(6 * _S, beat)

    names = [event.name for event in rig.events]
    assert MISSING_BEAT_EVENT not in names
    dumps = rig.named(STALL_DUMP_EVENT)
    assert dumps, f"a stalled writer was not dumped: {names}"
    assert dumps[0].fields["stall_started_monotonic_ns"] == beat
    # Its writer is the loop thread, frozen inside the write: the stall is
    # still open, so the dump is evidence of it.
    assert dumps[0].outcome == "success"
    (unreadable,) = rig.named(UNREADABLE_BEAT_EVENT)
    assert unreadable.error_type == "BeatMidWrite"


def test_the_emitted_record_never_exceeds_the_size_cap(
    rig: _Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    """The cap holds for the line written, every string in it bounded."""
    from scripts.watchdog import log_stall_event

    huge = "n" * 40_000
    rig.runner.outcomes["nonblocking"] = DumpOutcome(
        error_type="PySpyFailed", stderr=huge
    )
    rig.runner.outcomes["locked"] = DumpOutcome(
        threads=tuple(
            ThreadStack(
                thread_id=index,
                os_thread_id=index,
                name=huge,
                active=False,
                last_gil_holder=index == 0,
                frames=tuple(f"{huge}{frame}" for frame in range(70)),
            )
            for index in range(80)
        )
    )
    beat = _settled(rig)
    rig.at(1 * _S, beat)

    (dump,) = rig.named(STALL_DUMP_EVENT)
    log_stall_event(dump)
    line = capsys.readouterr().out.strip()
    assert len(line.encode()) <= 32 * 1024, f"{len(line.encode())} bytes"
    record = json.loads(line)
    assert record["truncated"] is True
    assert record["threads"][0]["last_gil_holder"] is True


# --- G4: concurrency, recovery, and the evidence rule ------------------------------


def test_a_threshold_dump_is_requested_on_the_poll_that_crosses_the_threshold(
    rig: _Rig,
) -> None:
    beat = _settled(rig)

    rig.at(1010 * _MS, beat)

    (dump,) = rig.named(STALL_DUMP_EVENT)
    assert (
        dump.fields["requested_monotonic_ns"]
        == dump.fields["threshold_crossed_monotonic_ns"]
        == beat + 1010 * _MS
    )


def test_a_dump_still_running_when_its_episode_recovers_is_cancelled_and_stale(
    tmp_path: Path,
) -> None:
    deferred = _Deferred()
    rig = _Rig(tmp_path, executor=deferred)
    try:
        rig.acknowledge()
        beat = rig.beat()
        rig.monitor.poll_once()
        deferred.run_all()  # the canary
        rig.events.clear()
        rig.runner.calls.clear()

        rig.at(3 * _S, beat)  # threshold dump, still in flight
        rig.clock.now = beat + 3100 * _MS
        rig.at(0, rig.beat())  # the loop beats again: the episode is over
        deferred.run_all()
    finally:
        rig.close()

    (dump,) = rig.named(STALL_DUMP_EVENT)
    assert (dump.outcome, dump.error_type) == ("stale", "CancelledOnRecovery")
    assert dump.fields["evidence"] == "cancelled"
    assert dump.fields["threads"] == []
    assert dump.fields["frames_attempt"] is None


def test_a_dump_that_completes_after_the_loop_beat_again_is_stale(rig: _Rig) -> None:
    """py-spy has no capture time: a dump that ends after recovery may be of it."""
    beat = _settled(rig)

    def the_loop_recovers(_mode: DumpMode) -> None:
        rig.clock.now += 10 * _MS
        rig.writer.beat(rig.clock.now)

    rig.runner.before_dump = the_loop_recovers
    rig.at(1 * _S, beat)

    (dump,) = rig.named(STALL_DUMP_EVENT)
    assert (dump.outcome, dump.error_type) == ("stale", "PostRecoveryPossible")
    assert dump.fields["evidence"] == "post_recovery_possible"
    assert dump.fields["last_stale_seen_monotonic_ns"] is None
    assert dump.fields["threads"] == []
    assert dump.fields["threads_total"] == 2


def test_a_dump_of_a_loop_sitting_in_its_own_poll_is_flagged(rig: _Rig) -> None:
    idle_loop = ThreadStack(
        thread_id=1,
        os_thread_id=_SERVER_PID,
        name="MainThread",
        active=False,
        last_gil_holder=True,
        frames=("select (selectors.py:468)", "_run_once (asyncio/base_events.py:1949)"),
    )
    rig.runner.outcomes["nonblocking"] = DumpOutcome(threads=(idle_loop,))
    beat = _settled(rig)

    rig.at(1 * _S, beat)

    (dump,) = rig.named(STALL_DUMP_EVENT)
    assert dump.fields["loop_idle_in_sample"] is True


def test_a_pausing_dump_that_finds_another_attached_is_busy_then_retried(
    rig: _Rig,
) -> None:
    """The kernel allows one tracer: a locked fallback takes its turn, and says so."""
    rig.runner.outcomes["nonblocking"] = DumpOutcome(error_type="PySpyFailed")
    beat = _settled(rig)
    holder = threading.Event()

    def another_pausing_dump_holds_the_turn() -> None:
        rig.monitor._pausing.acquire()  # pyright: ignore[reportPrivateUsage]
        holder.set()

    releaser = threading.Thread(target=another_pausing_dump_holds_the_turn)
    releaser.start()
    releaser.join()
    assert holder.is_set()
    threading.Timer(
        0.1,
        rig.monitor._pausing.release,  # pyright: ignore[reportPrivateUsage]
    ).start()

    rig.at(1 * _S, beat)

    (dump,) = rig.named(STALL_DUMP_EVENT)
    assert dump.outcome == "success"
    assert _attempted(dump) == [
        ("nonblocking", "error"),
        ("locked", "busy"),
        ("locked", "success"),
    ]
    assert dump.fields["frames_attempt"] == 2


def test_py_spy_refused_by_another_tracer_is_busy_and_retried_once(rig: _Rig) -> None:
    refused = DumpOutcome(
        error_type="PySpyFailed", stderr="Error: Failed to suspend process"
    )
    calls: list[DumpMode] = []

    def refuse_the_first_attach(mode: DumpMode) -> None:
        calls.append(mode)
        rig.runner.outcomes["locked"] = (
            refused if calls.count("locked") == 1 else DumpOutcome(threads=(_HOLDER,))
        )

    rig.acknowledge()
    rig.runner.before_dump = refuse_the_first_attach
    rig.at(0, rig.beat())

    (canary,) = rig.named(CANARY_EVENT)
    assert canary.outcome == "success"
    assert _attempted(canary) == [("locked", "busy"), ("locked", "success")]


def test_the_canary_waits_out_a_native_dump_instead_of_failing(tmp_path: Path) -> None:
    rig = _Rig(tmp_path)
    try:
        rig.acknowledge()
        rig.monitor._pausing.acquire()  # pyright: ignore[reportPrivateUsage]
        threading.Timer(
            0.1,
            rig.monitor._pausing.release,  # pyright: ignore[reportPrivateUsage]
        ).start()
        rig.at(0, rig.beat())
    finally:
        rig.close()

    (canary,) = rig.named(CANARY_EVENT)
    assert canary.outcome == "success"
    assert _attempted(canary) == [("locked", "busy"), ("locked", "success")]


def test_native_dumps_are_budgeted_by_the_cpu_they_cost(tmp_path: Path) -> None:
    """A native that burned more than the budget holds the next one off until
    the share refills it; one that burned next to nothing does not."""
    rig = _Rig(tmp_path, native_cpu_budget_s=0.1, native_cpu_share=0.01)
    rig.runner.outcomes["native"] = DumpOutcome(threads=(_HOLDER, _IDLE), cpu_ms=200.0)
    try:
        first = _settled(rig)
        rig.at(1 * _S, first)
        rig.at(3 * _S, first)
        # 100 ms budget - 200 ms spent + 4 s x 1% refilled = -60 ms: none left.
        rig.clock.now = first + 4 * _S
        second = rig.beat()
        rig.at(1 * _S, second)
        rig.at(3 * _S, second)
        # 20 s x 1% later the budget is positive again.
        rig.clock.now = second + 20 * _S
        third = rig.beat()
        rig.at(1 * _S, third)
        rig.at(3 * _S, third)
    finally:
        rig.close()

    natives = [
        (event.fields["stall_started_monotonic_ns"], event.error_type)
        for event in rig.named(STALL_DUMP_EVENT)
        if event.fields["reason"] == "native"
    ]
    assert natives == [(first, None), (second, "NativeRateLimited"), (third, None)]


def test_a_cheap_cancelled_native_costs_the_budget_almost_nothing(
    tmp_path: Path,
) -> None:
    rig = _Rig(tmp_path, native_cpu_budget_s=0.1, native_cpu_share=0.01)
    rig.runner.outcomes["native"] = DumpOutcome(threads=(_HOLDER, _IDLE), cpu_ms=5.0)
    try:
        first = _settled(rig)
        rig.at(1 * _S, first)
        rig.at(3 * _S, first)
        rig.clock.now = first + 4 * _S
        second = rig.beat()
        rig.at(1 * _S, second)
        rig.at(3 * _S, second)
    finally:
        rig.close()

    natives = [
        event.error_type
        for event in rig.named(STALL_DUMP_EVENT)
        if event.fields["reason"] == "native"
    ]
    assert natives == [None, None]


def test_a_hang_restart_reuses_the_episodes_native_dump(rig: _Rig) -> None:
    beat = _settled(rig)
    rig.at(1 * _S, beat)
    rig.at(3 * _S, beat)
    rig.runner.calls.clear()
    rig.clock.now = beat + 40 * _S

    rig.monitor.dump_before_restart()

    assert rig.runner.calls == [], "a second native dump was paid for"
    restart = rig.named(STALL_DUMP_EVENT)[-1]
    assert restart.fields["reason"] == "before_restart"
    assert restart.fields["reused_from"] == "native"
    assert restart.fields["mode"] == "native"
    assert restart.fields["heartbeat_age_ms"] == 40_000.0


# --- G34 review: pinned RED-first ---------------------------------------------------


def test_a_rate_limited_native_is_asked_for_again_once_the_budget_refills(
    tmp_path: Path,
) -> None:
    """One empty-budget poll must not cost a long stall its native capture."""
    rig = _Rig(tmp_path, native_cpu_budget_s=0.1, native_cpu_share=0.01)
    rig.runner.outcomes["native"] = DumpOutcome(threads=(_HOLDER, _IDLE), cpu_ms=200.0)
    try:
        first = _settled(rig)
        rig.at(1 * _S, first)
        rig.at(3 * _S, first)  # spends 200 ms of a 100 ms budget
        rig.clock.now = first + 4 * _S
        second = rig.beat()
        rig.at(1 * _S, second)
        rig.at(3 * _S, second)  # -60 ms left: limited
        rig.at(4 * _S, second)  # still limited: not reported again
        rig.at(15 * _S, second)  # +0.11 s refilled: allowed, same stall
    finally:
        rig.close()

    natives = [
        (event.fields["stall_started_monotonic_ns"], event.outcome, event.error_type)
        for event in rig.named(STALL_DUMP_EVENT)
        if event.fields["reason"] == "native"
    ]
    assert natives == [
        (first, "success", None),
        (second, "error", "NativeRateLimited"),
        (second, "success", None),
    ]


def test_a_job_launched_for_a_child_that_has_just_stopped_never_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`child_stopped` between an episode's publication and its first job."""
    rig = _Rig(tmp_path)
    monitor = rig.monitor
    try:
        beat = _settled(rig)
        launch = monitor._launch  # pyright: ignore[reportPrivateUsage]

        def stopped_in_between(*args: object, **kwargs: object) -> None:
            monitor.child_stopped()
            launch(*args, **kwargs)  # pyright: ignore[reportArgumentType]

        monkeypatch.setattr(monitor, "_launch", stopped_in_between)
        rig.at(1 * _S, beat)
    finally:
        rig.close()

    assert rig.runner.calls == [], "a dump ran for a child that had already stopped"
    assert not [
        event for event in rig.named(STALL_DUMP_EVENT) if event.outcome == "success"
    ]


def test_the_helper_kills_only_children_it_has_not_reaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reaped child's pid may be anyone's next: it leaves the registry at once."""
    killed: list[int] = []
    monkeypatch.setattr(stall_dump, "_kill_group", killed.append)
    live = stall_dump._LiveChildren()  # pyright: ignore[reportPrivateUsage]
    live.add(101)
    live.add(202)
    live.discard(101)  # reaped

    live.kill_all()

    assert killed == [202]
    assert len(live) == 1


# --- the inference loop's monitor ---------------------------------------------------

_INFERENCE_PID = 40
_REPLACEMENT_PID = 41
_INFERENCE_STARTTIME = 888


class _InferenceRig:
    """A monitor for the loop the server starts, and that loop's own channel.

    Process tree: watchdog child 20 -> server 30 -> inference 40. The monitor is
    told only of 20; it learns 40 from the record the inference process
    publishes, as it does in production.
    """

    def __init__(self, tmp_path: Path) -> None:
        self.clock = _Clock()
        self.tree = _Tree()
        self.tree.starttimes[_INFERENCE_PID] = _INFERENCE_STARTTIME
        self.tree.parents[_INFERENCE_PID] = _SERVER_PID
        self.runner = _Runner(self.clock)
        self.events: list[StallEvent] = []
        self.monitor = StallDumpMonitor(
            StallDumpSettings(heartbeat_dir=tmp_path, poll_s=3600.0),
            emit=self.events.append,
            first_beat_s=5.0,
            runner_factory=lambda _settings: self.runner,
            inspector=self.tree,
            clock_ns=self.clock,
            executor=_inline,
            role=INFERENCE_LOOP,
        )
        self.monitor.start()
        self.env = self.monitor.child_env()
        self.monitor.child_started(_CHILD_PID)
        self.started = self.clock.now
        self.writers: list[LoopHeartbeatWriter] = []

    def publish(self, pid: int, starttime: int) -> LoopHeartbeatWriter:
        """A new inference process opening its channel."""
        writer = LoopHeartbeatWriter.publish(
            self.monitor.heartbeat_path, pid=pid, starttime=starttime
        )
        self.writers.append(writer)
        return writer

    def beat(self, writer: LoopHeartbeatWriter) -> int:
        writer.beat(self.clock.now)
        return self.clock.now

    def at(self, offset_ns: int, since: int) -> None:
        self.clock.now = since + offset_ns
        self.monitor.poll_once()

    def settle(self, writer: LoopHeartbeatWriter) -> int:
        """Seen, its tracer named, declared and proven; returns its beat."""
        self.monitor.poll_once()  # takes up the file and names the dumper in it
        requested = writer.requested_tracer()
        assert requested == _DUMPER_PID
        writer.acknowledge_tracer(requested, _DECLARED)
        beat = self.beat(writer)
        self.monitor.poll_once()
        return beat

    def named(self, name: str) -> list[StallEvent]:
        return [event for event in self.events if event.name == name]

    def close(self) -> None:
        for writer in self.writers:
            writer.close()
        self.monitor.stop()


@pytest.fixture
def inference_rig(tmp_path: Path) -> Iterator[_InferenceRig]:
    created = _InferenceRig(tmp_path)
    yield created
    created.close()


def test_the_inference_loop_is_watched_at_the_pid_its_record_names(
    inference_rig: _InferenceRig,
) -> None:
    rig = inference_rig
    assert rig.env == {}, "the server's channel name is all its loops inherit"
    writer = rig.publish(_INFERENCE_PID, _INFERENCE_STARTTIME)

    beat = rig.settle(writer)
    rig.at(1 * _S, beat)

    (canary,) = rig.named(CANARY_EVENT)
    (dump,) = rig.named(STALL_DUMP_EVENT)
    assert rig.runner.calls == [
        (_INFERENCE_PID, "locked"),
        (_INFERENCE_PID, "nonblocking"),
    ]
    assert (canary.outcome, canary.fields["pid"], canary.fields["role"]) == (
        "success",
        _INFERENCE_PID,
        "inference",
    )
    assert (dump.outcome, dump.fields["pid"], dump.fields["role"]) == (
        "success",
        _INFERENCE_PID,
        "inference",
    )
    assert dump.fields["reason"] == "threshold"


@pytest.mark.parametrize("fate", ["gone", "recycled"])
def test_an_inference_pid_that_died_under_its_record_is_never_dumped(
    inference_rig: _InferenceRig, fate: str
) -> None:
    rig = inference_rig
    writer = rig.publish(_INFERENCE_PID, _INFERENCE_STARTTIME)
    beat = rig.settle(writer)
    rig.events.clear()
    rig.runner.calls.clear()
    if fate == "gone":
        del rig.tree.starttimes[_INFERENCE_PID]
    else:
        rig.tree.starttimes[_INFERENCE_PID] = _INFERENCE_STARTTIME + 1

    rig.at(1 * _S, beat)
    rig.at(30 * _S, beat)

    assert rig.runner.calls == []
    assert rig.events == [], "an ordinary exit of the inference loop raised an alarm"


def test_a_recycled_pid_first_seen_in_an_inference_record_is_ignored_quietly(
    inference_rig: _InferenceRig,
) -> None:
    rig = inference_rig
    writer = rig.publish(_INFERENCE_PID, _INFERENCE_STARTTIME + 5)
    writer.acknowledge_tracer(_DUMPER_PID, _DECLARED)
    beat = rig.beat(writer)

    rig.at(0, beat)
    rig.at(30 * _S, beat)

    assert rig.runner.calls == []
    assert rig.events == []


def test_a_replaced_inference_process_is_followed_and_proven_again(
    inference_rig: _InferenceRig,
) -> None:
    rig = inference_rig
    first = rig.publish(_INFERENCE_PID, _INFERENCE_STARTTIME)
    rig.settle(first)
    rig.tree.starttimes[_REPLACEMENT_PID] = _INFERENCE_STARTTIME + 100
    rig.tree.parents[_REPLACEMENT_PID] = _SERVER_PID
    del rig.tree.starttimes[_INFERENCE_PID]

    second = rig.publish(_REPLACEMENT_PID, _INFERENCE_STARTTIME + 100)
    rig.beat(first)  # the old process writes on into a file nobody reads
    replacement = rig.settle(second)
    rig.at(1 * _S, replacement)

    canaries = rig.named(CANARY_EVENT)
    assert [event.fields["pid"] for event in canaries] == [
        _INFERENCE_PID,
        _REPLACEMENT_PID,
    ]
    (dump,) = rig.named(STALL_DUMP_EVENT)
    assert (dump.fields["pid"], dump.fields["role"]) == (_REPLACEMENT_PID, "inference")
    assert dump.fields["stall_started_monotonic_ns"] == replacement


def test_an_inference_channel_not_published_yet_is_waited_for_then_reported(
    inference_rig: _InferenceRig,
) -> None:
    rig = inference_rig

    rig.at(4 * _S, rig.started)
    assert rig.events == []
    rig.at(5 * _S, rig.started)

    assert [(event.name, event.error_type) for event in rig.events] == [
        (MISSING_BEAT_EVENT, "NoFirstBeat")
    ]
    assert rig.events[0].fields == {"role": "inference"}


def test_the_monitors_of_one_supervisor_share_the_pausing_turn_and_native_budget(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    monitors = StallDumpMonitors.for_each_loop(
        StallDumpSettings(heartbeat_dir=tmp_path),
        emit=lambda _event: None,
        first_beat_s=5.0,
        runner_factory=lambda _settings: _Runner(clock),
    )
    server, inference = monitors.monitors

    assert (server.role, inference.role) == (SERVER_LOOP, INFERENCE_LOOP)
    assert server._pausing is inference._pausing  # pyright: ignore[reportPrivateUsage]
    assert (
        server._native_budget  # pyright: ignore[reportPrivateUsage]
        is inference._native_budget  # pyright: ignore[reportPrivateUsage]
    )
    assert server.heartbeat_path.name + "-inference" == inference.heartbeat_path.name


def test_the_supervisor_relay_reuses_only_a_validated_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock()
    tree = _Tree()
    tree.starttimes[os.getpid()] = 80
    tree.starttimes[_INFERENCE_PID] = _INFERENCE_STARTTIME
    tree.parents[_INFERENCE_PID] = _SERVER_PID
    relay = tmp_path / "evidence.json"
    def scheduler(_pid: int) -> tuple[int, int]:
        return (2, 8)

    monkeypatch.setattr(stall_dump, "read_loop_scheduler", scheduler)
    monkeypatch.setattr(stall_dump, "read_steal", lambda: {0: 0})
    monkeypatch.setattr(stall_dump, "read_throttle", lambda: (0, 0))
    written = threading.Event()
    write = stall_dump.write_guest_pulse

    def observed_write(path: Path, pulse: GuestPulse) -> None:
        write(path, pulse)
        written.set()

    monkeypatch.setattr(stall_dump, "write_guest_pulse", observed_write)
    monitors = StallDumpMonitors.for_each_loop(
        StallDumpSettings(heartbeat_dir=tmp_path, poll_s=3600.0),
        emit=lambda _event: None, first_beat_s=5.0,
        runner_factory=lambda _settings: _Runner(clock), inspector=tree,
        clock_ns=clock, guest_evidence_path=relay,
    )
    primary, inference = monitors.monitors
    monitors.start()
    try:
        monitors.child_env()
        monitors.child_started(_CHILD_PID)
        writer = LoopHeartbeatWriter.publish(
            inference.heartbeat_path, pid=_INFERENCE_PID, starttime=_INFERENCE_STARTTIME
        )
        try:
            writer.beat(clock.now)
            inference.poll_once()
            primary.poll_once()
            assert written.wait(BROWSER_COMMAND_TIMEOUT_S), "the initial relay write never finished"
            initial = read_guest_pulse(relay)
            assert initial is not None
            assert initial.loops[INFERENCE_LOOP].identity == (_INFERENCE_PID, _INFERENCE_STARTTIME)
            assert initial.loops[INFERENCE_LOOP].scheduler == (2, 8)
            assert initial.steal == {0: 0}
            assert initial.throttle == (0, 0)

            tree.starttimes[_INFERENCE_PID] += 1
            clock.now += _S
            written.clear()
            primary.poll_once()
            assert written.wait(BROWSER_COMMAND_TIMEOUT_S), "the replacement relay write never finished"
            later = read_guest_pulse(relay)
            assert later is not None
            assert later.sequence == initial.sequence + 1
            assert INFERENCE_LOOP not in later.loops
        finally:
            writer.close()
    finally:
        monitors.stop()


_RELAY_ERROR = "event_loop.stall_evidence.unavailable"
type _RelayRig = tuple[StallDumpMonitors, _Clock, LoopHeartbeatWriter, list[StallEvent], list[_Runner], threading.Event]


@pytest.fixture
def guest_relay_rig(tmp_path: Path) -> Iterator[_RelayRig]:
    clock = _Clock()
    tree = _Tree()
    tree.starttimes[os.getpid()] = _STARTTIME
    events: list[StallEvent] = []
    runners: list[_Runner] = []
    failed = threading.Event()

    def emit(event: StallEvent) -> None:
        events.append(event)
        if event.name == _RELAY_ERROR:
            failed.set()

    def runner(_settings: StallDumpSettings) -> _Runner:
        helper = _Runner(clock)
        runners.append(helper)
        return helper

    monitors = StallDumpMonitors.for_each_loop(
        # Drive each poll explicitly against the clock, not host scheduling.
        StallDumpSettings(heartbeat_dir=tmp_path, poll_s=3600.0),
        emit=emit, first_beat_s=5.0, runner_factory=runner, inspector=tree,
        clock_ns=clock, guest_evidence_path=tmp_path / "guest-relay.json",
    )
    monitors.start()
    try:
        env = monitors.child_env()
        monitors.child_started(_CHILD_PID)
        writer = LoopHeartbeatWriter(Path(env[HEARTBEAT_PATH_ENV]), pid=_SERVER_PID, starttime=_STARTTIME)
        try:
            yield monitors, clock, writer, events, runners, failed
        finally:
            writer.close()
    finally:
        monitors.stop()


@pytest.mark.parametrize("stop_while_parked", [False, True], ids=["latest", "bounded-stop"])
def test_a_parked_guest_relay_never_holds_primary_polls(
    guest_relay_rig: _RelayRig, stop_while_parked: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitors, clock, writer, events, runners, _failed = guest_relay_rig
    primary = monitors.monitors[0]
    entered, release, next_write, first_poll_returned = (threading.Event() for _ in range(4))
    recorded: list[GuestPulse] = []
    sinks: list[threading.Thread] = []

    def parked_write(_path: Path, pulse: GuestPulse) -> None:
        recorded.append(pulse)
        sinks.append(threading.current_thread())
        if len(recorded) == 1:
            entered.set()
            release.wait()
        else:
            next_write.set()

    def first_poll() -> None:
        primary.poll_once()
        first_poll_returned.set()

    monkeypatch.setattr(stall_dump, "write_guest_pulse", parked_write)
    driver = threading.Thread(target=first_poll, name="host-test-primary-poll")
    original_join = threading.Thread.join
    joins: list[float | None] = []

    def measured_join(thread: threading.Thread, timeout: float | None = None) -> None:
        if sinks and thread is sinks[0] and not release.is_set():
            joins.append(timeout)
            if timeout is None:
                return  # Let an unbounded-stop fault fail without trapping its test.
        original_join(thread, timeout)

    if stop_while_parked:
        monkeypatch.setattr(threading.Thread, "join", measured_join)
    writer.beat(clock.now)
    driver.start()
    try:
        assert entered.wait(BROWSER_COMMAND_TIMEOUT_S), "the relay did not enter its parked sink"
        assert sinks[0] is not driver, "guest relay I/O ran on the primary poll"
        assert first_poll_returned.wait(BROWSER_COMMAND_TIMEOUT_S), "the primary poll stayed in relay I/O"
        beats: list[int] = []
        # More updates than a single pending slot, while the first write owns the sink.
        for _ in range(3):
            clock.now += _S
            writer.beat(clock.now)
            primary.poll_once()
            beats.append(primary._child.last_beat_ns or 0)  # pyright: ignore[reportPrivateUsage]
        assert beats == [clock.now - 2 * _S, clock.now - _S, clock.now], "primary did not observe each published beat"
        assert not any(event.name == STALL_DUMP_EVENT for event in events), "a timely primary heartbeat was called stalled"
        assert [value.sequence for value in recorded] == [1], "more than one relay write entered the sink"
        if stop_while_parked:
            monitors.stop()
            assert joins == [stall_dump._KILL_GRACE_S], "relay cleanup join was not bounded"  # pyright: ignore[reportPrivateUsage]
            assert all(helper.closed for helper in runners)
            assert not primary.heartbeat_path.exists()
            [failure] = [event for event in events if event.name == _RELAY_ERROR]
            assert (failure.fields["phase"], failure.error_type) == ("stop", "TimeoutError")
        else:
            release.set()
            assert next_write.wait(BROWSER_COMMAND_TIMEOUT_S), "the latest pending relay value never arrived"
            assert [value.sequence for value in recorded] == [1, 4], "the relay did not coalesce to its latest value"
            assert recorded[1].loops[SERVER_LOOP].beat_ns == beats[-1]
            assert sinks == [sinks[0], sinks[0]], "the relay used more than one publisher thread"
    finally:
        release.set()
        original_join(driver, BROWSER_COMMAND_TIMEOUT_S)
        monitors.stop()
        if sinks and sinks[0] is not driver:
            original_join(sinks[0], BROWSER_COMMAND_TIMEOUT_S)
    assert not driver.is_alive()
    assert not sinks[0].is_alive()
    if stop_while_parked:
        assert [value.sequence for value in recorded] == [1], "the stopped relay drained a pending sample"


def test_guest_relay_reports_the_first_write_and_separate_cleanup_failure_without_retry(
    guest_relay_rig: _RelayRig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitors, clock, writer, events, _runners, failed = guest_relay_rig
    primary = monitors.monitors[0]
    paths: list[Path] = []
    unlink = Path.unlink

    def failed_replace(source: Path, _destination: Path) -> None:
        paths.append(source)
        raise FileNotFoundError("first fault in replace")

    def failed_unlink(path: Path, missing_ok: bool = False) -> None:
        if path in paths:
            raise PermissionError("second fault in temp cleanup")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(stall_evidence, "os", SimpleNamespace(replace=failed_replace))
    monkeypatch.setattr(Path, "unlink", failed_unlink)
    try:
        writer.beat(clock.now)
        primary.poll_once()
        assert failed.wait(BROWSER_COMMAND_TIMEOUT_S), "the first relay error was not reported"
        clock.now += _S
        writer.beat(clock.now)
        primary.poll_once()
        monitors.stop()
        assert len(paths) == 1, "the relay retried after its first write failure"
        assert [(event.fields.get("phase"), event.error_type) for event in events if event.name == _RELAY_ERROR] == [
            ("write", "FileNotFoundError"), ("cleanup", "PermissionError"),
        ], "the cleanup error hid the first write error or was lost"
    finally:
        for path in paths:
            unlink(path, missing_ok=True)


def test_a_companion_monitor_that_cannot_start_never_costs_the_server_its_dumps(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    events: list[StallEvent] = []
    settings = StallDumpSettings(heartbeat_dir=tmp_path, poll_s=3600.0)
    server = StallDumpMonitor(
        settings,
        emit=events.append,
        first_beat_s=5.0,
        runner_factory=lambda _settings: _Runner(clock),
    )

    def no_dumper(_settings: StallDumpSettings) -> _Runner:
        raise OSError("no helper")

    inference = StallDumpMonitor(
        settings,
        emit=events.append,
        first_beat_s=5.0,
        runner_factory=no_dumper,
        role=INFERENCE_LOOP,
    )
    monitors = StallDumpMonitors(server, [inference], emit=events.append)
    try:
        monitors.start()
        env = monitors.child_env()
        monitors.child_started(_CHILD_PID)
    finally:
        monitors.stop()

    assert env == {HEARTBEAT_PATH_ENV: str(server.heartbeat_path)}
    assert monitors.monitors == (server,)
    assert [(event.name, event.error_type, event.fields) for event in events] == [
        (UNAVAILABLE_EVENT, "OSError", {"role": "inference"})
    ]


@pytest.mark.parametrize("outcome", [1, 2, 3, 4])
def test_a_dumper_replacement_needs_its_own_successful_tracer_grant(
    rig: _Rig, outcome: int
) -> None:
    rig.beat()
    rig.monitor.poll_once()
    rig.writer.acknowledge_tracer(_DUMPER_PID, outcome)
    assert rig.monitor._tracer_ready(_SERVER_PID, _DUMPER_PID) is (outcome in (1, 2))  # pyright: ignore[reportPrivateUsage]
    assert not rig.monitor._tracer_ready(_SERVER_PID, _DUMPER_PID + 1)  # pyright: ignore[reportPrivateUsage]
