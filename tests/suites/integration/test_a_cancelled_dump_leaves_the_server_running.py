"""The real py-spy against a busy local target: collisions and resume (AC-15, G4).

The stall dumper's scheduling is pinned with a stand-in py-spy elsewhere. That
cannot show the two things only the kernel decides: that a second pausing
attach is refused while another tracer holds the target, and that killing a
py-spy in the middle of its pause detaches it and lets every thread run again.
Both are shown here with the real binary, which is why this file needs the
container's Linux and its venv's py-spy.

Observation windows:
- the collision is read from the single locked dump taken while a stand-in
  tracer holds the target seized;
- every target grants its dumper ptrace the way the server does
  (`declare_stall_dumper`), and the stand-in tracer is a thread of the target's
  parent: under Yama `ptrace_scope` 1 nothing else may trace it, and a dump
  refused for want of a grant must not pass for a collision;
- the pause is witnessed in `/proc/<target>/task/*/status` (`t (tracing
  stop)`, `TracerPid`) between py-spy attaching and the cancel, and the resume
  in the same files once the cancelled dump returns.
"""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import cast

import pytest

from tests.utils.gate_void import declare_void
from tests.utils.type_contracts import WaitUntil
from therapy.observability.stall_dump import (
    CANARY_EVENT,
    DumperClient,
    DumpOutcome,
    StallDumpMonitor,
    StallDumpSettings,
    StallEvent,
    tracer_busy,
)

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

#: Many threads, so a pausing dump spends long enough stopped to be watched,
#: and a main thread running bytecode, so the target is busy throughout. It
#: first lets the dumper named in argv trace it, as the server does.
_BUSY_TARGET = """\
import sys, threading
from therapy.observability.stall_dump import declare_stall_dumper
print(declare_stall_dumper(int(sys.argv[1])).outcome, flush=True)
parked = threading.Event()
for _ in range(256):
    threading.Thread(target=parked.wait, daemon=True).start()
print("ready", flush=True)
spins = 0
while True:
    spins += 1
"""

_PTRACE_SEIZE = 0x4206


@contextmanager
def _seized(pid: int, hold_s: float = 120.0) -> Generator[int]:
    """A stand-in for another tracer: a thread of this process, `pid`'s parent,
    seizes it and holds it until the block exits or `hold_s` passes. A tracer
    thread's exit detaches its tracees. Yields the thread's tid, the tracee's
    `TracerPid`."""
    seized = threading.Event()
    release = threading.Event()
    result: list[int] = []

    def hold() -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        code = cast("int", libc.ptrace(_PTRACE_SEIZE, pid, 0, 0))
        result.extend((threading.get_native_id(), ctypes.get_errno() if code else 0))
        seized.set()
        if not code:
            release.wait(hold_s)

    seizer = threading.Thread(target=hold, name="stand-in-tracer", daemon=True)
    seizer.start()
    try:
        assert seized.wait(10.0), "the stand-in tracer never tried to seize"
        tid, error = result
        assert not error, f"seize failed: errno {error}"
        yield tid
    finally:
        release.set()
        seizer.join(timeout=10.0)
        assert not seizer.is_alive(), "the stand-in tracer did not let go"


def _yama_scope() -> str:
    with suppress(FileNotFoundError):
        return Path("/proc/sys/kernel/yama/ptrace_scope").read_text().strip()
    return "absent"


def _status(pid: int, tid: str, key: str) -> str:
    for line in Path(f"/proc/{pid}/task/{tid}/status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name == key:
            return value.strip()
    return ""


def _threads(pid: int) -> list[str]:
    return sorted(os.listdir(f"/proc/{pid}/task"))


def _tracer_of(pid: int) -> int:
    return int(_status(pid, str(pid), "TracerPid") or 0)


def _stopped_threads(pid: int) -> list[str]:
    return [tid for tid in _threads(pid) if _status(pid, tid, "State").startswith("t")]


def _within(seconds: float) -> int:
    return time.monotonic_ns() + int(seconds * 1e9)


type TargetFor = Callable[[int], int]


@pytest.fixture
def target_for() -> Iterator[TargetFor]:
    """Starts a busy target that has declared the given dumper pid its tracer."""
    assert sys.platform.startswith("linux"), "needs the container's Linux"
    processes: list[subprocess.Popen[bytes]] = []

    def start(dumper: int) -> int:
        process = subprocess.Popen(
            [sys.executable, "-c", _BUSY_TARGET, str(dumper)], stdout=subprocess.PIPE
        )
        processes.append(process)
        assert process.stdout is not None
        assert process.stdout.readline().strip() == b"declared"
        assert process.stdout.readline().strip() == b"ready"
        return process.pid

    try:
        yield start
    finally:
        for process in processes:
            process.kill()
            process.wait()


@pytest.fixture
def client() -> Iterator[DumperClient]:
    dumper = DumperClient.spawn(StallDumpSettings())
    try:
        yield dumper
    finally:
        dumper.close()


def test_a_pausing_dump_is_refused_while_another_tracer_holds_the_target(
    target_for: TargetFor, client: DumperClient, wait_until: WaitUntil
) -> None:
    target = target_for(client.pid)
    with _seized(target) as seizer:
        assert _tracer_of(target) == seizer

        locked = client.dump(target, mode="locked", deadline_ns=_within(30.0))
        beside = client.dump(target, mode="nonblocking", deadline_ns=_within(30.0))

    print(f"[g4] locked={locked.error_type} stderr={locked.stderr[-300:]!r}")
    assert tracer_busy(locked), (
        f"a locked dump beside another tracer was not reported busy: "
        f"{locked.error_type} {locked.stderr[-500:]!r}"
    )
    # A non-pausing read needs no attach, so another tracer does not stop it.
    assert beside.ok, f"{beside.error_type} {beside.stderr[-500:]!r}"
    wait_until(lambda: _tracer_of(target) == 0, timeout=5.0)


def test_cancelling_a_dump_mid_pause_resumes_every_thread(
    target_for: TargetFor, client: DumperClient, wait_until: WaitUntil
) -> None:
    target = target_for(client.pid)
    cancel = threading.Event()
    results: list[DumpOutcome] = []
    native = threading.Thread(
        target=lambda: results.append(
            client.dump(target, mode="native", deadline_ns=_within(60.0), cancel=cancel)
        )
    )
    spy = 0
    spy_fd: int | None = None
    native.start()
    try:
        # Wait for py-spy to attach, then freeze it there: the target stays
        # stopped for as long as its tracer does.
        deadline = time.monotonic() + 60.0
        while not spy and time.monotonic() < deadline and native.is_alive():
            spy = _tracer_of(target)
        # Hold the process identity even if the helper reaps py-spy while we
        # inspect /proc. A saved integer PID can disappear or be reused.
        if spy:
            with suppress(ProcessLookupError):
                spy_fd = os.pidfd_open(spy)
            if spy_fd is not None and _tracer_of(target) != spy:
                os.close(spy_fd)
                spy_fd = None
        if spy_fd is not None:
            # Stop scanning at the first witness: reading all 257 statuses can
            # outlast the entire pause. Seized alone does not mean stopped.
            while (
                not any(
                    _status(target, tid, "State").startswith("t")
                    for tid in _threads(target)
                )
                and time.monotonic() < deadline
                and native.is_alive()
            ):
                pass
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(spy_fd, signal.SIGSTOP)
        frozen = False
        if spy_fd is not None:
            while time.monotonic() < deadline and native.is_alive():
                with suppress(FileNotFoundError):
                    frozen = _status(spy, str(spy), "State").startswith("T")
                if frozen or _tracer_of(target) != spy:
                    break
        stopped = _stopped_threads(target)
        if not frozen:
            # Reaping py-spy and delivering its result are separate steps.
            # Collect that result before deciding whether the miss is VOID.
            native.join(timeout=max(0.0, deadline - time.monotonic()))
            assert not native.is_alive(), "dump exceeded the observation deadline"
        if not frozen or not stopped:
            # No cancellation assertion has run. A finished dump's own error
            # remains RED; only a missed pause is an unformed precondition.
            completed_ok = not results or results[0].ok
            assert completed_ok, f"dump failed before pause: {results!r}"
            declare_void(
                "precondition",
                "py-spy's tracing stop was not held before cancellation",
                {
                    "spy": spy,
                    "pidfd_opened": spy_fd is not None,
                    "tracer_frozen": frozen,
                    "native_alive": native.is_alive(),
                    "stopped_threads": stopped,
                    "outcomes": [result.error_type for result in results],
                },
                pending={"completed_dump_ok": completed_ok, "pause_held": False},
                explains={"pause_held": "the observer did not freeze a tracing stop"},
            )
        assert spy, "py-spy never attached to the target"
        print(f"[g4] attached spy={spy} stopped_threads={len(stopped)}")
        assert stopped, "the target was not in tracing stop under the pausing dump"

        # A non-pausing read runs beside the paused native dump, not behind it.
        beside = client.dump(target, mode="nonblocking", deadline_ns=_within(30.0))
        assert beside.ok, f"{beside.error_type} {beside.stderr[-500:]!r}"

        cancel.set()
        native.join(timeout=30.0)
        assert not native.is_alive()

        (outcome,) = results
        assert outcome.error_type == "Cancelled"
        wait_until(lambda: _tracer_of(target) == 0, timeout=5.0)
        wait_until(lambda: not _stopped_threads(target), timeout=5.0)
        assert all(
            _status(target, tid, "TracerPid") == "0" for tid in _threads(target)
        ), "a thread of the target is still traced after the dump was cancelled"

    finally:
        cancel.set()
        if spy_fd is not None:
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(spy_fd, signal.SIGKILL)
            os.close(spy_fd)
        native.join(timeout=30.0)
        assert not native.is_alive(), "dump thread survived cleanup"


# --- G34 review: the retry waits for the holder; an unacknowledged py-spy -------

#: A target that beats into the supervisor's channel and declares its dumper,
#: as the server does, so the monitor's canary runs against it.
_DECLARING_TARGET = """\
import time
from therapy.observability.stall_dump import SupervisorChannel
channel = SupervisorChannel.from_env(lambda pid, declaration: None)
print("ready", flush=True)
while True:
    channel.beat(time.monotonic_ns())
    time.sleep(0.02)
"""


def test_the_canary_retries_once_the_other_tracer_has_let_go(
    tmp_path: Path, wait_until: WaitUntil
) -> None:
    """A collision with a tracer outside the supervisor is retried after it
    detaches, not the instant py-spy reports it."""
    events: list[StallEvent] = []
    monitor = StallDumpMonitor(
        StallDumpSettings(poll_s=0.05, heartbeat_dir=tmp_path),
        emit=events.append,
        first_beat_s=30.0,
    )
    monitor.start()
    target = subprocess.Popen(
        [sys.executable, "-c", _DECLARING_TARGET],
        stdout=subprocess.PIPE,
        env={**os.environ, **monitor.child_env()},
    )
    try:
        assert target.stdout is not None
        assert target.stdout.readline().strip() == b"ready"
        with _seized(target.pid, hold_s=1.5):
            monitor.child_started(target.pid)
            wait_until(
                lambda: any(event.name == CANARY_EVENT for event in events),
                timeout=20.0,
            )
    finally:
        monitor.stop()
        target.kill()
        target.wait()

    (canary,) = [event for event in events if event.name == CANARY_EVENT]
    attempts = cast("list[dict[str, object]]", canary.fields["attempts"])
    print(
        f"[g34] canary {canary.outcome} {[(a['mode'], a['outcome']) for a in attempts]}"
    )
    assert canary.outcome == "success", (
        f"the canary failed against a tracer that let go 1.5 s later: {attempts}"
    )
    assert [(a["mode"], a["outcome"]) for a in attempts] == [
        ("locked", "busy"),
        ("locked", "success"),
    ]


def test_the_real_py_spy_dumps_a_target_that_declared_its_dumper(
    tmp_path: Path, wait_until: WaitUntil
) -> None:
    """AC-15 at Yama scope 1: a process that declares its dumper through the product's
    own path (`SupervisorChannel.beat`, as the server and every worker do) is dumped
    by the real py-spy under that dumper, with no other tracer and no capability. The
    canary's first locked attempt succeeds. Reddening value: the canary fails."""
    print(f"[ac15] yama ptrace_scope={_yama_scope()}")
    events: list[StallEvent] = []
    monitor = StallDumpMonitor(
        StallDumpSettings(poll_s=0.05, heartbeat_dir=tmp_path),
        emit=events.append,
        first_beat_s=30.0,
    )
    monitor.start()
    target: subprocess.Popen[bytes] | None = None
    try:
        target = subprocess.Popen(
            [sys.executable, "-c", _DECLARING_TARGET],
            stdout=subprocess.PIPE,
            env={**os.environ, **monitor.child_env()},
        )
        assert target.stdout is not None
        assert target.stdout.readline().strip() == b"ready"
        monitor.child_started(target.pid)
        wait_until(
            lambda: any(event.name == CANARY_EVENT for event in events), timeout=20.0
        )
    finally:
        monitor.stop()
        if target is not None:
            target.kill()
            target.wait()

    (canary,) = [event for event in events if event.name == CANARY_EVENT]
    attempts = cast("list[dict[str, object]]", canary.fields["attempts"])
    print(f"[ac15] canary {canary.outcome} {[(a['mode'], a['outcome']) for a in attempts]}")
    assert canary.outcome == "success", f"the real py-spy could not dump a declaring target: {attempts}"
    assert [(a["mode"], a["outcome"]) for a in attempts] == [("locked", "success")]


#: A helper that launches the real py-spy as the real helper does, waits for it
#: to hold the target in tracing stop, freezes it there, and dies without
#: ever acknowledging it.
_DYING_HELPER = """\
import json, os, signal, subprocess, sys, time
request = json.loads(sys.stdin.readline())
pid = int(request["pid"])
command = [sys.argv[1], "dump", "--pid", str(pid), "--json", "--native"]
record = request.get("record")
if record:
    with open(record, "w") as launching:
        launching.write("launching\\n")
    command = ["sh", "-c", 'echo $$ > "$0" && exec "$@"', record, *command]
spy = subprocess.Popen(
    command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    start_new_session=True,
)
def stopped():
    for tid in os.listdir(f"/proc/{pid}/task"):
        with open(f"/proc/{pid}/task/{tid}/status") as status:
            for line in status:
                if line.startswith("State:") and line.split()[1] == "t":
                    return True
    return False
deadline = time.monotonic() + 30
while time.monotonic() < deadline and spy.poll() is None and not stopped():
    pass
alive = spy.poll() is None
if alive:
    os.kill(spy.pid, signal.SIGSTOP)
with open(sys.argv[2], "w") as witness:
    witness.write(f"{spy.pid if alive else 0} {int(alive and stopped())}")
os._exit(0)
"""


def test_a_py_spy_left_holding_the_target_by_a_dead_helper_is_killed(
    target_for: TargetFor, tmp_path: Path, wait_until: WaitUntil
) -> None:
    """The helper dies between launching py-spy and acknowledging it, with the
    target in tracing stop: the supervisor still finds and kills that py-spy."""
    witness = tmp_path / "witness"
    py_spy = str(Path(sys.executable).with_name("py-spy"))
    client = DumperClient([sys.executable, "-c", _DYING_HELPER, py_spy, str(witness)])
    spy = 0
    try:
        target = target_for(client.pid)
        outcome = client.dump(target, mode="native", deadline_ns=_within(5.0))
        wait_until(witness.exists, timeout=10.0)
        spy_text, held = witness.read_text().split()
        spy = int(spy_text)
        print(f"[g34] orphaned spy={spy} held_target_in_tracing_stop={held}")
        assert held == "1", "py-spy never held the target in tracing stop"
        assert not outcome.ok
        wait_until(lambda: _tracer_of(target) == 0, timeout=5.0)
        wait_until(lambda: not _stopped_threads(target), timeout=5.0)
    finally:
        if spy:
            with suppress(ProcessLookupError):
                os.kill(spy, signal.SIGKILL)
        client.close()
