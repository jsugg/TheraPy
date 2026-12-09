"""The out-of-process stall dump across its seams (AC-15 blind spot 2).

Each seam the real e2e crosses in one go is pinned here on its own: the loop's
heartbeat reaching the supervisor's channel, the dumper helper process and its
py-spy protocol (driven by a stand-in py-spy, since attaching a real one needs
Linux ptrace), the supervisor dumping a hung child before it restarts it, and
the test-only fault route that freezes the loop with the GIL held.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts.watchdog import Watchdog, log_stall_event
from tests.utils.type_contracts import FreePort, HttpTestClient, WaitUntil
from therapy.observability import capture
from therapy.observability.capture import start_capture
from therapy.observability.config import ObservabilityConfig
from therapy.observability.loop_heartbeat import (
    HEARTBEAT_PATH_ENV,
    LoopHeartbeatReader,
    LoopHeartbeatWriter,
    ProcFs,
)
from therapy.observability.stall_dump import (
    CANARY_EVENT,
    MAX_RESTART_BUDGET_S,
    PY_SPY_ENV,
    STALL_DUMP_EVENT,
    DumperClient,
    DumpOutcome,
    DumpRunner,
    StallDumpMonitor,
    StallDumpSettings,
    StallEvent,
)
from therapy.observability.stalls import watch_event_loop_stalls
from therapy.observability.telemetry import TelemetryState
from therapy.server import stall_fault
from therapy.server.stall_fault import HOLD_EVENT, STALL_FAULT_ENV, STALL_FAULT_PATH

pytestmark = pytest.mark.integration

#: Prints what `py-spy dump --json` prints, naming the mode it was asked for in
#: the holder's frame, so a test can tell which dump it got.
_FAKE_PY_SPY = """\
import json, os, sys, time
args = sys.argv[1:]
if args[:1] != ["dump"] or "--json" not in args:
    sys.exit(2)
behaviour = os.environ.get("FAKE_PY_SPY", "ok")
if os.environ.get("FAKE_PY_SPY_PIDFILE"):
    with open(os.environ["FAKE_PY_SPY_PIDFILE"], "w") as handle:
        handle.write(str(os.getpid()))
if behaviour == "slow":
    time.sleep(30)
if behaviour == "slow_native" and "--native" in args:
    # What a native dump costs on a loaded host: seconds of symbol loading.
    time.sleep(8)
if behaviour == "fail":
    sys.stderr.write("Error: Permission Denied\\n")
    sys.exit(1)
if behaviour == "race" and "--nonblocking" in args:
    # What a non-pausing read of a running thread produces.
    sys.stderr.write("Error: Failed to copy PyCodeObject\\n")
    sys.exit(1)
pid = int(args[args.index("--pid") + 1])
mode = (
    "native" if "--native" in args
    else "nonblocking" if "--nonblocking" in args
    else "locked"
)
print(json.dumps([
    {"thread_id": 7, "os_thread_id": pid, "thread_name": "worker", "active": False,
     "owns_gil": False, "frames": []},
    {"thread_id": 1, "os_thread_id": pid, "thread_name": "MainThread", "active": True,
     "owns_gil": True, "frames": [{"name": "held_" + mode, "filename": "fake.py",
     "short_filename": "fake.py", "line": 3}]},
]))
"""


@pytest.fixture
def fake_py_spy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = tmp_path / "py-spy"
    script.write_text(f"#!{sys.executable}\n{_FAKE_PY_SPY}")
    script.chmod(0o755)
    monkeypatch.setenv(PY_SPY_ENV, str(script))
    monkeypatch.delenv("FAKE_PY_SPY", raising=False)
    return script


def _recorder(
    events: list[tuple[str, dict[str, object]]],
) -> Callable[..., None]:
    """An `emit_event` stand-in that keeps what it was asked to log."""

    def record(event_name: str, **fields: object) -> None:
        events.append((event_name, fields))

    return record


def _within(seconds: float) -> int:
    """A deadline `seconds` from now, on the dumper's clock."""
    return time.monotonic_ns() + int(seconds * 1e9)


def _client() -> DumperClient:
    return DumperClient.spawn(StallDumpSettings())


# --- the loop's side -------------------------------------------------------------


def test_the_loop_heartbeat_reaches_the_supervisors_channel(tmp_path: Path) -> None:
    reader = LoopHeartbeatReader(tmp_path / "heartbeat")
    reader.recreate()
    writer = LoopHeartbeatWriter(reader.path, pid=os.getpid(), starttime=0)
    beats: list[int] = []

    async def scenario() -> None:
        async with watch_event_loop_stalls(
            threshold_s=1.0, poll_s=0.02, on_stall=lambda _stall: None, beacon=writer
        ):
            while len(set(beats)) < 3:
                record = reader.read()
                if record is not None and record.beat_ns:
                    beats.append(record.beat_ns)
                await asyncio.sleep(0.005)

    try:
        asyncio.run(asyncio.wait_for(scenario(), timeout=5.0))
    finally:
        writer.close()
        reader.remove()

    distinct = list(dict.fromkeys(beats))
    assert distinct == sorted(distinct)
    assert distinct[-1] <= time.monotonic_ns()


def test_a_named_channel_that_cannot_be_opened_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setenv(HEARTBEAT_PATH_ENV, str(tmp_path / "never-created"))
    monkeypatch.setattr(capture, "emit_event", _recorder(events))

    assert capture._open_supervisor_channel() is None  # pyright: ignore[reportPrivateUsage]

    assert [(name, fields["error_type"]) for name, fields in events] == [
        ("event_loop.heartbeat.channel", "FileNotFoundError")
    ]


# --- the dumper helper -------------------------------------------------------------


@pytest.mark.usefixtures("fake_py_spy")
def test_the_dumper_reads_the_server_in_the_mode_asked_for() -> None:
    client = _client()
    try:
        nonblocking = client.dump(4321, mode="nonblocking", deadline_ns=_within(10.0))
        locked = client.dump(4321, mode="locked", deadline_ns=_within(10.0))
        native = client.dump(4321, mode="native", deadline_ns=_within(10.0))
    finally:
        client.close()

    assert nonblocking.ok
    assert locked.ok
    assert native.ok
    holders = [
        [thread for thread in outcome.threads if thread.last_gil_holder]
        for outcome in (nonblocking, locked, native)
    ]
    assert [holder[0].frames for holder in holders] == [
        ("held_nonblocking (fake.py:3)",),
        ("held_locked (fake.py:3)",),
        ("held_native (fake.py:3)",),
    ]
    assert {thread.os_thread_id for thread in native.threads} == {4321}


@pytest.mark.usefixtures("fake_py_spy")
def test_a_py_spy_that_cannot_attach_is_an_error_with_its_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_PY_SPY", "fail")
    client = _client()
    try:
        outcome = client.dump(4321, mode="nonblocking", deadline_ns=_within(10.0))
    finally:
        client.close()

    assert outcome.error_type == "PySpyFailed"
    assert "Permission Denied" in outcome.stderr


@pytest.mark.usefixtures("fake_py_spy")
def test_a_py_spy_that_hangs_is_cut_off_at_the_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_PY_SPY", "slow")
    client = _client()
    started = time.monotonic()
    try:
        outcome = client.dump(4321, mode="native", deadline_ns=_within(1.5))
    finally:
        client.close()

    assert outcome.error_type == "TimeoutExpired"
    assert time.monotonic() - started < 5.0


def test_a_missing_py_spy_is_an_error_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PY_SPY_ENV, str(tmp_path / "absent"))
    client = _client()
    try:
        # A production deadline: the helper's own cold start falls inside it.
        timeout_s = StallDumpSettings().dump_timeout_s
        outcome = client.dump(4321, mode="nonblocking", deadline_ns=_within(timeout_s))
    finally:
        client.close()

    assert outcome.error_type == "PySpyMissing"


@pytest.mark.usefixtures("fake_py_spy")
def test_a_dumper_found_dead_is_replaced_before_the_request() -> None:
    client = _client()
    try:
        first_pid = client.pid
        os.kill(first_pid, signal.SIGKILL)
        # Exited before the dump starts, so the client sees it gone up front.
        client._process.wait()  # pyright: ignore[reportPrivateUsage]

        outcome = client.dump(4321, mode="nonblocking", deadline_ns=_within(10.0))
        replacement_pid = client.pid
    finally:
        client.close()

    assert outcome.ok, outcome
    assert replacement_pid != first_pid


@pytest.mark.usefixtures("fake_py_spy")
def test_a_dumper_dying_as_its_request_is_sent_is_unresponsive_then_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Alive at the client's check, dead by the write: the send itself fails."""
    send = DumperClient._send  # pyright: ignore[reportPrivateUsage]
    killed: list[int] = []

    def die_then_send(
        self: DumperClient, process: subprocess.Popen[bytes], request: object
    ) -> bool:
        if not killed:
            os.kill(process.pid, signal.SIGKILL)
            process.wait()
            killed.append(process.pid)
        return send(self, process, request)

    monkeypatch.setattr(DumperClient, "_send", die_then_send)
    client = _client()
    try:
        first_pid = client.pid
        lost = client.dump(4321, mode="nonblocking", deadline_ns=_within(1.0))
        recovered = client.dump(4321, mode="nonblocking", deadline_ns=_within(10.0))
        replacement_pid = client.pid
    finally:
        client.close()

    assert killed == [first_pid]
    assert lost.error_type == "DumperUnresponsive"
    assert recovered.ok
    assert replacement_pid != first_pid


@pytest.mark.usefixtures("fake_py_spy")
def test_a_helper_dead_with_a_request_in_flight_is_unresponsive_not_timed_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead helper is classified by its exit, not by when its reader runs."""
    reader_released = threading.Event()
    read_responses = DumperClient._read_responses  # pyright: ignore[reportPrivateUsage]
    send = DumperClient._send  # pyright: ignore[reportPrivateUsage]
    killed: list[int] = []

    def late_reader(self: DumperClient, process: subprocess.Popen[bytes]) -> None:
        # A descheduled reader: it handles nothing, EOF included, inside the window.
        reader_released.wait()
        read_responses(self, process)

    def send_then_die(
        self: DumperClient, process: subprocess.Popen[bytes], request: object
    ) -> bool:
        sent = send(self, process, request)
        if not killed:
            os.kill(process.pid, signal.SIGKILL)
            process.wait()
            killed.append(process.pid)
        return sent

    monkeypatch.setattr(DumperClient, "_read_responses", late_reader)
    monkeypatch.setattr(DumperClient, "_send", send_then_die)
    client = _client()
    try:
        lost = client.dump(4321, mode="nonblocking", deadline_ns=_within(1.0))
        reader_released.set()
        recovered = client.dump(4321, mode="nonblocking", deadline_ns=_within(10.0))
        replacement_pid = client.pid
    finally:
        reader_released.set()
        client.close()

    assert killed, "the helper was never killed with the request in flight"
    assert lost.error_type == "DumperUnresponsive"
    assert recovered.ok
    assert replacement_pid != killed[0]


# --- the supervisor ----------------------------------------------------------------


class _ThisHost:
    """`/proc` where there is one; elsewhere every process "started" at 0.

    The child publishes whatever `/proc` gives it, or 0 without one, so this
    agrees with it on either platform.
    """

    def starttime(self, pid: int) -> int | None:
        return ProcFs().starttime(pid) or 0

    def parent(self, pid: int) -> int | None:
        return ProcFs().parent(pid)


def _beat_once_then_hang(port: int) -> str:
    """A child that beats once — declaring the dumper its channel names, as the
    server does — then never runs its loop or answers a probe."""
    return (
        "import socket, time\n"
        "from therapy.observability.stall_dump import SupervisorChannel\n"
        "server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"server.bind(('127.0.0.1', {port}))\n"
        "server.listen()\n"
        "channel = SupervisorChannel.from_env(lambda pid, declaration: None)\n"
        "channel.beat(time.monotonic_ns())\n"
        "connections = []\n"
        "while True:\n"
        "    connection, _address = server.accept()\n"
        "    connections.append(connection)\n"
    )


def _records(output: str) -> list[dict[str, Any]]:
    return [cast("dict[str, Any]", json.loads(line)) for line in output.splitlines()]


def _index(records: list[dict[str, Any]], match: Callable[[dict[str, Any]], bool]) -> int:
    return next(index for index, record in enumerate(records) if match(record))


@pytest.mark.usefixtures("fake_py_spy")
@pytest.mark.parametrize(
    ("behaviour", "threshold_attempts"),
    [
        ("ok", [("nonblocking", "success")]),
        # The non-pausing read races the server and the locked one reads it.
        ("race", [("nonblocking", "error"), ("locked", "success")]),
    ],
)
def test_a_hung_child_is_dumped_before_it_is_restarted(
    behaviour: str,
    threshold_attempts: list[tuple[str, str]],
    tmp_path: Path,
    free_port: FreePort,
    wait_until: WaitUntil,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_PY_SPY", behaviour)
    port = free_port()
    monitor = StallDumpMonitor(
        StallDumpSettings(
            dump_after_s=0.2,
            native_after_s=30.0,
            poll_s=0.05,
            heartbeat_dir=tmp_path,
        ),
        emit=log_stall_event,
        first_beat_s=30.0,
        inspector=_ThisHost(),
    )
    watchdog = Watchdog(
        cmd=[sys.executable, "-c", _beat_once_then_hang(port)],
        url=f"http://127.0.0.1:{port}/health",
        interval=0.1,
        timeout=0.2,
        max_failures=2,
        # Long enough that the child has beaten and been dumped at the
        # threshold before the probes give up on it.
        grace=3.0,
        stall_dumps=monitor,
    )
    thread = threading.Thread(target=watchdog.run_forever)
    thread.start()
    try:
        wait_until(lambda: watchdog.child is not None)
        first_child = watchdog.child
        assert first_child is not None
        wait_until(lambda: watchdog.restart_count >= 1, timeout=20.0)
    finally:
        watchdog.request_stop()
        thread.join(timeout=20.0)

    assert not thread.is_alive()
    records = _records(capsys.readouterr().out)
    pid = first_child.pid
    canary = _index(
        records, lambda r: r["event.name"] == CANARY_EVENT and r.get("pid") == pid
    )
    threshold = _index(
        records,
        lambda r: r["event.name"] == STALL_DUMP_EVENT and r.get("reason") == "threshold",
    )
    before_restart = _index(
        records,
        lambda r: r["event.name"] == STALL_DUMP_EVENT
        and r.get("reason") == "before_restart",
    )
    stopped = _index(records, lambda r: r["event.name"] == "watchdog.child.stop")
    restarted = _index(records, lambda r: r["event.name"] == "watchdog.child.restart")

    # The canary runs on its own worker beside the episode's dumps, so only its
    # verdict is pinned here, not its place in the log.
    assert threshold < before_restart < stopped < restarted
    assert (records[canary]["outcome"], records[canary]["mode"]) == ("success", "locked")
    first = records[threshold]
    assert first["outcome"] == "success"
    assert first["mode"] == threshold_attempts[-1][0]
    attempts = [(attempt["mode"], attempt["outcome"]) for attempt in first["attempts"]]
    # A pausing fallback may find the canary's attach in flight: it then says
    # so (`busy`) and takes its turn. Nothing else may come between.
    assert [step for step in attempts if step != ("locked", "busy")] == threshold_attempts
    dump = records[before_restart]
    assert (dump["outcome"], dump["mode"], dump["pid"]) == ("success", "native", pid)
    assert dump["heartbeat_fresh"] is False
    assert dump["threads"][0]["frames"] == ["held_native (fake.py:3)"]
    assert all(record["component"] == "watchdog" for record in records)
    assert not monitor.heartbeat_path.exists()


# --- the test-only fault -----------------------------------------------------------


def _routes(app: FastAPI) -> set[str]:
    return {str(getattr(route, "path", "")) for route in app.routes}


def test_the_fault_route_does_not_exist_without_its_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(STALL_FAULT_ENV, raising=False)
    app = FastAPI()

    assert stall_fault.install(app) is False
    assert STALL_FAULT_PATH not in _routes(app)

    from therapy.server.app import app as shipped

    assert STALL_FAULT_PATH not in _routes(shipped), (
        "the shipped app carries the test-only GIL-hold route"
    )


def _hold(
    monkeypatch: pytest.MonkeyPatch, arm: str
) -> tuple[dict[str, Any], list[int], list[tuple[str, dict[str, object]]]]:
    """One hold through the route, with a Python thread stamping the clock.

    The stamper runs only while it holds the GIL, so a hold that keeps the GIL
    leaves a gap in its stamps the length of the hold, and one that does not
    leaves none.
    """
    monkeypatch.setenv(STALL_FAULT_ENV, "1")
    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(stall_fault, "emit_event", _recorder(events))
    app = FastAPI()
    assert stall_fault.install(app)
    stamps: list[int] = []
    stop = threading.Event()

    def stamp() -> None:
        while not stop.is_set():
            stamps.append(time.monotonic_ns())
            time.sleep(0.001)

    stamper = threading.Thread(target=stamp)
    with TestClient(app) as raw_client:
        client = cast("HttpTestClient", raw_client)
        stamper.start()
        try:
            response = client.post(STALL_FAULT_PATH, json={"arm": arm, "seconds": 0.3})
        finally:
            stop.set()
            stamper.join()
    assert response.status_code == 200
    return cast("dict[str, Any]", response.json()), stamps, events


def _inside(stamps: list[int], body: dict[str, Any]) -> list[int]:
    """Stamps well inside the hold, clear of its two edges."""
    start_ns = int(body["hold_start_monotonic_ns"])
    end_ns = int(body["hold_end_monotonic_ns"])
    return [t for t in stamps if start_ns + 20_000_000 < t < end_ns - 20_000_000]


@pytest.mark.parametrize(
    ("arm", "function"),
    [
        ("sleeping", "held_in_c_sleeping"),
        ("on_cpu", "held_in_c_on_cpu"),
        ("python", "held_in_python"),
    ],
)
def test_each_arm_holds_the_loop_thread_for_the_time_asked(
    monkeypatch: pytest.MonkeyPatch, arm: str, function: str
) -> None:
    body, _stamps, events = _hold(monkeypatch, arm)

    start_ns = int(body["hold_start_monotonic_ns"])
    end_ns = int(body["hold_end_monotonic_ns"])
    assert body["function"] == function
    assert body["pid"] == os.getpid()
    assert end_ns - start_ns >= 300_000_000
    assert [(name, fields["outcome"], fields["monotonic_ns"]) for name, fields in events] == [
        (HOLD_EVENT, "started", start_ns),
        (HOLD_EVENT, "ended", end_ns),
    ]
    assert {fields["stalled_in"] for _name, fields in events} == {function}


@pytest.mark.parametrize("arm", ["sleeping", "on_cpu"])
def test_the_native_arms_keep_the_gil_for_the_whole_hold(
    monkeypatch: pytest.MonkeyPatch, arm: str
) -> None:
    body, stamps, events = _hold(monkeypatch, arm)

    inside = _inside(stamps, body)
    assert inside == [], f"{len(inside)} stamps landed while the GIL was held"
    # One native call: no bytecode between calls, so nowhere to drop the GIL.
    assert body["calls"] == 1, body
    assert events[-1][1]["count"] == 1, events


#: How long the calibrating thread loses the CPU in its first timed round.
_DESCHEDULED_S = 0.05


class _DescheduledFirstRound:
    """The fault module's `time`, with its first calibration round descheduled.

    Every `perf_counter` reading after the first is `_DESCHEDULED_S` late, as if
    the thread lost the CPU inside the first round it timed: that round reads
    slow, every later round reads true. Everything else is the real module.
    """

    def __init__(self) -> None:
        self.readings = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    def perf_counter(self) -> float:
        self.readings += 1
        return time.perf_counter() + (0.0 if self.readings == 1 else _DESCHEDULED_S)


def test_a_descheduled_calibration_round_never_lets_the_on_cpu_hold_drop_the_gil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An under-estimated rate splits the hold into calls whose gaps drop the GIL."""
    clock = _DescheduledFirstRound()
    monkeypatch.setattr(stall_fault, "time", clock)
    body, stamps, _events = _hold(monkeypatch, "on_cpu")

    assert clock.readings >= 2, "the calibration was not timed on the patched clock"
    assert int(body["hold_end_monotonic_ns"]) - int(
        body["hold_start_monotonic_ns"]
    ) >= 300_000_000
    inside = _inside(stamps, body)
    assert inside == [], f"{len(inside)} stamps landed while the GIL was held"


def test_the_python_arm_runs_bytecode_and_lets_other_threads_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body, stamps, _events = _hold(monkeypatch, "python")

    assert _inside(stamps, body), "the pure-Python hold never yielded the GIL"


def test_the_fault_refuses_a_hold_longer_than_its_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(STALL_FAULT_ENV, "1")
    app = FastAPI()
    stall_fault.install(app)

    with TestClient(app) as raw_client:
        client = cast("HttpTestClient", raw_client)
        response = client.post(STALL_FAULT_PATH, json={"arm": "sleeping", "seconds": 31})

    assert response.status_code == 422


def test_a_supervised_child_is_given_the_channel_and_it_names_the_dumper(
    tmp_path: Path,
    fake_py_spy: Path,
) -> None:
    del fake_py_spy
    seen = tmp_path / "seen.json"
    monitor = StallDumpMonitor(
        StallDumpSettings(heartbeat_dir=tmp_path, poll_s=3600.0),
        emit=lambda _event: None,
        first_beat_s=30.0,
    )
    child_code = (
        "import json, os, sys\n"
        "from therapy.observability.loop_heartbeat import LoopHeartbeatWriter\n"
        "writer = LoopHeartbeatWriter.from_env()\n"
        "json.dump({'path': os.environ['THERAPY_LOOP_HEARTBEAT_PATH'],\n"
        "           'tracer': writer.requested_tracer()}, open(sys.argv[1], 'w'))\n"
    )
    watchdog = Watchdog(
        cmd=[sys.executable, "-c", child_code, str(seen)],
        url="http://127.0.0.1:9/health",
        interval=60.0,
        timeout=0.1,
        max_failures=3,
        grace=60.0,
        stall_dumps=monitor,
    )
    monitor.start()
    try:
        watchdog.start_child()
        child = watchdog.child
        assert child is not None
        child.wait(timeout=10.0)
    finally:
        watchdog.stop_child()
        monitor.stop()

    observed = cast("dict[str, object]", json.loads(seen.read_text()))
    assert observed["path"] == str(monitor.heartbeat_path)
    tracer = cast("int", observed["tracer"])
    # The dumper helper: neither PID 1 nor the supervisor, an ancestor.
    assert tracer > 1
    assert tracer != os.getpid()


# --- review findings, pinned RED-first -------------------------------------------


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_supervised_server_beats_with_telemetry_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The supervisor's heartbeat does not depend on exporting telemetry.

    `THERAPY_OTEL_ENABLED` defaults to 0, and the supervisor dumps by default:
    a heartbeat that only starts with telemetry leaves a default deployment's
    supervisor blind to every stall.
    """
    reader = LoopHeartbeatReader(tmp_path / "heartbeat")
    reader.recreate()
    monkeypatch.setenv(HEARTBEAT_PATH_ENV, str(reader.path))
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    monkeypatch.setenv("THERAPY_STALL_POLL_MS", "20")
    monkeypatch.setattr(
        "therapy.observability.telemetry.state",
        lambda: TelemetryState(enabled=False),
    )
    beats: set[int] = set()

    async def scenario() -> None:
        runtime = await start_capture(ObservabilityConfig.from_env(), build_version="t")
        try:

            async def until_beating() -> None:
                while len(beats) < 3:
                    record = reader.read()
                    if record is not None and record.beat_ns:
                        beats.add(record.beat_ns)
                    await asyncio.sleep(0.01)

            try:
                await asyncio.wait_for(until_beating(), timeout=5.0)
            except TimeoutError:
                pass
        finally:
            await runtime.close()

    try:
        asyncio.run(scenario())
    finally:
        reader.remove()

    assert len(beats) >= 3, (
        f"with telemetry off the supervisor's channel saw {len(beats)} beats in 5 s"
    )


@pytest.mark.usefixtures("fake_py_spy")
def test_replacing_a_wedged_dumper_leaves_no_py_spy_attached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wait_until: WaitUntil
) -> None:
    """A py-spy still attached to the server after its helper is gone keeps the
    server stopped under a locked or native dump; replacement must take it too."""
    pidfile = tmp_path / "py-spy.pid"
    monkeypatch.setenv("FAKE_PY_SPY", "slow")
    monkeypatch.setenv("FAKE_PY_SPY_PIDFILE", str(pidfile))
    client = _client()
    results: list[object] = []
    spy: int | None = None
    try:
        # Long enough for the helper's cold start and py-spy's to fit before
        # the wedge; the wedge is what this test is about.
        worker = threading.Thread(
            target=lambda: results.append(
                client.dump(4321, mode="locked", deadline_ns=_within(10.0))
            )
        )
        worker.start()
        wait_until(lambda: pidfile.exists() and pidfile.read_text() != "", timeout=10.0)
        attached = int(pidfile.read_text())
        spy = attached
        # The helper wedges with its py-spy child attached.
        os.kill(client.pid, signal.SIGSTOP)
        worker.join(timeout=60.0)
        assert not worker.is_alive()
        wait_until(lambda: not _pid_is_alive(attached), timeout=5.0)
    finally:
        if spy is not None and _pid_is_alive(spy):
            os.kill(spy, signal.SIGKILL)
        client.close()


@pytest.mark.usefixtures("fake_py_spy")
def test_a_hang_restart_is_not_held_up_by_a_dump_that_never_finishes(
    tmp_path: Path,
    free_port: FreePort,
    wait_until: WaitUntil,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every py-spy run hangs to its timeout; the restart still comes promptly.

    The server is down for as long as the restart waits, so diagnostics get a
    fixed budget (5 s) and no more, whatever is queued ahead of them.
    """
    monkeypatch.setenv("FAKE_PY_SPY", "slow")
    port = free_port()
    monitor = StallDumpMonitor(
        StallDumpSettings(dump_after_s=0.2, poll_s=0.05, heartbeat_dir=tmp_path),
        emit=log_stall_event,
        first_beat_s=30.0,
        inspector=_ThisHost(),
    )
    watchdog = Watchdog(
        cmd=[sys.executable, "-c", _beat_once_then_hang(port)],
        url=f"http://127.0.0.1:{port}/health",
        interval=0.1,
        timeout=0.2,
        max_failures=2,
        grace=2.0,
        stall_dumps=monitor,
    )
    thread = threading.Thread(target=watchdog.run_forever)
    started = time.monotonic()
    thread.start()
    try:
        # grace 2 s + two failed probes + the 5 s diagnostic budget, and slack.
        wait_until(lambda: watchdog.restart_count >= 1, timeout=12.0)
        restarted_after = time.monotonic() - started
    finally:
        watchdog.request_stop()
        thread.join(timeout=90.0)

    assert restarted_after < 12.0
    records = _records(capsys.readouterr().out)
    before_restart = [
        record
        for record in records
        if record["event.name"] == STALL_DUMP_EVENT
        and record.get("reason") == "before_restart"
    ]
    assert before_restart, "the restart took no dump at all"


@pytest.mark.parametrize("breakage", ["helper", "channel"])
def test_a_broken_diagnostic_never_keeps_the_server_down(
    breakage: str,
    tmp_path: Path,
    wait_until: WaitUntil,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The dump is a diagnostic: when it cannot start, the server still does."""

    def no_helper(_settings: StallDumpSettings) -> DumpRunner:
        raise OSError("cannot spawn the dumper")

    blocked = tmp_path / "not-a-directory"
    blocked.write_text("")
    monitor = StallDumpMonitor(
        StallDumpSettings(
            poll_s=0.05,
            heartbeat_dir=blocked if breakage == "channel" else tmp_path,
        ),
        emit=log_stall_event,
        first_beat_s=30.0,
        runner_factory=no_helper if breakage == "helper" else DumperClient.spawn,
    )
    watchdog = Watchdog(
        cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
        url="http://127.0.0.1:9/health",
        interval=60.0,
        timeout=0.1,
        max_failures=3,
        grace=60.0,
        stall_dumps=monitor,
    )
    thread = threading.Thread(target=watchdog.run_forever)
    thread.start()
    try:
        wait_until(lambda: watchdog.child is not None, timeout=10.0)
        assert thread.is_alive()
    finally:
        watchdog.request_stop()
        thread.join(timeout=20.0)

    records = _records(capsys.readouterr().out)
    assert any(
        record["event.name"] == "event_loop.stall_dump.unavailable"
        and record["severity"] == "ERROR"
        for record in records
    )


# --- G4: a slow native dump must not blind the next episode ------------------------

#: Beats, then two holds back to back — 4 s, then after 1 s of beating, 2 s —
#: writing each hold's last beat and its end as `CLOCK_MONOTONIC` ns.
_TWO_EPISODES = """\
import json, sys, time
from therapy.observability.stall_dump import SupervisorChannel
channel = SupervisorChannel.from_env(lambda pid, declaration: None)
def beat_for(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        channel.beat(time.monotonic_ns())
        time.sleep(0.02)
holds = []
beat_for(1.0)
# The second hold stays under `native_after_s`, with room for a stand-in
# py-spy started at nice 10 on a loaded host to finish inside it.
for hold_s in (4.0, 2.75):
    last_beat = time.monotonic_ns()
    channel.beat(last_beat)
    time.sleep(hold_s)
    holds.append([last_beat, time.monotonic_ns()])
    beat_for(1.0)
with open(sys.argv[1], "w") as handle:
    json.dump(holds, handle)
"""


def _eventually(predicate: Callable[[], bool], timeout: float) -> bool:
    """Whether `predicate` came true within `timeout`, polling the state it reads."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


@pytest.mark.usefixtures("fake_py_spy")
def test_a_slow_native_dump_never_blinds_the_next_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G4: one episode's 8 s native dump, then the next episode.

    The next episode's threshold dump is requested within the effective
    threshold plus one poll of its start, and the first episode's native dump,
    still running when that episode recovered, is reported stale rather than
    attributed to it.
    """
    monkeypatch.setenv("FAKE_PY_SPY", "slow_native")
    settings = StallDumpSettings(poll_s=0.25, heartbeat_dir=tmp_path)
    events: list[StallEvent] = []
    monitor = StallDumpMonitor(
        settings, emit=events.append, first_beat_s=30.0, inspector=_ThisHost()
    )
    timeline = tmp_path / "timeline.json"
    child: subprocess.Popen[bytes] | None = None
    monitor.start()
    try:
        child = subprocess.Popen(
            [sys.executable, "-c", _TWO_EPISODES, str(timeline)],
            env={**os.environ, **monitor.child_env()},
        )
        monitor.child_started(child.pid)
        child.wait(timeout=30.0)
        (first_start, first_end), (second_start, second_end) = cast(
            "list[list[int]]", json.loads(timeline.read_text())
        )

        def dumps_of(stall_start: int, reason: str) -> list[StallEvent]:
            return [
                event
                for event in events
                if event.name == STALL_DUMP_EVENT
                and event.fields.get("stall_started_monotonic_ns") == stall_start
                and event.fields.get("reason") == reason
            ]

        second_dumped = _eventually(
            lambda: bool(dumps_of(second_start, "threshold")), timeout=2.0
        )
        first_native_reported = _eventually(
            lambda: bool(dumps_of(first_start, "native")), timeout=2.0
        )
    finally:
        monitor.stop()
        if child is not None and child.poll() is None:
            child.kill()

    bound_ns = int((settings.effective_threshold_s + settings.poll_s) * 1e9)
    second = dumps_of(second_start, "threshold")
    assert second_dumped, (
        "the second episode got no threshold dump: the first episode's native "
        f"dump held the dumper. Dumps: {[(e.fields.get('reason'), e.outcome) for e in events if e.name == STALL_DUMP_EVENT]}"
    )
    requested = cast("int", second[0].fields["requested_monotonic_ns"])
    assert requested - second_start <= bound_ns, (
        f"requested {(requested - second_start) / 1e6:.1f} ms into the episode, "
        f"past {bound_ns / 1e6:.0f} ms"
    )
    # The contract, not just a request: a dump that read the second stall
    # while it lasted, with frames, attributed to it.
    dump = second[0]
    launched = cast("int", dump.fields["launched_monotonic_ns"])
    assert (dump.outcome, dump.fields["evidence"]) == ("success", "valid"), (
        f"the second episode's dump was {dump.outcome} ({dump.error_type})"
    )
    assert dump.fields["threads"], "the second episode's dump carries no frames"
    assert second_start <= launched < second_end, (
        f"launched {(launched - second_start) / 1e6:.1f} ms into a stall of "
        f"{(second_end - second_start) / 1e6:.1f} ms"
    )
    native = dumps_of(first_start, "native")
    assert first_native_reported, "the first episode's native dump was never reported"
    assert native[0].outcome == "stale", (
        "a native dump still running when its episode recovered at "
        f"{(first_end - first_start) / 1e6:.0f} ms was attributed to it: "
        f"{native[0].outcome} {native[0].error_type}"
    )
    assert "threads" not in native[0].fields or native[0].fields["threads"] == []


# --- G34 review: the restart bound and orphaned py-spy ----------------------------


#: A dumper that reads requests and never answers one.
_MUTE_HELPER = "import sys, time\nfor _ in sys.stdin:\n    pass\ntime.sleep(120)\n"


def _beat_once_without_declaring(port: int) -> str:
    """A child that beats once and hangs, never acknowledging a tracer, so no
    canary ever takes the pausing turn."""
    return (
        "import socket, time\n"
        "from therapy.observability.loop_heartbeat import LoopHeartbeatWriter\n"
        "server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"server.bind(('127.0.0.1', {port}))\n"
        "server.listen()\n"
        "LoopHeartbeatWriter.from_env().beat(time.monotonic_ns())\n"
        "connections = []\n"
        "while True:\n"
        "    connection, _address = server.accept()\n"
        "    connections.append(connection)\n"
    )


def _wall(record: dict[str, Any]) -> float:
    from datetime import datetime

    return datetime.strptime(
        str(record["timestamp"]), "%Y-%m-%dT%H:%M:%S.%fZ"
    ).timestamp()


def test_a_hang_restart_waits_no_longer_than_its_budget_on_a_mute_dumper(
    tmp_path: Path,
    free_port: FreePort,
    wait_until: WaitUntil,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Kill grace and helper replacement count against the 5 s budget too."""
    port = free_port()
    monitor = StallDumpMonitor(
        StallDumpSettings(dump_after_s=0.2, poll_s=0.05, heartbeat_dir=tmp_path),
        emit=log_stall_event,
        first_beat_s=30.0,
        runner_factory=lambda _settings: DumperClient(
            [sys.executable, "-c", _MUTE_HELPER]
        ),
        inspector=_ThisHost(),
    )
    watchdog = Watchdog(
        cmd=[sys.executable, "-c", _beat_once_without_declaring(port)],
        url=f"http://127.0.0.1:{port}/health",
        interval=0.1,
        timeout=0.2,
        max_failures=2,
        grace=2.0,
        stall_dumps=monitor,
    )
    thread = threading.Thread(target=watchdog.run_forever)
    thread.start()
    try:
        wait_until(lambda: watchdog.restart_count >= 1, timeout=30.0)
    finally:
        watchdog.request_stop()
        thread.join(timeout=60.0)

    records = _records(capsys.readouterr().out)
    threshold = _index(records, lambda r: r["event.name"] == "watchdog.probe.threshold")
    stopped = next(
        index
        for index, record in enumerate(records)
        if index > threshold and record["event.name"] == "watchdog.child.stop"
    )
    waited = _wall(records[stopped]) - _wall(records[threshold])
    print(f"[g34] threshold -> child stop: {waited:.3f} s")
    assert waited <= MAX_RESTART_BUDGET_S + 0.25, (
        f"the restart waited {waited:.3f} s on diagnostics, past the "
        f"{MAX_RESTART_BUDGET_S} s budget"
    )


def _block_successor_spawns(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Event, threading.Event, list[int]]:
    """Block every successor before it is spawned, but not the first helper."""
    spawn = DumperClient._spawn  # pyright: ignore[reportPrivateUsage]
    entered = threading.Event()
    release = threading.Event()
    spawned: list[int] = []

    def controlled_spawn(self: DumperClient) -> subprocess.Popen[bytes]:
        if spawned:
            entered.set()
            release.wait()
        process = spawn(self)
        spawned.append(process.pid)
        return process

    monkeypatch.setattr(DumperClient, "_spawn", controlled_spawn)
    return entered, release, spawned


def test_replacing_an_unresponsive_helper_never_holds_up_the_dump(
    monkeypatch: pytest.MonkeyPatch, wait_until: WaitUntil
) -> None:
    entered, release, _spawned = _block_successor_spawns(monkeypatch)
    client = DumperClient([sys.executable, "-c", _MUTE_HELPER])
    first_pid = client.pid
    deadline_ns = _within(2.0)
    outcomes: list[DumpOutcome] = []
    returned_at: list[int] = []
    returned = threading.Event()

    def run_dump() -> None:
        outcomes.append(client.dump(4321, mode="native", deadline_ns=deadline_ns))
        returned_at.append(time.monotonic_ns())
        returned.set()

    worker = threading.Thread(target=run_dump)
    worker.start()
    try:
        assert entered.wait(timeout=5.0), "the unresponsive helper was not condemned"
        assert returned.wait(timeout=0.25), "dump waited for the successor to spawn"
        assert not release.is_set()
        outcome = outcomes[0]
        assert returned_at[0] - deadline_ns <= 250_000_000
        assert not outcome.ok
        assert outcome.completed_ns is not None
        assert outcome.completed_ns - deadline_ns <= 250_000_000
        wait_until(lambda: not _pid_is_alive(first_pid), timeout=5.0)

        release.set()
        wait_until(lambda: client.pid != first_pid, timeout=5.0)
    finally:
        release.set()
        worker.join(timeout=5.0)
        client.close()


def test_a_dump_during_a_replacement_never_reaches_the_condemned_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release, _spawned = _block_successor_spawns(monkeypatch)
    send = DumperClient._send  # pyright: ignore[reportPrivateUsage]
    sent_to: list[int] = []

    def recording_send(
        self: DumperClient, process: subprocess.Popen[bytes], request: object
    ) -> bool:
        sent_to.append(process.pid)
        return send(self, process, request)

    monkeypatch.setattr(DumperClient, "_send", recording_send)
    client = DumperClient([sys.executable, "-c", _MUTE_HELPER])
    condemned_pid = client.pid
    first_returned = threading.Event()
    second_outcomes: list[DumpOutcome] = []
    second_returned_at: list[int] = []
    second_returned = threading.Event()

    def first_dump() -> None:
        client.dump(4321, mode="native", deadline_ns=_within(2.0))
        first_returned.set()

    first = threading.Thread(target=first_dump)
    first.start()
    try:
        assert entered.wait(timeout=5.0), "the first helper was not condemned"
        sent_to.clear()
        second_deadline_ns = _within(1.0)

        def second_dump() -> None:
            second_outcomes.append(
                client.dump(4321, mode="native", deadline_ns=second_deadline_ns)
            )
            second_returned_at.append(time.monotonic_ns())
            second_returned.set()

        second = threading.Thread(target=second_dump)
        second.start()
        assert second_returned.wait(timeout=1.25), (
            "a dump waited past its deadline for the replacement"
        )
        second.join(timeout=5.0)
        assert second_outcomes[0].error_type == "DumperUnresponsive"
        assert second_returned_at[0] - second_deadline_ns <= 250_000_000
        assert condemned_pid not in sent_to

        release.set()
        assert first_returned.wait(timeout=5.0)
        sent_to.clear()
        client.dump(4321, mode="native", deadline_ns=_within(1.0))
        assert sent_to
        assert condemned_pid not in sent_to
    finally:
        release.set()
        first.join(timeout=5.0)
        client.close()


def test_two_expiries_at_once_replace_the_helper_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn = DumperClient._spawn  # pyright: ignore[reportPrivateUsage]
    spawn_calls = 0
    successor_spawns = 0
    calls_lock = threading.Lock()
    successor_spawned = threading.Event()

    def counting_spawn(self: DumperClient) -> subprocess.Popen[bytes]:
        nonlocal spawn_calls, successor_spawns
        with calls_lock:
            spawn_calls += 1
            if spawn_calls > 1:
                successor_spawns += 1
                successor_spawned.set()
        return spawn(self)

    monkeypatch.setattr(DumperClient, "_spawn", counting_spawn)
    client = DumperClient([sys.executable, "-c", _MUTE_HELPER])
    start = threading.Barrier(3)
    outcomes: list[DumpOutcome] = []

    def dump_once() -> None:
        start.wait()
        outcomes.append(client.dump(4321, mode="native", deadline_ns=_within(2.0)))

    workers = [threading.Thread(target=dump_once) for _ in range(2)]
    for worker in workers:
        worker.start()
    try:
        start.wait()
        for worker in workers:
            worker.join(timeout=5.0)
        assert all(not worker.is_alive() for worker in workers)
        assert len(outcomes) == 2
        assert successor_spawned.wait(timeout=5.0)
        with calls_lock:
            assert successor_spawns == 1
    finally:
        client.close()


@pytest.mark.usefixtures("fake_py_spy")
def test_a_failed_successor_is_reported_once_and_retried_by_the_next_dump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn = DumperClient._spawn  # pyright: ignore[reportPrivateUsage]
    spawn_calls = 0
    failing = True

    def failing_successor(self: DumperClient) -> subprocess.Popen[bytes]:
        nonlocal spawn_calls
        spawn_calls += 1
        if spawn_calls > 1 and failing:
            raise OSError("successor spawn failed")
        return spawn(self)

    monkeypatch.setattr(DumperClient, "_spawn", failing_successor)
    client = _client()
    try:
        first_pid = client.pid
        os.kill(first_pid, signal.SIGKILL)
        # Exited before the dump starts, so the dump itself condemns it and waits.
        client._process.wait()  # pyright: ignore[reportPrivateUsage]
        lost = client.dump(4321, mode="nonblocking", deadline_ns=_within(10.0))
        calls_after_failure = spawn_calls
        failing = False
        recovered = client.dump(4321, mode="nonblocking", deadline_ns=_within(10.0))
        replacement_pid = client.pid
    finally:
        client.close()

    assert lost.error_type == "DumperUnresponsive"
    assert "successor spawn failed" in lost.stderr
    # One failed successor, reported: not respawned in a loop until the deadline.
    assert calls_after_failure == 2
    assert recovered.ok
    assert replacement_pid != first_pid


@pytest.mark.usefixtures("fake_py_spy")
def test_a_replacer_that_cannot_start_leaves_the_next_dump_free_to_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused: list[str] = []

    class RefusingOnce(threading.Thread):
        """What a process out of threads does to the replacer, once."""

        def start(self) -> None:
            if self.name == "therapy-stall-dump-replace" and not refused:
                refused.append(self.name)
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(threading, "Thread", RefusingOnce)
    client = _client()
    try:
        first_pid = client.pid
        os.kill(first_pid, signal.SIGKILL)
        client._process.wait()  # pyright: ignore[reportPrivateUsage]
        lost = client.dump(4321, mode="nonblocking", deadline_ns=_within(10.0))
        recovered = client.dump(4321, mode="nonblocking", deadline_ns=_within(10.0))
        replacement_pid = client.pid
    finally:
        client.close()

    assert refused, "the replacer was never refused"
    assert lost.error_type == "DumperUnresponsive"
    assert recovered.ok
    assert replacement_pid != first_pid


def test_a_dump_cancelled_while_its_helper_is_replaced_ends_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release, _spawned = _block_successor_spawns(monkeypatch)
    client = DumperClient([sys.executable, "-c", _MUTE_HELPER])
    first = threading.Thread(
        target=lambda: client.dump(4321, mode="native", deadline_ns=_within(2.0))
    )
    first.start()
    try:
        assert entered.wait(timeout=5.0), "the unresponsive helper was not condemned"
        cancel = threading.Event()
        cancel.set()
        deadline_ns = _within(10.0)
        cancelled = client.dump(
            4321, mode="native", deadline_ns=deadline_ns, cancel=cancel
        )
        returned = time.monotonic_ns()
        assert not release.is_set()
    finally:
        release.set()
        first.join(timeout=5.0)
        client.close()

    assert cancelled.error_type == "Cancelled"
    # Long before its answer window: a recovered stall frees the pausing turn.
    assert deadline_ns - returned > 5_000_000_000


def test_closing_during_a_replacement_leaves_no_helper_behind(
    monkeypatch: pytest.MonkeyPatch, wait_until: WaitUntil
) -> None:
    entered, release, spawned = _block_successor_spawns(monkeypatch)
    client = DumperClient([sys.executable, "-c", _MUTE_HELPER])
    dump_returned = threading.Event()
    close_returned = threading.Event()

    def run_dump() -> None:
        client.dump(4321, mode="native", deadline_ns=_within(2.0))
        dump_returned.set()

    def close() -> None:
        client.close()
        close_returned.set()

    dump_worker = threading.Thread(target=run_dump)
    dump_worker.start()
    close_worker: threading.Thread | None = None
    try:
        assert entered.wait(timeout=5.0), "the unresponsive helper was not condemned"
        close_worker = threading.Thread(target=close)
        close_worker.start()
        assert close_returned.wait(timeout=1.25), (
            "close waited for the blocked successor spawn"
        )
        release.set()
        assert dump_returned.wait(timeout=5.0)
        wait_until(lambda: len(spawned) >= 2, timeout=5.0)
        wait_until(lambda: all(not _pid_is_alive(pid) for pid in spawned), timeout=5.0)
    finally:
        release.set()
        dump_worker.join(timeout=5.0)
        if close_worker is not None:
            close_worker.join(timeout=5.0)


#: A helper that launches py-spy as the real one does — recording its pid where
#: the request says, before py-spy can run — and dies before acknowledging it.
_DYING_HELPER = """\
import json, os, subprocess, sys
request = json.loads(sys.stdin.readline())
command = [sys.argv[1], "dump", "--pid", str(request["pid"]), "--json"]
record = request.get("record")
if record:
    with open(record, "w") as launching:
        launching.write("launching\\n")
    command = ["sh", "-c", 'echo $$ > "$0" && exec "$@"', record, *command]
spy = subprocess.Popen(
    command,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
with open(sys.argv[2], "w") as witness:
    witness.write(str(spy.pid))
os._exit(0)
"""


def test_a_py_spy_whose_helper_died_before_acknowledging_it_is_still_killed(
    tmp_path: Path,
    fake_py_spy: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait_until: WaitUntil,
) -> None:
    witness = tmp_path / "spawned.pid"
    monkeypatch.setenv("FAKE_PY_SPY", "slow")
    client = DumperClient(
        [sys.executable, "-c", _DYING_HELPER, str(fake_py_spy), str(witness)]
    )
    spy: int | None = None
    try:
        started = time.monotonic()
        outcome = client.dump(4321, mode="locked", deadline_ns=_within(3.0))
        took = time.monotonic() - started
        wait_until(lambda: witness.exists() and witness.read_text() != "", timeout=10.0)
        spawned = int(witness.read_text())
        spy = spawned
        assert not outcome.ok
        assert took <= 3.25, f"the dump took {took:.3f} s against a 3 s deadline"
        assert _eventually(lambda: not _pid_is_alive(spawned), timeout=5.0), (
            f"py-spy {spy} outlived its helper and the request it served"
        )
    finally:
        if spy is not None and _pid_is_alive(spy):
            os.kill(spy, signal.SIGKILL)
        client.close()
