"""Dump a frozen event loop's threads from outside the process (AC-15 blind spot 2).

Native code that holds the GIL freezes the loop and every in-process observer
with it: each one is a Python thread and needs the GIL to look. The only
observer that cannot be starved that way is another process. So the PID-1
supervisor watches the loop heartbeat (`therapy.observability.loop_heartbeat`)
and, when it goes stale, has `py-spy` read every thread's stack straight out of
the server's memory — the GIL holder marked, native frames on request.

Three processes, deliberately:

* the **server** beats into the shared channel and, under Yama, declares the
  dumper the channel names as the one process allowed to ptrace it
  (`SupervisorChannel`, `declare_stall_dumper`);
* the **dumper** is a long-lived helper the supervisor starts in its own branch
  of the process tree, at `nice(10)`. Yama extends a declared tracer's
  permission to its descendants, so the tracer must not be the supervisor (an
  ancestor of the server and of everything the server starts) and never PID 1.
  Only the helper's own `py-spy` children inherit the grant. It serves requests
  concurrently, each py-spy in its own process group, so cancelling one dump
  kills that py-spy alone; a replaced helper's pid reaches the running server
  through the channel, which re-declares it;
* the **supervisor** runs `StallDumpMonitor`, which decides when to dump and
  reports each dump as one bounded, structured `event_loop.stall_dump` record.

One monitor per loop (`StallDumpMonitors`): the server's, the inference
service's, and one per configured conversation worker (`worker-1` ..
`worker-N`). Every loop but the server's runs in a process the server starts
and restarts on its own, so its monitor learns the pid it watches from the
heartbeat record, validated by starttime, follows each replacement's fresh
channel, and tags every record with its role and pid. All share one pausing
turn and one native CPU budget.

Per stall episode: a non-pausing `--nonblocking` dump at the threshold; one
pausing `--native` dump once the stall reaches `native_after_s`; then a
`--nonblocking` dump every `repeat_every_s`, all capped per episode. A
`--native` dump is also taken before any hang restart, within a fixed budget
that diagnostics never exceed — the server is down for as long as it lasts —
unless the episode already holds one to reuse. Native dumps are rate-limited by the CPU they actually cost.

Dumps never queue behind each other's episodes. Non-pausing reads run at once
and side by side; the kernel allows one tracer per thread, so pausing ones
(native, locked, the canary) take turns, and a collision is reported as
`TracerBusy` and retried once. py-spy reports no capture time, so a dump is
evidence for a stall only if it launched after the stall began and the stall
was still open — no new beat — once it completed. A dump still running when
its episode recovers is cancelled, which detaches py-spy and resumes the
server, and every dump that fails the rule is reported `stale`, without frames.

The threshold is judged on polls, and the channel holds only the latest beat,
so a stall is dumped for certain only once it lasts `dump_after_s + poll_s`
(`StallDumpSettings.effective_threshold_s`); a shorter one is dumped only if a
poll happens to land inside it.

A `--nonblocking` read races any thread that is running: frames and code
objects change under the reader and `process_vm_readv` fails (`Bad address`).
So every request is a short chain of modes tried at once under one deadline,
stopping at the first that works — `nonblocking` falls back to `locked`
(py-spy's default, which pauses the process for the read), and `native` to
`nonblocking` and then `locked` (py-spy refuses `--native` with
`--nonblocking`). The record lists every attempt with its own launch and
completion times and CPU cost, and names the one whose frames it carries. A canary proves,
for every dumper pid the server has declared, that the dumper can read the
server at all, because a lane with Yama scope 0 can never show otherwise. It
runs `locked`: that needs ptrace attach as well as the memory read, the
superset every fallback and the native dump rely on, and it cannot race.
"""

from __future__ import annotations

import ctypes
import errno
import io
import json
import os
import select
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, Final, Literal, Protocol, cast

from therapy.observability.loop_heartbeat import (
    HEARTBEAT_PATH_ENV,
    INFERENCE_LOOP,
    SERVER_LOOP,
    HeartbeatRecord,
    LoopHeartbeatReader,
    LoopHeartbeatWriter,
    LoopRole,
    ProcessInspector,
    ProcFs,
    ancestors,
    descends_from,
    publishes_own_channel,
    supervisor_channel_path,
    worker_loop_roles,
)
from therapy.observability.stall_evidence import (
    GuestPulse,
    GuestRelayWriteFailure,
    LoopPulse,
    read_loop_scheduler,
    read_steal,
    read_throttle,
    write_guest_pulse,
)

PY_SPY_ENV: Final = "THERAPY_PY_SPY"

STALL_DUMP_EVENT: Final = "event_loop.stall_dump"
CANARY_EVENT: Final = "event_loop.stall_dump.ready"
TRACER_EVENT: Final = "event_loop.stall_dump.tracer"
UNACKNOWLEDGED_EVENT: Final = "event_loop.stall_dump.tracer_unacknowledged"
UNAVAILABLE_EVENT: Final = "event_loop.stall_dump.unavailable"
MISSING_BEAT_EVENT: Final = "event_loop.heartbeat.missing"
UNREADABLE_BEAT_EVENT: Final = "event_loop.heartbeat.unreadable"
INVALID_BEAT_EVENT: Final = "event_loop.heartbeat.invalid"
MONITOR_FAILURE_EVENT: Final = "event_loop.stall_dump.monitor"

#: The same floor `watch_event_loop_stalls` reports at in production.
DEFAULT_DUMP_AFTER_S: Final = 1.0

#: The most a hang restart may wait on diagnostics.
MAX_RESTART_BUDGET_S: Final = 5.0

_PR_SET_PTRACER: Final = 0x59616D61

#: Event size bounds. The GIL holder's stack is the finding and is kept
#: deepest; everything else is context, and every string is bounded.
_HOLDER_FRAMES: Final = 64
_OTHER_FRAMES: Final = 8
_MAX_THREADS: Final = 64
_MAX_EVENT_BYTES: Final = 32 * 1024
#: Room left for the fixed fields the supervisor's log adds to every record.
_SCHEMA_RESERVE_BYTES: Final = 1024
_MAX_FRAME_CHARS: Final = 256
_MAX_NAME_CHARS: Final = 64
_MAX_STDERR_CHARS: Final = 1024

#: How much sooner than its deadline the helper is told to give up on py-spy,
#: so its own answer arrives before the supervisor stops waiting for it.
_HELPER_MARGIN_S: Final = 0.25

type JsonValue = (
    str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]
)
type EventOutcome = Literal["success", "error", "timeout", "stale"]
type EventSeverity = Literal["INFO", "WARNING", "ERROR"]
type DumpReason = Literal["threshold", "native", "repeat", "before_restart"]
type DumpMode = Literal["nonblocking", "locked", "native"]
type TracerOutcome = Literal["declared", "unsupported", "refused", "error"]

#: Wire codes for `TracerOutcome` in the channel's acknowledgement slot.
_TRACER_OUTCOMES: Final[tuple[TracerOutcome, ...]] = (
    "declared",
    "unsupported",
    "refused",
    "error",
)


def _tracer_outcome(code: int | None) -> TracerOutcome | None:
    if code is None or not 1 <= code <= len(_TRACER_OUTCOMES):
        return None
    return _TRACER_OUTCOMES[code - 1]


# --- server side -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TracerDeclaration:
    """What became of the server's request to let a dumper trace it."""

    outcome: TracerOutcome
    error_type: str | None = None


def declare_stall_dumper(
    pid: int, inspector: ProcessInspector | None = None
) -> TracerDeclaration:
    """Allow the supervisor's dumper, and only it, to ptrace this process.

    The pid is refused when it is PID 1 or one of this process's ancestors:
    Yama extends the grant to the tracer's descendants, and an ancestor's
    descendants are this server and everything it starts. Where Yama is absent
    `prctl` answers `EINVAL`; nothing restricts ptrace there, so that is
    `unsupported`, not an error.
    """
    if pid <= 1:
        return TracerDeclaration("refused", "InvalidPid")
    if pid in ancestors(os.getpid(), inspector or ProcFs()):
        return TracerDeclaration("refused", "TracerIsAncestor")
    if not sys.platform.startswith("linux"):
        return TracerDeclaration("unsupported", "NotLinux")
    libc = ctypes.CDLL(None, use_errno=True)
    result = cast(
        "int",
        libc.prctl(
            ctypes.c_int(_PR_SET_PTRACER),
            ctypes.c_ulong(pid),
            ctypes.c_ulong(0),
            ctypes.c_ulong(0),
            ctypes.c_ulong(0),
        ),
    )
    if result == 0:
        return TracerDeclaration("declared")
    code = ctypes.get_errno()
    if code == errno.EINVAL:
        return TracerDeclaration("unsupported", "YamaAbsent")
    return TracerDeclaration("error", errno.errorcode.get(code, str(code)))


class SupervisorChannel:
    """The server's end: beat, and keep the dumper the supervisor names declared.

    Called on the loop thread once per heartbeat. The tracer check is one
    seqlocked read; a declaration runs only when the named pid changes — at the
    first beat, and after the supervisor replaces its dumper.
    """

    def __init__(
        self,
        writer: LoopHeartbeatWriter,
        on_declared: Callable[[int, TracerDeclaration], None],
        inspector: ProcessInspector | None = None,
    ) -> None:
        self._writer = writer
        self._on_declared = on_declared
        self._inspector = inspector
        self._declared = 0

    @classmethod
    def from_env(
        cls,
        on_declared: Callable[[int, TracerDeclaration], None],
        role: LoopRole = SERVER_LOOP,
    ) -> SupervisorChannel | None:
        """`role`'s channel, `None` when unsupervised; raises when unusable."""
        writer = LoopHeartbeatWriter.from_env(role)
        return None if writer is None else cls(writer, on_declared)

    def beat(self, monotonic_ns: int) -> None:
        self._writer.beat(monotonic_ns)
        requested = self._writer.requested_tracer()
        if not requested or requested == self._declared:
            return
        declaration = declare_stall_dumper(requested, self._inspector)
        self._writer.acknowledge_tracer(
            requested, _TRACER_OUTCOMES.index(declaration.outcome) + 1
        )
        self._declared = requested
        self._on_declared(requested, declaration)

    def close(self) -> None:
        self._writer.close()


# --- py-spy output -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ThreadStack:
    """One thread as py-spy saw it; frames innermost first."""

    thread_id: int
    os_thread_id: int | None
    name: str | None
    active: bool
    #: py-spy's "(gil)" mark. py-spy reads the interpreter's last GIL holder,
    #: not whether the GIL is held right now, so it is named for what it is.
    last_gil_holder: bool
    frames: tuple[str, ...]


def _frame_label(raw: Mapping[str, object]) -> str:
    name = str(raw.get("name", "?"))
    short = raw.get("short_filename")
    filename = str(
        short if isinstance(short, str) and short else raw.get("filename", "?")
    )
    line = raw.get("line")
    label = (
        f"{name} ({filename}:{line})"
        if isinstance(line, int) and line
        else (f"{name} ({filename})")
    )
    return label[:_MAX_FRAME_CHARS]


def parse_dump(stdout: str) -> tuple[ThreadStack, ...]:
    """Validate `py-spy dump --json` output; `ValueError` when it is not that."""
    try:
        document: object = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("py-spy output is not JSON") from exc
    if not isinstance(document, list):
        raise ValueError("py-spy output is not a list of threads")
    threads: list[ThreadStack] = []
    for raw_thread in cast("list[object]", document):
        if not isinstance(raw_thread, dict):
            raise ValueError("py-spy thread entry is not an object")
        thread = cast("dict[str, object]", raw_thread)
        thread_id = thread.get("thread_id")
        raw_frames = thread.get("frames")
        if not isinstance(thread_id, int) or not isinstance(raw_frames, list):
            raise ValueError("py-spy thread entry lacks thread_id or frames")
        frames: list[str] = []
        for raw_frame in cast("list[object]", raw_frames):
            if not isinstance(raw_frame, dict):
                raise ValueError("py-spy frame is not an object")
            frames.append(_frame_label(cast("dict[str, object]", raw_frame)))
        os_thread_id = thread.get("os_thread_id")
        name = thread.get("thread_name")
        threads.append(
            ThreadStack(
                thread_id=thread_id,
                os_thread_id=os_thread_id if isinstance(os_thread_id, int) else None,
                name=name[:_MAX_NAME_CHARS] if isinstance(name, str) else None,
                active=thread.get("active") is True,
                last_gil_holder=thread.get("owns_gil") is True,
                frames=tuple(frames),
            )
        )
    return tuple(threads)


def _thread_entry(thread: ThreadStack, depth: int) -> dict[str, JsonValue]:
    frames: list[JsonValue] = [
        frame[:_MAX_FRAME_CHARS] for frame in thread.frames[:depth]
    ]
    return {
        "thread_id": thread.thread_id,
        "os_thread_id": thread.os_thread_id,
        "name": None if thread.name is None else thread.name[:_MAX_NAME_CHARS],
        "active": thread.active,
        "last_gil_holder": thread.last_gil_holder,
        "frames": frames,
        "frames_total": len(thread.frames),
    }


def _encoded_size(value: object) -> int:
    # Default separators: what the supervisor's log writes.
    return len(json.dumps(value).encode())


def bounded_threads(
    threads: Sequence[ThreadStack], budget_bytes: int = _MAX_EVENT_BYTES
) -> tuple[list[dict[str, JsonValue]], bool]:
    """The threads as event entries within `budget_bytes`, and whether cut.

    The GIL holder goes first and keeps the deepest stack; over budget the
    other threads lose frames before they lose their place, and only then does
    the holder's own stack shrink, or, past that, go too.
    """
    ordered = sorted(threads, key=lambda thread: not thread.last_gil_holder)
    shown = ordered[:_MAX_THREADS]
    entries = [
        _thread_entry(
            thread, _HOLDER_FRAMES if thread.last_gil_holder else _OTHER_FRAMES
        )
        for thread in shown
    ]
    truncated = len(ordered) > len(shown) or any(
        len(cast("list[JsonValue]", entry["frames"])) < len(thread.frames)
        for entry, thread in zip(entries, shown, strict=True)
    )
    if _encoded_size(entries) <= budget_bytes:
        return entries, truncated
    for entry in entries[1:]:
        entry["frames"] = cast("list[JsonValue]", entry["frames"])[:1]
    while _encoded_size(entries) > budget_bytes and len(entries) > 1:
        entries.pop()
    while entries and _encoded_size(entries) > budget_bytes:
        frames = cast("list[JsonValue]", entries[0]["frames"])
        if not frames:
            entries.pop()
            break
        entries[0]["frames"] = frames[: len(frames) // 2]
    return entries, True


# --- the dumper helper ---------------------------------------------------------


def _resolve_py_spy() -> str | None:
    configured = os.environ.get(PY_SPY_ENV)
    if configured:
        return configured
    beside_interpreter = Path(sys.executable).with_name("py-spy")
    if beside_interpreter.is_file():
        return str(beside_interpreter)
    return shutil.which("py-spy")


#: The py-spy flags for each mode; `locked` is py-spy's default.
_MODE_FLAGS: Final[dict[str, tuple[str, ...]]] = {
    "nonblocking": ("--nonblocking",),
    "locked": (),
    "native": ("--native",),
}

#: What each requested mode falls back to, in order, when it fails.
_FALLBACKS: Final[dict[DumpMode, tuple[DumpMode, ...]]] = {
    "nonblocking": ("nonblocking", "locked"),
    "locked": ("locked",),
    "native": ("native", "nonblocking", "locked"),
}

#: The modes that ptrace-attach and stop the server. The kernel allows one
#: tracer per thread, so two of these cannot overlap.
_PAUSING_MODES: Final[frozenset[str]] = frozenset({"locked", "native"})

#: What py-spy prints when another tracer already holds the target.
_TRACER_BUSY_MARKERS: Final = ("Failed to suspend", "Operation not permitted")

#: How long a killed py-spy's helper gets to report it before the helper
#: itself is taken for wedged.
_KILL_GRACE_S: Final = 1.0

#: Kept back from a dump's deadline for tearing it down if it overruns —
#: killing its py-spy, waiting for the helper's answer, condemning the helper —
#: so the whole request still ends by the deadline.
_TEARDOWN_RESERVE_S: Final = 0.5

#: Kept back from the helper's grace for condemning it: signals and a thread
#: start. Its successor is spawned off the caller's path.
_FOREGROUND_RESERVE_S: Final = 0.05

#: How often a waiting request looks at its cancel flag.
_WAIT_SLICE_S: Final = 0.05

#: Lower than the server, so a dump's CPU never competes with the hold it is
#: diagnosing on equal terms. Inherited by every py-spy the helper starts.
_HELPER_NICENESS: Final = 10


def _kill_group(pid: int) -> None:
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def _read_all(stream: IO[bytes] | None, into: list[bytes]) -> None:
    if stream is not None:
        into.append(stream.read())


#: What a record holds between the decision to launch and py-spy's pid.
_LAUNCHING: Final = "launching"

#: Records the shell's own pid — py-spy's, once `exec` replaces it — before
#: py-spy runs at all, so no attach can happen that the supervisor cannot find.
_RECORD_THEN_EXEC: Final = (
    'test -f "$0.allowed" && echo $$ > "$0" '
    '&& test -f "$0.allowed" && exec "$@"'
)


def _py_spy_command(py_spy: str, pid: int, mode: str, record: str | None) -> list[str]:
    command = [py_spy, "dump", "--pid", str(pid), "--json", *_MODE_FLAGS[mode]]
    return ["sh", "-c", _RECORD_THEN_EXEC, record, *command] if record else command


def _run_py_spy(
    py_spy: str | None,
    pid: int,
    *,
    mode: str,
    timeout_s: float,
    on_started: Callable[[int], None],
    record: str | None = None,
) -> dict[str, JsonValue]:
    """One py-spy run in its own process group; its CPU time from `wait4`.

    With `record`, py-spy's pid is in that file before py-spy runs, which is
    how the supervisor reaches a py-spy whose start this helper never got to
    acknowledge. The timeout and the reap do not depend on the acknowledgement.
    """
    if py_spy is None:
        return {"error_type": "PySpyMissing", "stdout": "", "stderr": ""}
    if mode not in _MODE_FLAGS:
        return {"error_type": "UnknownMode", "stdout": "", "stderr": ""}
    if not os.access(py_spy, os.X_OK):
        return {"error_type": "PySpyMissing", "stdout": "", "stderr": py_spy}
    try:
        if record:
            # A launch is under way from here on: the supervisor waits for a
            # pid to replace this rather than concluding nothing ran.
            Path(record).write_text(f"{_LAUNCHING}\n")
        # Its own group: cancelling this dump must never touch its siblings.
        process = subprocess.Popen(
            _py_spy_command(py_spy, pid, mode, record),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        return {"error_type": type(exc).__name__, "stdout": "", "stderr": str(exc)}
    expired = threading.Event()

    def expire() -> None:
        expired.set()
        _kill_group(process.pid)

    timer = threading.Timer(timeout_s, expire)
    timer.daemon = True
    timer.start()
    stdout: list[bytes] = []
    stderr: list[bytes] = []
    readers = [
        threading.Thread(target=_read_all, args=(process.stdout, stdout), daemon=True),
        threading.Thread(target=_read_all, args=(process.stderr, stderr), daemon=True),
    ]
    for reader in readers:
        reader.start()
    try:
        on_started(process.pid)
    except Exception:  # noqa: BLE001 - an unsent acknowledgement must not skip the reap
        pass
    _, status, usage = os.wait4(process.pid, 0)
    timer.cancel()
    for reader in readers:
        reader.join()
    if record:
        with suppress(OSError):
            os.unlink(record)
    returncode = os.waitstatus_to_exitcode(status)
    process.returncode = returncode
    if expired.is_set():
        error_type: str | None = "TimeoutExpired"
    elif returncode < 0:
        error_type = "PySpyKilled"
    else:
        error_type = None if returncode == 0 else "PySpyFailed"
    return {
        "error_type": error_type,
        "stdout": b"".join(stdout).decode("utf-8", errors="replace"),
        "stderr": b"".join(stderr).decode("utf-8", errors="replace"),
        "cpu_ms": round((usage.ru_utime + usage.ru_stime) * 1000, 3),
    }


class _LiveChildren:
    """The helper's py-spy children that are still unreaped, and only those.

    An unreaped child's pid cannot be reused, so killing what is in here never
    touches an unrelated process; a reaped one leaves at once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pids: set[int] = set()

    def add(self, pid: int) -> None:
        with self._lock:
            self._pids.add(pid)

    def discard(self, pid: int) -> None:
        with self._lock:
            self._pids.discard(pid)

    def kill_all(self) -> None:
        with self._lock:
            pids = list(self._pids)
        for pid in pids:
            _kill_group(pid)

    def __len__(self) -> int:
        with self._lock:
            return len(self._pids)


def serve_dump_requests(requests: IO[bytes], responses: IO[bytes]) -> int:
    """The helper: run each request's py-spy at once, beside any already running.

    Requests and responses are JSON lines carrying the caller's request id, so
    answers that arrive out of order still reach the request they answer. Each
    py-spy's pid is written to the request's record before it runs, then
    acknowledged; either lets the supervisor cancel exactly that dump. EOF —
    the supervisor going away — ends the helper and every dump still running.
    """
    with suppress(OSError):
        os.nice(_HELPER_NICENESS)
    py_spy = _resolve_py_spy()
    write_lock = threading.Lock()
    live = _LiveChildren()

    def respond(payload: dict[str, JsonValue]) -> None:
        with write_lock:
            responses.write(json.dumps(payload).encode() + b"\n")
            responses.flush()

    def serve(
        request_id: int, pid: int, mode: str, timeout_s: float, record: str | None
    ) -> None:
        spy_pid: list[int] = []

        def started(child: int) -> None:
            spy_pid.append(child)
            live.add(child)
            respond({"id": request_id, "event": "started", "spy_pid": child})

        try:
            result = _run_py_spy(
                py_spy,
                pid,
                mode=mode,
                timeout_s=timeout_s,
                on_started=started,
                record=record,
            )
        finally:
            for child in spy_pid:
                live.discard(child)
        with suppress(OSError, ValueError):
            respond({"id": request_id, "event": "done", **result})

    for line in requests:
        request_id: int | None = None
        try:
            request = cast("dict[str, object]", json.loads(line))
            request_id = int(cast("int", request["id"]))
            pid = int(cast("int", request["pid"]))
            mode = str(request["mode"])
            timeout_s = float(cast("float", request["timeout_s"]))
            raw_record = request.get("record")
            record = raw_record if isinstance(raw_record, str) else None
        except (ValueError, KeyError, TypeError) as exc:
            if request_id is not None:
                respond(
                    {
                        "id": request_id,
                        "event": "done",
                        "error_type": type(exc).__name__,
                        "stdout": "",
                        "stderr": "",
                    }
                )
            continue
        threading.Thread(
            target=serve, args=(request_id, pid, mode, timeout_s, record), daemon=True
        ).start()
    live.kill_all()
    return 0


@dataclass(frozen=True, slots=True)
class DumpOutcome:
    """What one dump attempt produced, and when it actually ran."""

    threads: tuple[ThreadStack, ...] = ()
    error_type: str | None = None
    stderr: str = ""
    #: `CLOCK_MONOTONIC` ns when the request left for py-spy; `None` when it
    #: never did.
    launched_ns: int | None = None
    completed_ns: int | None = None
    #: CPU py-spy itself burned, user plus system.
    cpu_ms: float | None = None

    @property
    def ok(self) -> bool:
        return self.error_type is None


def tracer_busy(outcome: DumpOutcome) -> bool:
    """Whether py-spy failed because another tracer already held the target."""
    return outcome.error_type == "PySpyFailed" and any(
        marker in outcome.stderr for marker in _TRACER_BUSY_MARKERS
    )


class DumpRunner(Protocol):
    """Whatever performs dumps for the monitor; the dumper helper in production."""

    @property
    def pid(self) -> int: ...

    def dump(
        self,
        pid: int,
        *,
        mode: DumpMode,
        deadline_ns: int,
        cancel: threading.Event | None = None,
    ) -> DumpOutcome:
        """One attempt, ended by its result, `deadline_ns` or `cancel`.

        Concurrent calls run concurrently. A cancelled or expired attempt has
        its py-spy killed, which detaches it and resumes the server.
        """
        ...

    def close(self) -> None: ...


@dataclass(slots=True)
class _Pending:
    """One request in flight to the helper."""

    process: subprocess.Popen[bytes]
    #: Where the helper's launch writes py-spy's pid before py-spy runs.
    record: Path
    done: threading.Event = field(default_factory=threading.Event)
    spy_pid: int | None = None
    kill_requested: bool = False
    response: dict[str, object] | None = None
    reaped: bool = False


_STDLIB_SELECT = select.select


class DumperClient:
    """The supervisor's handle on the dumper helper process."""

    def __init__(self, command: Sequence[str]) -> None:
        self._command = list(command)
        self.tracer_ready: Callable[[int, int], bool] | None = None
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._pending: dict[int, _Pending] = {}
        self._next_id = 1
        self._closed = False
        self._replacement: tuple[subprocess.Popen[bytes], threading.Event] | None = None
        #: Why the last successor failed to start; the next condemnation retries.
        self._spawn_error = ""
        self._records = Path(tempfile.mkdtemp(prefix="therapy-stall-dump-"))
        #: Helpers whose stdout reached EOF: their reader has seen them go.
        self._helpers_at_eof: weakref.WeakSet[subprocess.Popen[bytes]] = (
            weakref.WeakSet()
        )
        self._process = self._spawn()

    @classmethod
    def spawn(cls, _settings: StallDumpSettings) -> DumperClient:
        return cls([sys.executable, "-m", "therapy.observability.stall_dump"])

    @property
    def pid(self) -> int:
        return self._process.pid

    def _spawn(self) -> subprocess.Popen[bytes]:
        # Its own session: the server's group is killed on a hang restart and
        # the dumper must outlive it.
        process = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=True,
            bufsize=0,
        )
        assert process.stdin is not None
        os.set_blocking(process.stdin.fileno(), False)
        assert process.stdout is not None
        process.stdout = io.BufferedReader(cast("io.RawIOBase", process.stdout))
        threading.Thread(
            target=self._read_responses,
            args=(process,),
            name="therapy-stall-dump-responses",
            daemon=True,
        ).start()
        return process

    def dump(
        self,
        pid: int,
        *,
        mode: DumpMode,
        deadline_ns: int,
        cancel: threading.Event | None = None,
    ) -> DumpOutcome:
        # Everything, the teardown of a dump that overruns included, ends by
        # `deadline_ns`: a hang restart is waiting on it.
        launched = _now()
        answer_by = deadline_ns - int(_TEARDOWN_RESERVE_S * 1e9)
        while True:
            with self._lock:
                if self._closed:
                    return DumpOutcome(
                        error_type="DumperUnresponsive",
                        launched_ns=launched,
                        completed_ns=_now(),
                    )
                process = self._process
                if process.poll() is not None or process in self._helpers_at_eof:
                    self._condemn_locked(process)
                replacement = self._replacement
                if replacement is not None and replacement[0] is self._process:
                    condemned, replacement_done = replacement
                else:
                    request_id = self._next_id
                    self._next_id += 1
                    pending = _Pending(
                        self._process, self._records / f"{request_id}.pid"
                    )
                    try:
                        Path(f"{pending.record}.allowed").touch()
                    except OSError as error:
                        return DumpOutcome(
                            error_type="PermitUnavailable",
                            stderr=str(error),
                            completed_ns=_now(),
                        )
                    self._pending[request_id] = pending
                    break
            replaced = self._await_replacement(replacement_done, answer_by, cancel)
            if replaced is None:
                return DumpOutcome(
                    error_type="Cancelled", launched_ns=launched, completed_ns=_now()
                )
            with self._lock:
                # A successor that failed to start leaves the condemned helper
                # current: report it now rather than condemn it again in a loop.
                failed = replaced and self._process is condemned
                spawn_error = self._spawn_error if failed else ""
            if not replaced or failed:
                return DumpOutcome(
                    error_type="DumperUnresponsive",
                    stderr=spawn_error,
                    launched_ns=launched,
                    completed_ns=_now(),
                )
        timeout_s = (answer_by - _now()) / 1e9 - _HELPER_MARGIN_S
        if timeout_s <= 0:
            self._finish_pending(request_id, pending)
            return DumpOutcome(error_type="DeadlineExceeded")
        if self.tracer_ready is not None and not self.tracer_ready(pid, process.pid):
            self._finish_pending(request_id, pending)
            return DumpOutcome(
                error_type="TracerNotDeclared", launched_ns=launched, completed_ns=_now()
            )
        request = {
            "deadline_ns": answer_by,
            "id": request_id,
            "pid": pid,
            "mode": mode,
            "timeout_s": timeout_s,
            "record": str(pending.record),
        }
        try:
            if not self._send(pending.process, request):
                with self._lock:
                    self._condemn_locked(pending.process)
                return DumpOutcome(
                    error_type="DumperUnresponsive",
                    launched_ns=launched,
                    completed_ns=_now(),
                )
            ended = self._await(pending, answer_by, cancel)
            # Judged now, before any teardown of ours can end a silent helper: a
            # helper that already exited is lost, however late its reader runs.
            helper_exited = ended == "expired" and self._helper_exited(pending.process)
            helper_lost = (pending.response or {}).get("error_type") == (
                "DumperUnresponsive"
            )
            if ended != "done" or helper_lost:
                self._settle(pending, deadline_ns)
            if ended != "done":
                grace = min(
                    _KILL_GRACE_S,
                    max(
                        0.0,
                        (deadline_ns - _now()) / 1e9 - _FOREGROUND_RESERVE_S,
                    ),
                )
                if not pending.done.wait(timeout=grace):
                    with self._lock:
                        self._condemn_locked(pending.process)
            completed = _now()
        finally:
            self._finish_pending(request_id, pending)
        response = pending.response or {}
        if ended == "cancelled":
            return DumpOutcome(
                error_type="Cancelled",
                launched_ns=launched,
                completed_ns=completed,
                cpu_ms=_cpu_ms(response),
            )
        if ended == "expired":
            return DumpOutcome(
                error_type="DumperUnresponsive" if helper_exited else "TimeoutExpired",
                launched_ns=launched,
                completed_ns=completed,
                cpu_ms=_cpu_ms(response),
            )
        return self._outcome(response, launched, completed)

    @staticmethod
    def _await_replacement(
        done: threading.Event, answer_by: int, cancel: threading.Event | None
    ) -> bool | None:
        """Whether the successor came in time; `None` once cancelled, so a
        recovered stall never keeps the pausing turn waiting on a spawn."""
        while True:
            remaining = (answer_by - _now()) / 1e9
            if done.wait(timeout=max(0.0, min(remaining, _WAIT_SLICE_S))):
                return True
            if cancel is not None and cancel.is_set():
                return None
            if remaining <= 0:
                return False

    def _helper_exited(self, process: subprocess.Popen[bytes]) -> bool:
        """Whether a helper is gone: its reader saw EOF, or it has exited."""
        with self._lock:
            at_eof = process in self._helpers_at_eof
        return at_eof or process.poll() is not None

    def _send(self, process: subprocess.Popen[bytes], request: object) -> bool:
        stdin = process.stdin
        if stdin is None:
            return False
        deadline = cast("dict[str, int]", request).get("deadline_ns", _now() + 10**9)
        remaining = max(0.0, (deadline - _now()) / 1e9)
        if not self._write_lock.acquire(timeout=remaining):
            return False
        try:
            data = memoryview(json.dumps(request).encode() + b"\n")
            while data:
                remaining = (deadline - _now()) / 1e9
                if remaining <= 0:
                    return False
                try:
                    written = os.write(stdin.fileno(), data)
                except BlockingIOError:
                    timeout_s = min(remaining, _WAIT_SLICE_S)
                    if select.select is _STDLIB_SELECT:
                        with selectors.DefaultSelector() as selector:
                            selector.register(stdin.fileno(), selectors.EVENT_WRITE)
                            selector.select(timeout=timeout_s)
                    else:
                        select.select([], [stdin.fileno()], [], timeout_s)
                    continue
                if written == 0:
                    return False
                data = data[written:]
        except (OSError, ValueError):
            return False
        finally:
            self._write_lock.release()
        return True

    @staticmethod
    def _revoke_launch(pending: _Pending) -> None:
        with suppress(FileNotFoundError):
            Path(f"{pending.record}.allowed").unlink()

    def _finish_pending(self, request_id: int, pending: _Pending) -> None:
        self._revoke_launch(pending)
        if pending.kill_requested:
            self._kill(pending)
        with self._lock:
            self._pending.pop(request_id, None)
        with suppress(OSError):
            pending.record.unlink()

    @staticmethod
    def _await(
        pending: _Pending, deadline_ns: int, cancel: threading.Event | None
    ) -> Literal["done", "cancelled", "expired"]:
        while True:
            remaining = (deadline_ns - _now()) / 1e9
            if pending.done.wait(timeout=max(0.0, min(remaining, _WAIT_SLICE_S))):
                return "done"
            if cancel is not None and cancel.is_set():
                return "cancelled"
            if remaining <= 0:
                return "expired"

    def _settle(self, pending: _Pending, _until_ns: int) -> None:
        """Revoke a late launch before reading and killing its published pid."""
        self._kill(pending)

    def _kill(self, pending: _Pending) -> None:
        """Kill this request's py-spy, by its own group, without the helper.

        The acknowledged pid if there is one, else the one the launch recorded
        before py-spy ran: a helper that died before acknowledging still left
        it there.
        """
        with self._lock:
            if pending.reaped:
                return
            pending.kill_requested = True
            self._revoke_launch(pending)
            spy_pid = pending.spy_pid or _recorded_pid(pending.record)
            if spy_pid is not None:
                _kill_group(spy_pid)

    def _read_responses(self, process: subprocess.Popen[bytes]) -> None:
        stdout = process.stdout
        if stdout is not None:
            for line in stdout:
                self._dispatch(line, process)
            # Closed here, by its only reader: closing it from another thread
            # would wait on this one's read, without bound.
            with suppress(OSError):
                stdout.close()
        # The helper is gone: nothing it was running will ever answer.
        with self._lock:
            self._helpers_at_eof.add(process)
            orphans = [
                pending
                for pending in self._pending.values()
                if pending.process is process and not pending.done.is_set()
            ]
        for pending in orphans:
            self._kill(pending)
            with self._lock:
                if not pending.done.is_set():
                    pending.response = {"error_type": "DumperUnresponsive"}
                    pending.done.set()
        with self._lock:
            if orphans and not self._closed and getattr(self, "_process", None) is process:
                self._condemn_locked(process)

    def _dispatch(
        self, line: bytes, process: subprocess.Popen[bytes] | None = None
    ) -> None:
        try:
            message = cast("dict[str, object]", json.loads(line))
            request_id = int(cast("int", message["id"]))
        except (ValueError, KeyError, TypeError):
            return
        with self._lock:
            pending = self._pending.get(request_id)
            if pending is None or (process is not None and pending.process is not process):
                return
            if message.get("event") == "started":
                if pending.reaped:
                    return
                spy_pid = message.get("spy_pid")
                if isinstance(spy_pid, int):
                    pending.spy_pid = spy_pid
                    if pending.kill_requested:
                        _kill_group(spy_pid)
                return
            pending.reaped = True
            pending.spy_pid = None
            pending.kill_requested = False
            self._revoke_launch(pending)
            if not pending.done.is_set():
                pending.response = message
                pending.done.set()

    def _condemn_locked(self, process: subprocess.Popen[bytes]) -> None:
        """Condemn the current helper and start its single-flight replacement."""
        if process is not self._process:
            return
        replacement = self._replacement
        if replacement is not None and replacement[0] is process:
            return
        for pending in self._pending.values():
            if pending.process is process and not pending.reaped:
                pending.kill_requested = True
                self._revoke_launch(pending)
                spy_pid = pending.spy_pid or _recorded_pid(pending.record)
                if spy_pid is not None:
                    _kill_group(spy_pid)
        _kill_group(process.pid)
        done = threading.Event()
        self._replacement = (process, done)
        try:
            threading.Thread(
                target=self._replace_in_background,
                args=(process, done),
                name="therapy-stall-dump-replace",
                daemon=True,
            ).start()
        except RuntimeError as exc:
            # Out of threads: the killed helper stays current, so the next
            # dump finds it exited and condemns it again.
            self._spawn_error = f"helper replacement failed: {exc!r}"
            self._replacement = None
            done.set()

    def _replace_in_background(
        self, old: subprocess.Popen[bytes], done: threading.Event
    ) -> None:
        """Reap a condemned helper and publish its successor when still current."""
        new: subprocess.Popen[bytes] | None = None
        published = False
        spawn_error = ""
        try:
            self._terminate(old, _KILL_GRACE_S)
            new = self._spawn()
        except Exception as exc:  # noqa: BLE001 - reported by the next dump, which retries
            spawn_error = f"helper replacement failed: {exc!r}"
        finally:
            with self._lock:
                self._spawn_error = spawn_error
                if new is not None and not self._closed and self._process is old:
                    self._process = new
                    published = True
                replacement = self._replacement
                if (
                    replacement is not None
                    and replacement[0] is old
                    and replacement[1] is done
                ):
                    self._replacement = None
            done.set()
            if new is not None and not published:
                self._terminate(new, _KILL_GRACE_S)

    @staticmethod
    def _terminate(process: subprocess.Popen[bytes], wait_s: float) -> None:
        """Kill a helper and reap it within `wait_s`, or abandon it.

        A helper in uninterruptible sleep outlives SIGKILL until the kernel
        lets go; waiting for it would make the dump's deadline its own. It is
        left to a reaper thread instead. Its stdout belongs to the thread
        reading it, which closes it at EOF.
        """
        _kill_group(process.pid)
        if process.stdin is not None:
            # Closing a pipe to a dead helper flushes into nothing.
            with suppress(OSError):
                process.stdin.close()
        try:
            process.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            threading.Thread(
                target=process.wait, name="therapy-stall-dump-reaper", daemon=True
            ).start()

    @staticmethod
    def _outcome(
        response: Mapping[str, object], launched: int, completed: int
    ) -> DumpOutcome:
        stderr = str(response.get("stderr") or "")[-_MAX_STDERR_CHARS:]
        error_type = response.get("error_type")
        cpu_ms = _cpu_ms(response)
        if isinstance(error_type, str):
            return DumpOutcome(
                error_type=error_type,
                stderr=stderr,
                launched_ns=launched,
                completed_ns=completed,
                cpu_ms=cpu_ms,
            )
        try:
            threads = parse_dump(str(response.get("stdout") or ""))
        except ValueError:
            return DumpOutcome(
                error_type="UnreadableDump",
                stderr=stderr,
                launched_ns=launched,
                completed_ns=completed,
                cpu_ms=cpu_ms,
            )
        return DumpOutcome(
            threads=threads,
            stderr=stderr,
            launched_ns=launched,
            completed_ns=completed,
            cpu_ms=cpu_ms,
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            current = self._process
            replacement = self._replacement
            replacement_done = replacement[1] if replacement is not None else None
            pending_requests = list(self._pending.items())
            for _request_id, pending in pending_requests:
                if not pending.reaped:
                    pending.kill_requested = True
                    self._revoke_launch(pending)
                    spy_pid = pending.spy_pid or _recorded_pid(pending.record)
                    if spy_pid is not None:
                        _kill_group(spy_pid)
                if not pending.done.is_set():
                    pending.response = {"error_type": "DumperUnresponsive"}
                    pending.done.set()
        if replacement_done is not None:
            replacement_done.wait(timeout=_KILL_GRACE_S)
        self._terminate(current, _KILL_GRACE_S)
        for request_id, pending in pending_requests:
            self._finish_pending(request_id, pending)
        shutil.rmtree(self._records, ignore_errors=True)


def _proc_tracer_pid(pid: int) -> int | None:
    """`pid`'s tracer from `/proc`, 0 for none; `None` where it cannot be read."""
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError):
        return None
    for line in status.splitlines():
        name, _, value = line.partition(":")
        if name == "TracerPid":
            return int(value.strip() or 0)
    return None


def _recorded_pid(record: Path) -> int | None:
    """The py-spy pid a launch recorded, if it is still its own group's leader.

    py-spy runs as the leader of its own session, so a recorded pid that no
    longer leads its group is not that py-spy any more.
    """
    try:
        pid = int(record.read_text().strip())
    except (OSError, ValueError):
        return None
    try:
        return pid if os.getpgid(pid) == pid else None
    except OSError:
        return None


def _cpu_ms(response: Mapping[str, object]) -> float | None:
    value = response.get("cpu_ms")
    return float(value) if isinstance(value, (int, float)) else None


def _now() -> int:
    return time.monotonic_ns()


# --- the supervisor's monitor --------------------------------------------------


def _default_heartbeat_dir() -> Path:
    # tmpfs, so a beat never dirties a disk page.
    shm = Path("/dev/shm")
    return shm if shm.is_dir() else Path(tempfile.gettempdir())


def _env_float(environ: Mapping[str, str], name: str, default: float) -> float:
    raw = environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float") from exc


def _env_int(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


@dataclass(frozen=True, slots=True)
class StallDumpSettings:
    """When to dump, how often, within what budget, and where the beat lives."""

    dump_after_s: float = DEFAULT_DUMP_AFTER_S
    native_after_s: float = 3.0
    repeat_every_s: float = 10.0
    max_dumps_per_episode: int = 5
    #: The most one dump request, with all its fallbacks, may take.
    dump_timeout_s: float = 10.0
    #: The most a hang restart waits on its dump, waits for the dumper included.
    restart_budget_s: float = MAX_RESTART_BUDGET_S
    #: Native dumps cost seconds of CPU each (py-spy reloads every symbol), so
    #: they are budgeted by the CPU they actually burn, as `wait4` reports it:
    #: up to `native_cpu_budget_s` at once, refilled at `native_cpu_share` of
    #: one core. A count would charge a native cancelled after 10 ms the same
    #: as one that ran for seconds; a storm of stalls still cannot turn its own
    #: diagnosis into load beyond that share, at `nice(10)` besides.
    native_cpu_budget_s: float = 10.0
    native_cpu_share: float = 0.1
    poll_s: float = 0.25
    heartbeat_dir: Path = field(default_factory=_default_heartbeat_dir)

    def __post_init__(self) -> None:
        if min(self.dump_after_s, self.repeat_every_s, self.dump_timeout_s) <= 0:
            raise ValueError("stall dump intervals must be greater than 0")
        if self.poll_s <= 0:
            raise ValueError("stall dump poll interval must be greater than 0")
        if self.native_after_s < self.dump_after_s:
            raise ValueError("the native dump cannot come before the first dump")
        if self.max_dumps_per_episode < 1:
            raise ValueError("at least one dump per stall episode is required")
        if not 0 < self.restart_budget_s <= MAX_RESTART_BUDGET_S:
            raise ValueError(
                f"the restart dump budget must be in (0, {MAX_RESTART_BUDGET_S}] s"
            )
        if self.native_cpu_budget_s < 0 or not 0 < self.native_cpu_share <= 1:
            raise ValueError(
                "the native dump budget needs a CPU budget >= 0 and a share in (0, 1]"
            )

    @property
    def effective_threshold_s(self) -> float:
        """The shortest stall that is dumped whatever the poll phase.

        The channel holds only the latest beat, so the monitor learns of a
        stall only on a poll that lands at least `dump_after_s` into it; a stall
        must outlast the gap between two polls as well to be sure of one.
        """
        return self.dump_after_s + self.poll_s

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> StallDumpSettings | None:
        """Settings from `THERAPY_STALL_DUMP*`; `None` when switched off."""
        if environ.get("THERAPY_STALL_DUMP", "1") == "0":
            return None
        defaults = cls()
        return cls(
            dump_after_s=_env_float(
                environ, "THERAPY_STALL_DUMP_AFTER_S", defaults.dump_after_s
            ),
            native_after_s=_env_float(
                environ, "THERAPY_STALL_DUMP_NATIVE_AFTER_S", defaults.native_after_s
            ),
            repeat_every_s=_env_float(
                environ, "THERAPY_STALL_DUMP_EVERY_S", defaults.repeat_every_s
            ),
            max_dumps_per_episode=_env_int(
                environ, "THERAPY_STALL_DUMP_MAX", defaults.max_dumps_per_episode
            ),
            dump_timeout_s=_env_float(
                environ, "THERAPY_STALL_DUMP_TIMEOUT_S", defaults.dump_timeout_s
            ),
            restart_budget_s=_env_float(
                environ,
                "THERAPY_STALL_DUMP_RESTART_BUDGET_S",
                defaults.restart_budget_s,
            ),
            native_cpu_budget_s=_env_float(
                environ,
                "THERAPY_STALL_DUMP_NATIVE_CPU_BUDGET_S",
                defaults.native_cpu_budget_s,
            ),
            native_cpu_share=_env_float(
                environ,
                "THERAPY_STALL_DUMP_NATIVE_CPU_SHARE",
                defaults.native_cpu_share,
            ),
            poll_s=_env_float(environ, "THERAPY_STALL_DUMP_POLL_S", defaults.poll_s),
            heartbeat_dir=Path(
                environ.get("THERAPY_LOOP_HEARTBEAT_DIR", str(defaults.heartbeat_dir))
            ),
        )


class NativeCpuBudget:
    """Native-dump CPU as `wait4` reports it, refilled at a share of one core.

    One per supervisor, however many loops it watches: the share bounds what
    the supervisor's diagnosis costs the host, not what one loop's does.
    """

    def __init__(self, settings: StallDumpSettings) -> None:
        self._cap_ms = settings.native_cpu_budget_s * 1000
        self._share = settings.native_cpu_share
        self._lock = threading.Lock()
        #: CPU still to spend, in ms; may go below zero after a charge.
        self._left_ms = self._cap_ms
        self._refilled_ns: int | None = None

    @property
    def left_ms(self) -> float:
        with self._lock:
            return self._left_ms

    def allows(self, now: int) -> bool:
        """Whether native CPU is left; the dump's real cost is charged later."""
        with self._lock:
            if self._refilled_ns is not None:
                self._left_ms = min(
                    self._cap_ms,
                    self._left_ms + (now - self._refilled_ns) / 1e6 * self._share,
                )
            self._refilled_ns = now
            return self._left_ms > 0

    def charge(self, spent_ms: float) -> None:
        with self._lock:
            self._left_ms -= spent_ms


@dataclass(frozen=True, slots=True)
class StallEvent:
    """One record for the supervisor's structured log."""

    name: str
    outcome: EventOutcome
    severity: EventSeverity
    duration_ms: float | None = None
    error_type: str | None = None
    fields: Mapping[str, JsonValue] = field(default_factory=dict[str, JsonValue])


type StallEventSink = Callable[[StallEvent], None]
type RunnerFactory = Callable[[StallDumpSettings], DumpRunner]
type Executor = Callable[[Callable[[], None]], None]


@dataclass(frozen=True, slots=True)
class _Beat:
    """A validated server identity and the beat it is judged by."""

    pid: int
    starttime: int
    beat_ns: int


@dataclass(slots=True)
class _Job:
    """One dump request running on a worker, cancellable on recovery."""

    reason: DumpReason
    mode: DumpMode
    requested_ns: int
    deadline_ns: int
    cancel: threading.Event = field(default_factory=threading.Event)


@dataclass(slots=True)
class _Episode:
    """One stall, from the last beat before it until the next beat."""

    generation: int
    started_ns: int
    #: The poll that first saw the stall past the threshold.
    threshold_crossed_ns: int
    #: The latest poll that still saw this stall's beat as the last one.
    last_stale_seen_ns: int
    dumps: int = 0
    native_done: bool = False
    native_limited_reported: bool = False
    last_request_ns: int = 0
    jobs: list[_Job] = field(default_factory=list[_Job])
    #: A valid native dump's record, reused by a hang restart in this episode.
    native_fields: dict[str, JsonValue] | None = None


@dataclass(slots=True)
class _ChildState:
    generation: int = 0
    pid: int | None = None
    started_ns: int = 0
    identity: tuple[int, int] | None = None
    #: The last beat read consistently, aged while the slot is mid-write.
    last_beat_ns: int | None = None
    unreadable_since_ns: int | None = None
    unreadable_reported: bool = False
    missing_reported: bool = False
    invalid_reported: bool = False
    #: The dumper pid named in this child's channel.
    requested_tracer: int | None = None
    acknowledged_wait_since_ns: int | None = None
    unacknowledged_reported: bool = False
    #: The dumper pid the canary last ran for.
    canary_tracer: int | None = None


@dataclass(frozen=True, slots=True)
class _ChainResult:
    """One request's fallback chain: every attempt, and the one reported."""

    outcome: DumpOutcome
    #: The mode that produced `outcome`.
    mode: DumpMode
    #: Index into `attempts` of the attempt whose frames are reported.
    frames_attempt: int | None
    attempts: list[JsonValue]


#: Innermost frames that mean the loop thread was in the event loop itself —
#: idle or polling — when it was read, not in whatever held it.
_LOOP_IDLE_FRAMES: Final = (
    "select (",
    "_run_once (",
    "run_forever (",
    "run_until_complete (",
    "run (asyncio/runners.py",
    "epoll_wait (",
    "uv__io_poll (",
    "uv_run (",
)


def _loop_idle_in_sample(threads: Sequence[ThreadStack], pid: int) -> bool | None:
    """Whether the loop (main) thread's top frame is the loop's own idle frame."""
    loop = next((thread for thread in threads if thread.os_thread_id == pid), None)
    if loop is None or not loop.frames:
        return None
    return loop.frames[0].startswith(_LOOP_IDLE_FRAMES)


class StallDumpMonitor:
    """Watch one loop's heartbeat and dump its process's threads when it stalls.

    Every dump runs on a worker, so polling never waits on one and a new
    episode's threshold dump is launched on the poll that sees it. Pausing
    dumps (native, locked, the canary) take turns behind one semaphore: a
    request that finds it held is recorded as `TracerBusy` and retried once,
    and so is one py-spy reports as refused by another tracer. A dump still
    running when its episode recovers is cancelled — its py-spy killed, which
    detaches and resumes the server — and reported `stale`. A dump's frames
    count for a stall only if it was launched after the stall began and the
    supervisor saw the stall still open after the dump completed; any other dump
    is `stale` and carries no frames.

    The `server` role watches the loop of the supervisor's own child. Any other
    role watches a loop that child starts and replaces at will: its process
    publishes its own channel, so the watched pid is whatever the current
    record names. That pid is checked against its starttime on every poll, a
    dead or recycled one is ignored, a new file starts the watch over as a new
    child would, and every record says which role and pid it is about.
    """

    def __init__(
        self,
        settings: StallDumpSettings,
        *,
        emit: StallEventSink,
        first_beat_s: float,
        runner_factory: RunnerFactory = DumperClient.spawn,
        inspector: ProcessInspector | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        executor: Executor | None = None,
        tracer_of: Callable[[int], int | None] | None = None,
        role: LoopRole = SERVER_LOOP,
        pausing: threading.BoundedSemaphore | None = None,
        native_budget: NativeCpuBudget | None = None,
        armed_by: Callable[[], int | None] | None = None,
        after_poll: Callable[[], None] | None = None,
    ) -> None:
        self._settings = settings
        self._role: LoopRole = role
        #: When this loop can first exist, if later than its server's start:
        #: `None` while it cannot yet, and its missing first beat is no news.
        self._armed_by = armed_by
        self._first_beat_seen_ns: int | None = None
        self._follows = publishes_own_channel(role)
        self._sink = emit
        self._emit: StallEventSink = emit if role == SERVER_LOOP else self._tagged
        self._first_beat_ns = int(first_beat_s * 1e9)
        self._runner_factory = runner_factory
        self._inspector: ProcessInspector = inspector or ProcFs()
        self._clock_ns = clock_ns
        self._after_poll = after_poll
        self._executor: Executor = executor or self._on_a_worker
        self._tracer_of = tracer_of or _proc_tracer_pid
        self._reader = LoopHeartbeatReader(
            supervisor_channel_path(settings.heartbeat_dir, os.getpid(), role)
        )
        self._runner: DumpRunner | None = None
        self._lock = threading.Lock()
        self._pausing = pausing or threading.BoundedSemaphore(1)
        self._native_budget = native_budget or NativeCpuBudget(settings)
        self._child = _ChildState()
        self._episode: _Episode | None = None
        self._workers: list[threading.Thread] = []
        self._stopped = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"therapy-stall-dump-{role}", daemon=True
        )

    @property
    def heartbeat_path(self) -> Path:
        return self._reader.path

    @property
    def role(self) -> LoopRole:
        return self._role

    def start(self) -> None:
        """Start the dumper and the watching thread; raises when it cannot."""
        self._runner = self._runner_factory(self._settings)
        if isinstance(self._runner, DumperClient):
            self._runner.tracer_ready = self._tracer_ready
        self._thread.start()

    def _tracer_ready(self, target: int, helper: int) -> bool:
        with self._lock:
            record = self._reader.read()
            return (
                record is not None
                and self._child.identity == (record.pid, record.starttime)
                and record.pid == target
                and record.declared_tracer_pid == helper
                and _tracer_outcome(record.declaration_outcome) in ("declared", "unsupported")
            )

    def stop(self) -> None:
        self._stopped.set()
        if self._thread.is_alive():
            self._thread.join(timeout=self._settings.poll_s * 4 + 1.0)
        with self._lock:
            episode, self._episode = self._episode, None
            workers = list(self._workers)
        if episode is not None:
            self._end_episode(episode)
        for worker in workers:
            worker.join(timeout=_KILL_GRACE_S * 2)
        if self._runner is not None:
            self._runner.close()
        with self._lock:
            self._reader.remove()

    # Called by the supervisor around each child's life.

    def child_env(self) -> dict[str, str]:
        """A fresh channel for the next child, naming the current dumper.

        A role whose process publishes its own channel gets nothing here: its
        loop starts after the child's, and finds the server's channel named in
        the environment it inherits. Whatever the previous child's left is gone.
        """
        if self._follows:
            with self._lock:
                self._reader.remove()
                self._child = _ChildState(generation=self._child.generation + 1)
            return {}
        runner = self._require_runner()
        with self._lock:
            self._reader.recreate()
            self._reader.request_tracer(runner.pid)
            self._child = _ChildState(
                generation=self._child.generation + 1, requested_tracer=runner.pid
            )
        return {HEARTBEAT_PATH_ENV: str(self._reader.path)}

    def child_started(self, pid: int) -> None:
        with self._lock:
            self._child.pid = pid
            self._child.started_ns = self._clock_ns()
            self._first_beat_seen_ns = None

    def child_stopped(self) -> None:
        with self._lock:
            self._child = _ChildState(generation=self._child.generation + 1)
            self._first_beat_seen_ns = None
            episode, self._episode = self._episode, None
        if episode is not None:
            self._end_episode(episode)

    def dump_before_restart(self) -> None:
        """One pausing dump of the hung child, within the restart budget.

        An episode that already holds a valid native dump lends it instead of
        paying for a second. Otherwise every wait — for the pausing turn, for
        each fallback — counts against the one budget, so the restart that
        follows is never later than it.
        """
        deadline = self._clock_ns() + int(self._settings.restart_budget_s * 1e9)
        with self._lock:
            identity = self._child.identity
            record = self._reader.read()
            cached = self._child.last_beat_ns
            episode = self._episode
        beat_ns = cached if record is None or record.beat_ns is None else record.beat_ns
        if (
            identity is None
            or record is None
            or beat_ns is None
            or beat_ns == 0
            or ((record.pid, record.starttime) != identity)
        ):
            self._emit(
                StallEvent(
                    STALL_DUMP_EVENT,
                    outcome="error",
                    severity="ERROR",
                    error_type="NoValidatedHeartbeat",
                    fields={"reason": "before_restart"},
                )
            )
            return
        beat = _Beat(record.pid, record.starttime, beat_ns)
        age_ns = self._clock_ns() - beat_ns
        extra: dict[str, JsonValue] = {
            "heartbeat_age_ms": round(age_ns / 1e6, 3),
            "heartbeat_fresh": age_ns < self._settings.dump_after_s * 1e9,
        }
        with self._lock:
            reused = (
                dict(episode.native_fields)
                if episode is not None
                and episode.started_ns == beat_ns
                and episode.native_fields is not None
                else None
            )
        if reused is not None:
            reused.update(extra)
            reused["reason"] = "before_restart"
            reused["reused_from"] = "native"
            self._emit(
                StallEvent(
                    STALL_DUMP_EVENT,
                    outcome="success",
                    severity="WARNING",
                    fields=reused,
                )
            )
            return
        job = _Job(
            reason="before_restart",
            mode="native",
            requested_ns=self._clock_ns(),
            deadline_ns=deadline,
        )
        self._run_job(job, beat, episode=None, extra=extra)

    # The watching thread.

    def _run(self) -> None:
        while not self._stopped.wait(self._settings.poll_s):
            try:
                self.poll_once()
            except Exception as exc:  # noqa: BLE001 - the watcher must survive
                self._emit(
                    StallEvent(
                        MONITOR_FAILURE_EVENT,
                        outcome="error",
                        severity="ERROR",
                        error_type=type(exc).__name__,
                    )
                )

    def _on_a_worker(self, work: Callable[[], None]) -> None:
        worker = threading.Thread(
            target=work, name="therapy-stall-dump-job", daemon=True
        )
        with self._lock:
            self._workers = [alive for alive in self._workers if alive.is_alive()]
            self._workers.append(worker)
        worker.start()

    def poll_once(self) -> None:
        """One look at the heartbeat; the watching thread calls this per poll."""
        self._poll_for_dump()
        if self._after_poll is not None:
            self._after_poll()

    def _poll_for_dump(self) -> None:
        runner = self._require_runner()
        with self._lock:
            replaced = self._follow_channel_locked()
            child = self._child
            if child.pid is not None and child.requested_tracer != runner.pid:
                # The dumper was replaced: the running server must learn the
                # new pid, and the canary must prove the new grant.
                self._reader.request_tracer(runner.pid)
                child.requested_tracer = runner.pid
                child.acknowledged_wait_since_ns = None
                child.unacknowledged_reported = False
            generation = child.generation
            child_pid = child.pid
            started_ns = child.started_ns
            record = self._reader.read() if child_pid is not None else None
        if replaced is not None:
            self._end_episode(replaced)
        if child_pid is None:
            return
        now = self._clock_ns()
        beat_ns = self._beat_ns(record, generation, now)
        if record is None or beat_ns is None:
            waiting_since = self._first_beat_due_from(started_ns)
            if waiting_since is not None:
                self._report_missing_beat(generation, now - waiting_since)
            return
        if self._first_beat_seen_ns is None:
            self._first_beat_seen_ns = now
        if not self._validate(record, child_pid, generation):
            return
        beat = _Beat(record.pid, record.starttime, beat_ns)
        self._keep_tracer_proven(record, beat, runner.pid, generation, now)
        self._watch(beat, now, generation)

    def _follow_channel_locked(self) -> _Episode | None:
        """Take up the file a replaced process published, for a role that follows.

        A new file is a new process: its identity, beat, tracer grant and
        canary start over, dated from now, as a new child's would. Returns the
        previous process's episode, for the caller to end outside the lock.
        """
        if not self._follows or self._child.pid is None or not self._reader.follow():
            return None
        self._child = _ChildState(
            generation=self._child.generation + 1,
            pid=self._child.pid,
            started_ns=self._clock_ns(),
        )
        episode, self._episode = self._episode, None
        return episode

    def _tagged(self, event: StallEvent) -> None:
        """Name the role, and the watched pid where the record has none."""
        fields: dict[str, JsonValue] = {**event.fields, "role": self._role}
        identity = self._child.identity
        if identity is not None:
            fields.setdefault("pid", identity[0])
        self._sink(replace(event, fields=fields))

    def _beat_ns(
        self, record: HeartbeatRecord | None, generation: int, now: int
    ) -> int | None:
        """The beat to judge by: the slot's, or the last one read while it is
        mid-write. `None` before any beat."""
        with self._lock:
            child = self._child
            if child.generation != generation:
                return None
            if record is not None and record.beat_ns is not None:
                child.unreadable_since_ns = None
                child.unreadable_reported = False
                if record.beat_ns:
                    child.last_beat_ns = record.beat_ns
                return record.beat_ns or None
            if record is None or child.last_beat_ns is None:
                return None
            if child.unreadable_since_ns is None:
                child.unreadable_since_ns = now
            unreadable_for = now - child.unreadable_since_ns
            report = (
                not child.unreadable_reported
                and unreadable_for >= self._settings.dump_after_s * 1e9
            )
            if report:
                child.unreadable_reported = True
            cached = child.last_beat_ns
        if report:
            self._emit(
                StallEvent(
                    UNREADABLE_BEAT_EVENT,
                    outcome="error",
                    severity="WARNING",
                    duration_ms=round(unreadable_for / 1e6, 3),
                    error_type="BeatMidWrite",
                    fields={"last_beat_monotonic_ns": cached},
                )
            )
        return cached

    def first_beat_seen_ns(self) -> int | None:
        """When this loop's first beat since its server started was read, if yet.

        A replacement of the loop does not reset it; a new server does.
        """
        return self._first_beat_seen_ns

    def observed_pulse(self) -> LoopPulse | None:
        """Read a beat already scoped to this supervisor and fence PID reuse."""
        with self._lock:
            record = self._reader.read()
            if record is None or not record.beat_ns:
                return None
            identity = (record.pid, record.starttime)
            if identity != self._child.identity:
                return None
        scheduler = read_loop_scheduler(record.pid)
        if self._inspector.starttime(record.pid) != record.starttime:
            return None
        with self._lock:
            if identity != self._child.identity:
                return None
            return LoopPulse(identity, record.beat_ns, scheduler)

    def _first_beat_due_from(self, started_ns: int) -> int | None:
        """Since when a first beat is owed: the start, or the arming if later."""
        if self._armed_by is None:
            return started_ns
        armed_ns = self._armed_by()
        return None if armed_ns is None else max(started_ns, armed_ns)

    def _report_missing_beat(self, generation: int, waited_ns: int) -> None:
        if waited_ns < self._first_beat_ns:
            return
        with self._lock:
            if self._child.generation != generation or self._child.missing_reported:
                return
            self._child.missing_reported = True
        self._emit(
            StallEvent(
                MISSING_BEAT_EVENT,
                outcome="error",
                severity="ERROR",
                duration_ms=round(waited_ns / 1e6, 3),
                error_type="NoFirstBeat",
            )
        )

    def _identity_problem(self, record: HeartbeatRecord, child_pid: int) -> str | None:
        if record.pid <= 1:
            return "InvalidPid"
        starttime = self._inspector.starttime(record.pid)
        if starttime is None:
            return "ProcessGone"
        if starttime != record.starttime:
            return "PidReused"
        if not descends_from(record.pid, child_pid, self._inspector):
            return "NotDescendant"
        return None

    def _validate(
        self, record: HeartbeatRecord, child_pid: int, generation: int
    ) -> bool:
        identity = (record.pid, record.starttime)
        with self._lock:
            known = self._child.identity == identity
        if known:
            # A followed loop can die under a record that outlives it.
            return (
                not self._follows
                or self._inspector.starttime(record.pid) == record.starttime
            )
        problem = self._identity_problem(record, child_pid)
        with self._lock:
            if self._child.generation != generation:
                return False
            if problem is None:
                self._child.identity = identity
                return True
            if self._child.invalid_reported or (
                # Exiting is how a followed loop ends; the server reports that.
                self._follows and problem in ("ProcessGone", "PidReused")
            ):
                return False
            self._child.invalid_reported = True
        self._emit(
            StallEvent(
                INVALID_BEAT_EVENT,
                outcome="error",
                severity="ERROR",
                error_type=problem,
                fields={"pid": record.pid},
            )
        )
        return False

    def _keep_tracer_proven(
        self,
        record: HeartbeatRecord,
        beat: _Beat,
        tracer: int,
        generation: int,
        now: int,
    ) -> None:
        """Run the canary once the server has declared the current dumper.

        Until it does, wait; a server that never acknowledges is reported once,
        since its dumps are only as good as a grant nobody confirmed.
        """
        acknowledged = record.declared_tracer_pid == tracer
        with self._lock:
            child = self._child
            if child.generation != generation:
                return
            if acknowledged:
                run_canary = child.canary_tracer != tracer
                if run_canary:
                    child.canary_tracer = tracer
                report_unacknowledged = False
            else:
                run_canary = False
                if child.acknowledged_wait_since_ns is None:
                    child.acknowledged_wait_since_ns = now
                report_unacknowledged = (
                    not child.unacknowledged_reported
                    and now - child.acknowledged_wait_since_ns
                    >= self._settings.dump_after_s * 1e9
                )
                if report_unacknowledged:
                    child.unacknowledged_reported = True
        if report_unacknowledged:
            self._emit(
                StallEvent(
                    UNACKNOWLEDGED_EVENT,
                    outcome="error",
                    severity="ERROR",
                    error_type="TracerNotDeclared",
                    fields={"pid": beat.pid, "tracer_pid": tracer},
                )
            )
        if run_canary:
            declaration = _tracer_outcome(record.declaration_outcome)
            self._executor(lambda: self._canary(beat, tracer, declaration))

    def _canary(
        self, beat: _Beat, tracer: int, declaration: TracerOutcome | None
    ) -> None:
        # Behind the pausing turn like every attach, so it waits out a native
        # dump rather than colliding with one and reading as a blind dumper.
        deadline = self._clock_ns() + int(self._settings.dump_timeout_s * 1e9)
        chain = self._run_chain(beat.pid, "locked", deadline, threading.Event())
        outcome = chain.outcome
        error_type = outcome.error_type or (None if outcome.threads else "EmptyDump")
        self._emit(
            StallEvent(
                CANARY_EVENT,
                outcome=self._outcome(error_type),
                severity="INFO" if error_type is None else "ERROR",
                duration_ms=self._duration_ms(outcome),
                error_type=error_type,
                fields={
                    "pid": beat.pid,
                    "tracer_pid": tracer,
                    "tracer_declaration": declaration,
                    "mode": chain.mode,
                    "frames_attempt": chain.frames_attempt,
                    "attempts": chain.attempts,
                    "threads_total": len(outcome.threads),
                    "launched_monotonic_ns": outcome.launched_ns,
                    "completed_monotonic_ns": outcome.completed_ns,
                },
            )
        )

    def _watch(self, beat: _Beat, now: int, generation: int) -> None:
        with self._lock:
            episode = self._episode
            ended = episode is not None and (
                episode.generation != generation or episode.started_ns != beat.beat_ns
            )
            if ended:
                self._episode = None
        if ended and episode is not None:
            self._end_episode(episode)
            episode = None
        if now - beat.beat_ns < self._settings.dump_after_s * 1e9:
            with self._lock:
                episode, self._episode = self._episode, None
            if episode is not None:
                self._end_episode(episode)
            return
        if episode is None:
            episode = _Episode(
                generation=generation,
                started_ns=beat.beat_ns,
                threshold_crossed_ns=now,
                last_stale_seen_ns=now,
            )
            with self._lock:
                self._episode = episode
            self._launch(episode, beat, "threshold", "nonblocking", now)
            return
        with self._lock:
            episode.last_stale_seen_ns = now
        if episode.dumps >= self._settings.max_dumps_per_episode:
            return
        if (
            not episode.native_done
            and now - beat.beat_ns >= self._settings.native_after_s * 1e9
        ):
            if self._native_allowed(now):
                episode.native_done = True
                self._launch(episode, beat, "native", "native", now)
                return
            # Asked again on every later poll of this stall, until the budget
            # allows it or the stall ends; said once.
            if not episode.native_limited_reported:
                episode.native_limited_reported = True
                self._report_rate_limited(episode, beat, now)
        if now - episode.last_request_ns >= self._settings.repeat_every_s * 1e9:
            self._launch(episode, beat, "repeat", "nonblocking", now)

    def _native_allowed(self, now: int) -> bool:
        """Whether native CPU is left; the dump's real cost is charged later."""
        return self._native_budget.allows(now)

    def _charge_native(self, chain: _ChainResult) -> None:
        spent = 0.0
        for attempt in chain.attempts:
            if isinstance(attempt, dict) and attempt.get("mode") == "native":
                cost = attempt.get("cpu_ms")
                spent += cost if isinstance(cost, (int, float)) else 0.0
        self._native_budget.charge(spent)

    def _report_rate_limited(self, episode: _Episode, beat: _Beat, now: int) -> None:
        self._emit(
            StallEvent(
                STALL_DUMP_EVENT,
                outcome="error",
                severity="WARNING",
                error_type="NativeRateLimited",
                fields={
                    "pid": beat.pid,
                    "reason": "native",
                    "requested_mode": "native",
                    "stall_started_monotonic_ns": episode.started_ns,
                    "requested_monotonic_ns": now,
                    "native_cpu_left_ms": round(self._native_budget.left_ms, 3),
                },
            )
        )

    def _launch(
        self,
        episode: _Episode,
        beat: _Beat,
        reason: DumpReason,
        mode: DumpMode,
        now: int,
    ) -> None:
        job = _Job(
            reason=reason,
            mode=mode,
            requested_ns=now,
            deadline_ns=now + int(self._settings.dump_timeout_s * 1e9),
        )
        with self._lock:
            # Re-checked with the job attached in the same breath: a child that
            # stopped since the episode was published gets no dump at all.
            if (
                self._episode is not episode
                or self._child.generation != episode.generation
            ):
                return
            episode.dumps += 1
            episode.last_request_ns = now
            episode.jobs.append(job)
        self._executor(lambda: self._run_job(job, beat, episode=episode))

    def _end_episode(self, episode: _Episode) -> None:
        """The loop beat again: whatever is still dumping this stall is stale."""
        with self._lock:
            jobs = list(episode.jobs)
        for job in jobs:
            job.cancel.set()

    def _run_job(
        self,
        job: _Job,
        beat: _Beat,
        *,
        episode: _Episode | None,
        extra: Mapping[str, JsonValue] | None = None,
    ) -> None:
        problem = self._liveness_problem(beat)
        if problem is None:
            chain = self._run_chain(beat.pid, job.mode, job.deadline_ns, job.cancel)
        else:
            chain = _ChainResult(DumpOutcome(error_type=problem), job.mode, None, [])
        self._report(job, beat, chain, episode, extra or {})

    def _report(
        self,
        job: _Job,
        beat: _Beat,
        chain: _ChainResult,
        episode: _Episode | None,
        extra: Mapping[str, JsonValue],
    ) -> None:
        """Judge one finished request by the evidence rule, and log it once."""
        if job.mode == "native":
            self._charge_native(chain)
        outcome = chain.outcome
        still_open_at = self._stall_still_open(beat)
        launched = outcome.launched_ns
        if outcome.ok:
            valid = (
                launched is not None
                and launched >= beat.beat_ns
                and still_open_at is not None
                and outcome.completed_ns is not None
                and outcome.completed_ns <= still_open_at
            )
            evidence = "valid" if valid else "post_recovery_possible"
            error_type = None if valid else "PostRecoveryPossible"
            event_outcome: EventOutcome = "success" if valid else "stale"
        elif job.cancel.is_set():
            evidence, error_type, event_outcome = (
                "cancelled",
                "CancelledOnRecovery",
                "stale",
            )
        else:
            evidence = "none"
            error_type = outcome.error_type
            event_outcome = self._outcome(error_type)
        fields: dict[str, JsonValue] = {
            "pid": beat.pid,
            "reason": job.reason,
            "requested_mode": job.mode,
            "mode": chain.mode,
            "frames_attempt": chain.frames_attempt
            if event_outcome == "success"
            else None,
            "attempts": chain.attempts,
            "evidence": evidence,
            "stall_started_monotonic_ns": beat.beat_ns,
            "threshold_crossed_monotonic_ns": (
                None if episode is None else episode.threshold_crossed_ns
            ),
            "requested_monotonic_ns": job.requested_ns,
            "launched_monotonic_ns": launched,
            "completed_monotonic_ns": outcome.completed_ns,
            "last_stale_seen_monotonic_ns": still_open_at,
            "stalled_for_ms": (
                None if launched is None else round((launched - beat.beat_ns) / 1e6, 3)
            ),
            "cpu_ms": outcome.cpu_ms,
            "threads_total": len(outcome.threads),
            **extra,
        }
        if event_outcome == "success":
            fields["loop_idle_in_sample"] = _loop_idle_in_sample(
                outcome.threads, beat.pid
            )
            budget = _MAX_EVENT_BYTES - _SCHEMA_RESERVE_BYTES - _encoded_size(fields)
            threads, truncated = bounded_threads(outcome.threads, budget)
        else:
            # Frames that may postdate the stall are never offered as its evidence.
            threads, truncated = [], bool(outcome.threads)
        fields["threads"] = cast("list[JsonValue]", threads)
        fields["truncated"] = truncated
        if (
            event_outcome == "success"
            and chain.mode == "native"
            and episode is not None
        ):
            with self._lock:
                episode.native_fields = dict(fields)
        self._emit(
            StallEvent(
                STALL_DUMP_EVENT,
                outcome=event_outcome,
                severity="WARNING" if event_outcome == "success" else "ERROR",
                duration_ms=self._duration_ms(outcome),
                error_type=error_type,
                fields=fields,
            )
        )

    def _stall_still_open(self, beat: _Beat) -> int | None:
        """When the supervisor last saw this stall still open: now, if the
        channel's last beat is still the stall's and still past the threshold,
        else `None`.

        A slot caught mid-write is judged by the last consistent beat, as a
        poll judges it: its writer is the loop thread, frozen inside the write.
        """
        with self._lock:
            record = self._reader.read()
            cached = self._child.last_beat_ns
        now = self._clock_ns()
        if record is None:
            return None
        current = cached if record.beat_ns is None else record.beat_ns
        if current != beat.beat_ns:
            return None
        if now - beat.beat_ns < self._settings.dump_after_s * 1e9:
            return None
        return now

    def _run_chain(
        self, pid: int, mode: DumpMode, deadline_ns: int, cancel: threading.Event
    ) -> _ChainResult:
        """Try `mode`, then each fallback, until one reads the server, time is
        up, or the request is cancelled."""
        attempts: list[JsonValue] = []
        outcome = DumpOutcome(error_type="DeadlineExceeded")
        used: DumpMode = mode
        for used in _FALLBACKS[mode]:
            if cancel.is_set():
                outcome = DumpOutcome(error_type="Cancelled")
                attempts.append(self._attempt(used, outcome))
            elif self._clock_ns() >= deadline_ns:
                outcome = DumpOutcome(error_type="DeadlineExceeded")
                attempts.append(self._attempt(used, outcome))
            elif used in _PAUSING_MODES:
                outcome = self._pausing_attempt(
                    pid, used, deadline_ns, cancel, attempts
                )
            else:
                outcome = self._require_runner().dump(
                    pid, mode=used, deadline_ns=deadline_ns, cancel=cancel
                )
                attempts.append(self._attempt(used, outcome))
            if outcome.ok or outcome.error_type in ("DeadlineExceeded", "Cancelled"):
                break
        frames_attempt = len(attempts) - 1 if outcome.ok else None
        return _ChainResult(outcome, used, frames_attempt, attempts)

    def _pausing_attempt(
        self,
        pid: int,
        mode: DumpMode,
        deadline_ns: int,
        cancel: threading.Event,
        attempts: list[JsonValue],
    ) -> DumpOutcome:
        """A pausing dump in its turn; a busy tracer is reported and retried once.

        Busy means the pausing turn is held by another dump, or py-spy was
        refused by a tracer already attached. The one retry waits for the turn,
        but never past the deadline or a cancel: a fallback is never queued
        past the episode it belongs to.
        """
        retried = False
        have_turn = self._pausing.acquire(blocking=False)
        while True:
            if not have_turn:
                attempts.append(self._busy(mode))
                if retried:
                    return self._unfinished(cancel)
                retried = True
                have_turn = self._take_turn(deadline_ns, cancel)
                if not have_turn:
                    return self._unfinished(cancel)
            try:
                outcome = self._require_runner().dump(
                    pid, mode=mode, deadline_ns=deadline_ns, cancel=cancel
                )
            finally:
                self._pausing.release()
                have_turn = False
            if tracer_busy(outcome) and not retried:
                attempts.append(self._busy(mode, outcome))
                retried = True
                # The holder is a tracer outside this monitor: retry once it
                # has let go, not the instant py-spy says it is there.
                if not self._wait_for_tracer_gone(pid, deadline_ns, cancel):
                    return self._unfinished(cancel)
                have_turn = self._take_turn(deadline_ns, cancel)
                if not have_turn:
                    return self._unfinished(cancel)
                continue
            attempts.append(self._attempt(mode, outcome))
            return outcome

    def _wait_for_tracer_gone(
        self, pid: int, deadline_ns: int, cancel: threading.Event
    ) -> bool:
        """Wait until `pid` has no tracer, unless cancelled or out of time.

        Where the tracer cannot be read (no `/proc`), there is nothing to wait
        on and the retry goes ahead.
        """
        while True:
            tracer = self._tracer_of(pid)
            if not tracer:
                return True
            remaining = (deadline_ns - self._clock_ns()) / 1e9
            if remaining <= 0 or cancel.wait(min(remaining, _WAIT_SLICE_S)):
                return False

    def _take_turn(self, deadline_ns: int, cancel: threading.Event) -> bool:
        """Wait for the pausing turn and keep it, unless cancelled or out of time."""
        while not cancel.is_set():
            remaining = (deadline_ns - self._clock_ns()) / 1e9
            if remaining <= 0:
                return False
            if self._pausing.acquire(timeout=min(remaining, _WAIT_SLICE_S)):
                return True
        return False

    @staticmethod
    def _unfinished(cancel: threading.Event) -> DumpOutcome:
        return DumpOutcome(
            error_type="Cancelled" if cancel.is_set() else "DeadlineExceeded"
        )

    def _attempt(self, mode: DumpMode, outcome: DumpOutcome) -> dict[str, JsonValue]:
        attempt: dict[str, JsonValue] = {
            "mode": mode,
            "outcome": self._outcome(outcome.error_type),
            "error_type": outcome.error_type,
            "launched_monotonic_ns": outcome.launched_ns,
            "completed_monotonic_ns": outcome.completed_ns,
        }
        if outcome.cpu_ms is not None:
            attempt["cpu_ms"] = outcome.cpu_ms
        if outcome.stderr and not outcome.ok:
            attempt["stderr"] = outcome.stderr[-_MAX_STDERR_CHARS:]
        return attempt

    def _busy(
        self, mode: DumpMode, outcome: DumpOutcome | None = None
    ) -> dict[str, JsonValue]:
        attempt = self._attempt(mode, outcome or DumpOutcome(error_type="TracerBusy"))
        attempt["outcome"] = "busy"
        attempt["error_type"] = "TracerBusy"
        return attempt

    def _liveness_problem(self, beat: _Beat) -> str | None:
        starttime = self._inspector.starttime(beat.pid)
        if starttime is None:
            return "ProcessGone"
        return "PidReused" if starttime != beat.starttime else None

    @staticmethod
    def _duration_ms(outcome: DumpOutcome) -> float | None:
        if outcome.launched_ns is None or outcome.completed_ns is None:
            return None
        return round((outcome.completed_ns - outcome.launched_ns) / 1e6, 3)

    @staticmethod
    def _outcome(error_type: str | None) -> EventOutcome:
        if error_type is None:
            return "success"
        return (
            "timeout"
            if error_type in ("TimeoutExpired", "DeadlineExceeded")
            else "error"
        )

    def _require_runner(self) -> DumpRunner:
        if self._runner is None:
            raise RuntimeError("the stall dump monitor was not started")
        return self._runner


class StallDumps(Protocol):
    """What the supervisor drives around each child's life."""

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def child_env(self) -> dict[str, str]: ...

    def child_started(self, pid: int) -> None: ...

    def child_stopped(self) -> None: ...

    def dump_before_restart(self) -> None: ...


class _GuestRelayPublisher:
    """One writer and one latest pending pulse, never file I/O under the poll's lock."""

    def __init__(self, path: Path, emit: StallEventSink) -> None:
        self._path = path
        self._emit = emit
        self._condition = threading.Condition()
        self._state: Literal["accepting", "failed", "stopped"] = "accepting"
        self._pending: GuestPulse | None = None
        self._thread = threading.Thread(
            target=self._run, name="therapy-guest-relay", daemon=True
        )

    @property
    def accepting(self) -> bool:
        with self._condition:
            return self._state == "accepting"

    def start(self) -> None:
        try:
            self._thread.start()
        except RuntimeError as exc:
            self._disable()
            self._report("start", exc)

    def submit(self, pulse: GuestPulse) -> None:
        with self._condition:
            if self._state == "accepting":
                self._pending = pulse
                self._condition.notify()

    def stop(self) -> None:
        with self._condition:
            if self._state == "stopped":
                return
            self._state = "stopped"
            self._pending = None
            self._condition.notify()
        if self._thread.is_alive():
            # Give optional diagnostics the existing helper teardown grace, not a poll's budget.
            self._thread.join(timeout=_KILL_GRACE_S)
            if self._thread.is_alive():
                self._report("stop", TimeoutError())

    def _disable(self) -> None:
        with self._condition:
            if self._state == "accepting":
                self._state = "failed"
                self._pending = None

    def _report(self, phase: Literal["start", "write", "cleanup", "stop"], error: Exception) -> None:
        self._emit(StallEvent(
            "event_loop.stall_evidence.unavailable", "error", "WARNING",
            error_type=type(error).__name__, fields={"phase": phase},
        ))

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._state == "accepting" and self._pending is None:
                    self._condition.wait()
                if self._state != "accepting":
                    return
                pulse, self._pending = self._pending, None
            assert pulse is not None
            try:
                write_guest_pulse(self._path, pulse)
            except GuestRelayWriteFailure as exc:
                self._disable()
                self._report("write", exc.write_error)
                self._report("cleanup", exc.cleanup_error)
                return
            except Exception as exc:  # noqa: BLE001 - the optional relay reports its first failure and stops
                self._disable()
                self._report("write", exc)
                return


class StallDumpMonitors:
    """The supervisor's monitors, one per loop it watches, driven as one.

    The server's monitor leads: its failures stay the supervisor's to handle,
    and only it dumps before a hang restart, which restarts the server. A
    companion that fails is reported and dropped, so watching a second loop can
    never cost the first its dumps.
    """

    def __init__(
        self,
        primary: StallDumpMonitor,
        companions: Sequence[StallDumpMonitor],
        *,
        emit: StallEventSink,
        guest_relay: _GuestRelayPublisher | None = None,
    ) -> None:
        self._primary = primary
        self._companions = list(companions)
        self._emit = emit
        self._guest_relay = guest_relay

    @classmethod
    def for_each_loop(
        cls,
        settings: StallDumpSettings,
        *,
        emit: StallEventSink,
        first_beat_s: float,
        runner_factory: RunnerFactory = DumperClient.spawn,
        worker_count: int = 0,
        inspector: ProcessInspector | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        guest_evidence_path: Path | None = None,
    ) -> StallDumpMonitors:
        """The server's monitor, the inference loop's, and `worker_count` workers'.

        Two pausing dumps never run at once, whichever loops they read, and
        native dumps of any of them draw on the one CPU budget. A worker the
        server is not configured to start gets no monitor, so it can never be
        reported as a loop that missed its first beat.

        The server starts its workers only once the inference service is warm,
        which can be most of `first_beat_s` after the server starts. So a
        worker's first beat is owed `first_beat_s` after the inference loop's
        first beat, not the server's start; until the inference loop has beaten
        no worker can exist, and none is reported missing.
        """
        pausing = threading.BoundedSemaphore(1)
        native_budget = NativeCpuBudget(settings)

        def monitor(
            role: LoopRole,
            armed_by: Callable[[], int | None] | None = None,
            after_poll: Callable[[], None] | None = None,
        ) -> StallDumpMonitor:
            return StallDumpMonitor(
                settings,
                emit=emit,
                first_beat_s=first_beat_s,
                runner_factory=runner_factory,
                inspector=inspector,
                clock_ns=clock_ns,
                role=role,
                pausing=pausing,
                native_budget=native_budget,
                armed_by=armed_by,
                after_poll=after_poll,
            )

        inference = monitor(INFERENCE_LOOP)
        workers = [
            monitor(role, armed_by=inference.first_beat_seen_ns)
            for role in worker_loop_roles(worker_count)
        ]
        proc = inspector or ProcFs()
        watchdog_pid = os.getpid()
        sequence = 0
        guest_relay = _GuestRelayPublisher(guest_evidence_path, emit) if guest_evidence_path is not None else None

        def submit_guest_evidence() -> None:
            nonlocal sequence
            if guest_relay is None or not guest_relay.accepting:
                return
            starttime = proc.starttime(watchdog_pid)
            if starttime is None:
                return
            sequence += 1
            loops = {
                observer.role: pulse
                for observer in (primary, inference, *workers)
                if (pulse := observer.observed_pulse()) is not None
            }
            sample = GuestPulse(
                (watchdog_pid, starttime), sequence, clock_ns(), loops, read_steal(), read_throttle()
            )
            guest_relay.submit(sample)

        primary = monitor(
            SERVER_LOOP,
            after_poll=submit_guest_evidence if guest_relay is not None else None,
        )
        return cls(primary, [inference, *workers], emit=emit, guest_relay=guest_relay)

    @property
    def monitors(self) -> tuple[StallDumpMonitor, ...]:
        return (self._primary, *self._companions)

    def start(self) -> None:
        self._primary.start()
        self._each_companion(lambda companion: companion.start())
        if self._guest_relay is not None:
            self._guest_relay.start()

    def stop(self) -> None:
        try:
            self._each_companion(lambda companion: companion.stop())
            self._primary.stop()
        finally:
            if self._guest_relay is not None:
                self._guest_relay.stop()

    def child_env(self) -> dict[str, str]:
        env = self._primary.child_env()
        self._each_companion(lambda companion: env.update(companion.child_env()))
        return env

    def child_started(self, pid: int) -> None:
        self._primary.child_started(pid)
        self._each_companion(lambda companion: companion.child_started(pid))

    def child_stopped(self) -> None:
        self._primary.child_stopped()
        self._each_companion(lambda companion: companion.child_stopped())

    def dump_before_restart(self) -> None:
        self._primary.dump_before_restart()

    def _each_companion(self, action: Callable[[StallDumpMonitor], None]) -> None:
        for companion in tuple(self._companions):
            try:
                action(companion)
            except Exception as exc:  # noqa: BLE001 - never costs the server its dumps
                self._companions.remove(companion)
                self._emit(
                    StallEvent(
                        UNAVAILABLE_EVENT,
                        outcome="error",
                        severity="ERROR",
                        error_type=type(exc).__name__,
                        fields={"role": companion.role},
                    )
                )
                with suppress(Exception):
                    companion.stop()


if __name__ == "__main__":
    raise SystemExit(serve_dump_requests(sys.stdin.buffer, sys.stdout.buffer))
