"""The event loop's heartbeat, published to a watcher in another process.

Every in-process stall watcher is a Python thread, and a Python thread needs the
GIL to look at anything. Native code that holds the GIL while it freezes the
loop therefore blinds all of them for exactly the stall they exist to explain.
The only observer that cannot be starved that way lives in another process, and
it needs one fact from this one: when the loop last ran.

The channel is a small file on tmpfs, mapped by both sides. The supervisor
creates and zeroes it before every child start and names it in
`THERAPY_LOOP_HEARTBEAT_PATH`; the server publishes its own identity once and
then beats a single `CLOCK_MONOTONIC` reading. `CLOCK_MONOTONIC` is one clock
for every process in the container, so the two sides compare like with like.

The same file carries the ptrace grant both ways. The supervisor names the pid
of its current dumper (`request_tracer`); the server declares that pid to Yama
and acknowledges what came of it. A dumper the supervisor has to replace gets
a new pid, and this is how the running server learns it.

One channel per loop (`LoopRole`). The server's keeps the name the supervisor
gives it; every other loop's sits beside it, suffixed with its role: the
inference service's, and one per configured conversation worker
(`worker-1` .. `worker-N`). A loop the server starts — and restarts, out of
the supervisor's sight — cannot be handed a zeroed file before each start, so
its process publishes a fresh one itself (`LoopHeartbeatWriter.publish`) and
the supervisor follows whichever file is at the path
(`LoopHeartbeatReader.follow`).

A Python store of eight bytes into an mmap is not promised to be atomic, and a
torn reading would act on a value nobody wrote. Every value that changes after
the header is published therefore lives in a seqlocked slot with a single
writer: the sequence goes odd before the stores and even after them, and a
reader accepts values only between two identical even sequence readings. The
identity fields are written once, before the header makes the record visible.

Layout (little-endian, every field 8-byte aligned):

    0  magic u32   4  version u32
    8  pid         16  starttime (/proc/<pid>/stat field 22)
   24  beat slot:   seq, beat_ns (0 = no beat yet)                 [server]
   40  tracer slot: seq, tracer_pid (0 = none)                     [supervisor]
   56  ack slot:    seq, declared_tracer_pid, declaration outcome  [server]
"""

from __future__ import annotations

import mmap
import os
import struct
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, NewType, Protocol

HEARTBEAT_PATH_ENV: Final = "THERAPY_LOOP_HEARTBEAT_PATH"

#: A conversation worker's loop, `worker-<index>`; made by `worker_loop_role`.
WorkerLoopRole = NewType("WorkerLoopRole", str)
#: Which event loop a channel carries.
type LoopRole = Literal["server", "inference"] | WorkerLoopRole
SERVER_LOOP: Final[LoopRole] = "server"
INFERENCE_LOOP: Final[LoopRole] = "inference"
#: The most worker loops one supervisor watches, so the role names stay finite.
MAX_WORKER_LOOPS: Final = 64


def worker_loop_role(index: int) -> WorkerLoopRole:
    """The loop role of the conversation worker numbered `index`, from 1."""
    if isinstance(index, bool) or not 1 <= index <= MAX_WORKER_LOOPS:
        raise ValueError(f"worker index must be between 1 and {MAX_WORKER_LOOPS}")
    return WorkerLoopRole(f"worker-{index}")


def worker_loop_roles(count: int) -> tuple[WorkerLoopRole, ...]:
    """The roles of `count` workers, `worker-1` first; none for a count of 0."""
    if isinstance(count, bool) or not 0 <= count <= MAX_WORKER_LOOPS:
        raise ValueError(f"worker count must be between 0 and {MAX_WORKER_LOOPS}")
    return tuple(worker_loop_role(index) for index in range(1, count + 1))


_MAGIC: Final = 0x42484C54  # "TLHB", little-endian
_VERSION: Final = 2
_HEADER = struct.Struct("<II")
_VALUE = struct.Struct("<q")
_SEQ = struct.Struct("<Q")
_PID_AT: Final = 8
_STARTTIME_AT: Final = 16
RECORD_SIZE: Final = 80

#: A writer sits between its two sequence stores for a few hundred
#: nanoseconds; a reader that keeps colliding with it gives up and says so.
_READ_ATTEMPTS: Final = 8

#: Deep enough for any real launcher chain (`docker-init` → `uv` → python).
_MAX_ANCESTRY: Final = 64


class _Slot:
    """A sequence word followed by `width` values, with one writer."""

    def __init__(self, at: int, width: int) -> None:
        self._at = at
        self._width = width

    def write(self, mapped: mmap.mmap, seq: int, *values: int) -> int:
        """Publish `values`; returns the writer's new (even) sequence."""
        _SEQ.pack_into(mapped, self._at, seq + 1)
        for index, value in enumerate(values):
            _VALUE.pack_into(mapped, self._at + 8 * (index + 1), value)
        _SEQ.pack_into(mapped, self._at, seq + 2)
        return seq + 2

    def sequence(self, mapped: mmap.mmap) -> int:
        """The slot's sequence word as it stands; exact for the slot's own writer."""
        (seq,) = _SEQ.unpack_from(mapped, self._at)
        return int(seq)

    def read(self, mapped: mmap.mmap) -> tuple[int, ...] | None:
        """The slot's values, or `None` while its writer is mid-store."""
        for _ in range(_READ_ATTEMPTS):
            (before,) = _SEQ.unpack_from(mapped, self._at)
            if before % 2:
                continue
            values = tuple(
                _VALUE.unpack_from(mapped, self._at + 8 * (index + 1))[0]
                for index in range(self._width)
            )
            (after,) = _SEQ.unpack_from(mapped, self._at)
            if before == after:
                return values
        return None


_BEAT = _Slot(24, 1)
_TRACER = _Slot(40, 1)
_ACK = _Slot(56, 2)


@dataclass(frozen=True, slots=True)
class HeartbeatRecord:
    """One reading of the channel. `None` marks a slot caught mid-write."""

    pid: int
    starttime: int
    #: `CLOCK_MONOTONIC` of the last beat, in ns; 0 before the first one.
    beat_ns: int | None
    #: The dumper pid the server last declared to Yama, 0 before any.
    declared_tracer_pid: int | None
    #: What came of that declaration, as a code the declarer defines.
    declaration_outcome: int | None


class ProcessInspector(Protocol):
    """The two facts about another process that identity checks need."""

    def starttime(self, pid: int) -> int | None: ...

    def parent(self, pid: int) -> int | None: ...


class ProcFs:
    """`ProcessInspector` over Linux `/proc`; answers `None` where it cannot."""

    def starttime(self, pid: int) -> int | None:
        fields = self._stat_fields(pid)
        # Field 22 overall; the list starts at field 3 (state).
        return int(fields[19]) if fields is not None and len(fields) > 19 else None

    def parent(self, pid: int) -> int | None:
        fields = self._stat_fields(pid)
        return int(fields[1]) if fields is not None and len(fields) > 1 else None

    @staticmethod
    def _stat_fields(pid: int) -> list[str] | None:
        try:
            text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        except (OSError, UnicodeDecodeError):
            return None
        return stat_fields(text)


def stat_fields(text: str) -> list[str] | None:
    """`/proc/<pid>/stat` fields from field 3 (state) on, or `None`.

    `comm` (field 2) is parenthesised and may itself contain spaces or `)`, so
    the split happens after the LAST closing parenthesis.
    """
    _, closing, rest = text.rpartition(")")
    return rest.split() if closing else None


def ancestors(pid: int, inspector: ProcessInspector) -> list[int]:
    """`pid`'s parent chain, nearest first, stopping before PID 0."""
    chain: list[int] = []
    current = inspector.parent(pid)
    while current is not None and current > 0 and len(chain) < _MAX_ANCESTRY:
        chain.append(current)
        if current == 1:
            break
        current = inspector.parent(current)
    return chain


def descends_from(pid: int, ancestor: int, inspector: ProcessInspector) -> bool:
    """Whether `pid` is `ancestor` or one of its descendants."""
    return pid == ancestor or ancestor in ancestors(pid, inspector)


def role_channel_path(server_channel: Path, role: LoopRole) -> Path:
    """`role`'s channel, beside the server's channel at `server_channel`."""
    if role == SERVER_LOOP:
        return server_channel
    return server_channel.with_name(f"{server_channel.name}-{role}")


def supervisor_channel_path(
    directory: Path, supervisor_pid: int, role: LoopRole = SERVER_LOOP
) -> Path:
    """Where the supervisor `supervisor_pid` reads `role`'s heartbeat."""
    return role_channel_path(
        directory / f"therapy-loop-heartbeat-{supervisor_pid}", role
    )


def publishes_own_channel(role: LoopRole) -> bool:
    """Whether `role`'s process creates its channel rather than being handed one.

    The supervisor starts the server, so it zeroes the server's channel before
    every start. Every other loop is started by the server, so only its own
    process knows when a new one begins.
    """
    return role != SERVER_LOOP


type _FileIdentity = tuple[int, int]


def _map_identified(path: Path) -> tuple[mmap.mmap, _FileIdentity]:
    fd = os.open(path, os.O_RDWR)
    try:
        status = os.fstat(fd)
        if status.st_size < RECORD_SIZE:
            raise ValueError(f"heartbeat channel {path} is smaller than a record")
        return mmap.mmap(fd, RECORD_SIZE), (status.st_dev, status.st_ino)
    finally:
        os.close(fd)


def _map(path: Path) -> mmap.mmap:
    return _map_identified(path)[0]


class LoopHeartbeatWriter:
    """The server's side: publish identity once, beat, and answer the tracer."""

    def __init__(self, path: Path, *, pid: int, starttime: int) -> None:
        self._map = _map(path)
        _VALUE.pack_into(self._map, _PID_AT, pid)
        _SEQ.pack_into(self._map, _STARTTIME_AT, starttime)
        # The supervisor hands over a zeroed file, so both slots start at 0.
        self._beat_seq = _BEAT.write(self._map, 0, 0)
        self._ack_seq = _ACK.write(self._map, 0, 0, 0)
        # Last: the header is what makes the identity above visible.
        _HEADER.pack_into(self._map, 0, _MAGIC, _VERSION)

    @classmethod
    def publish(cls, path: Path, *, pid: int, starttime: int) -> LoopHeartbeatWriter:
        """A new channel at `path`, written whole and only then swapped in.

        For a loop whose process publishes its own channel. The rename makes the
        complete record visible at once, and leaves a previous process's file —
        with anything it still writes — on an inode the supervisor stops reading.
        """
        fd, staging = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            os.ftruncate(fd, RECORD_SIZE)
        finally:
            os.close(fd)
        writer: LoopHeartbeatWriter | None = None
        try:
            writer = cls(Path(staging), pid=pid, starttime=starttime)
            os.replace(staging, path)
        except BaseException:
            if writer is not None:
                writer.close()
            with suppress(OSError):
                os.unlink(staging)
            raise
        return writer

    @classmethod
    def from_env(cls, role: LoopRole = SERVER_LOOP) -> LoopHeartbeatWriter | None:
        """`role`'s channel beside the one the supervisor named; `None` unsupervised.

        Raises `OSError`/`ValueError` when one was named and cannot be used,
        which the caller must report: a supervisor waiting on a channel this
        process never writes is blind, and that has to be loud.
        """
        raw = os.environ.get(HEARTBEAT_PATH_ENV)
        if not raw:
            return None
        pid = os.getpid()
        starttime = ProcFs().starttime(pid) or 0
        path = role_channel_path(Path(raw), role)
        if publishes_own_channel(role):
            return cls.publish(path, pid=pid, starttime=starttime)
        return cls(path, pid=pid, starttime=starttime)

    def beat(self, monotonic_ns: int) -> None:
        self._beat_seq = _BEAT.write(self._map, self._beat_seq, monotonic_ns)

    def requested_tracer(self) -> int | None:
        """The dumper pid the supervisor names now; `None` while mid-write."""
        values = _TRACER.read(self._map)
        return None if values is None else values[0]

    def acknowledge_tracer(self, pid: int, outcome: int) -> None:
        self._ack_seq = _ACK.write(self._map, self._ack_seq, pid, outcome)

    def close(self) -> None:
        self._map.close()


class LoopHeartbeatReader:
    """The supervisor's side: own the file, name the tracer, read consistently."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._map: mmap.mmap | None = None
        self._tracer_seq = 0
        #: The file `follow` last looked at, mapped or not; `None` for none.
        self._followed: _FileIdentity | None = None

    def recreate(self) -> None:
        """Replace the channel with a fresh, zeroed file.

        A new inode rather than zeroing in place: a previous child that is
        somehow still alive keeps writing into the old mapping, and nothing it
        writes can then be mistaken for the new child's beat.
        """
        self.close()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.unlink(missing_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.ftruncate(fd, RECORD_SIZE)
            self._map = mmap.mmap(fd, RECORD_SIZE)
        finally:
            os.close(fd)
        self._tracer_seq = 0

    def follow(self) -> bool:
        """Map whichever channel is at the path now; whether that changed.

        For a channel its writer publishes: every new writer brings a new file,
        so a changed file is a new process, and no file is no process yet. A
        file too short to be a record is followed but reads as nothing.
        """
        try:
            status = os.stat(self.path)
        except FileNotFoundError:
            current = None
        else:
            current = (status.st_dev, status.st_ino)
        if current == self._followed:
            return False
        self.close()
        if current is None:
            return True
        try:
            mapped, current = _map_identified(self.path)
        except FileNotFoundError:
            return True
        except ValueError:
            self._followed = current
            return True
        self._map = mapped
        self._followed = current
        # This side is the slot's only writer, so its word is exact.
        self._tracer_seq = _TRACER.sequence(mapped)
        return True

    def request_tracer(self, pid: int) -> None:
        """Name the dumper the server must allow to trace it."""
        if self._map is not None:
            self._tracer_seq = _TRACER.write(self._map, self._tracer_seq, pid)

    def read(self) -> HeartbeatRecord | None:
        """The current record, or `None` while the server has not published."""
        mapped = self._map
        if mapped is None:
            return None
        magic, version = _HEADER.unpack_from(mapped, 0)
        if magic != _MAGIC or version != _VERSION:
            return None
        (pid,) = _VALUE.unpack_from(mapped, _PID_AT)
        (starttime,) = _SEQ.unpack_from(mapped, _STARTTIME_AT)
        beat = _BEAT.read(mapped)
        ack = _ACK.read(mapped)
        return HeartbeatRecord(
            pid=pid,
            starttime=starttime,
            beat_ns=None if beat is None else beat[0],
            declared_tracer_pid=None if ack is None else ack[0],
            declaration_outcome=None if ack is None else ack[1],
        )

    def close(self) -> None:
        self._followed = None
        if self._map is not None:
            self._map.close()
            self._map = None

    def remove(self) -> None:
        self.close()
        self.path.unlink(missing_ok=True)
