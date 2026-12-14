"""The workers each boot of main spawned, kept past main's death (C2 §3, Restart).

A worker leads a session of its own (`WorkerSupervisor._spawn`), out of reach of a
signal to main's group, and the kernel's parent-death signal exists only on Linux
(`supervision.die_with_parent`). So main records each worker it spawns, by pid and
start time, and at its next start signals each one an earlier boot left, but only
while that pid still names the process recorded: the kernel hands pids out again,
and a pid that names someone else's process now is left alone.

The kernel pins the process first (a pidfd), the identity is checked after, and
every signal, the escalation included, goes through the pin, so no pid handed out
between the check and the signal can be reached. Only the recorded process is
signalled, never a group by its number, which nothing can pin. Its group has no one
else in it: everything a worker starts leads a session of its own (the stall dump
helpers), and a process that ever stayed in it is left to whatever reaps an orphan.
Where nothing can pin a process (no pidfd: macOS, an old kernel), or a start time
or a host boot id cannot be read, nothing can be proved, and nothing is signalled.
Start times count from the host's boot, so each worker is recorded with that boot's
id too, and one recorded under another is gone whatever its pid now names. Main's
own pid, and its own group, are never signalled, whatever the record says.

One small JSON file, rewritten whole on every change, by main alone: main takes an
exclusive lock beside it at startup and holds it for as long as it lives
(`DataDirOwnership`, R31), and reads, writes or acts on the record only while it
holds it, so a second main on the same data never starts. The kernel lets the lock
go with the process that held it. One that cannot be opened or taken fails closed:
no record is written and nothing signalled. The record helps the next boot and is
never this one's condition: a write that fails is reported, and the pool supervises
on.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import selectors
import signal
import sys
import tempfile
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

from therapy.observability.logging import emit_event
from therapy.observability.loop_heartbeat import stat_fields

#: What main did about each worker an earlier boot recorded.
EARLIER_BOOT_EVENT: Final = "worker.earlier_boot"
#: A write of this boot's record that failed, the data directory's lock that could
#: not be opened or taken (`unclaimed`), or another main holding it (`held`).
RECORD_EVENT: Final = "worker.boot_record"
#: The kernel's id for this boot of the host; Linux only.
_HOST_BOOT_ID: Final = Path("/proc/sys/kernel/random/boot_id")
#: As a supervisor gives a child it terminates (`supervision._end`).
_TERMINATED_WITHIN_S: Final = 5.0
_POLL_S: Final = 0.05

type _Fate = Literal["signalled", "killed", "gone", "pid_reused", "unverifiable"]


class RecordHeldElsewhere(RuntimeError):
    """Another main, still running, holds this data's worker record."""


@dataclass(frozen=True, slots=True)
class RecordedWorker:
    """One worker as main spawned it: its slot, its pid, that pid's start time, and
    the host boot that start time counts from."""

    index: int
    pid: int
    #: `/proc/<pid>/stat` field 22; None where it cannot be read.
    starttime: int | None
    #: `host_boot_id()` at the spawn; None where it cannot be read.
    host_boot: str | None


def host_boot_id() -> str | None:
    """This boot of the host, as the kernel names it; None where it cannot be read."""
    try:
        named = _HOST_BOOT_ID.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return named or None


def _identity(pid: int) -> tuple[str, int] | None:
    """The process `pid` names now, as state and start time; None if none can be read."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError):
        return None
    fields = stat_fields(text)
    if fields is None or len(fields) <= 19:
        return None
    return fields[0], int(fields[19])


def start_time(pid: int) -> int | None:
    """`pid`'s start time, while it runs; None where `/proc` cannot say."""
    identity = _identity(pid)
    return None if identity is None else identity[1]


def _still_the_one(worker: RecordedWorker) -> bool:
    """Whether the recorded process still runs under its pid; a zombie has ended."""
    identity = _identity(worker.pid)
    return (
        identity is not None and identity[0] != "Z" and identity[1] == worker.starttime
    )


def _pidfd_bindings() -> bool:
    """Whether this Python can both pin a process and signal it through the pin.

    Only Linux has them, and a Linux build can still lack either one.
    """
    return hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal")


def _pinned(pid: int) -> int | _Fate:
    """A kernel reference to the process `pid` names now, or why there is none."""
    if sys.platform != "linux" or not _pidfd_bindings():
        return "unverifiable"
    try:
        return os.pidfd_open(pid)
    except ProcessLookupError:
        return "gone"
    except OSError:
        # No pidfd on this kernel, or not ours to pin: nothing proves the rest.
        return "unverifiable"


def _signal(pinned: int, signum: signal.Signals) -> None:
    """The pinned process alone; one that has ended since takes nothing."""
    if sys.platform == "linux" and _pidfd_bindings():
        with suppress(ProcessLookupError):
            signal.pidfd_send_signal(pinned, signum)


def _ended(pinned: int) -> bool:
    """A pidfd reads ready once its process has ended, a zombie included."""
    with selectors.DefaultSelector() as selector:
        selector.register(pinned, selectors.EVENT_READ)
        return bool(selector.select(timeout=0))


def _report(worker: RecordedWorker, fate: _Fate) -> None:
    emit_event(
        EARLIER_BOOT_EVENT,
        severity=logging.WARNING if fate in ("signalled", "killed") else logging.INFO,
        component="worker",
        operation="startup",
        outcome=fate,
        index=worker.index,
        pid=worker.pid,
    )


async def _end(worker: RecordedWorker) -> None:
    """Pin it, check it is still the one recorded, then TERM, then KILL, through the pin."""
    if worker.pid in (os.getpid(), os.getpgrp()):
        # Main itself, or the group it is in, has that pid now: never an earlier worker.
        _report(worker, "pid_reused")
        return
    this_host_boot = host_boot_id()
    if worker.starttime is None or worker.host_boot is None or this_host_boot is None:
        _report(worker, "unverifiable")
        return
    if worker.host_boot != this_host_boot:
        _report(worker, "gone")
        return
    pinned = _pinned(worker.pid)
    if not isinstance(pinned, int):
        _report(worker, pinned)
        return
    try:
        # After the pin: a pid handed out since names another start time here.
        if not _still_the_one(worker):
            _report(worker, "gone" if start_time(worker.pid) is None else "pid_reused")
            return
        _signal(pinned, signal.SIGTERM)
        _report(worker, "signalled")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _TERMINATED_WITHIN_S
        while not _ended(pinned):
            if loop.time() >= deadline:
                _signal(pinned, signal.SIGKILL)
                _report(worker, "killed")
                return
            await asyncio.sleep(_POLL_S)
    finally:
        os.close(pinned)


async def end_earlier_boots(record: BootRecord) -> None:
    """Every worker an earlier boot recorded and left running, ended; nobody else.

    Only by the main that holds the record (`claim`): raises `RecordHeldElsewhere`,
    having signalled nothing, if another main holds it, and does nothing if the
    lock cannot be opened at all.
    """
    if not record.claim():
        return
    results = await asyncio.gather(
        *(_end(worker) for worker in record.earlier()), return_exceptions=True,
    )
    failures = [result for result in results if isinstance(result, BaseException)]
    if failures:
        first, *others = failures
        for error in others:
            first.add_note(f"additional earlier-boot worker failure: {error!r}")
        raise first


def ownership_lock(record_path: Path) -> Path:
    """The lock beside a data directory's worker record, which its main holds."""
    return record_path.with_name(f"{record_path.name}.lock")


def _report_unowned(exc: OSError) -> None:
    emit_event(
        RECORD_EVENT,
        severity=logging.WARNING,
        component="worker",
        operation="record",
        outcome="unclaimed",
        error_type=type(exc).__name__,
    )


class DataDirOwnership:
    """One main's exclusive hold on its data directory, for as long as it lives (R31).

    Main holds the exclusive `flock`. A bounded erase recovery may inherit it
    until it exits. Conversation workers do not inherit it.
    """

    def __init__(
        self,
        lock: int,
        *,
        on_adopted: Callable[[int, Path], None] | None = None,
    ) -> None:
        self._lock: int | None = lock
        self._on_adopted = on_adopted

    @classmethod
    def adopt_inherited_fd(
        cls,
        fd: int,
        lock_path: Path,
        *,
        on_adopted: Callable[[int, Path], None] | None = None,
    ) -> DataDirOwnership:
        """Adopt an already-locked descriptor inherited from an external supervisor.

        Duplicates the descriptor with `O_CLOEXEC` so child workers never inherit it,
        verifies its inode matches `lock_path`, and verifies the exclusive flock.
        """
        dup_fd = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 0)
        try:
            if not os.path.samestat(os.fstat(dup_fd), lock_path.stat()):
                raise RuntimeError(f"inherited lock fd does not match {lock_path}")
            fcntl.flock(dup_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(dup_fd)
            raise
        return cls(dup_fd, on_adopted=on_adopted)

    @classmethod
    def take(cls, lock_path: Path) -> DataDirOwnership | None:
        """This main's hold, or None, reported, where the lock cannot be opened or taken.

        Raises `RecordHeldElsewhere`, having taken nothing, if a running main holds it.
        """
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        except OSError as exc:
            _report_unowned(exc)
            return None
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(lock)
            emit_event(
                RECORD_EVENT,
                severity=logging.ERROR,
                component="worker",
                operation="startup",
                outcome="held",
            )
            raise RecordHeldElsewhere(
                f"another main holds {lock_path}: one main per data directory"
            ) from None
        except OSError as exc:
            os.close(lock)
            _report_unowned(exc)
            return None
        return cls(lock)

    @property
    def held(self) -> bool:
        return self._lock is not None

    def retain(self) -> DataDirOwnership | None:
        """Own another descriptor for the same flock, independently of this one's close."""
        if (lock := self._lock) is None:
            return None
        try:
            return DataDirOwnership(os.dup(lock))
        except OSError as error:
            _report_unowned(error)
            return None

    def subprocess_fds(self, path: Path) -> tuple[int, ...]:
        """Pass the verified data-directory lock to an erase process."""
        if (lock := self._lock) is None:
            return ()
        try:
            if not os.path.samestat(os.fstat(lock), path.stat()):
                return ()
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return ()
        return (lock,)

    def set_on_adopted(self, callback: Callable[[int, Path], None] | None) -> None:
        """Register a hook notified with `(new_fd, path)` after a root-exchange `adopt()`."""
        self._on_adopted = callback

    def adopt(self, replacement: DataDirOwnership, path: Path) -> None:
        """Replace this hold after an elected directory exchange."""
        if replacement is self or not self.held or not replacement.subprocess_fds(path):
            raise RuntimeError("Data directory ownership could not be handed over")
        old, self._lock = self._lock, replacement._lock
        replacement._lock = None
        assert old is not None
        os.close(old)
        if self._on_adopted is not None and self._lock is not None:
            self._on_adopted(self._lock, path)

    def release(self) -> None:
        lock, self._lock = self._lock, None
        if lock is not None:
            os.close(lock)


class BootRecord:
    """This boot's workers, and what an earlier boot's record says of its own.

    Written only while this boot owns the directory (`claim`), by retaining the
    main's hold or acquiring one when used without a main.
    """

    def __init__(
        self,
        path: Path,
        *,
        boot_id: str,
        ownership: DataDirOwnership | None = None,
    ) -> None:
        self._path = path
        self._boot_id = boot_id
        self._workers: dict[int, RecordedWorker] = {}
        self._external_ownership = ownership
        self._ownership: DataDirOwnership | None = None

    @property
    def claimed(self) -> bool:
        """This main holds the record, and will until `release` or its end."""
        return self._ownership is not None and self._ownership.held

    def claim(self) -> bool:
        """Hold the data directory for this main's lifetime; whether it is held.

        Raises `RecordHeldElsewhere` if a running main holds it. A lock that cannot
        be opened or taken is reported and fails closed: nothing is written or
        signalled on an unclaimed record.
        """
        if self._ownership is None:
            external = self._external_ownership
            self._ownership = (
                DataDirOwnership.take(ownership_lock(self._path)) if external is None else external.retain()
            )
        return self.claimed

    def release(self) -> None:
        """Close the record's hold without closing main's own descriptor."""
        if self._ownership is not None:
            self._ownership.release()

    def earlier(self) -> tuple[RecordedWorker, ...]:
        """The workers the record names, if another boot wrote it; else none."""
        try:
            stored = cast(object, json.loads(self._path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return ()
        if not isinstance(stored, dict):
            return ()
        record = cast(dict[str, object], stored)
        workers = record.get("workers")
        if record.get("boot_id") == self._boot_id or not isinstance(workers, list):
            return ()
        return tuple(
            worker
            for worker in map(_recorded, cast(list[object], workers))
            if worker is not None
        )

    def start(self) -> None:
        """From now on the record is this boot's, naming no worker yet."""
        self._workers.clear()
        self._save()

    def remember(self, worker: RecordedWorker) -> None:
        """`worker` is its slot's process from now on."""
        self._workers[worker.index] = worker
        self._save()

    def forget(self, index: int) -> None:
        """Drop a slot whose worker was intentionally stopped and reaped."""
        if self._workers.pop(index, None) is not None:
            self._save()

    def spawned(self, index: int, pid: int) -> None:
        """The process just spawned for slot `index`, under the start time it has now.

        Called once the launch owner holds the process, before it can become warm.
        An ordinary record write failure does not stop supervision.
        """
        self.remember(RecordedWorker(index, pid, start_time(pid), host_boot_id()))

    def _save(self) -> None:
        if not self.claimed:
            return
        try:
            self._write()
        except OSError as exc:
            self._report_record("error", exc)

    def _report_record(self, outcome: str, exc: OSError) -> None:
        emit_event(
            RECORD_EVENT,
            severity=logging.WARNING,
            component="worker",
            operation="record",
            outcome=outcome,
            error_type=type(exc).__name__,
            count=len(self._workers),
        )

    def _write(self) -> None:
        payload = json.dumps(
            {
                "boot_id": self._boot_id,
                "workers": [
                    {
                        "index": worker.index,
                        "pid": worker.pid,
                        "starttime": worker.starttime,
                        "host_boot": worker.host_boot,
                    }
                    for worker in sorted(self._workers.values(), key=lambda w: w.index)
                ],
            }
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, staging = tempfile.mkstemp(
            prefix=f".{self._path.name}.", dir=self._path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as staged:
                staged.write(payload)
            os.replace(staging, self._path)
        except BaseException:
            with suppress(OSError):
                os.unlink(staging)
            raise


def _recorded(entry: object) -> RecordedWorker | None:
    if not isinstance(entry, dict):
        return None
    fields = cast(dict[str, object], entry)
    index, pid, started, host_boot = (
        fields.get("index"),
        fields.get("pid"),
        fields.get("starttime"),
        fields.get("host_boot"),
    )
    if (
        not isinstance(index, int)
        or not isinstance(pid, int)
        or isinstance(pid, bool)
        or pid <= 1
        or not (started is None or isinstance(started, int))
        or not (host_boot is None or isinstance(host_boot, str))
    ):
        return None
    return RecordedWorker(index, pid, started, host_boot)
