"""Publish archived voice quality from the HTTP server's wake-driven worker."""

from __future__ import annotations

import errno
import logging
import os
import sqlite3
import stat
from _thread import start_new_thread
from collections.abc import Generator
from contextlib import closing, contextmanager, suppress
from hashlib import sha256
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import gettempdir
from threading import Event, Lock, Thread
from typing import Literal, cast

from therapy import audio_quality
from therapy.accounts.catalog import deployment_root, member_accounts
from therapy.database import database_path
from therapy.observability import telemetry
from therapy.observability.logging import emit_event
from therapy.write_fence import DurableWritesRevoked, FencedConnection

_EVENT = "voice.archive_audio_quality"
# The longest accepted held turn is 600 seconds at 16 kHz.
_MAX_FRAMES = 600 * 16_000
_QUEUE_CAPACITY = 32
_SHUTDOWN_SECONDS = 3.0
_WAKE_DIRECTORY = Path(gettempdir()) / f"therapy-audio-quality-{os.getuid()}"
type Archive = tuple[Path, Path]  # database and archive root
type PendingTurn = tuple[int, str, str]
type Totals = tuple[int, int, int]
type WakeFailure = Literal["full", "unavailable", "error"]

# The fork guard covers the whole lifetime of observer-owned SQLite handles.
# Audio analysis and telemetry publication never hold it.
_IO = Lock()
_SERVICES: dict[Path, ArchiveQualityService] = {}
_failure_lock = Lock()
_WAKE_FAILURES: dict[WakeFailure, int] = {"full": 0, "unavailable": 0, "error": 0}


def wake_failures() -> dict[WakeFailure, int]:
    """Process-local counts for collection outside the archive writer."""
    with _failure_lock:
        return _WAKE_FAILURES.copy()


def _count_wake_failure(reason: WakeFailure) -> None:
    with _failure_lock:
        _WAKE_FAILURES[reason] += 1


def _forget_inherited_service() -> None:
    global _failure_lock
    for service in _SERVICES.values():
        service.close_descriptors()
    _SERVICES.clear()
    _failure_lock = Lock()
    for reason in _WAKE_FAILURES:
        _WAKE_FAILURES[reason] = 0
    _IO.release()


os.register_at_fork(
    before=_IO.acquire,
    after_in_parent=_IO.release,
    after_in_child=_forget_inherited_service,
)


def _wake_path(root: Path) -> Path:
    key = sha256(os.fsencode(root)).hexdigest()[:24]
    return _WAKE_DIRECTORY / f"{key}.wake"


def _open_pipe(path: Path, flags: int) -> int:
    fd = os.open(path, flags | os.O_NONBLOCK | os.O_NOFOLLOW)
    if stat.S_ISFIFO(os.fstat(fd).st_mode):
        return fd
    os.close(fd)
    raise OSError(errno.EINVAL, "archive quality wake path is not a FIFO")


def observe_archived_audio(archive: Archive, *, wake_root: Path | None = None) -> None:
    """Wake the HTTP observer after commit, including from another process."""
    try:
        root = wake_root or deployment_root(archive[1])
        service = _SERVICES.get(root)
        if service is not None:
            with suppress(Full):
                service.pending.put_nowait(archive)
        fd = _open_pipe(_wake_path(root), os.O_WRONLY)
        try:
            os.write(fd, b"R")
        finally:
            os.close(fd)
    except BlockingIOError:
        # A full pipe already has a wake. Its scan covers all pending rows.
        _count_wake_failure("full")
    except OSError as error:
        _count_wake_failure(
            "unavailable" if error.errno in (errno.ENOENT, errno.ENXIO) else "error"
        )


class ArchiveQualityService:
    """The observer owned by one HTTP serving lifecycle."""

    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir.resolve()
        self.wake_path = _wake_path(self.root)
        self.pending: Queue[Archive] = Queue(maxsize=_QUEUE_CAPACITY)
        self._stopping = Event()
        self._finished = Event()
        self._reader = self._writer = -1
        self._worker: Thread | None = None
        with _IO:
            if self.root in _SERVICES:
                raise OSError(
                    errno.EALREADY, "archive quality observer already serving"
                )
            self.wake_path.parent.mkdir(exist_ok=True, mode=0o700)
            info = self.wake_path.parent.lstat()
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o077
            ):
                raise PermissionError("archive quality wake directory is not private")
            with suppress(FileExistsError):
                os.mkfifo(self.wake_path, 0o600)
            try:
                self._reader = _open_pipe(self.wake_path, os.O_RDONLY)
                # Keep a writer open so an idle reader sleeps between senders.
                self._writer = _open_pipe(self.wake_path, os.O_WRONLY)
                os.set_blocking(self._reader, True)
                _SERVICES[self.root] = self
                start_new_thread(self._start_worker, ())
            except BaseException:
                _SERVICES.pop(self.root, None)
                self.close_descriptors()
                raise

    def close_descriptors(self) -> None:
        for fd in (self._reader, self._writer):
            if fd >= 0:
                os.close(fd)
        self._reader = self._writer = -1

    @property
    def is_stopped(self) -> bool:
        worker = self._worker
        return self._finished.is_set() and (worker is None or not worker.is_alive())

    def stop_and_join(self, *, timeout: float | None = None) -> bool:
        """Stop the observer and return True only once the worker thread has positively exited."""
        with _IO:
            if self._reader < 0:
                return self.is_stopped
            self._stopping.set()
            with suppress(BlockingIOError, OSError):
                os.write(self._writer, b"R")
        wait_s = _SHUTDOWN_SECONDS if timeout is None else max(0.0, timeout)
        drained = self._finished.wait(wait_s)
        if drained and self._worker is not None:
            self._worker.join(timeout=max(0.1, wait_s))
        stopped = drained and (self._worker is None or not self._worker.is_alive())
        with _IO:
            if _SERVICES.get(self.root) is self:
                _SERVICES.pop(self.root)
                if stopped and self._reader >= 0:
                    with suppress(FileNotFoundError, OSError):
                        if os.path.samestat(os.fstat(self._reader), self.wake_path.lstat()):
                            self.wake_path.unlink()
            if self._finished.is_set():
                self.close_descriptors()
        return stopped

    def close(self) -> None:
        self.stop_and_join()

    def _finish(self) -> None:
        with _IO:
            self._finished.set()
            if _SERVICES.get(self.root) is not self:
                self.close_descriptors()

    def _start_worker(self) -> None:
        while not self._stopping.is_set():
            try:
                worker = Thread(
                    target=self._run, name="archive-audio-quality", daemon=True
                )
                worker.start()
                self._worker = worker
            except Exception as error:
                _worker_failure(error)
                self._stopping.wait(0.25)
            else:
                return
        self._finish()

    def _run(self) -> None:
        try:
            while not self._stopping.is_set():
                self._drain_wake()
                if not self._stopping.is_set():
                    os.read(self._reader, 65536)
        finally:
            self._finish()

    def _drain_wake(self) -> None:
        roots = [self.root]
        try:
            with _IO:
                roots.extend(root for _, root in member_accounts(self.root))
        except Exception as error:
            _worker_failure(error)
        archives = dict.fromkeys((database_path(root), root) for root in roots)
        for _ in range(_QUEUE_CAPACITY):
            try:
                archives[self.pending.get_nowait()] = None
            except Empty:
                break
        for archive in archives:
            if self._stopping.is_set():
                return
            try:
                self._scan(archive)
            except (FileNotFoundError, DurableWritesRevoked):
                pass
            except Exception as error:
                _worker_failure(error)

    @contextmanager
    def _connection(
        self,
        database: Path,
        *,
        completing: bool = False,
    ) -> Generator[sqlite3.Connection]:
        with _IO:
            if self._reader < 0 or (self._stopping.is_set() and not completing):
                raise DurableWritesRevoked("archive observer is stopping")
            with closing(
                sqlite3.connect(
                    f"{database.as_uri()}?mode=rw",
                    uri=True,
                    timeout=0 if completing else 0.25,
                    factory=FencedConnection,
                )
            ) as connection:
                connection.execute("PRAGMA wal_autocheckpoint=0")
                yield connection

    def _scan(self, archive: Archive) -> None:
        database, _ = archive
        while not self._stopping.is_set():
            identity = database.stat()
            with self._connection(database) as connection:
                if (
                    connection.execute(
                        """
                    SELECT 1 FROM sqlite_schema
                    WHERE type = 'table' AND name = 'archived_audio_quality'
                    """
                    ).fetchone()
                    is None
                ):
                    return
                totals = cast(
                    Totals,
                    connection.execute(
                        """
                        SELECT committed, analyzed, failed
                        FROM archived_audio_quality_totals WHERE id = 1
                        """
                    ).fetchone(),
                )
                pending = cast(
                    list[PendingTurn],
                    connection.execute(
                        """
                        SELECT q.turn_id, t.session_id, t.audio_path
                        FROM archived_audio_quality AS q JOIN turns AS t ON t.id = q.turn_id
                        WHERE q.state = 'pending'
                        ORDER BY q.turn_id
                        LIMIT ?
                        """,
                        (_QUEUE_CAPACITY,),
                    ).fetchall(),
                )
            _coverage(totals)
            if not pending:
                return
            for turn in pending:
                self._measure(archive, identity, turn)

    def _measure(
        self,
        archive: Archive,
        identity: os.stat_result,
        turn: PendingTurn,
    ) -> None:
        database, root = archive
        turn_id, session_id, path = turn
        result: audio_quality.AudioQuality | None = None
        error_type: str | None = None
        try:
            result = audio_quality.analyze_wav(root / path, max_frames=_MAX_FRAMES)
        except Exception as error:
            error_type = type(error).__name__

        with self._connection(database) as connection:
            if not os.path.samestat(identity, database.stat()):
                return
            pending = connection.execute(
                """
                SELECT 1 FROM archived_audio_quality AS q JOIN turns AS t ON t.id = q.turn_id
                WHERE q.turn_id = ? AND q.state = 'pending' AND t.audio_path = ?
                """,
                (turn_id, path),
            ).fetchone()
        if pending is None or self._stopping.is_set():
            return

        # A restart can replay this turn until the terminal state commits.
        _publish_measurement(session_id, turn_id, result, error_type)

        state = "failed" if result is None else "analyzed"
        while True:
            try:
                with self._connection(database, completing=True) as connection, connection:
                    if not os.path.samestat(identity, database.stat()):
                        return
                    connection.execute(
                        """
                        UPDATE archived_audio_quality SET state = ?
                        WHERE turn_id = ? AND state = 'pending'
                          AND EXISTS (SELECT 1 FROM turns WHERE id = ? AND audio_path = ?)
                        """,
                        (state, turn_id, turn_id, path),
                    )
                return
            except sqlite3.OperationalError as error:
                code = getattr(error, "sqlite_errorcode", 0) & 0xFF
                if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise
            # The fork guard and SQLite handle are both released during the wait.
            if self._stopping.wait(0.025):
                return


@contextmanager
def serve_audio_archives(data_dir: Path) -> Generator[ArchiveQualityService]:
    service = ArchiveQualityService(data_dir)
    try:
        yield service
    finally:
        service.close()


def _worker_failure(error: Exception) -> None:
    with suppress(Exception):
        emit_event(
            f"{_EVENT}_worker",
            severity=logging.WARNING,
            component="voice",
            operation="archive_audio_quality",
            outcome="error",
            error_type=type(error).__name__,
            rate_limited=True,
        )


def _coverage(totals: Totals) -> None:
    if totals[0] > 0:
        for stage, value in zip(
            ("committed", "analyzed", "failed"), totals, strict=True
        ):
            telemetry.record_metric(
                "therapy_audio_quality_coverage", value, {"stage": stage}
            )


def _publish_measurement(
    session_id: str,
    turn_id: int,
    result: audio_quality.AudioQuality | None,
    error_type: str | None,
) -> None:
    if result is None:
        emit_event(
            _EVENT,
            severity=logging.WARNING,
            component="voice",
            operation="archive_audio_quality",
            outcome="error",
            session_id=session_id,
            stored_turn_id=turn_id,
            error_type=error_type,
        )
        return

    duration = result.duration_ms / 1000
    dimensions = {"capture_kind": "unknown", "browser_family": "unknown"}
    telemetry.record_metric("therapy_archive_audio_recordings_total", 1, dimensions)
    telemetry.record_metric("therapy_archive_audio_seconds_total", duration, dimensions)
    telemetry.record_metric(
        "therapy_archive_audio_defects_total",
        result.silence_count,
        {**dimensions, "defect": "silence"},
    )
    telemetry.record_metric(
        "therapy_archive_audio_grid_steps_total", result.grid_step_count, dimensions
    )
    emit_event(
        _EVENT,
        component="voice",
        operation="archive_audio_quality",
        outcome="success",
        session_id=session_id,
        stored_turn_id=turn_id,
        audio_seconds=duration,
        silence_count=result.silence_count,
        splice_count=result.splice_count,
        grid_step_count=result.grid_step_count,
        flat_pause_count=result.flat_pause_count,
        capture_kind="unknown",
        browser_family="unknown",
    )
