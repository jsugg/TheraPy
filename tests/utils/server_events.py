"""Event-driven access to structured records appended to a server log."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Event, Thread
from types import TracebackType
from typing import Self, cast

from watchfiles import Change, watch

type JsonRecord = dict[str, object]


@dataclass(frozen=True)
class ServerEvent:
    """One structured server record and its append-order position."""

    ordinal: int
    record: JsonRecord


class ServerEventCursor:
    """Observe structured server records appended after construction."""

    _READY_TIMEOUT_SECONDS = 5.0
    _JOIN_TIMEOUT_SECONDS = 2.0
    _WATCH_TIMEOUT_MILLISECONDS = 20

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path.resolve(strict=True)
        initial = self._log_path.stat()
        if not self._log_path.is_file():
            raise ValueError(f"server log is not a regular file: {self._log_path}")

        self._identity = (initial.st_dev, initial.st_ino)
        self._offset = initial.st_size
        self._condition = Condition()
        self._stop = Event()
        self._thread = Thread(
            target=self._observe,
            name=f"server-event-cursor:{self._log_path.name}",
            daemon=True,
        )
        self._records: list[ServerEvent] = []
        self._failure: Exception | None = None
        self._wake_write_fd: int | None = None
        self._ready = False
        self._started = False
        self._closed = False

    def __enter__(self) -> Self:
        if self._started:
            raise RuntimeError("a server event cursor cannot be entered more than once")
        self._started = True
        self._thread.start()

        with self._condition:
            signalled = self._condition.wait_for(
                lambda: self._ready or self._failure is not None,
                timeout=self._READY_TIMEOUT_SECONDS,
            )
            failure = self._failure

        if not signalled or failure is not None:
            self._stop_and_join()
            if failure is not None:
                raise RuntimeError(
                    f"server log watcher failed before readiness: {self._log_path}"
                ) from failure
            raise TimeoutError(
                f"server log watcher did not become ready within "
                f"{self._READY_TIMEOUT_SECONDS:.1f}s: {self._log_path}"
            )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        shutdown_failure = self._stop_and_join()
        with self._condition:
            self._closed = True
            worker_failure = self._failure
            self._condition.notify_all()

        failure = shutdown_failure or worker_failure
        if failure is None:
            return
        if exc_value is not None:
            exc_value.add_note(f"server event cursor cleanup also failed: {failure}")
            return
        raise RuntimeError(f"server event cursor failed: {self._log_path}") from failure

    def wait_for(
        self,
        predicate: Callable[[JsonRecord], bool],
        *,
        timeout: float,
    ) -> ServerEvent:
        """Wait for the first appended record satisfying `predicate`."""
        if timeout <= 0:
            raise ValueError("timeout must be positive")

        matched: ServerEvent | None = None

        def result_available() -> bool:
            nonlocal matched
            matched = next(
                (event for event in self._records if predicate(event.record)),
                None,
            )
            return matched is not None or self._failure is not None or self._closed

        with self._condition:
            if not self._started or not self._ready:
                raise RuntimeError("server event cursor is not ready")
            signalled = self._condition.wait_for(result_available, timeout=timeout)
            failure = self._failure
            closed = self._closed

        if matched is not None:
            return matched
        if failure is not None:
            raise RuntimeError(f"server log watcher failed: {self._log_path}") from failure
        if closed:
            raise RuntimeError("server event cursor closed before a matching record arrived")
        if not signalled:
            raise TimeoutError(
                f"no matching server event arrived within {timeout:.3f}s: {self._log_path}"
            )
        raise RuntimeError("server event cursor reached an invalid state")

    def wait_for_fields(
        self,
        expected: Mapping[str, object],
        *,
        timeout: float,
    ) -> ServerEvent:
        """Wait for the first appended record containing every exact field.

        Args:
            expected: Required record fields and values.
            timeout: Positive maximum wait in seconds.

        Returns:
            The first matching event in append order.

        Raises:
            ValueError: If no fields are supplied or the timeout is invalid.
            RuntimeError: If the cursor is unavailable or its watcher fails.
            TimeoutError: If no matching record arrives before the deadline.
        """
        if not expected:
            raise ValueError("at least one expected field is required")
        required = dict(expected)
        return self.wait_for(
            lambda record: all(
                key in record and record[key] == value
                for key, value in required.items()
            ),
            timeout=timeout,
        )

    def snapshot(self) -> tuple[ServerEvent, ...]:
        """Return an append-order tuple of records observed so far."""
        with self._condition:
            return tuple(self._records)

    def _observe(self) -> None:
        """Publish complete records after the filesystem watcher is registered."""
        try:
            if sys.platform == "darwin":
                self._observe_darwin()
            else:
                self._observe_watchfiles()

            if not self._stop.is_set():
                raise RuntimeError("server log watcher stopped unexpectedly")
        except Exception as error:
            with self._condition:
                self._failure = error
                self._condition.notify_all()

    def _observe_darwin(self) -> None:
        """Observe an open writer through Darwin vnode notifications."""
        if sys.platform != "darwin":
            raise RuntimeError("the Darwin log observer requires Darwin")

        import select

        wake_read_fd, wake_write_fd = os.pipe()
        try:
            os.set_blocking(wake_read_fd, False)
            os.set_blocking(wake_write_fd, False)
            event_queue = select.kqueue()
            try:
                with self._condition:
                    self._wake_write_fd = wake_write_fd

                with self._log_path.open("rb") as watched_log:
                    watched_fd = watched_log.fileno()
                    vnode_flags = (
                        select.KQ_NOTE_WRITE
                        | select.KQ_NOTE_EXTEND
                        | select.KQ_NOTE_DELETE
                        | select.KQ_NOTE_RENAME
                        | select.KQ_NOTE_REVOKE
                    )
                    event_queue.control(
                        [
                            select.kevent(
                                watched_fd,
                                filter=select.KQ_FILTER_VNODE,
                                flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                                fflags=vnode_flags,
                            ),
                            select.kevent(
                                wake_read_fd,
                                filter=select.KQ_FILTER_READ,
                                flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                            ),
                        ],
                        0,
                        0,
                    )
                    self._scan_and_mark_ready()

                    while not self._stop.is_set():
                        events = event_queue.control(None, 8, None)
                        if self._stop.is_set():
                            break
                        if any(event.ident == watched_fd for event in events):
                            self._scan()
            finally:
                event_queue.close()
        finally:
            with self._condition:
                self._wake_write_fd = None
            os.close(wake_write_fd)
            os.close(wake_read_fd)

    def _observe_watchfiles(self) -> None:
        """Observe path changes with watchfiles on non-Darwin hosts."""
        first_yield = True
        for changes in watch(
            self._log_path.parent,
            watch_filter=self._matches_log,
            debounce=0,
            step=1,
            rust_timeout=self._WATCH_TIMEOUT_MILLISECONDS,
            yield_on_timeout=True,
            recursive=False,
            stop_event=self._stop,
        ):
            if first_yield:
                self._scan_and_mark_ready()
                first_yield = False
                continue
            if changes:
                self._scan()

    def _scan_and_mark_ready(self) -> None:
        """Publish raced records before exposing watcher readiness."""
        self._scan()
        with self._condition:
            self._ready = True
            self._condition.notify_all()

    def _matches_log(self, _change: Change, changed_path: str) -> bool:
        """Accept notifications only for this cursor's log file."""
        return Path(changed_path).resolve() == self._log_path

    def _scan(self) -> None:
        """Read and publish newly completed JSON-object lines."""
        with self._log_path.open("rb") as server_log:
            opened = os.fstat(server_log.fileno())
            identity = (opened.st_dev, opened.st_ino)
            if identity != self._identity:
                raise RuntimeError(f"server log was replaced: {self._log_path}")
            if opened.st_size < self._offset:
                raise RuntimeError(f"server log was truncated: {self._log_path}")
            server_log.seek(self._offset)
            appended = server_log.read()

        final_newline = appended.rfind(b"\n")
        if final_newline < 0:
            return

        complete = appended[: final_newline + 1]
        parsed: list[JsonRecord] = []
        for raw_line in complete.splitlines():
            line = raw_line.strip()
            if not line.startswith(b"{"):
                continue
            decoded: object = json.loads(line.decode("utf-8"))
            if not isinstance(decoded, dict):
                raise ValueError("structured server log line is not a JSON object")
            candidate = cast(dict[object, object], decoded)
            if not all(isinstance(key, str) for key in candidate):
                raise ValueError("structured server log record has a non-string key")
            parsed.append(cast(JsonRecord, candidate))

        self._offset += len(complete)
        if not parsed:
            return
        with self._condition:
            for record in parsed:
                self._records.append(
                    ServerEvent(ordinal=len(self._records), record=record)
                )
            self._condition.notify_all()

    def _stop_and_join(self) -> Exception | None:
        """Stop the watcher and return a bounded-shutdown failure, if any."""
        self._stop.set()
        with self._condition:
            if self._wake_write_fd is not None:
                try:
                    os.write(self._wake_write_fd, b"\0")
                except (BlockingIOError, OSError):
                    pass
        if self._started:
            self._thread.join(timeout=self._JOIN_TIMEOUT_SECONDS)
        if self._thread.is_alive():
            return TimeoutError(
                f"server log watcher did not stop within "
                f"{self._JOIN_TIMEOUT_SECONDS:.1f}s"
            )
        return None
