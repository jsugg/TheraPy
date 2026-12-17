"""Durable metadata-only append-only spool and retry drainer for TTS usage receipts.

Each receipt is appended synchronously as one compact JSONL line under the resolved
data directory (`.tts-usage-spool.jsonl`, mode `0o600`, `O_NOFOLLOW`, never following
symlinks or logging raw file contents). Only explicit allowlisted `TTSUsageReport`
metadata fields are serialized — never transcript text, prompts, API keys, or headers.

In-process and cross-process spool mutations (`append`, corrupt-line cleanup,
`acknowledge` compaction, and `sync`) are serialized by a per-path thread lock plus
`fcntl.flock` on a sibling `.tts-usage-spool.lock` file. No spool lock is ever held
while invoking the user-supplied `deliver` callback.

Delivery is single-consumer: every drain, in this process or another worker sharing
the data directory, first takes a non-blocking lease (`.tts-usage-spool.drain.lock`),
so concurrent drains never deliver a receipt twice. A crash between `deliver` and the
acknowledgement compaction can still replay a receipt, so recorders must be idempotent
on `(attempt_id, disposition)`. A drain whose acknowledgement compaction fails keeps
the lease until it succeeds. A receipt that fails permanently moves to
`.tts-usage-spool.deadletter.jsonl` (same format and mode) instead of blocking the rest:
at once on a non-retryable error, otherwise only after `max_delivery_attempts` and a
later receipt proving the recorder healthy, so a recorder outage never dead-letters.
"""

from __future__ import annotations

import asyncio
import errno
import fcntl
import json
import logging
import math
import os
import stat
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Collection, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Final, Literal, Protocol, cast, get_args
from weakref import WeakKeyDictionary, WeakValueDictionary

from therapy.extensions import TTSUsageDisposition, TTSUsageReport
from therapy.server.data_marker import DataVolumeRefused, require_data_marker

_LOGGER: Final = logging.getLogger(__name__)

TTS_USAGE_SPOOL_FILENAME: Final = ".tts-usage-spool.jsonl"
TTS_USAGE_SPOOL_LOCK_FILENAME: Final = ".tts-usage-spool.lock"
TTS_USAGE_SPOOL_DRAIN_LOCK_FILENAME: Final = ".tts-usage-spool.drain.lock"
TTS_USAGE_SPOOL_DEADLETTER_FILENAME: Final = ".tts-usage-spool.deadletter.jsonl"
DEFAULT_RETRY_BASE_S: Final = 0.05
DEFAULT_RETRY_MAX_S: Final = 5.0
DEFAULT_MAX_DELIVERY_ATTEMPTS: Final = 10
DEFAULT_NON_RETRYABLE_ERRORS: Final[tuple[type[BaseException], ...]] = (
    KeyError,
    TypeError,
    ValueError,
    AttributeError,
)
_DEFAULT_COMPACT_BATCH: Final = 16
_BUSY_BACKOFF_CAP_S: Final = 0.25
_READ_CHUNK_BYTES: Final = 65_536
_SPOOL_IO_ERRORS: Final[tuple[type[Exception], ...]] = (OSError, DataVolumeRefused)
_VALID_DISPOSITIONS: Final[frozenset[str]] = frozenset(
    get_args(TTSUsageDisposition.__value__)
)

_REQUIRED_STR_FIELDS: Final[tuple[str, ...]] = (
    "account_id",
    "attempt_id",
    "provider",
    "model",
    "credential_ref",
    "route_id",
    "route_stamp",
)
_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(
    {
        *_REQUIRED_STR_FIELDS,
        "characters",
        "provider_cost_units",
        "provider_request_id",
        "disposition",
    }
)

type SpoolEntryKey = tuple[str, str]
type _PassOutcome = Literal["empty", "stopped", "retry", "busy"]
type _FlushStatus = Literal["flushed", "noop", "failed"]
type _FailureVerdict = Literal["moved", "retry", "stopped"]
type _ProbeVerdict = Literal["healthy", "outage", "unknown", "stopped"]


class SyncRunner(Protocol):
    """Run a zero-argument synchronous callable off the event loop."""

    def __call__[R](self, func: Callable[[], R], /) -> Awaitable[R]: ...


async def _default_run_sync[R](func: Callable[[], R], /) -> R:
    return await asyncio.to_thread(func)


class _LockBox:
    """Weak-referenceable per-directory spool mutation and drain-lease locks.

    `drain_lock` is only ever taken while not holding `lock`.
    """

    __slots__ = ("lock", "drain_lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.drain_lock = threading.Lock()


_LOCK_REGISTRY_GUARD: Final = threading.Lock()
_LOCK_BOXES: Final[WeakValueDictionary[str, _LockBox]] = WeakValueDictionary()


def _lock_box_for(root: Path) -> _LockBox:
    key = os.path.abspath(os.fspath(root))
    with _LOCK_REGISTRY_GUARD:
        box = _LOCK_BOXES.get(key)
        if box is None:
            box = _LockBox()
            _LOCK_BOXES[key] = box
        return box


def resolve_tts_usage_data_dir(data_dir: Path | None = None) -> Path:
    """Resolve and optionally confine the directory holding the TTS usage spool."""
    raw = (
        Path(os.environ.get("THERAPY_DATA_DIR", "data"))
        if data_dir is None
        else data_dir
    )
    volume = require_data_marker(raw)
    if volume is not None:
        return volume.confine(raw)
    return raw


def _canonical_dir_key(data_dir: Path) -> Path:
    """Normalize a data directory path without resolving symlinks."""
    return Path(os.path.abspath(os.fspath(data_dir)))


def _entry_key(report: TTSUsageReport) -> SpoolEntryKey:
    return (report.attempt_id, report.disposition)


def _normalize_cost_units(value: object) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    cost = float(value)
    return cost if math.isfinite(cost) and cost >= 0 else None


def serialize_tts_usage_report(report: TTSUsageReport) -> bytes:
    """Serialize strictly the allowlisted metadata fields of one `TTSUsageReport`."""
    payload: dict[str, object] = {
        "account_id": report.account_id,
        "attempt_id": report.attempt_id,
        "provider": report.provider,
        "model": report.model,
        "credential_ref": report.credential_ref,
        "route_id": report.route_id,
        "route_stamp": report.route_stamp,
        "characters": report.characters,
        "provider_cost_units": _normalize_cost_units(report.provider_cost_units),
        "provider_request_id": report.provider_request_id,
        "disposition": report.disposition,
    }
    disposition = payload["disposition"]
    if not isinstance(disposition, str) or disposition not in _VALID_DISPOSITIONS:
        raise ValueError("TTSUsageReport.disposition is not a known disposition")
    if not payload.keys() <= _ALLOWED_KEYS:
        raise ValueError("TTSUsageReport serialization contained disallowed keys")
    for field_name in _REQUIRED_STR_FIELDS:
        if not isinstance(payload[field_name], str):
            raise ValueError(f"TTSUsageReport.{field_name} must be a string")
    if not report.attempt_id:
        raise ValueError("TTSUsageReport.attempt_id must be non-empty")
    if isinstance(report.characters, bool) or report.characters < 0:
        raise ValueError("TTSUsageReport.characters must be a non-negative integer")
    raw_request_id = payload["provider_request_id"]
    if raw_request_id is not None and not isinstance(raw_request_id, str):
        raise ValueError("TTSUsageReport.provider_request_id must be a string or None")
    encoded = json.dumps(
        payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return encoded.encode("utf-8") + b"\n"


def deserialize_tts_usage_report(raw_line: bytes) -> TTSUsageReport | None:
    """Parse one JSONL spool line into a `TTSUsageReport`, or `None` if corrupt."""
    try:
        decoded = raw_line.decode("utf-8", errors="strict")
        parsed_obj: object = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed_obj, dict):
        return None
    parsed = cast("dict[object, object]", parsed_obj)
    if not all(isinstance(k, str) for k in parsed):
        return None
    data = cast("dict[str, object]", parsed)
    if not data.keys() <= _ALLOWED_KEYS:
        return None
    if not all(field in data for field in (*_REQUIRED_STR_FIELDS, "characters")):
        return None
    account_id = data["account_id"]
    attempt_id = data["attempt_id"]
    provider = data["provider"]
    model = data["model"]
    credential_ref = data["credential_ref"]
    route_id = data["route_id"]
    route_stamp = data["route_stamp"]
    characters = data["characters"]
    raw_cost = data.get("provider_cost_units")
    request_id = data.get("provider_request_id")
    disposition = data.get("disposition", "delivered")
    if not (
        isinstance(account_id, str)
        and isinstance(attempt_id, str)
        and attempt_id
        and isinstance(provider, str)
        and isinstance(model, str)
        and isinstance(credential_ref, str)
        and isinstance(route_id, str)
        and isinstance(route_stamp, str)
    ):
        return None
    if (
        not isinstance(characters, int)
        or isinstance(characters, bool)
        or characters < 0
    ):
        return None
    cost_units: float | None = None
    if raw_cost is not None:
        cost_units = _normalize_cost_units(raw_cost)
        if cost_units is None:
            return None
    if request_id is not None and not isinstance(request_id, str):
        return None
    if not isinstance(disposition, str) or disposition not in _VALID_DISPOSITIONS:
        return None
    return TTSUsageReport(
        account_id=account_id,
        attempt_id=attempt_id,
        provider=provider,
        model=model,
        credential_ref=credential_ref,
        route_id=route_id,
        route_stamp=route_stamp,
        characters=characters,
        provider_cost_units=cost_units,
        provider_request_id=request_id,
        disposition=cast("TTSUsageDisposition", disposition),
    )


def _open_root_fd(root: Path, *, create: bool) -> int | None:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        return os.open(root, flags)
    except FileNotFoundError:
        if not create:
            return None
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        return os.open(root, flags)


def _enforce_regular_0600(fd: int, label: str) -> os.stat_result:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise OSError(errno.EINVAL, f"{label} is not a regular file")
    if stat.S_IMODE(info.st_mode) != 0o600:
        os.fchmod(fd, 0o600)
    return info


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        count = os.write(fd, view[written:])
        if count <= 0:
            raise OSError(errno.EIO, "short write to TTS usage spool")
        written += count


def _append_line_locked(
    root_fd: int, filename: str, line: bytes, *, label: str, fsync: bool
) -> None:
    fd = os.open(
        filename,
        os.O_CREAT
        | os.O_APPEND
        | os.O_RDWR
        | os.O_NOFOLLOW
        | os.O_CLOEXEC
        | os.O_NONBLOCK,
        0o600,
        dir_fd=root_fd,
    )
    try:
        info = _enforce_regular_0600(fd, label)
        # A crash can leave a torn last line; terminate it so it cannot swallow this one.
        torn = info.st_size > 0 and os.pread(fd, 1, info.st_size - 1) != b"\n"
        _write_all(fd, b"\n" + line if torn else line)
        if fsync:
            os.fsync(fd)
    finally:
        os.close(fd)


def _flock_exclusive(fd: int, *, blocking: bool) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if not blocking and exc.errno in (
            errno.EAGAIN,
            errno.EACCES,
            errno.EWOULDBLOCK,
        ):
            return False
        raise
    return True


def _require_regular_entry(info: os.stat_result) -> None:
    if stat.S_ISLNK(info.st_mode):
        raise OSError(errno.ELOOP, "TTS usage spool is a symlink")
    if not stat.S_ISREG(info.st_mode):
        raise OSError(errno.EINVAL, "TTS usage spool is not a regular file")


def _emit_usage_event(outcome: str, error_type: str) -> None:
    from therapy.observability.logging import emit_event

    emit_event(
        "tts.usage_report",
        severity=logging.WARNING,
        component="tts",
        operation="usage_report",
        outcome=outcome,
        error_type=error_type,
    )


def _read_spool_bytes(root_fd: int) -> bytes | None:
    try:
        fd = os.open(
            TTS_USAGE_SPOOL_FILENAME,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
            dir_fd=root_fd,
        )
    except FileNotFoundError:
        return None
    try:
        _enforce_regular_0600(fd, "TTS usage spool")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, _READ_CHUNK_BYTES)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _truncate_spool(root_fd: int, *, fsync: bool) -> None:
    fd = os.open(
        TTS_USAGE_SPOOL_FILENAME,
        os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
        dir_fd=root_fd,
    )
    try:
        _enforce_regular_0600(fd, "TTS usage spool")
        os.ftruncate(fd, 0)
        if fsync:
            os.fsync(fd)
    finally:
        os.close(fd)


def _replace_spool(root_fd: int, payload: bytes, *, fsync: bool) -> None:
    tmp_name = f".tts-usage-spool.{uuid.uuid4().hex}.tmp"
    fd = os.open(
        tmp_name,
        os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
        dir_fd=root_fd,
    )
    closed = False
    try:
        _enforce_regular_0600(fd, "TTS usage spool staging file")
        _write_all(fd, payload)
        if fsync:
            os.fsync(fd)
        os.close(fd)
        closed = True
        os.replace(
            tmp_name,
            TTS_USAGE_SPOOL_FILENAME,
            src_dir_fd=root_fd,
            dst_dir_fd=root_fd,
        )
    except BaseException:
        if not closed:
            os.close(fd)
        with suppress(OSError):
            os.unlink(tmp_name, dir_fd=root_fd)
        raise
    if fsync:
        os.fsync(root_fd)


class _DrainLease:
    """A held single-consumer drain lease; `release` is idempotent and does no disk I/O."""

    __slots__ = ("_guard", "_lock_box", "_lock_fd")

    def __init__(self, lock_box: _LockBox, lock_fd: int) -> None:
        self._guard = threading.Lock()
        self._lock_box: _LockBox | None = lock_box
        self._lock_fd = lock_fd

    def release(self) -> None:
        with self._guard:
            lock_box = self._lock_box
            self._lock_box = None
        if lock_box is None:
            return
        try:
            with suppress(OSError):
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            with suppress(OSError):
                os.close(self._lock_fd)
        finally:
            lock_box.drain_lock.release()

    def __del__(self) -> None:
        self.release()


class TTSUsageSpool:
    """Append-only `0o600` JSONL spool for pending `TTSUsageReport` receipts."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self._data_dir = resolve_tts_usage_data_dir(data_dir)
        self._lock_box = _lock_box_for(self._data_dir)

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def spool_path(self) -> Path:
        return self._data_dir / TTS_USAGE_SPOOL_FILENAME

    @property
    def lock_path(self) -> Path:
        return self._data_dir / TTS_USAGE_SPOOL_LOCK_FILENAME

    @property
    def deadletter_path(self) -> Path:
        return self._data_dir / TTS_USAGE_SPOOL_DEADLETTER_FILENAME

    @contextmanager
    def _lock(self, *, create: bool, blocking: bool = True) -> Generator[int | None]:
        """Yield the data directory fd under the spool lock.

        Yields `None` when the spool is absent (`create=False`) or, with
        `blocking=False`, when another thread or process holds the lock.
        """
        root = resolve_tts_usage_data_dir(self._data_dir)
        if not self._lock_box.lock.acquire(blocking=blocking):
            yield None
            return
        try:
            root_fd = _open_root_fd(root, create=create)
            if root_fd is None:
                yield None
                return
            try:
                if not create:
                    try:
                        os.lstat(TTS_USAGE_SPOOL_FILENAME, dir_fd=root_fd)
                    except FileNotFoundError:
                        yield None
                        return
                lock_fd = os.open(
                    TTS_USAGE_SPOOL_LOCK_FILENAME,
                    os.O_CREAT
                    | os.O_RDWR
                    | os.O_NOFOLLOW
                    | os.O_CLOEXEC
                    | os.O_NONBLOCK,
                    0o600,
                    dir_fd=root_fd,
                )
                try:
                    _enforce_regular_0600(lock_fd, "TTS usage spool lock")
                    if not _flock_exclusive(lock_fd, blocking=blocking):
                        yield None
                        return
                    try:
                        yield root_fd
                    finally:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)
            finally:
                os.close(root_fd)
        finally:
            self._lock_box.lock.release()

    def acquire_drain_lease(self) -> Literal["empty", "busy"] | _DrainLease:
        """Take the single-consumer drain lease without waiting.

        Returns `"busy"` when another drain holds it and `"empty"` when there is no
        spool file to drain (creating no files).
        """
        if not self._lock_box.drain_lock.acquire(blocking=False):
            return "busy"
        lease: _DrainLease | None = None
        try:
            root = resolve_tts_usage_data_dir(self._data_dir)
            root_fd = _open_root_fd(root, create=False)
            if root_fd is None:
                return "empty"
            try:
                try:
                    info = os.lstat(TTS_USAGE_SPOOL_FILENAME, dir_fd=root_fd)
                except FileNotFoundError:
                    return "empty"
                _require_regular_entry(info)
                lock_fd = os.open(
                    TTS_USAGE_SPOOL_DRAIN_LOCK_FILENAME,
                    os.O_CREAT
                    | os.O_RDWR
                    | os.O_NOFOLLOW
                    | os.O_CLOEXEC
                    | os.O_NONBLOCK,
                    0o600,
                    dir_fd=root_fd,
                )
                try:
                    _enforce_regular_0600(lock_fd, "TTS usage spool drain lock")
                    if not _flock_exclusive(lock_fd, blocking=False):
                        return "busy"
                    lease = _DrainLease(self._lock_box, lock_fd)
                    return lease
                finally:
                    if lease is None:
                        os.close(lock_fd)
            finally:
                os.close(root_fd)
        finally:
            if lease is None:
                self._lock_box.drain_lock.release()

    @contextmanager
    def try_drain_lease(self) -> Generator[bool | None]:
        """Hold the drain lease for a block: `True` held, `False` busy, `None` no spool."""
        lease = self.acquire_drain_lease()
        if not isinstance(lease, _DrainLease):
            yield None if lease == "empty" else False
            return
        try:
            yield True
        finally:
            lease.release()

    def has_pending(self) -> bool:
        """Return whether the spool file exists and is non-empty without creating files."""
        root = resolve_tts_usage_data_dir(self._data_dir)
        root_fd = _open_root_fd(root, create=False)
        if root_fd is None:
            return False
        try:
            try:
                info = os.lstat(TTS_USAGE_SPOOL_FILENAME, dir_fd=root_fd)
            except FileNotFoundError:
                return False
            _require_regular_entry(info)
            return info.st_size > 0
        finally:
            os.close(root_fd)

    def append(self, report: TTSUsageReport, *, fsync: bool = False) -> None:
        """Append one `TTSUsageReport` line atomically under the spool lock."""
        line = serialize_tts_usage_report(report)
        with self._lock(create=True) as root_fd:
            assert root_fd is not None
            _append_line_locked(
                root_fd,
                TTS_USAGE_SPOOL_FILENAME,
                line,
                label="TTS usage spool",
                fsync=fsync,
            )

    def try_append(self, report: TTSUsageReport, *, fsync: bool = False) -> bool:
        """Append like `append`, or return `False` at once if the spool lock is held."""
        line = serialize_tts_usage_report(report)
        with self._lock(create=True, blocking=False) as root_fd:
            if root_fd is None:
                return False
            _append_line_locked(
                root_fd,
                TTS_USAGE_SPOOL_FILENAME,
                line,
                label="TTS usage spool",
                fsync=fsync,
            )
            return True

    def dead_letter(self, report: TTSUsageReport) -> None:
        """Durably append `report` to the metadata-only dead-letter spool."""
        line = serialize_tts_usage_report(report)
        with self._lock(create=True) as root_fd:
            assert root_fd is not None
            _append_line_locked(
                root_fd,
                TTS_USAGE_SPOOL_DEADLETTER_FILENAME,
                line,
                label="TTS usage dead-letter spool",
                fsync=True,
            )

    def sync(self) -> None:
        """Flush spool bytes to durable storage if the spool file exists."""
        with self._lock(create=False) as root_fd:
            if root_fd is None:
                return
            try:
                fd = os.open(
                    TTS_USAGE_SPOOL_FILENAME,
                    os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                    dir_fd=root_fd,
                )
            except FileNotFoundError:
                return
            try:
                _enforce_regular_0600(fd, "TTS usage spool")
                os.fsync(fd)
            finally:
                os.close(fd)

    def read_pending(self) -> list[TTSUsageReport]:
        """Read all valid pending receipts in FIFO order, dropping corrupt lines."""
        with self._lock(create=False) as root_fd:
            if root_fd is None:
                return []
            raw_data = _read_spool_bytes(root_fd)
            if not raw_data:
                return []
            reports: list[TTSUsageReport] = []
            seen_keys: set[SpoolEntryKey] = set()
            valid_raw: list[bytes] = []
            needs_rewrite = False
            for raw in raw_data.splitlines(keepends=True):
                if not raw.strip():
                    needs_rewrite = True
                    continue
                report = deserialize_tts_usage_report(raw)
                if report is None:
                    needs_rewrite = True
                    _LOGGER.warning(
                        "tts usage spool skipping corrupt line (bytes=%d)", len(raw)
                    )
                    continue
                normalized = raw if raw.endswith(b"\n") else raw + b"\n"
                if normalized is not raw:
                    needs_rewrite = True
                valid_raw.append(normalized)
                key = _entry_key(report)
                if key not in seen_keys:
                    seen_keys.add(key)
                    reports.append(report)
            if needs_rewrite:
                if valid_raw:
                    _replace_spool(root_fd, b"".join(valid_raw), fsync=True)
                else:
                    _truncate_spool(root_fd, fsync=True)
            return reports

    def acknowledge(
        self,
        keys: Collection[str | SpoolEntryKey],
        *,
        fsync: bool = True,
    ) -> int:
        """Remove delivered receipts matching `keys` while preserving concurrent appends."""
        attempt_ids: set[str] = set()
        typed_keys: set[SpoolEntryKey] = set()
        for item in keys:
            if isinstance(item, str):
                attempt_ids.add(item)
            else:
                typed_keys.add(item)
        if not attempt_ids and not typed_keys:
            return 0
        with self._lock(create=False) as root_fd:
            if root_fd is None:
                return 0
            raw_data = _read_spool_bytes(root_fd)
            if not raw_data:
                return 0
            kept: list[bytes] = []
            removed = 0
            for raw in raw_data.splitlines(keepends=True):
                if not raw.strip():
                    removed += 1
                    continue
                report = deserialize_tts_usage_report(raw)
                if report is None:
                    kept.append(raw if raw.endswith(b"\n") else raw + b"\n")
                    continue
                if report.attempt_id in attempt_ids or _entry_key(report) in typed_keys:
                    removed += 1
                else:
                    kept.append(raw if raw.endswith(b"\n") else raw + b"\n")
            if removed == 0:
                return 0
            if not kept:
                _truncate_spool(root_fd, fsync=fsync)
            else:
                _replace_spool(root_fd, b"".join(kept), fsync=fsync)
            return removed


class TTSUsageSpoolDrain:
    """Single-consumer sequential drainer over a `TTSUsageSpool` with backoff & replay.

    Holds no strong reference to any event loop and clears its asyncio state when
    idle so closed loops are always eligible for garbage collection.

    `on_write_error(report, exc)` runs when a write deferred by a contended spool
    lock fails; it may run on the caller's thread or on a `run_sync` worker thread.
    """

    def __init__(
        self,
        spool: TTSUsageSpool,
        deliver: Callable[[TTSUsageReport], None],
        *,
        run_sync: SyncRunner | None = None,
        retry_base_s: float = DEFAULT_RETRY_BASE_S,
        retry_max_s: float = DEFAULT_RETRY_MAX_S,
        compact_batch: int = _DEFAULT_COMPACT_BATCH,
        auto_start: bool = True,
        can_deliver: Callable[[], bool] | None = None,
        on_idle: Callable[[TTSUsageSpoolDrain], None] | None = None,
        max_delivery_attempts: int = DEFAULT_MAX_DELIVERY_ATTEMPTS,
        non_retryable_errors: tuple[
            type[BaseException], ...
        ] = DEFAULT_NON_RETRYABLE_ERRORS,
        on_write_error: Callable[[TTSUsageReport, Exception], None] | None = None,
    ) -> None:
        self._spool = spool
        self._deliver = deliver
        self._run_sync: SyncRunner = _default_run_sync if run_sync is None else run_sync
        self._retry_base_s = max(0.001, retry_base_s)
        self._retry_max_s = max(self._retry_base_s, retry_max_s)
        self._compact_batch = max(1, compact_batch)
        self._can_deliver = can_deliver
        self._on_idle = on_idle
        self._max_delivery_attempts = max(1, max_delivery_attempts)
        self._non_retryable_errors = non_retryable_errors
        self._on_write_error = on_write_error
        self._worker: asyncio.Task[None] | None = None
        self._writer_task: asyncio.Task[None] | None = None
        self._wake: asyncio.Event | None = None
        self._enqueue_gen = 0
        self._state_lock = threading.Lock()
        self._ack_flush_lock = threading.Lock()
        self._write_flush_lock = threading.Lock()
        self._active_stop: threading.Event | None = None
        self._pending_acks: set[SpoolEntryKey] = set()
        self._pending_writes: deque[TTSUsageReport] = deque()
        self._writer_running = False
        self._failure_counts: dict[SpoolEntryKey, int] = {}
        self._probe_failures: dict[SpoolEntryKey, int] = {}
        self._held_lease: _DrainLease | None = None
        self._pass_in_flight = False
        if auto_start and self._spool.has_pending():
            self.start()

    @property
    def spool(self) -> TTSUsageSpool:
        return self._spool

    @property
    def data_dir(self) -> Path:
        return self._spool.data_dir

    def start(self) -> bool:
        """Ensure the background drainer task is running if an event loop is active."""
        if self._can_deliver is not None and not self._can_deliver():
            return False
        if self._worker is not None and not self._worker.done():
            return True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        self._worker = loop.create_task(self._run(), name="therapy-tts-usage")
        return True

    def enqueue(self, report: TTSUsageReport) -> None:
        """Persist `report` to the spool without blocking the event loop, then drain.

        When the spool lock is contended the write is queued, in order, for a
        background writer; with no running loop it waits for the lock instead.
        """
        serialize_tts_usage_report(report)
        with self._state_lock:
            queued = bool(self._pending_writes) or self._writer_running
            if queued:
                self._pending_writes.append(report)
        if queued:
            self._ensure_writer()
            return
        if not self._spool.try_append(report):
            with self._state_lock:
                self._pending_writes.append(report)
            self._ensure_writer()
            return
        self._enqueue_gen += 1
        self.start()

    def _ensure_writer(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._flush_pending_writes_sync()
            self._enqueue_gen += 1
            self.start()
            return
        with self._state_lock:
            if self._writer_running:
                return
            self._writer_running = True
        self._writer_task = loop.create_task(
            self._run_writer(), name="therapy-tts-usage-writer"
        )

    async def _run_writer(self) -> None:
        current = asyncio.current_task()
        try:
            while True:
                with self._state_lock:
                    if not self._pending_writes:
                        self._writer_running = False
                        break
                await self._run_sync(self._flush_pending_writes_sync)
                self._enqueue_gen += 1
        finally:
            with self._state_lock:
                self._writer_running = False
            if self._writer_task is current:
                self._writer_task = None
        if not self.start():
            self._notify_idle()

    def _flush_pending_writes_sync(self) -> None:
        with self._write_flush_lock:
            while True:
                with self._state_lock:
                    if not self._pending_writes:
                        return
                    report = self._pending_writes[0]
                try:
                    self._spool.append(report)
                except Exception as exc:
                    with self._state_lock:
                        self._pending_writes.popleft()
                    self._write_failed(report, exc)
                    continue
                with self._state_lock:
                    self._pending_writes.popleft()

    def _write_failed(self, report: TTSUsageReport, exc: Exception) -> None:
        if self._on_write_error is not None:
            try:
                self._on_write_error(report, exc)
                return
            except Exception as callback_exc:
                _LOGGER.warning(
                    "tts usage spool write-error handler failed (%s)",
                    type(callback_exc).__name__,
                )
        _LOGGER.warning(
            "tts usage spool deferred write failed (%s); receipt not persisted",
            type(exc).__name__,
        )

    def _has_pending_writes(self) -> bool:
        with self._state_lock:
            return bool(self._pending_writes) or self._writer_running

    def _has_pending_acks(self) -> bool:
        with self._state_lock:
            return bool(self._pending_acks)

    def _is_pending_ack(self, key: SpoolEntryKey) -> bool:
        with self._state_lock:
            return key in self._pending_acks

    def _notify_idle(self) -> None:
        if (
            self._on_idle is not None
            and not self._has_pending_writes()
            and not self._has_pending_acks()
        ):
            with suppress(Exception):
                self._on_idle(self)

    def _should_stop(self, run_stop: threading.Event) -> bool:
        return run_stop.is_set() or (
            self._can_deliver is not None and not self._can_deliver()
        )

    def _record_ack(self, key: SpoolEntryKey) -> bool:
        with self._state_lock:
            self._pending_acks.add(key)
            return len(self._pending_acks) >= self._compact_batch

    def _flush_pending_acks(self, run_stop: threading.Event | None) -> _FlushStatus:
        with self._ack_flush_lock:
            with self._state_lock:
                if (
                    run_stop is not None and run_stop.is_set()
                ) or not self._pending_acks:
                    return "noop"
                batch = set(self._pending_acks)
                self._pending_acks.clear()
            try:
                self._spool.acknowledge(batch, fsync=True)
            except _SPOOL_IO_ERRORS as exc:
                _LOGGER.warning(
                    "tts usage spool compact failed (%s)", type(exc).__name__
                )
                with self._state_lock:
                    self._pending_acks.update(batch)
                return "failed"
            return "flushed"

    def _settle_before_retry(self, run_stop: threading.Event) -> None:
        if self._flush_pending_acks(run_stop) != "flushed":
            with suppress(*_SPOOL_IO_ERRORS):
                self._spool.sync()

    def _deliver_pass(self, run_stop: threading.Event) -> tuple[_PassOutcome, bool]:
        with self._state_lock:
            if self._pass_in_flight:
                return ("busy", False)
            self._pass_in_flight = True
            lease = self._held_lease
        result: tuple[_PassOutcome, bool] | None = None
        try:
            if run_stop.is_set():
                result = ("stopped", False)
                return result
            if lease is None:
                try:
                    acquired = self._spool.acquire_drain_lease()
                except _SPOOL_IO_ERRORS as exc:
                    _LOGGER.warning(
                        "tts usage spool drain lease failed (%s)", type(exc).__name__
                    )
                    result = ("retry", False)
                    return result
                if not isinstance(acquired, _DrainLease):
                    result = (acquired, False)
                    return result
                with self._state_lock:
                    self._held_lease = acquired
            result = self._deliver_leased(run_stop)
            return result
        finally:
            self._end_pass(run_stop, result)

    def _end_pass(
        self, run_stop: threading.Event, result: tuple[_PassOutcome, bool] | None
    ) -> None:
        stopped = result is None or result[0] == "stopped" or run_stop.is_set()
        try:
            if stopped:
                # Acknowledge what this pass delivered before another drain can take the lease.
                self._flush_pending_acks(None)
        finally:
            # Unacknowledged deliveries keep the lease so no other drain redelivers them.
            # A lease being released is detached in the same step that ends the pass,
            # so a pass starting next can never run on it.
            lease: _DrainLease | None = None
            with self._state_lock:
                self._pass_in_flight = False
                keep = (
                    not stopped
                    and result is not None
                    and result[0] == "retry"
                    and bool(self._pending_acks)
                    and not run_stop.is_set()
                )
                if not keep:
                    lease = self._held_lease
                    self._held_lease = None
            if lease is not None:
                lease.release()

    def _deliver_leased(self, run_stop: threading.Event) -> tuple[_PassOutcome, bool]:
        progressed = False
        while True:
            if self._should_stop(run_stop):
                return ("stopped", progressed)
            if self._has_pending_acks():
                if self._flush_pending_acks(run_stop) == "failed":
                    return ("retry", progressed)
                if run_stop.is_set():
                    return ("stopped", progressed)
            try:
                pending = self._spool.read_pending()
            except _SPOOL_IO_ERRORS as exc:
                _LOGGER.warning("tts usage spool read failed (%s)", type(exc).__name__)
                return ("retry", progressed)
            if not pending:
                return ("empty", progressed)
            live = {_entry_key(report) for report in pending}
            for stale in self._failure_counts.keys() - live:
                del self._failure_counts[stale]
            for stale in self._probe_failures.keys() - live:
                del self._probe_failures[stale]
            handled: set[SpoolEntryKey] = set()
            for idx, report in enumerate(pending):
                if self._should_stop(run_stop):
                    return ("stopped", progressed)
                key = _entry_key(report)
                if key in handled or self._is_pending_ack(key):
                    continue
                try:
                    self._deliver(report)
                except Exception as exc:
                    verdict, probed = self._on_delivery_failure(
                        run_stop, report, key, exc, pending[idx + 1 :], handled
                    )
                    progressed = progressed or probed
                    if verdict != "moved":
                        return (verdict, progressed)
                    progressed = True
                    handled.add(key)
                    if self._flush_pending_acks(None) == "failed":
                        return ("retry", progressed)
                    continue
                self._failure_counts.pop(key, None)
                self._probe_failures.clear()
                progressed = True
                if (
                    self._record_ack(key)
                    and self._flush_pending_acks(run_stop) == "failed"
                ):
                    return ("retry", progressed)
            if self._flush_pending_acks(run_stop) == "failed":
                return ("retry", progressed)

    def _on_delivery_failure(
        self,
        run_stop: threading.Event,
        report: TTSUsageReport,
        key: SpoolEntryKey,
        exc: Exception,
        behind: list[TTSUsageReport],
        handled: set[SpoolEntryKey],
    ) -> tuple[_FailureVerdict, bool]:
        """Decide whether a failed receipt is retried, dead-lettered or stays put.

        Retryable failures keep strict FIFO order until `max_delivery_attempts`; then a
        receipt behind it probes the recorder, and only a healthy recorder (plus one more
        failure of this receipt) dead-letters it. An outage keeps everything spooled.
        """
        attempts = self._failure_counts.get(key, 0) + 1
        self._failure_counts[key] = attempts
        error_type = type(exc).__name__
        if isinstance(exc, self._non_retryable_errors):
            return (
                self._dead_letter(run_stop, report, key, attempts, error_type),
                False,
            )
        if attempts < self._max_delivery_attempts:
            self._settle_before_retry(run_stop)
            _LOGGER.warning(
                "tts usage spool delivery failed (%s); retaining for retry", error_type
            )
            return ("retry", False)
        probe, progressed = self._probe_behind(run_stop, behind, handled)
        if probe == "stopped":
            self._failure_counts[key] = self._max_delivery_attempts - 1
            return ("stopped", progressed)
        if probe != "healthy":
            # Failures taken while the recorder was unavailable never spend this
            # receipt's own retries.
            self._failure_counts[key] = 0
            self._settle_before_retry(run_stop)
            _LOGGER.warning(
                "tts usage spool delivery failed (%s); recorder unavailable, retaining",
                error_type,
            )
            return ("retry", progressed)
        if self._should_stop(run_stop):
            self._failure_counts[key] = self._max_delivery_attempts - 1
            return ("stopped", True)
        try:
            self._deliver(report)
        except Exception as confirm_exc:
            verdict = self._dead_letter(
                run_stop, report, key, attempts + 1, type(confirm_exc).__name__
            )
            return (verdict, True)
        self._failure_counts.pop(key, None)
        self._probe_failures.clear()
        self._record_ack(key)
        return ("moved", True)

    def _probe_behind(
        self,
        run_stop: threading.Event,
        behind: list[TTSUsageReport],
        handled: set[SpoolEntryKey],
    ) -> tuple[_ProbeVerdict, bool]:
        """Deliver the next pending receipt to tell an outage from a bad receipt."""
        progressed = False
        for probe in behind:
            if self._should_stop(run_stop):
                return ("stopped", progressed)
            key = _entry_key(probe)
            if key in handled or self._is_pending_ack(key):
                continue
            try:
                self._deliver(probe)
            except Exception as exc:
                if not isinstance(exc, self._non_retryable_errors):
                    # A probe failing `max_delivery_attempts` times may be bad itself;
                    # probe past it so adjacent bad receipts cannot block the spool.
                    # Probe failures stay apart from head attempts: an outage must
                    # not spend the retries a receipt gets once it reaches the head.
                    probe_attempts = self._probe_failures.get(key, 0) + 1
                    self._probe_failures[key] = min(
                        probe_attempts, self._max_delivery_attempts
                    )
                    if probe_attempts < self._max_delivery_attempts:
                        return ("outage", progressed)
                    continue
                attempts = self._failure_counts.get(key, 0) + 1
                self._failure_counts[key] = attempts
                verdict = self._dead_letter(
                    run_stop, probe, key, attempts, type(exc).__name__
                )
                if verdict != "moved":
                    return ("unknown", progressed)
                handled.add(key)
                progressed = True
                if self._flush_pending_acks(None) == "failed":
                    return ("unknown", progressed)
                continue
            self._failure_counts.pop(key, None)
            self._probe_failures.clear()
            handled.add(key)
            self._record_ack(key)
            return ("healthy", True)
        return ("unknown", progressed)

    def _dead_letter(
        self,
        run_stop: threading.Event,
        report: TTSUsageReport,
        key: SpoolEntryKey,
        attempts: int,
        error_type: str,
    ) -> Literal["moved", "retry"]:
        """Move a permanently failing receipt aside; `"retry"` keeps it in the spool."""
        try:
            self._spool.dead_letter(report)
        except Exception as dead_letter_exc:
            self._settle_before_retry(run_stop)
            _LOGGER.warning(
                "tts usage spool dead-letter failed (%s); retaining for retry",
                type(dead_letter_exc).__name__,
            )
            return "retry"
        self._failure_counts.pop(key, None)
        _LOGGER.warning(
            "tts usage receipt dead-lettered after %d attempt(s) (%s)",
            attempts,
            error_type,
        )
        _emit_usage_event("dead_lettered", error_type)
        with self._state_lock:
            self._pending_acks.add(key)
        return "moved"

    async def _run(self) -> None:
        current = asyncio.current_task()
        delay = self._retry_base_s
        busy_cap = min(self._retry_max_s, _BUSY_BACKOFF_CAP_S)
        busy_delay = min(self._retry_base_s, busy_cap)
        run_stop: threading.Event | None = None
        try:
            while True:
                if self._can_deliver is not None and not self._can_deliver():
                    return
                seen_gen = self._enqueue_gen
                run_stop = threading.Event()
                with self._state_lock:
                    self._active_stop = run_stop
                step_stop = run_stop
                outcome, progressed = await self._run_sync(
                    lambda stop=step_stop: self._deliver_pass(stop)
                )
                if progressed:
                    delay = self._retry_base_s
                if outcome == "stopped":
                    return
                if outcome == "empty":
                    if self._enqueue_gen != seen_gen:
                        continue
                    return
                wake = self._wake
                if wake is None:
                    wake = asyncio.Event()
                    self._wake = wake
                wake.clear()
                if outcome == "busy":
                    try:
                        await asyncio.wait_for(wake.wait(), timeout=busy_delay)
                        busy_delay = min(self._retry_base_s, busy_cap)
                    except TimeoutError:
                        busy_delay = min(busy_cap, busy_delay * 2.0)
                    continue
                busy_delay = min(self._retry_base_s, busy_cap)
                try:
                    await asyncio.wait_for(wake.wait(), timeout=delay)
                    delay = self._retry_base_s
                except TimeoutError:
                    delay = min(self._retry_max_s, delay * 2.0)
        finally:
            lease: _DrainLease | None = None
            with self._state_lock:
                if run_stop is not None:
                    run_stop.set()
                    if self._active_stop is run_stop:
                        self._active_stop = None
                # An in-flight pass sees `run_stop` and releases the lease itself.
                if not self._pass_in_flight:
                    lease = self._held_lease
                    self._held_lease = None
            if lease is not None:
                lease.release()
            if self._worker is current:
                self._worker = None
            self._wake = None
            self._notify_idle()

    async def drain(self, timeout_s: float = 5.0) -> None:
        """Wait until pending receipts finish delivering or `timeout_s` expires.

        Every spool write, compaction and `fsync` here runs through `run_sync`.
        """
        deadline = time.monotonic() + max(0.0, timeout_s)
        writer = self._writer_task
        if writer is not None and not writer.done():
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    asyncio.shield(writer),
                    timeout=max(0.0, deadline - time.monotonic()),
                )
        if self._can_deliver is not None and not self._can_deliver():
            await self._settle_off_loop(self._stop_and_sync_now, timeout_s)
            self._notify_idle()
            return
        if self._worker is None or self._worker.done():
            try:
                pending = await self._run_sync(self._spool.has_pending)
            except _SPOOL_IO_ERRORS as exc:
                _LOGGER.warning("tts usage spool probe failed (%s)", type(exc).__name__)
                pending = False
            if pending:
                self.start()
        worker = self._worker
        if worker is None or worker.done():
            await self._settle_off_loop(self._settle_now, timeout_s)
            self._notify_idle()
            return
        if self._wake is not None:
            self._wake.set()
        try:
            await asyncio.wait_for(
                asyncio.shield(worker), timeout=max(0.0, deadline - time.monotonic())
            )
        except TimeoutError:
            _LOGGER.warning("tts usage report drain timed out")
            with self._state_lock:
                if self._active_stop is not None:
                    self._active_stop.set()
            self._notify_idle()
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
            await self._settle_off_loop(self._stop_and_sync_now, timeout_s)

    async def _settle_off_loop(
        self, settle: Callable[[], None], timeout_s: float
    ) -> None:
        try:
            await asyncio.wait_for(
                self._run_sync(settle), timeout=min(0.25, max(0.05, timeout_s))
            )
        except TimeoutError:
            _LOGGER.warning("tts usage spool final flush timed out")

    def _settle_now(self) -> None:
        self._flush_pending_writes_sync()
        self._flush_pending_acks(None)

    def _stop_and_sync_now(self) -> None:
        with self._state_lock:
            if self._active_stop is not None:
                self._active_stop.set()
        self._flush_pending_writes_sync()
        if self._flush_pending_acks(None) != "flushed":
            with suppress(*_SPOOL_IO_ERRORS):
                self._spool.sync()


_LOOP_DRAINS: Final[
    WeakKeyDictionary[asyncio.AbstractEventLoop, dict[Path, TTSUsageSpoolDrain]]
] = WeakKeyDictionary()


def remove_loop_drain(drain: TTSUsageSpoolDrain) -> None:
    """Detach `drain` from the running event loop's registry when idle or timed out."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    by_dir = _LOOP_DRAINS.get(loop)
    if by_dir is None:
        return
    key = _canonical_dir_key(drain.data_dir)
    if by_dir.get(key) is drain:
        by_dir.pop(key, None)
    if not by_dir:
        _LOOP_DRAINS.pop(loop, None)


def get_or_create_loop_drain(
    *,
    data_dir: Path | None,
    factory: Callable[[Path], TTSUsageSpoolDrain],
    create: bool = True,
) -> TTSUsageSpoolDrain | None:
    """Return the active drain for `(running_loop, resolved_data_dir)`."""
    resolved = resolve_tts_usage_data_dir(data_dir)
    key = _canonical_dir_key(resolved)
    loop = asyncio.get_running_loop()
    by_dir = _LOOP_DRAINS.get(loop)
    if by_dir is not None and key in by_dir:
        return by_dir[key]
    if not create:
        return None
    drain = factory(resolved)
    if by_dir is None:
        by_dir = {}
        _LOOP_DRAINS[loop] = by_dir
    by_dir[key] = drain
    return drain


def active_loop_drains() -> tuple[TTSUsageSpoolDrain, ...]:
    """Snapshot all drains registered on the running event loop."""
    by_dir = _LOOP_DRAINS.get(asyncio.get_running_loop())
    return tuple(by_dir.values()) if by_dir else ()


async def _run_in_background_thread[R](func: Callable[[], R], /) -> R:
    from therapy.observability.model import WorkloadClass
    from therapy.observability.telemetry import run_in_thread

    return await run_in_thread(WorkloadClass.BACKGROUND, func)


def start_tts_usage_spool_replay(
    data_dir: Path | None = None,
    *,
    factory: Callable[[Path], TTSUsageSpoolDrain] | None = None,
) -> bool:
    """Start replaying an existing non-empty spool on the running loop, if any."""
    resolved = resolve_tts_usage_data_dir(data_dir)
    if not TTSUsageSpool(resolved).has_pending():
        return False
    if factory is None:
        from therapy import extensions
        from therapy.inference_routing import (
            report_tts_usage,
            report_tts_usage_after_spool_failure,
        )

        def _has_recorder() -> bool:
            return any(
                policy.record_tts_usage is not None
                for policy in extensions.worker_policies()
            )

        if not _has_recorder():
            return False

        def _default_factory(root: Path) -> TTSUsageSpoolDrain:
            return TTSUsageSpoolDrain(
                TTSUsageSpool(root),
                lambda report: report_tts_usage(report, raise_on_error=True),
                run_sync=_run_in_background_thread,
                can_deliver=_has_recorder,
                on_idle=remove_loop_drain,
                on_write_error=report_tts_usage_after_spool_failure,
            )

        factory = _default_factory
    drain = get_or_create_loop_drain(data_dir=resolved, factory=factory, create=True)
    return drain is not None and drain.start()
