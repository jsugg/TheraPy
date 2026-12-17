"""Durable metadata-only append-only spool and retry drainer for TTS usage receipts.

Each receipt is appended synchronously as one compact JSONL line under the resolved
data directory (`.tts-usage-spool.jsonl`, mode `0o600`, `O_NOFOLLOW`, never following
symlinks or logging raw file contents). Only explicit allowlisted `TTSUsageReport`
metadata fields are serialized — never transcript text, prompts, API keys, or headers.

In-process and cross-process spool mutations (`append`, corrupt-line cleanup,
`acknowledge` compaction, and `sync`) are serialized by a per-path thread lock plus
`fcntl.flock` on a sibling `.tts-usage-spool.lock` file. No file lock is ever held
while invoking the user-supplied `deliver` callback.
"""

from __future__ import annotations

import asyncio
import dataclasses
import errno
import fcntl
import json
import logging
import math
import os
import stat
import threading
import uuid
from collections.abc import Awaitable, Callable, Collection, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Final, Literal, Protocol, cast
from weakref import WeakKeyDictionary, WeakValueDictionary

from therapy.extensions import TTSUsageReport
from therapy.server.data_marker import require_data_marker

_LOGGER: Final = logging.getLogger(__name__)

TTS_USAGE_SPOOL_FILENAME: Final = ".tts-usage-spool.jsonl"
TTS_USAGE_SPOOL_LOCK_FILENAME: Final = ".tts-usage-spool.lock"
DEFAULT_RETRY_BASE_S: Final = 0.05
DEFAULT_RETRY_MAX_S: Final = 5.0
_DEFAULT_COMPACT_BATCH: Final = 16
_READ_CHUNK_BYTES: Final = 65_536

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

type SpoolEntryKey = tuple[str, str | None]
type _PassOutcome = Literal["empty", "stopped", "retry"]


class SyncRunner(Protocol):
    """Run a zero-argument synchronous callable off the event loop."""

    def __call__[R](self, func: Callable[[], R], /) -> Awaitable[R]: ...


async def _default_run_sync[R](func: Callable[[], R], /) -> R:
    return await asyncio.to_thread(func)


class _LockBox:
    """Weak-referenceable wrapper around `threading.Lock`."""

    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.Lock()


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


def _has_disposition_field() -> bool:
    return any(
        item.name == "disposition" for item in dataclasses.fields(TTSUsageReport)
    )


def _entry_key(report: TTSUsageReport) -> SpoolEntryKey:
    disposition = getattr(report, "disposition", None)
    return (report.attempt_id, disposition if isinstance(disposition, str) else None)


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
    }
    disposition = getattr(report, "disposition", None)
    if disposition is not None:
        if not isinstance(disposition, str):
            raise ValueError("TTSUsageReport.disposition must be a string or None")
        payload["disposition"] = disposition
    if not payload.keys() <= _ALLOWED_KEYS:
        raise ValueError("TTSUsageReport serialization contained disallowed keys")
    for field_name in _REQUIRED_STR_FIELDS:
        if not isinstance(payload[field_name], str):
            raise ValueError(f"TTSUsageReport.{field_name} must be a string")
    if not report.attempt_id:
        raise ValueError("TTSUsageReport.attempt_id must be non-empty")
    if (
        isinstance(report.characters, bool)
        or report.characters < 0
    ):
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
    disposition = data.get("disposition")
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
    if not isinstance(characters, int) or isinstance(characters, bool) or characters < 0:
        return None
    cost_units: float | None = None
    if raw_cost is not None:
        cost_units = _normalize_cost_units(raw_cost)
        if cost_units is None:
            return None
    if request_id is not None and not isinstance(request_id, str):
        return None
    if disposition is not None and not isinstance(disposition, str):
        return None
    report = TTSUsageReport(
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
    )
    if disposition is not None and _has_disposition_field():
        return cast("Callable[..., TTSUsageReport]", dataclasses.replace)(
            report, disposition=disposition
        )
    return report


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

    @contextmanager
    def _lock(self, *, create: bool) -> Generator[int | None]:
        root = resolve_tts_usage_data_dir(self._data_dir)
        with self._lock_box.lock:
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
                    fcntl.flock(lock_fd, fcntl.LOCK_EX)
                    try:
                        yield root_fd
                    finally:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)
            finally:
                os.close(root_fd)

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
            if stat.S_ISLNK(info.st_mode):
                raise OSError(errno.ELOOP, "TTS usage spool is a symlink")
            if not stat.S_ISREG(info.st_mode):
                raise OSError(errno.EINVAL, "TTS usage spool is not a regular file")
            return info.st_size > 0
        finally:
            os.close(root_fd)

    def append(self, report: TTSUsageReport, *, fsync: bool = False) -> None:
        """Append one `TTSUsageReport` line atomically under the spool lock."""
        line = serialize_tts_usage_report(report)
        with self._lock(create=True) as root_fd:
            assert root_fd is not None
            fd = os.open(
                TTS_USAGE_SPOOL_FILENAME,
                os.O_CREAT
                | os.O_APPEND
                | os.O_WRONLY
                | os.O_NOFOLLOW
                | os.O_CLOEXEC
                | os.O_NONBLOCK,
                0o600,
                dir_fd=root_fd,
            )
            try:
                _enforce_regular_0600(fd, "TTS usage spool")
                _write_all(fd, line)
                if fsync:
                    os.fsync(fd)
            finally:
                os.close(fd)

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
    """Single-worker sequential drainer over a `TTSUsageSpool` with backoff & replay.

    Holds no strong reference to any event loop and clears its asyncio state when
    idle so closed loops are always eligible for garbage collection.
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
    ) -> None:
        self._spool = spool
        self._deliver = deliver
        self._run_sync: SyncRunner = _default_run_sync if run_sync is None else run_sync
        self._retry_base_s = max(0.001, retry_base_s)
        self._retry_max_s = max(self._retry_base_s, retry_max_s)
        self._compact_batch = max(1, compact_batch)
        self._can_deliver = can_deliver
        self._on_idle = on_idle
        self._worker: asyncio.Task[None] | None = None
        self._wake: asyncio.Event | None = None
        self._enqueue_gen = 0
        self._state_lock = threading.Lock()
        self._ack_flush_lock = threading.Lock()
        self._active_stop: threading.Event | None = None
        self._pending_acks: set[SpoolEntryKey] = set()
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
        """Persist `report` to the spool and start draining if not already running."""
        self._spool.append(report)
        self._enqueue_gen += 1
        self.start()

    def _record_ack(self, run_stop: threading.Event, key: SpoolEntryKey) -> bool:
        with self._state_lock:
            if run_stop.is_set():
                return False
            self._pending_acks.add(key)
            return len(self._pending_acks) >= self._compact_batch

    def _flush_pending_acks(self, run_stop: threading.Event | None) -> bool:
        with self._ack_flush_lock:
            with self._state_lock:
                if (run_stop is not None and run_stop.is_set()) or not self._pending_acks:
                    return False
                batch = set(self._pending_acks)
                self._pending_acks.clear()
            try:
                self._spool.acknowledge(batch, fsync=True)
            except OSError as exc:
                _LOGGER.warning(
                    "tts usage spool compact failed (%s)", type(exc).__name__
                )
                with self._state_lock:
                    if run_stop is None or not run_stop.is_set():
                        self._pending_acks.update(batch)
                return False
            return True

    def _deliver_pass(self, run_stop: threading.Event) -> tuple[_PassOutcome, bool]:
        progressed = False
        while True:
            if run_stop.is_set():
                return ("stopped", progressed)
            if self._can_deliver is not None and not self._can_deliver():
                return ("stopped", progressed)
            try:
                pending = self._spool.read_pending()
            except OSError as exc:
                _LOGGER.warning(
                    "tts usage spool read failed (%s)", type(exc).__name__
                )
                return ("retry", progressed)
            if not pending:
                return ("empty", progressed)
            for report in pending:
                if run_stop.is_set():
                    return ("stopped", progressed)
                if self._can_deliver is not None and not self._can_deliver():
                    return ("stopped", progressed)
                try:
                    self._deliver(report)
                except Exception as exc:
                    if not self._flush_pending_acks(run_stop):
                        with suppress(OSError):
                            self._spool.sync()
                    _LOGGER.warning(
                        "tts usage spool delivery failed (%s); retaining for retry",
                        type(exc).__name__,
                    )
                    return ("retry", progressed)
                progressed = True
                if self._record_ack(run_stop, _entry_key(report)):
                    self._flush_pending_acks(run_stop)
            self._flush_pending_acks(run_stop)

    async def _run(self) -> None:
        current = asyncio.current_task()
        delay = self._retry_base_s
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
                try:
                    await asyncio.wait_for(wake.wait(), timeout=delay)
                    delay = self._retry_base_s
                except TimeoutError:
                    delay = min(self._retry_max_s, delay * 2.0)
        finally:
            if run_stop is not None:
                with self._state_lock:
                    run_stop.set()
                    if self._active_stop is run_stop:
                        self._active_stop = None
            self._flush_pending_acks(None)
            if self._worker is current:
                self._worker = None
            self._wake = None
            if self._on_idle is not None:
                with suppress(Exception):
                    self._on_idle(self)

    async def drain(self, timeout_s: float = 5.0) -> None:
        """Wait until pending receipts finish delivering or `timeout_s` expires."""
        if self._can_deliver is not None and not self._can_deliver():
            self._stop_and_sync_now()
            if self._on_idle is not None:
                with suppress(Exception):
                    self._on_idle(self)
            return
        if (self._worker is None or self._worker.done()) and self._spool.has_pending():
            self.start()
        worker = self._worker
        if worker is None or worker.done():
            self._flush_pending_acks(None)
            if self._on_idle is not None:
                with suppress(Exception):
                    self._on_idle(self)
            return
        if self._wake is not None:
            self._wake.set()
        try:
            await asyncio.wait_for(asyncio.shield(worker), timeout=timeout_s)
        except TimeoutError:
            _LOGGER.warning("tts usage report drain timed out")
            with self._state_lock:
                if self._active_stop is not None:
                    self._active_stop.set()
            if self._on_idle is not None:
                with suppress(Exception):
                    self._on_idle(self)
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
            self._stop_and_sync_now()

    def _stop_and_sync_now(self) -> None:
        with self._state_lock:
            if self._active_stop is not None:
                self._active_stop.set()
        if not self._flush_pending_acks(None):
            with suppress(OSError):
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
        from therapy.inference_routing import report_tts_usage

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
                can_deliver=_has_recorder,
                on_idle=remove_loop_drain,
            )

        factory = _default_factory
    drain = get_or_create_loop_drain(data_dir=resolved, factory=factory, create=True)
    return drain is not None and drain.start()
