"""Drain an isolated server inside the Linux container, by exact environment marker."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from collections.abc import Iterable
from pathlib import Path

_PROC = Path("/proc")
_LEADERS = (b"-m\0therapy.server\0", b"scripts/watchdog.py\0")
_POLL_S = 0.1
_DRAIN_S = 15.0
_SUPERVISOR_GRACE_S = 10.0
# The watchdog has its grace, and one poll more to be seen gone.
_SUPERVISOR_BOUND_S = _SUPERVISOR_GRACE_S + _POLL_S


def _has_marker(process: Path, marker: bytes) -> bool:
    try:
        return marker in (process / "environ").read_bytes().split(b"\0")
    except (ProcessLookupError, FileNotFoundError, PermissionError):
        return False


def _marked(marker: bytes) -> list[Path]:
    return [
        path
        for path in _PROC.iterdir()
        if path.name.isdecimal() and _has_marker(path, marker)
    ]


def _leader(process: Path) -> bool:
    try:
        command = (process / "cmdline").read_bytes()
    except (ProcessLookupError, FileNotFoundError, PermissionError):
        return False
    return any(leader in command for leader in _LEADERS)


def _supervisor(process: Path) -> bool:
    """The watchdog's own interpreter, not the `uv run` that launched and forwards to it."""
    try:
        argv = (process / "cmdline").read_bytes().split(b"\0")
    except (ProcessLookupError, FileNotFoundError, PermissionError):
        return False
    return (
        len(argv) > 1
        and os.path.basename(argv[0]).startswith(b"python")
        and os.path.basename(argv[1]) == b"watchdog.py"
    )


def _signal_marked(
    processes: Iterable[Path], marker: bytes, signum: signal.Signals
) -> None:
    for process in processes:
        try:
            fd = os.pidfd_open(int(process.name))
            try:
                # Pin the identity before checking the marker to rule out PID reuse.
                if _has_marker(process, marker):
                    signal.pidfd_send_signal(fd, signum)
            finally:
                os.close(fd)
        except ProcessLookupError:
            continue


def reap(server_id: str) -> int:
    """Return zero only when no process with this exact server ID remains."""
    return drain(server_id)[0]


def drain(server_id: str) -> tuple[int, bool]:
    """`reap`'s status, and whether a supervisor outlived its grace to stop alone."""
    marker = os.fsencode(f"THERAPY_E2E_SERVER_ID={server_id}")
    drain = time.monotonic() + _DRAIN_S
    # The watchdog alone first, once: it stops its main and logs that stop. A
    # second SIGTERM (forwarded by its launcher) can land while it is logging.
    supervisors = [process for process in _marked(marker) if _supervisor(process)]
    _signal_marked(supervisors, marker, signal.SIGTERM)
    bound = min(drain, time.monotonic() + _SUPERVISOR_BOUND_S)
    while supervisors and time.monotonic() < bound:
        # The last sample is taken at the bound, never after it.
        time.sleep(max(0.0, min(_POLL_S, bound - time.monotonic())))
        supervisors = [
            process for process in supervisors if _has_marker(process, marker)
        ]
    expired = bool(supervisors)
    processes = _marked(marker)
    leaders = [process for process in processes if _leader(process)]
    _signal_marked(leaders or processes, marker, signal.SIGTERM)
    while processes and time.monotonic() < drain:
        time.sleep(_POLL_S)
        processes = _marked(marker)
    confirm = time.monotonic() + 2
    while processes:
        _signal_marked(processes, marker, signal.SIGKILL)
        if time.monotonic() >= confirm:
            return 3, expired
        time.sleep(_POLL_S)
        processes = _marked(marker)
    return 0, expired


if __name__ == "__main__":
    status, expired = drain(sys.argv[1])
    # The harness certifies the bytes that ran, wherever they were run from.
    with open(__file__, "rb") as source:
        digest = hashlib.sha256(source.read()).hexdigest()
    print(json.dumps({"reaper_sha256": digest, "supervisor_grace_expired": expired}))
    raise SystemExit(status)
