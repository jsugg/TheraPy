#!/usr/bin/env -S uv run python
"""Refuse a gate launched where macOS throttles it (exit 2), before it runs anything.

A process tree spawned by a LaunchAgent with no `ProcessType` can run QoS-clamped,
with timer coalescing that makes headless
Chromium's fake audio sink run ~60 ms late, so the realtime audio DOM lane reds
8-12 of 61 at double wall time. launchd's default soft NOFILE of 256 makes sqlite
fail with "unable to open database file" mid-suite. Neither red is the product's,
and neither can be told from one after the fact, so the gate never starts there.

Launch from an `Interactive` launchd job (or an agent spawned from one) with
`SoftResourceLimits NumberOfFiles` raised. Darwin only: other platforms' priority
numbers mean something else.

`ps pri` is current scheduling priority, not a QoS-class query. Darwin can
adjust it independently of a job's ProcessType: timeshare decay under host load
lowers an Interactive job's sample below 31 (26 seen at load ~40), so only the
clamp itself refuses; host load is not a reason to refuse a run. A refused sample
does not establish App Nap, display sleep, or a changed launchd classification.
`caffeinate -dims` holds sleep assertions, not scheduling/QoS guarantees;
`taskpolicy -B` clears Darwin background mode, not every external QoS clamp.
A refused launch measured nothing and repeat_e2e records it as VOID before a run.
"""

from __future__ import annotations

import ctypes
import os
import resource
import subprocess
import sys
from dataclasses import dataclass

#: Darwin's utility ceiling (20) also covers the background ceiling (4).
THROTTLED_PRIORITY = 20
MIN_SOFT_NOFILE = 65_536
#: Darwin SDK mach/thread_info.h: THREAD_EXTENDED_INFO flavor and name capacity.
_THREAD_EXTENDED_INFO = 5
_MAX_THREAD_NAME_SIZE = 64
# Reuse the shard runner's local ps census timeout for optional telemetry.
_PS_SAMPLE_S = 0.5


class _ThreadExtendedInfo(ctypes.Structure):
    """Darwin's thread_extended_info_data_t, in SDK field order."""

    _fields_ = [
        ("pth_user_time", ctypes.c_uint64),
        ("pth_system_time", ctypes.c_uint64),
        ("pth_cpu_usage", ctypes.c_int32),
        ("pth_policy", ctypes.c_int32),
        ("pth_run_state", ctypes.c_int32),
        ("pth_flags", ctypes.c_int32),
        ("pth_sleep_time", ctypes.c_int32),
        ("pth_curpri", ctypes.c_int32),
        ("pth_priority", ctypes.c_int32),
        ("pth_maxpriority", ctypes.c_int32),
        ("pth_name", ctypes.c_char * _MAX_THREAD_NAME_SIZE),
    ]


@dataclass(frozen=True)
class LaunchContext:
    ok: bool
    detail: str


def _policy_ceiling() -> int:
    """Read the calling thread's Darwin scheduling ceiling."""
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    pthread_self = lib.pthread_self
    pthread_self.argtypes = []
    pthread_self.restype = ctypes.c_void_p
    pthread_mach_thread = lib.pthread_mach_thread_np
    pthread_mach_thread.argtypes = [ctypes.c_void_p]
    pthread_mach_thread.restype = ctypes.c_uint
    thread_info = lib.thread_info
    thread_info.argtypes = [
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.POINTER(_ThreadExtendedInfo),
        ctypes.POINTER(ctypes.c_uint),
    ]
    thread_info.restype = ctypes.c_int

    info = _ThreadExtendedInfo()
    # Mach counts natural_t words, not bytes.
    expected_count = ctypes.sizeof(info) // ctypes.sizeof(ctypes.c_uint)
    count = ctypes.c_uint(expected_count)
    kr: int = thread_info(
        pthread_mach_thread(pthread_self()),
        _THREAD_EXTENDED_INFO,
        ctypes.byref(info),
        ctypes.byref(count),
    )
    if kr != 0 or count.value != expected_count:
        raise OSError(
            f"thread_info returned kr={kr}, count={count.value}/{expected_count}"
        )
    return info.pth_maxpriority


def _priority() -> int:
    out = subprocess.run(
        ["ps", "-o", "pri=", "-p", str(os.getpid())],
        capture_output=True,
        text=True,
        check=True,
        timeout=_PS_SAMPLE_S,
    ).stdout
    return int(out.strip())


def _soft_nofile() -> int:
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    return soft


def check() -> LaunchContext:
    """Whether this process may run a gate, and what it found."""
    if sys.platform != "darwin":
        return LaunchContext(True, f"not judged on {sys.platform}")
    nofile = _soft_nofile()
    try:
        priority = str(_priority())
    except (OSError, subprocess.SubprocessError, ValueError):
        priority = "unknown"
    found = f"priority {priority}, NOFILE {nofile}"
    problems: list[str] = []
    try:
        ceiling = _policy_ceiling()
    except (OSError, AttributeError) as exc:
        problems.append(f"scheduling policy unknown: {exc}")
    else:
        found += f", ceiling {ceiling}"
        if ceiling <= THROTTLED_PRIORITY:
            problems.append(
                f"ceiling {ceiling} <= {THROTTLED_PRIORITY} (QoS-clamped launch)"
            )
    if nofile < MIN_SOFT_NOFILE:
        problems.append(f"NOFILE {nofile} < {MIN_SOFT_NOFILE}")
    if problems:
        return LaunchContext(False, "; ".join([found, *problems]))
    return LaunchContext(True, found)


def main() -> int:
    result = check()
    if result.ok:
        print(f"=== LAUNCH CONTEXT: PASS — {result.detail} ===")
        return 0
    print(
        f"=== LAUNCH CONTEXT: BLOCK — {result.detail}. Launch from an Interactive "
        "launchd job with NumberOfFiles raised (tests/scripts/launch_context.py). ==="
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
