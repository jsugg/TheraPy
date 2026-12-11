"""Which threads of this process spent CPU across a window.

A build that measures a hundred times its isolated cost inside the server is
being crowded by something; this names the threads that ran while it waited.
Linux only (``/proc/self/task``); elsewhere every snapshot is empty. Resolution
is one scheduler tick (``SC_CLK_TCK``), so it sees windows of tens of ms, not ms.

`python_threads` is the reading for the event loop: no file per thread, only
each Python thread's own CPU clock and the process's, at ns resolution.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

type ThreadCpu = dict[int, tuple[str, int]]

#: Linux's `MAKE_THREAD_CPUCLOCK(tid, CPUCLOCK_SCHED)`: what glibc's
#: `pthread_getcpuclockid` returns, derived from the kernel thread id instead.
#: CPython warns that an expired `pthread_t` may crash that call, and a thread
#: can exit between `threading.enumerate()` and it; an exited thread id only
#: makes `clock_gettime` fail.
_PER_THREAD_SCHED_CLOCK = 0b110


@dataclass(frozen=True, slots=True)
class PythonThreadCpu:
    """CPU seconds of the process and of each live Python thread, at one instant."""

    process_s: float
    #: Keyed by native thread id: (thread name, CPU seconds).
    threads: dict[int, tuple[str, float]]


_TASKS = Path("/proc/self/task")


def _tick_ms() -> float:
    try:
        return 1000.0 / os.sysconf("SC_CLK_TCK")
    except (AttributeError, OSError, ValueError):
        return 10.0


def snapshot(tasks: Path = _TASKS) -> ThreadCpu:
    """CPU ticks (user+system) per live thread, keyed by thread id."""
    threads: ThreadCpu = {}
    # Python threads all show the interpreter's `comm`; their own names say more.
    python_names = {
        thread.native_id: thread.name
        for thread in threading.enumerate()
        if thread.native_id is not None
    }
    try:
        entries = os.listdir(tasks)
    except OSError:
        return threads
    for entry in entries:
        try:
            raw = (tasks / entry / "stat").read_text()
        except OSError:
            continue  # the thread ended between listing and reading
        head, _, tail = raw.rpartition(")")
        comm = head.partition("(")[2]
        fields = tail.split()
        try:
            tid = int(entry)
            threads[tid] = (
                python_names.get(tid, comm),
                int(fields[11]) + int(fields[12]),
            )
        except (IndexError, ValueError):
            continue
    return threads


def top_consumers(before: ThreadCpu, after: ThreadCpu, n: int = 6) -> str:
    """The ``n`` threads that spent the most CPU between two snapshots."""
    tick = _tick_ms()
    spent: dict[str, float] = {}
    for tid, (comm, ticks) in after.items():
        delta = ticks - before.get(tid, (comm, 0))[1]
        if delta > 0:
            spent[comm] = spent.get(comm, 0.0) + delta * tick
    return _ranked(spent, n)


def python_threads() -> PythonThreadCpu | None:
    """Read every Python thread's CPU clock; None off Linux. No file is read."""
    if sys.platform != "linux":
        return None
    process_s = time.process_time()
    threads: dict[int, tuple[str, float]] = {}
    for thread in threading.enumerate():
        native_id = thread.native_id
        if native_id is None:
            continue
        try:
            spent_s = time.clock_gettime((~native_id << 3) | _PER_THREAD_SCHED_CLOCK)
        except OSError:
            continue  # the thread ended after it was listed
        threads[native_id] = (thread.name, spent_s)
    return PythonThreadCpu(process_s, threads)


def python_consumers(
    before: PythonThreadCpu, after: PythonThreadCpu, n: int = 6
) -> str:
    """The ``n`` biggest CPU spenders between two readings, in ms.

    Python threads are named; what the process spent beyond them (native
    threads, and Python threads that ended inside the window) is one `native`
    entry.
    """
    spent: dict[str, float] = {}
    python_ms = 0.0
    for native_id, (name, spent_s) in after.threads.items():
        delta_ms = (spent_s - before.threads.get(native_id, (name, 0.0))[1]) * 1000
        if delta_ms > 0:
            spent[name] = spent.get(name, 0.0) + delta_ms
            python_ms += delta_ms
    native_ms = (after.process_s - before.process_s) * 1000 - python_ms
    if native_ms > 0:
        spent["native"] = spent.get("native", 0.0) + native_ms
    return _ranked(spent, n)


def _ranked(spent: dict[str, float], n: int) -> str:
    # Under half a ms renders as 0: clock-read skew and float noise, not a spender.
    shown = [(name, ms) for name, ms in spent.items() if ms >= 0.5]
    ranked = sorted(shown, key=lambda item: item[1], reverse=True)[:n]
    return ",".join(f"{name}:{ms:.0f}" for name, ms in ranked)
