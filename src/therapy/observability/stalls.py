"""Name what blocked the event loop, while it is still blocked.

`therapy_event_loop_lag_seconds` measures sleep drift and is the authoritative
signal that the loop stalled. It is structurally incapable of saying *what*
stalled it: the monitor that records the number is itself a coroutine, so it
only runs once the loop is free again, and by then the offending frame has
returned. Sixteen watchdog probe failures and two multi-second stalls went
undiagnosed for a whole field test for exactly this reason.

So the observer has to live outside the loop. A heartbeat task stamps a
monotonic clock; a daemon thread watches that stamp, and when it goes stale it
samples the loop thread's stack — repeatedly, because one sample of a long
stall could land on any frame. The stall is reported on recovery, when its
duration is finally known.

**What this deliberately does not do.** It does not use `loop.set_debug(True)`,
whose slow-callback logging carries the same information at a cost paid by
every callback in the process. It does not interrupt, cancel or time out
anything: a stall is evidence, and turning evidence into an intervention is how
a diagnostic becomes an outage of its own. And it never records locals or
arguments — a stack sample here is a list of code locations, which discloses
nothing a reader of the repository cannot already see.
"""

from __future__ import annotations

import logging
import os
import select
import selectors
import sys
import threading
import time
import traceback
from collections import Counter
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from therapy.observability import clock

# Frames as `traceback.extract_stack` yields them: outermost first, and the
# innermost — the frame actually executing — last.
type Frames = list[tuple[str, int, str]]

_VENDORED = (
    "site-packages",
    "dist-packages",
    "/usr/lib/python",
    "/usr/local/lib/python",
)

#: Frames of ours that are on the loop thread's stack for the entire life of the
#: process, and so can never be the thing that held it.
#:
#: `python -m therapy.server` calls `uvicorn.run(...)` synchronously from `main`,
#: which is where the loop then runs — so `__main__.main` is under every sample
#: this watcher will ever take. Counting it as attributable made the fallback
#: below unreachable and reported every stall in vendored or C code as the line
#: that started the server. A whole field test's stalls read `__main__.main:66`,
#: which is true, permanent, and no help to anybody.
_BOOTSTRAP = ("/therapy/server/__main__.py",)


@dataclass(frozen=True, slots=True)
class Stall:
    """One period during which the loop did not run its heartbeat."""

    # Wall-clock, read off the heartbeat rather than counted off the sampler:
    # `samples * poll_s` collapses to near zero on exactly the C-extension and
    # GIL-starvation holds this exists to report, because no sample succeeds.
    seconds: float
    location: str
    # How many stack samples the watcher actually got. Zero is meaningful: the
    # loop was held somewhere the sampler could not reach.
    samples: int
    # How the stalled thread actually spent the hold, straight from the
    # scheduler. `None` where it could not be read (no `/proc`, or a watcher
    # that never learned the thread's TID), which is not the same as zero.
    on_cpu_ms: float | None = None
    runq_wait_ms: float | None = None
    # Wall time the scheduler figures above cover: the whole episode, which is
    # longer than `seconds` whenever the episode was a run of polls. Without it
    # an on-CPU figure larger than the duration reads as an impossibility
    # rather than as two different windows.
    window_s: float | None = None
    # Where in the episode the successful samples landed, as offsets from its
    # first over-threshold reading. A count alone cannot separate one unbroken
    # hold that only released at the end from a run of shorter holds the loop
    # lost anyway, and those are different defects.
    first_sample_s: float | None = None
    last_sample_s: float | None = None
    # CFS bandwidth throttling across the same hold. `schedstat` cannot see it,
    # so without these a throttled container is indistinguishable from a lock.
    throttled_count: int | None = None
    throttled_ms: float | None = None
    # What the loop thread was actually sitting in, as a distribution over the
    # hold. One reading of a twenty-second hold says nothing about the rest.
    syscalls: str | None = None
    # The last heartbeat before the stall, as the very `CLOCK_MONOTONIC` ns
    # reading that beat also published to the supervisor's channel. The
    # supervisor dates its `event_loop.stall_dump` from the same last beat, so
    # for one unbroken stall the two values are equal: a join key. `None`
    # where the beat carried no shared reading.
    started_monotonic_ns: int | None = None


class LoopBeacon(Protocol):
    """Where the loop's heartbeat is also published, out of process."""

    def beat(self, monotonic_ns: int) -> None: ...


def owned_location(frames: Frames) -> str:
    """Name the deepest frame in this repository, falling back to the deepest.

    A stall attributed to `selectors.select` or `threading.wait` is true and
    worthless — every stall ends in one. The frame worth naming is the deepest
    one inside `therapy`, because that is the code someone can go and change.
    Third-party frames are still named when there is nothing of ours in the
    stack at all, since "a stall we cannot attribute" is itself a finding.

    The bootstrap frames are excluded from that first pass for the same reason
    `selectors.select` is: they are under every sample, so naming one says only
    that the server was running. They stay eligible for the fallback, because a
    sample containing nothing else still has to point somewhere.
    """
    if not frames:
        return "unknown"
    owned = [
        frame
        for frame in frames
        if f"{'/'}therapy{'/'}" in frame[0]
        and not any(mark in frame[0] for mark in _VENDORED)
        and not any(mark in frame[0] for mark in _BOOTSTRAP)
    ]
    filename, lineno, function = (owned or frames)[-1]
    return f"{Path(filename).stem}.{function}:{lineno}"


def read_schedstat(native_id: int) -> tuple[float, float] | None:
    """`(on_cpu_ms, runqueue_wait_ms)` for one thread, or `None`.

    The two numbers that separate the three ways a loop stops making progress,
    and the only ones the kernel will hand over without `perf` or a privileged
    tracer: a hold that is nearly all runqueue wait was descheduled by the
    machine, one that is nearly all on-CPU never yielded, and one that is
    neither was asleep on a lock. Kernels built without `CONFIG_SCHEDSTATS`
    publish the file with zeros, which is why the caller compares DELTAS and a
    flat pair reads as "asleep" rather than as an answer.
    """
    try:
        fields = Path(f"/proc/self/task/{native_id}/schedstat").read_text().split()
    except OSError:
        return None
    try:
        cpu, wait = int(fields[0]), int(fields[1])
        if min(cpu, wait) < 0 or (cpu, wait) == (0, 0):
            return None
        return cpu / 1e6, wait / 1e6
    except (IndexError, ValueError):
        return None


#: The three syscall numbers this module has to tell apart, x86-64 and arm64.
#: Anything else is reported by number rather than guessed at: a wrong name is
#: worse than a number, and the point of the field is to be believed.
_SYSCALL_NAMES: dict[str, dict[str, str]] = {
    "x86_64": {"202": "futex", "232": "epoll_wait", "281": "epoll_pwait"},
    "aarch64": {"98": "futex", "22": "epoll_pwait", "213": "epoll_pwait2"},
}


def read_syscall(native_id: int) -> str | None:
    """Which syscall one thread is sitting in right now, or `None`.

    The reading a Python stack sample cannot give. Under uvloop the innermost
    Python frame is the native loop boundary and looks the same whether the
    thread is parked in `epoll_wait` or waiting to reacquire the GIL; this
    separates them. Read from the WATCHER thread about the loop thread, so it
    answers while the loop is held rather than after it recovers.
    """
    try:
        first = Path(f"/proc/self/task/{native_id}/syscall").read_text().split()
    except OSError:
        return None
    if not first:
        return None
    token = first[0]
    if token == "running" or token == "-1":
        return "running"
    return _SYSCALL_NAMES.get(os.uname().machine, {}).get(token, token)


def read_cpu_throttle() -> tuple[int, float] | None:
    """`(nr_throttled, throttled_usec)` for this cgroup, or `None`.

    The gap `schedstat` leaves. A cgroup that has spent its CFS bandwidth quota
    is not eligible to run until the quota replenishes, and that wall time need
    not be charged to any task as runqueue wait -- so "neither on-CPU nor
    waiting runnable" does not by itself mean the thread was asleep on a lock.
    Only a DELTA across the hold answers it: these are lifetime counters.
    """
    try:
        text = Path("/sys/fs/cgroup/cpu.stat").read_text()
    except OSError:
        return None
    values: dict[str, str] = {}
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        values[key] = value
    try:
        return int(values["nr_throttled"]), float(values["throttled_usec"])
    except (KeyError, ValueError):
        return None


def _sample(thread_id: int) -> Frames | None:
    """The stack of one thread, right now, without pausing it."""
    # The only way to see another thread's stack without cooperating with it,
    # and cooperation is precisely what a blocked thread cannot offer.
    frame = sys._current_frames().get(thread_id)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    if frame is None:
        return None
    return [
        (item.filename, item.lineno or 0, item.name)
        for item in traceback.extract_stack(frame)
    ]


class _StallWatcher(threading.Thread):
    """Polls a heartbeat from outside the loop and samples it when it goes stale."""

    def __init__(
        self,
        loop_thread_id: int,
        threshold_s: float,
        poll_s: float,
        on_stall: Callable[[Stall], None],
        loop_native_id: int | None = None,
    ) -> None:
        super().__init__(name="therapy-stall-watch", daemon=True)
        self._loop_thread_id = loop_thread_id
        # The OS thread id, which `/proc` indexes by — distinct from the
        # `threading` ident above, which it does not.
        self._loop_native_id = loop_native_id
        # Scheduler counters as of the first poll that saw this stall, so the
        # report can subtract and say how the hold was spent.
        self._entry_schedstat: tuple[float, float] | None = None
        # When that baseline was taken. The scheduler delta covers the whole
        # EPISODE — last healthy poll to recovery — while `seconds` is the worst
        # single gap inside it, so the two are not comparable without this.
        self._entry_at: float | None = None
        #: Process-scoped, so unlike the schedstat baseline it is primed
        #: whether or not the loop thread's native id could be resolved.
        self._entry_throttle: tuple[int, float] | None = None
        self._threshold_s = threshold_s
        self._poll_s = poll_s
        self._on_stall = on_stall
        # One tuple, so a reader never pairs one beat's seconds with another's
        # nanoseconds: assignment of the pair is atomic.
        self._beat: tuple[float, int | None] = (clock.now(), None)
        # Not `_stop`: `threading.Thread` already owns that name.
        self._stopped = threading.Event()
        # Open-descriptor count sampled by THIS thread (off the loop) so the
        # loop-side liveness emit never lists `/proc/self/fd`. `None` until the
        # first poll, or permanently on a host without `/proc`.
        self.fd_count: int | None = None

    def beat(self, monotonic_ns: int | None = None) -> None:
        """Called from the loop. Assignment is atomic; no lock is warranted.

        `monotonic_ns` is the beat's shared reading, the same one published to
        the supervisor; `clock.now()` is `CLOCK_MONOTONIC` too, so the two
        forms are one clock.
        """
        self._beat = (
            (clock.now(), None)
            if monotonic_ns is None
            else (monotonic_ns / 1e9, monotonic_ns)
        )

    def stop(self) -> None:
        self._stopped.set()

    def run(self) -> None:
        samples: Counter[str] = Counter()
        peak_s = 0.0
        dumped = False
        episode_at: float | None = None
        episode_beat: int | None = None
        syscalls: Counter[str] = Counter()
        first_sample_at: float | None = None
        last_sample_at: float | None = None
        while not self._stopped.wait(self._poll_s):
            beat, beat_ns = self._beat
            # Sample the open-descriptor count here, off the loop: `/proc/self/fd`
            # is process-scoped, so reading it from this watcher thread is
            # equivalent and removes a directory-listing syscall from the loop.
            self.fd_count = sample_fd_count()
            now = clock.now()
            stalled_for = now - beat
            if stalled_for > self._threshold_s:
                if episode_at is None:
                    episode_at = now
                    episode_beat = beat_ns
                # The LARGEST gap in the episode, not the last one. Beats can
                # arrive mid-episode and still land over the threshold, so the
                # readings sawtooth — a plain assignment let a run of polls
                # whose worst gap was seconds report whatever the final tooth
                # happened to be. One measured e2e report said 106 ms for an
                # episode whose own scheduler delta covered 279 ms of CPU.
                peak_s = max(peak_s, stalled_for)
                # A long hold is one a stack sample may misattribute: the
                # sampling thread needs the GIL to extract frames, so on a
                # C-extension hold it records only the recovery tail (measured
                # 225ms of a 20.6s gap). Once per stall, past a threshold where
                # attribution has clearly failed, dump every thread's stack
                # straight from this thread — `faulthandler` takes no GIL from
                # the held loop and no signal, which is why it is safe here
                # where a sampler is not.
                if not dumped and stalled_for >= _DUMP_THRESHOLD_S:
                    dumped = True
                    _dump_all_threads(
                        stalled_for,
                        read_schedstat(self._loop_native_id)
                        if self._loop_native_id
                        else None,
                        self._entry_schedstat,
                    )
                if self._loop_native_id:
                    # Before the stack sample, which needs the GIL and may not
                    # get it: this reading does not.
                    syscall = read_syscall(self._loop_native_id)
                    if syscall is not None:
                        syscalls[syscall] += 1
                frames = _sample(self._loop_thread_id)
                if frames is not None:
                    samples[owned_location(frames)] += 1
                    if first_sample_at is None:
                        first_sample_at = now
                    last_sample_at = now
                continue
            # Budget the dump PER STALL, not per watcher lifetime. `dumped` used
            # to be set once and never cleared, so every process spent its single
            # dump on the earliest >=_DUMP_THRESHOLD_S hold — in practice always
            # the startup model load — and a mid-conversation hold, the case the
            # dump exists for, could never produce one. Resetting here, on the
            # first beat that arrives inside the threshold, ties the budget to
            # the stall rather than to the run.
            dumped = False
            if peak_s:
                # Recovered. The reported span is the largest `stalled_for`
                # this thread observed during the episode, short by at most one
                # `poll_s` of tail. It is
                # deliberately NOT `samples * poll_s`: that counted successful
                # stack samples, and a sample needs the GIL, so a C-extension
                # or GIL-starvation hold — the ones this module exists for —
                # reported a few hundred milliseconds of recovery tail for a
                # twenty-second stall. Reporting on the heartbeat instead makes
                # the duration independent of whether attribution succeeded.
                self._report(
                    samples,
                    peak_s,
                    self._offsets(episode_at, first_sample_at, last_sample_at),
                    syscalls,
                    episode_beat,
                )
                samples = Counter()
                syscalls = Counter()
                peak_s = 0.0
                episode_at = None
                episode_beat = None
                first_sample_at = None
                last_sample_at = None
            # Re-prime the scheduler baseline from this HEALTHY poll, AFTER the
            # report has consumed the old one. Taking it on the first
            # over-threshold poll instead meant a hold already past
            # `_DUMP_THRESHOLD_S` when the watcher first saw it sampled its
            # baseline and its reading in the same iteration and published
            # `on_cpu=0.000ms runq_wait=0.000ms` — a zero that measures the
            # instrument, and reads exactly like the "asleep on a lock" verdict
            # this split exists to license.
            if self._loop_native_id:
                self._entry_schedstat = read_schedstat(self._loop_native_id)
                self._entry_at = clock.now()
            self._entry_throttle = read_cpu_throttle()
        if peak_s:
            self._report(
                samples,
                peak_s,
                self._offsets(episode_at, first_sample_at, last_sample_at),
                syscalls,
                episode_beat,
            )

    @staticmethod
    def _offsets(
        episode_at: float | None,
        first_at: float | None,
        last_at: float | None,
    ) -> tuple[float | None, float | None]:
        """Sample times as offsets from the episode's first reading."""
        if episode_at is None or first_at is None or last_at is None:
            return None, None
        return first_at - episode_at, last_at - episode_at

    def _schedstat_delta(self) -> tuple[float | None, float | None, float | None]:
        """How the stalled thread spent the hold, against the pre-stall baseline.

        `None` where there is no baseline that predates the stall — a watcher
        whose very first poll was already over threshold has nothing to
        subtract, and must say so rather than subtract the reading from itself.
        """
        entry = self._entry_schedstat
        if entry is None or not self._loop_native_id:
            return None, None, None
        now = read_schedstat(self._loop_native_id)
        if now is None or any(
            current < baseline for baseline, current in zip(entry, now, strict=True)
        ):
            return None, None, None
        window = None if self._entry_at is None else clock.measure(self._entry_at)
        return now[0] - entry[0], now[1] - entry[1], window

    def _throttle_delta(self) -> tuple[int | None, float | None]:
        """Throttling the cgroup took during the hold, against its baseline."""
        entry = self._entry_throttle
        if entry is None:
            return None, None
        now = read_cpu_throttle()
        if now is None or any(
            current < baseline for baseline, current in zip(entry, now, strict=True)
        ):
            return None, None
        return now[0] - entry[0], (now[1] - entry[1]) / 1000.0

    def _report(
        self,
        samples: Counter[str],
        seconds: float,
        offsets: tuple[float | None, float | None] = (None, None),
        syscalls: Counter[str] | None = None,
        started_monotonic_ns: int | None = None,
    ) -> None:
        # The modal location, not the last: a long stall is sampled many times
        # and the tail of it can land anywhere, so the frame seen most often is
        # the one that held the loop rather than the one it finished in. An
        # empty counter is not an error and must not suppress the report — it
        # is the signature of a hold the sampler could not enter, so it gets a
        # duration and a name that says attribution failed.
        location = samples.most_common(1)[0][0] if samples else _UNSAMPLED
        on_cpu_ms, runq_wait_ms, window_s = self._schedstat_delta()
        throttled_count, throttled_ms = self._throttle_delta()
        self._on_stall(
            Stall(
                seconds=seconds,
                location=location,
                samples=sum(samples.values()),
                on_cpu_ms=on_cpu_ms,
                runq_wait_ms=runq_wait_ms,
                window_s=window_s,
                first_sample_s=offsets[0],
                last_sample_s=offsets[1],
                throttled_count=throttled_count,
                throttled_ms=throttled_ms,
                syscalls=_summarise(syscalls),
                started_monotonic_ns=started_monotonic_ns,
            )
        )


def _summarise(syscalls: Counter[str] | None) -> str | None:
    """The syscall distribution as `name:count`, commonest first, top three."""
    if not syscalls:
        return None
    # `|` and not `,`: this rides inside `phase_ms`, which is itself comma
    # separated, and a field a reader cannot split is not evidence.
    return "|".join(f"{name}:{n}" for name, n in syscalls.most_common(3))


#: Reported in place of a frame when every stack sample failed. Named rather
#: than blank because "held where the sampler could not go" is a finding.
_UNSAMPLED = "unsampled"

#: A stall this long has outlived every plausible attribution the sampler can
#: make — its GIL starvation means a long C hold records only a recovery tail.
#: One all-thread dump per stall past this point is the discriminator between a
#: GIL-holder, a blocked syscall, and a dead host slice.
_DUMP_THRESHOLD_S = 5.0


def _dump_all_threads(
    stalled_for: float,
    schedstat_now: tuple[float, float] | None = None,
    schedstat_entry: tuple[float, float] | None = None,
) -> None:
    """Write every thread's stack to stderr once during a long hold."""
    import faulthandler

    try:
        # A header first: the dump itself carries no timestamps. The scheduler
        # split rides here rather than waiting for the recovery event, because
        # a hold this long is exactly the one whose `event_loop.stalled` will
        # report a collapsed duration — and a dump nobody can attribute is the
        # thing the stacks below already are.
        spent = ""
        if schedstat_now is not None and schedstat_entry is not None:
            spent = (
                f" on_cpu={schedstat_now[0] - schedstat_entry[0]:.3f}ms"
                f" runq_wait={schedstat_now[1] - schedstat_entry[1]:.3f}ms"
            )
        print(
            f"therapy.stall_dump stalled_for={stalled_for:.3f}s{spent}",
            file=sys.stderr,
            flush=True,
        )
        faulthandler.dump_traceback(file=sys.stderr)
        sys.stderr.flush()
    except Exception:
        # The dump must never be able to kill the watcher that emits it.
        logging.exception("stall thread-stack dump failed")


_LIVENESS_EVERY_BEATS = 20
"""~5s at the default poll; coarse on purpose — the trend is the evidence."""


def sample_fd_count() -> int | None:
    """Count open descriptors; `None` when `/proc/self/fd` is unavailable."""
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        # Non-Linux dev host: /proc is absent and the count is unavailable.
        return None


@dataclass(frozen=True, slots=True)
class WatchedLoop:
    """Which worker a watched loop is, in a log every worker writes to (C2 §6.4)."""

    index: int
    incarnation: str
    pid: int


def _who(loop: WatchedLoop | None) -> dict[str, Any]:
    """An event's fields naming `loop`; the server's own events name nobody."""
    return {} if loop is None else asdict(loop)


def emit_loop_liveness(fd_count: int | None, loop: WatchedLoop | None = None) -> None:
    """Emit a loop-side heartbeat carrying the open-descriptor count.

    `fd_count` is sampled off the loop by the watcher thread; the loop only
    relays it. `None` (no `/proc`) emits nothing rather than guessing.
    """
    from therapy.observability.logging import emit_event

    if fd_count is None:
        return
    emit_event(
        "server.loop_liveness",
        component="runtime",
        operation="liveness",
        outcome="watched",
        count=fd_count,
        **_who(loop),
    )


def _publish(stall: Stall, loop: WatchedLoop | None = None) -> None:
    """A stall on both planes: a number to alert on, a name to act on."""
    from therapy.observability.logging import emit_event
    from therapy.observability.telemetry import record_metric

    record_metric("therapy_event_loop_stalls_total", 1, {"component": "runtime"})
    # `duration_ms` is the heartbeat gap; `count` is how many stack samples
    # backed the attribution, and a low count against a long duration means the
    # name is a guess. The scheduler split says WHICH kind of hold this was:
    # runqueue wait means the machine descheduled us, on-CPU means a coroutine
    # never yielded, and neither means the thread was asleep on a lock.
    parts: list[str] = []
    if stall.on_cpu_ms is not None and stall.runq_wait_ms is not None:
        parts.append(f"on_cpu={stall.on_cpu_ms:.3f}")
        parts.append(f"runq_wait={stall.runq_wait_ms:.3f}")
        if stall.window_s is not None:
            parts.append(f"window={stall.window_s * 1000:.3f}")
    # Sample shape rides here rather than in `count` because it must survive a
    # host with no `/proc`, where the scheduler split above is absent entirely.
    if stall.first_sample_s is not None and stall.last_sample_s is not None:
        parts.append(f"first_sample={stall.first_sample_s * 1000:.3f}")
        parts.append(f"last_sample={stall.last_sample_s * 1000:.3f}")
    if stall.throttled_count is not None and stall.throttled_ms is not None:
        parts.append(f"throttled={stall.throttled_count}")
        parts.append(f"throttled_ms={stall.throttled_ms:.3f}")
    if stall.syscalls is not None:
        parts.append(f"syscalls={stall.syscalls}")
    phase_ms = ",".join(parts) if parts else None
    emit_event(
        "event_loop.stalled",
        severity=logging.WARNING,
        component="runtime",
        operation="event_loop",
        outcome="degraded",
        duration_ms=stall.seconds * 1000,
        count=stall.samples,
        rate_limited=True,
        rate_limit_escalation=True,
        stalled_in=stall.location,
        phase_ms=phase_ms,
        monotonic_ns=stall.started_monotonic_ns,
        **_who(loop),
    )


@asynccontextmanager
async def watch_event_loop_stalls(
    *,
    threshold_s: float = 1.0,
    poll_s: float = 0.25,
    on_stall: Callable[[Stall], None] | None = None,
    beacon: LoopBeacon | None = None,
    watched: WatchedLoop | None = None,
) -> AsyncGenerator[None]:
    """Watch the running loop for the duration of the block.

    The default threshold is well under the client's 3 s `connectionLossTimer`,
    so a stall long enough to drop a call is always reported before the browser
    reacts to it — the point of the exercise is to have the attribution in hand
    when the offline banner appears, not after.

    `beacon` publishes the same heartbeat to the supervisor's out-of-process
    stall dumper (`therapy.observability.stall_dump`), the one observer a GIL
    held by native code cannot blind. `watched` names a worker's loop on what
    this reports; `on_stall`, when given, replaces that report.
    """
    import asyncio

    watcher = _StallWatcher(
        loop_thread_id=threading.get_ident(),
        threshold_s=threshold_s,
        poll_s=poll_s,
        on_stall=on_stall or partial(_publish, loop=watched),
        # Taken here because here is the loop's own thread; the watcher runs on
        # another one and cannot ask for it on its own behalf.
        loop_native_id=threading.get_native_id(),
    )

    async def heartbeat() -> None:
        beats = 0
        while True:
            # One reading per beat, shared: it is what joins this watcher's
            # reports to the supervisor's dumps of the same stall.
            now_ns = time.monotonic_ns()
            watcher.beat(now_ns)
            if beacon is not None:
                beacon.beat(now_ns)
            beats += 1
            if beats % _LIVENESS_EVERY_BEATS == 0:
                # Periodic loop-side liveness with the open-descriptor count.
                # A wedged loop stops these too, so the LAST one before a
                # silence says whether descriptors were exhausted (the
                # "socket hang up with a live process" signature) or the count
                # was ordinary and something else held the loop.
                emit_loop_liveness(watcher.fd_count, watched)
            await asyncio.sleep(poll_s / 2)

    watcher.start()
    beating = asyncio.create_task(heartbeat())
    try:
        yield
    finally:
        beating.cancel()
        watcher.stop()
        watcher.join(timeout=poll_s * 4)


async def publish_loop_heartbeat(beacon: LoopBeacon, interval_s: float) -> None:
    """Beat into the supervisor's channel without the in-process watcher.

    For a server whose stall watch is off (telemetry disabled): the supervisor
    dumps whatever the telemetry state, so it needs the beat regardless. Runs
    until cancelled.
    """
    import asyncio

    while True:
        beacon.beat(time.monotonic_ns())
        await asyncio.sleep(interval_s)


_STDLIB_SELECT = select.select


class SeamStallWatcher(threading.Thread):
    """Watches the loop over a heartbeat fd and reports a stall on timeout.

    A dedicated thread blocks in `select` over a self-pipe read end. The loop's
    heartbeat task writes a byte on a fixed cadence; when the select times out
    without a byte having arrived, the loop did not run — it is held. The thread
    needs no GIL to observe this, which is why it is safe where an `faulthandler`
    SIGALRM sampler is not: a sampler can segfault a C-extension init under load,
    and is therefore unusable on a voice lane that synthesises per frame.
    """

    def __init__(
        self,
        *,
        blame: str,
        timeout_s: float,
        threshold_s: float,
        read_fd: int,
        on_stall: Callable[[Stall], None],
    ) -> None:
        super().__init__(name="therapy-seam-stall-watch", daemon=True)
        self._blame = blame
        self._timeout_s = timeout_s
        self._threshold_s = threshold_s
        self._read_fd = read_fd
        self._on_stall = on_stall
        self._stopped = threading.Event()
        self._started_at: float | None = None
        # `wake_r` is public on purpose: the stall-watcher unit tests drive
        # `run` with a scripted `select` and must name the wake fd as readable.
        self.wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_w, False)

    def start(self) -> None:
        """Anchor the stall clock before yielding to a potentially starved thread."""
        self._started_at = clock.now()
        super().start()

    def stop(self) -> None:
        """Request the watching thread to exit and wake it out of select."""
        self._stopped.set()
        try:
            os.write(self._wake_w, b"\x00")
        except BlockingIOError:
            pass

    def close(self) -> None:
        """Close the wake fds after the thread has joined."""
        os.close(self.wake_r)
        os.close(self._wake_w)

    def run(self) -> None:
        # Detect a hold by the MEASURED silence since the last heartbeat read,
        # gated on `threshold_s` — not by counting timed-out `select` windows.
        # Two properties ride on measuring the gap rather than counting windows:
        #
        #  1. No cry-wolf. An `asyncio.sleep(beat_interval_s)` resume can land
        #     ~300 ms late on this host (see the idle-latency pin in the test
        #     suite), so a single — even two — timed-out select trips on a live
        #     but briefly jittery loop. A gap measurement with a threshold clear
        #     of that jitter tail does not.
        #  2. No GIL blindness. A C extension that holds the GIL without
        #     releasing starves this thread of Python for the whole hold, so it
        #     gets the GIL back only once the hold ends. A *consecutive*-timeout
        #     counter then needs a second empty window the resumed heartbeats
        #     deny it — it goes silent on the very on-loop C-call stall this
        #     gate exists to catch. The gap is already the whole hold after one
        #     post-hold step, so measuring it still reports that stall.
        stalled = False
        last_beat = self._started_at if self._started_at is not None else clock.now()
        selector: selectors.BaseSelector | None = None
        if select.select is _STDLIB_SELECT:
            selector = selectors.DefaultSelector()
            selector.register(self._read_fd, selectors.EVENT_READ)
            selector.register(self.wake_r, selectors.EVENT_READ)
        try:
            while True:
                if self._stopped.is_set():
                    # Stop is requested at the loop top, not only via the wake byte:
                    # a thread starved of a CPU slice across the whole hold can be
                    # descheduled right at the loop boundary, observe `_stopped`,
                    # and return before any over-threshold silence ever reaches a
                    # report branch — a silent miss under load. Report the pending
                    # span on the first slice that can, then exit. Mirrors the tail
                    # safeguard `_StallWatcher.run` keeps over its samples.
                    elapsed = clock.now() - last_beat
                    if stalled or elapsed > self._threshold_s:
                        self._report(elapsed)
                    return
                if selector is not None:
                    readable = [
                        key.fd for key, _ in selector.select(timeout=self._timeout_s)
                    ]
                else:
                    readable, _, _ = select.select(
                        [self._read_fd, self.wake_r], [], [], self._timeout_s
                    )
                now = clock.now()
                elapsed = now - last_beat
                if self.wake_r in readable:
                    # Stop requested: report the still-open stall now, then exit.
                    if stalled or elapsed > self._threshold_s:
                        self._report(elapsed)
                    return
                if self._read_fd in readable:
                    # A heartbeat closed the gap; if it had crossed the threshold
                    # this read is the recovery point — emit once, then re-stamp
                    # from this read so the next gap is measured heartbeat to
                    # heartbeat. Drain the backlog so a full select afterwards is
                    # measured from a clean pipe.
                    #
                    # The `or elapsed` arm closes a GIL-hold gap: a C call that
                    # never releases the GIL starves this thread of Python for the
                    # whole hold, so its first post-hold step often lands on a byte
                    # that was already in the pipe when the hold began (the prime
                    # byte, or a last beat written just before it). That byte would
                    # read as a fresh beat from a live loop and hide a real hold;
                    # `elapsed` still carries the full silence, so report on it.
                    if stalled or elapsed > self._threshold_s:
                        self._report(elapsed)
                    stalled = False
                    os.read(self._read_fd, 1024)
                    last_beat = now
                    continue
                # No heartbeat this window. Flag a stall once the actual silence,
                # not a single timed-out select, crosses the threshold.
                if not stalled and elapsed > self._threshold_s:
                    stalled = True
        finally:
            if selector is not None:
                selector.close()

    def _report(self, seconds: float) -> None:
        # The sink runs inside this daemon thread; if it raises, the thread
        # dies silently and the watchdog goes blind. Surface it instead.
        try:
            self._on_stall(Stall(seconds=seconds, location=self._blame, samples=1))
        except Exception:
            logging.exception(
                "seam stall watcher's on_stall sink raised; the watchdog is "
                "now blind to loop holds for the rest of this seam"
            )


@asynccontextmanager
async def watch_loop_around_seam(
    *,
    blame: str,
    timeout_s: float = 0.2,
    beat_interval_s: float = 0.01,
    threshold_s: float = 0.4,
    on_stall: Callable[[Stall], None] = _publish,
) -> AsyncGenerator[None]:
    """Arm a heartbeat-fd responsiveness gate for the duration of the block.

    The loop that enters this context is held accountable for staying alive:
    a heartbeat task stamps a self-pipe every `beat_interval_s` and a daemon
    thread watching that pipe from outside the loop reports a stall — with
    `stalled_in` set to `blame` — the moment the silence since the last
    heartbeat crosses `threshold_s`. That is the one signal a watching thread
    cannot miss: the loop wrote nothing because the loop did not run.

    The stall is decided by the measured gap, not by a timed-out `select`, so
    `threshold_s` and `timeout_s` are independent dials: `timeout_s` is how
    often the pipe is re-checked, `threshold_s` is how long a silence has to be
    before it counts as a hold. That keeps the gate silent under asyncio
    wake-up jitter and still loud under a C call that holds the GIL (see
    `SeamStallWatcher.run`).

    Reuses `_publish`, so the `event_loop.stalled` it emits is byte-identical
    to the sampled watcher (same `stalled_in`, `duration_ms`, `rate_limited`).

    Args:
        blame: The `stalled_in` value to name the stall; must equal the seam's
            identity exactly so the e2e gate can prefix-select it.
        timeout_s: How often the watching thread re-checks the heartbeat pipe.
            Short, but it no longer keys the stall decision — that is
            `threshold_s`.
        beat_interval_s: Heartbeat cadence the loop writes the self-pipe on.
        threshold_s: Minimum heartbeat silence that qualifies as a stall.
            Decoupled from `timeout_s`: set clear of the host's worst observed
            asyncio wake-up jitter (the gate would cry wolf below it) and well
            under every block the gate is built to catch.
        on_stall: Sink for the `Stall`; defaults to `_publish`.

    Yields:
        None.
    """
    # The pipe must never go quiet between beats on a healthy loop, or the gate
    # reports false stalls. The heartbeat has to be strictly faster than the
    # timeout window it is accountable to.
    assert beat_interval_s < timeout_s, (
        f"heartbeat interval {beat_interval_s}s must be shorter than the "
        f"stall timeout {timeout_s}s; otherwise a healthy loop goes quiet "
        "between beats and the gate false-positives"
    )
    # The stall threshold must clear one select window, so a single timed-out
    # poll on a briefly-jittery live loop can never by itself declare a stall.
    assert threshold_s > timeout_s, (
        f"stall threshold {threshold_s}s must exceed the poll window "
        f"{timeout_s}s; otherwise a single empty select false-positives"
    )
    import asyncio

    read_fd, write_fd = os.pipe()
    # Non-blocking write: a stalled loop would otherwise block our heartbeat on
    # a full pipe and stall the very loop we are guarding.
    os.set_blocking(write_fd, False)

    watcher = SeamStallWatcher(
        blame=blame,
        timeout_s=timeout_s,
        threshold_s=threshold_s,
        read_fd=read_fd,
        on_stall=on_stall,
    )

    async def heartbeat() -> None:
        while True:
            try:
                os.write(write_fd, b"\x00")
            except BlockingIOError:
                pass
            await asyncio.sleep(beat_interval_s)

    # Prime the pipe so the first select has a heartbeat already present; the
    # watcher thread can otherwise start and time out before the loop's first
    # write lands, reporting a stall for a loop that was never held.
    os.write(write_fd, b"\x00")
    watcher.start()
    beating = asyncio.create_task(heartbeat())
    try:
        yield
    finally:
        beating.cancel()
        watcher.stop()
        # Join without a deadline, then close the wake fds only after the
        # watcher thread has actually exited; a live thread reading the wake fd
        # while the context closes it would read a closed fd on the next select.
        watcher.join()
        os.close(read_fd)
        os.close(write_fd)
        watcher.close()
