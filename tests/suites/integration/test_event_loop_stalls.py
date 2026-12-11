"""The loop stalls for ~4 s and nothing records what stalled it.

Sixteen `watchdog.probe.failed` events, two of them at `duration_ms` 3845 and
4342. A stall that long outlives the client's 3 s `connectionLossTimer`, so the
browser sees `disconnected` and raises the offline banner — and the client made that
banner permanent. This is the mechanism that turns a transient server hiccup
into a dead session, which is why it is filed as the trigger behind the offline-banner
reports rather than as a separate complaint.

`therapy_event_loop_lag_seconds` already measures *that* the loop stalled. What
went undiagnosed for a whole field test is *what* stalled it, and no amount of
lag histogram answers that: by the time the monitor wakes up to record the
number, the frame that blocked it has already returned. The attribution has to
be sampled from outside the loop, while it is still stuck.

Every test here is a pin, not a reproduction. The blocking-decode one keeps a
hazard already mitigated (`_transcribe_utterance`, field test 2026-07-10) from
drifting back onto the loop; the attribution ones hold the watchdog that samples
the stalled stack from outside the loop and names the owning frame. Each goes red
only if its guard regresses, never as a standing failure.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import os
import resource
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

from tests.utils.type_contracts import MetricCall
from therapy.observability.capture import start_capture
from therapy.observability.config import ObservabilityConfig
from therapy.observability.interactions import JsonValue, require_json_object
from therapy.observability.stalls import Stall
from therapy.observability.telemetry import TelemetryState

pytestmark = pytest.mark.integration


@pytest.fixture
def observed(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[MetricCall], list[tuple[str, dict[str, object]]]]:
    """Everything the stall would have to show up in, if it showed up at all."""
    metrics: list[MetricCall] = []
    events: list[tuple[str, dict[str, object]]] = []

    def record(
        name: str, value: float, attributes: dict[str, str] | None = None
    ) -> None:
        metrics.append((name, value, attributes or {}))

    def emit(event_name: str, **fields: object) -> None:
        events.append((event_name, fields))

    monkeypatch.setattr("therapy.observability.telemetry.record_metric", record)
    monkeypatch.setattr("therapy.observability.logging.emit_event", emit)
    return metrics, events


def _spin(seconds: float) -> None:
    """Block this thread without sleeping.

    Used by the stall-generation tests, which need the loop genuinely held.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        pass


def _decode_worker(seconds: float) -> None:
    """Stand in for `_transcribe_utterance`'s off-loop decode.

    The real decode runs in `to_thread` and is C (faster-whisper → ctranslate2):
    probed 2026-08-20, the probe thread's pure-Python ticker advanced ~0.63 ticks/
    ms across a 1.53s transcribe, so the GIL is free for the duration. A pure-
    Python `_spin` here holds the GIL instead and, under contention, starves the
    heartbeat's 10ms wakeup (measured 0.176 vs 0.094 worst-latency for the same
    block) — a false "decode blocked the loop" reading on a loaded gate. `time.
    sleep` is the faithful model: blocked C work that releases the GIL like the
    real decode, and moving the decode back ON the loop would still block it for
    the full 0.4s and red the assert.
    """
    time.sleep(seconds)


def _block_loop_for_rate_limit_escalation(seconds: float) -> None:
    """Block the calling loop while leaving the watcher thread runnable."""
    time.sleep(seconds)


def _logged_stalls(stream: io.StringIO) -> list[dict[str, JsonValue]]:
    records = [
        require_json_object(json.loads(line), "test.event_loop.stalled")
        for line in stream.getvalue().splitlines()
    ]
    return [
        record for record in records if record.get("event.name") == "event_loop.stalled"
    ]


async def _wait_for_logged_stalls(
    stream: io.StringIO,
    expected: int,
    *,
    timeout_s: float = 3.0,
) -> list[dict[str, JsonValue]]:
    """Poll captured records until the expected count or a monotonic deadline."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while True:
        records = _logged_stalls(stream)
        if len(records) >= expected or loop.time() >= deadline:
            return records
        await asyncio.sleep(0.01)


def test_a_blocking_decode_does_not_stall_the_event_loop() -> None:
    """The mitigation that already exists, pinned so it cannot quietly regress.

    `_transcribe_utterance` is off the loop because consuming the segment
    generator on it starved WebRTC keepalives and dropped a call mid-turn. The
    thing that made that expensive to find is that the loop looks fine right
    up until it does not, so this measures the loop's own responsiveness while
    blocking work runs, rather than trusting the call graph.
    """

    async def scenario() -> float:
        worst = 0.0

        async def heartbeat() -> None:
            nonlocal worst
            while True:
                before = time.monotonic()
                await asyncio.sleep(0.01)
                worst = max(worst, time.monotonic() - before - 0.01)

        beat = asyncio.create_task(heartbeat())
        # The off-loop decode is C and GIL-free (`_transcribe_utterance` →
        # ctranslate2), so the worker stands in for that GIL behaviour; see
        # `_decode_worker` for measurement and why `_spin` would false-red here.
        # 2 s of blocking work keeps a real on-loop decode >=4x above the bound;
        # gate co-load noise reached ~0.38 s on this host (VERIFICATION.md, 2026-08-21).
        await asyncio.to_thread(_decode_worker, 2.0)
        beat.cancel()
        return worst

    worst_delay = asyncio.run(scenario())

    assert worst_delay < 0.5, (
        f"the loop was unresponsive for {worst_delay:.3f}s while blocking work "
        "ran in a worker thread; something is back on the loop"
    )


def _stall_the_loop_under_observation() -> None:
    """Block the running loop long enough that any watcher must have noticed."""

    async def scenario() -> None:
        from therapy.observability.stalls import watch_event_loop_stalls

        async with watch_event_loop_stalls(threshold_s=0.05, poll_s=0.01):
            await asyncio.sleep(0.05)
            # 0.5s starved the sampler: `_spin` is pure-Python, so the watcher
            # daemon thread only wins the GIL in 5ms slices, and on a loaded
            # host it can lose every slice across the whole window (m19/m20/m29
            # reds: zero events, zero metrics = zero polls landed). A 2s window
            # shrinks that loss probability superlinearly at ~1.5s suite cost.
            _spin(2.0)
            await asyncio.sleep(0.05)

    asyncio.run(scenario())


def _stall_the_loop_around_the_launch_seam(
    on_stall: Callable[[Stall], None],
) -> None:
    """Arm the seam watcher, then hold the loop inside the seam it guards."""

    async def scenario() -> None:
        from therapy.observability.logging import emit_event
        from therapy.observability.stalls import watch_loop_around_seam

        async with watch_loop_around_seam(
            blame="runtime._default_pipeline_runner",
            timeout_s=0.05,
            beat_interval_s=0.01,
            on_stall=on_stall,
        ):
            emit_event(
                "voice.pipeline_launch_started",
                component="voice",
                operation="launch",
                outcome="started",
            )
            await asyncio.sleep(0.05)
            _spin(0.5)
            emit_event(
                "voice.pipeline_launched",
                component="voice",
                operation="launch",
                outcome="done",
            )

    asyncio.run(scenario())


def test_the_launch_seam_watcher_reds_on_a_loop_block() -> None:
    """A pin: the fd/select seam gate carries the launch-path stall it guards.

    The global sampled watcher cannot catch a loop held on the launch path
    (GIL starvation under the sampler, REFUTED 2026-08-19), so a regression
    back to an on-loop launch would go green on it. This exercises the dedicated
    heartbeat-fd watcher directly with a test-local sink (never the module
    `_publish`, whose global event sink a late watcher thread of a neighbouring
    test could leak into) and proves it names the seam exactly.
    """
    stalls: list[Stall] = []
    _stall_the_loop_around_the_launch_seam(stalls.append)

    # The seam watcher emits an exact `stalled_in` (no `:line` suffix) with
    # `samples=1`, which the sampled global watcher never produces — it appends
    # `:line` and counts samples it took. Matching exactly keeps this pin from
    # false-greening on a global sampler that happened to be armed.
    assert stalls, (
        "the loop was held half a second inside the seam and no stall was recorded"
    )
    assert stalls[0].location == "runtime._default_pipeline_runner", (
        f"stall blamed on {stalls[0].location!r}, not runtime._default_pipeline_runner"
    )
    assert stalls[0].samples == 1, (
        f"the seam stall carried {stalls[0].samples} samples, not 1"
    )
    # One sustained hold is one stall, not a storm: the watcher accumulates the
    # held span and emits once on recovery.
    assert len(stalls) == 1, (
        f"a single {0.5}s hold inside the seam produced {len(stalls)} stall "
        "records; the watcher must report once on recovery, not per select "
        f"timeout. records: {[s.location for s in stalls]}"
    )
    # `seconds` is the accumulated hold, not the fixed threshold — the e2e gate
    # reads `duration_ms` as "how long it held the loop". A single 0.05s select
    # window is the threshold; ~0.4s proves accumulation over the threshold.
    assert stalls[0].seconds > 0.3, (
        f"the seam stall reported {stalls[0].seconds}s but the loop was held "
        "~0.5s; the held span must be accumulated, not the threshold"
    )


class _FakeClock:
    """A `clock` stand-in whose readings are scripted, not monotonic-time-read."""

    def __init__(self, *, start: float) -> None:
        self._t = start

    def now(self) -> float:
        return self._t

    def measure(self, since: float) -> float | None:
        elapsed = self._t - since
        return None if elapsed < 0.0 else elapsed

    def advance(self, seconds: float) -> None:
        self._t += seconds


def test_the_seam_watcher_reports_a_hold_caught_while_a_stale_byte_was_in_the_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pin: a C-GIL hold with a leftover byte in the pipe is still reported.

    The readable branch re-stamps `last_beat` for every heartbeat it drains, so
    a byte that was already in the pipe when a hold began (the prime byte, or a
    last beat written just before the hold) reads as *fresh* and hides the hold.
    But if the hold outlasts the stall threshold, `elapsed` is the full silence
    even when the recovering step lands on that stale byte — the hold has to be
    reported on it, not swallowed by the drain-and-restamp. This never used to
    be exercised (every real holder is `_spin`/`time.sleep`, which also free the
    GIL so the thread drains bytes while it is still held); the C-extension
    continuous-GIL-hold case only yields its one post-hold step here.
    """
    from therapy.observability import stalls as stalls_module
    from therapy.observability.stalls import SeamStallWatcher

    reported: list[Stall] = []
    read_fd, write_fd = os.pipe()
    watcher = SeamStallWatcher(
        blame="runtime._default_pipeline_runner",
        timeout_s=0.05,
        threshold_s=0.4,
        read_fd=read_fd,
        on_stall=reported.append,
    )
    # The hold is modelled with a scripted clock, not a wall-clock sleep: the
    # thread is never started, and `run` is driven synchronously below. A byte
    # already in the pipe stands in for the leftover beat the GIL-starved thread
    # finds at its first post-hold step. `os.set_blocking(write_fd, False)` is
    # irrelevant here because the write happens before any select; the write fd
    # is closed so `run` cannot block on it.
    fake = _FakeClock(start=10.0)
    monkeypatch.setattr(stalls_module, "clock", fake)
    os.write(write_fd, b"\x00")  # the stale byte, sat waiting through the hold

    first_call = True

    def scripted_select(
        _read: list[int], _wake: list[int], _err: list[int], _timeout: float
    ) -> tuple[list[int], list[int], list[int]]:
        # The thread stamps `last_beat` at its healthy pre-hold clock before the
        # first select. Advancing the clock inside the select models the 0.5s
        # C-GIL hold passing while the thread was blocked (and GIL-starved), so
        # the storing step sees `elapsed == hold`. First iteration: the stale
        # byte is readable, so a fresh-beat drain would reset `last_beat` and
        # swallow the hold. Second: wake -> exit.
        nonlocal first_call
        if first_call:
            first_call = False
            fake.advance(0.5)  # the C-GIL hold: 0.5s the thread could not see
            return [read_fd], [], []
        return [watcher.wake_r], [], []

    monkeypatch.setattr(stalls_module.select, "select", scripted_select)
    watcher.start()
    watcher.join(timeout=5)
    os.close(read_fd)
    os.close(write_fd)

    assert reported, (
        "a 0.5s hold hid behind a stale pipe byte and no stall was recorded; "
        "the readable branch must report on `elapsed` even when it thinks the "
        "byte is a fresh beat"
    )
    assert reported[0].seconds > 0.4, (
        f"the hold reported {reported[0].seconds}s, not the ~0.5s the scripted "
        "clock put between the last beat and recovery"
    )


def test_the_launch_seam_watcher_never_cries_wolf_on_a_responsive_loop() -> None:
    """A pin: the seam gate is silent on a loop that never held.

    A watch that cries wolf is worse than no watch — a busy-but-healthy loop
    producing `event_loop.stalled` sends the next investigation somewhere false.
    This arms the same fd/select watcher with a test-local sink and runs a
    responsive loop for the same window the block test uses, asserting nothing
    was reported. The local sink makes the test order-independent.
    """
    stalls: list[Stall] = []

    async def scenario() -> None:
        from therapy.observability.stalls import watch_loop_around_seam

        async with watch_loop_around_seam(
            blame="runtime._default_pipeline_runner",
            timeout_s=0.05,
            beat_interval_s=0.01,
            on_stall=stalls.append,
        ):
            for _ in range(60):
                await asyncio.sleep(0.01)

    asyncio.run(scenario())

    assert not stalls, (
        f"a responsive loop was reported as stalled by the seam watcher: "
        f"{[s.location for s in stalls]}"
    )


def _on_loop_load_blocks_the_seam(on_stall: Callable[[Stall], None]) -> None:
    """Hold the loop inside the seam the way the G-14 mutation would.

    The G-14 mutation for AC-13 reverts the launch to the pre-fix on-loop path:
    `run_bot = _load_run_bot()` plus an inline block in the coroutine, running
    the import on the very loop the connection is negotiated on. This helper
    reproduces exactly that hold against the synthetic seam, so it can prove the
    gate reddens the moment a launch ever goes back on-loop — without needing
    the real pipeline or a real browser.
    """

    async def scenario() -> None:
        from therapy.observability.stalls import watch_loop_around_seam

        async with watch_loop_around_seam(
            blame="runtime._default_pipeline_runner",
            timeout_s=0.2,
            beat_interval_s=0.01,
            on_stall=on_stall,
        ):
            # The mutation's mechanism: the loop is held for ~2s with no
            # heartbeat task able to run. No worker thread.
            time.sleep(2.0)

    asyncio.run(scenario())


def test_seam_watcher_reports_hold_when_thread_starts_after_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A watcher thread starved until stop() must measure from start(), not run()."""
    from therapy.observability import stalls as stalls_module
    from therapy.observability.stalls import SeamStallWatcher

    reported: list[Stall] = []
    read_fd, write_fd = os.pipe()
    watcher = SeamStallWatcher(
        blame="runtime._default_pipeline_runner",
        timeout_s=0.05,
        threshold_s=0.4,
        read_fd=read_fd,
        on_stall=reported.append,
    )

    def _no_spawn(_thread: threading.Thread) -> None:
        return None

    try:
        fake = _FakeClock(start=10.0)
        monkeypatch.setattr(stalls_module, "clock", fake)
        monkeypatch.setattr(threading.Thread, "start", _no_spawn)
        watcher.start()
        fake.advance(0.6)
        watcher.stop()
        watcher.run()
    finally:
        watcher.close()
        os.close(read_fd)
        os.close(write_fd)

    assert len(reported) == 1
    assert reported[0].location == "runtime._default_pipeline_runner"
    assert math.isclose(reported[0].seconds, 0.6)


def test_seam_watcher_works_above_fd_setsize() -> None:
    """SeamStallWatcher must not fail with ValueError when pipe fds exceed 1023."""
    from therapy.observability.stalls import SeamStallWatcher

    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft <= 1060:
        pytest.skip("RLIMIT_NOFILE too low for high-fd test")
    raw_r, write_fd = os.pipe()
    high_r = os.dup2(raw_r, 1052)
    os.close(raw_r)
    reported: list[Stall] = []
    watcher = SeamStallWatcher(
        blame="runtime._default_pipeline_runner",
        timeout_s=0.05,
        threshold_s=0.15,
        read_fd=high_r,
        on_stall=reported.append,
    )
    try:
        watcher.start()
        time.sleep(0.25)
        watcher.stop()
        watcher.join(timeout=5)
    finally:
        watcher.close()
        os.close(high_r)
        os.close(write_fd)

    assert len(reported) == 1
    assert reported[0].location == "runtime._default_pipeline_runner"


def test_the_seam_gate_reds_for_the_mutation_that_fix_prevented() -> None:
    """The red G-14 proves the fix restores a genuinely blocking guard.

    Before the fix, the launch ran on the loop and held it for the whole import
    (measured 3.6-17.2s under the per-module lock contention). The seam gate
    must red on that exact on-loop hold. This is the mutation-proof: it holds
    the loop inside the armed seam the way the mutation does and asserts the
    gate blames `runtime._default_pipeline_runner` with a single accumulated
    stall. Test-local sink, so it is order-independent.
    Kept in-tree because it is the gate's red — rerun it, mutate `runtime.py`
    back to on-loop, and it still reds; restore the fix and it stays the proof
    of what the fix was for.
    """
    stalls: list[Stall] = []
    _on_loop_load_blocks_the_seam(stalls.append)

    assert stalls, (
        "the on-loop launch hold (G-14 mechanism) was not blamed on "
        "runtime._default_pipeline_runner"
    )
    assert stalls[0].location == "runtime._default_pipeline_runner", (
        f"stall blamed on {stalls[0].location!r}"
    )
    assert stalls[0].samples == 1, f"the seam stall carried {stalls[0].samples} samples"
    assert stalls[0].seconds > 1.0, (
        f"the seam reported {stalls[0].seconds}s for a ~2s hold; the held span "
        "must be accumulated, not the 200ms threshold"
    )


def test_the_watchdog_records_the_stalling_operation(
    observed: tuple[list[MetricCall], list[tuple[str, dict[str, object]]]],
) -> None:
    """A pin: a stall names the operation that caused it, not just its length.

    `therapy_event_loop_lag_seconds` says the loop was late. It cannot say what
    made it late, because by the time the monitor coroutine is scheduled again
    the frame that blocked it has already returned. The attribution has to be
    sampled from another thread while the loop is still stuck — and the answer
    has to be a function in this repo, not the syscall it happened to end in.
    """
    metrics, events = observed

    _stall_the_loop_under_observation()

    named = [
        (name, fields)
        for name, fields in events
        if "_spin" in str(fields.get("stalled_in", ""))
    ]
    assert named, (
        "the loop was blocked for half a second and nothing named the function "
        f"that blocked it. events: {[name for name, _ in events]}, "
        f"metrics: {sorted({name for name, _, _ in metrics})}"
    )


def test_attribution_names_this_repo_not_the_sleep_it_ended_in() -> None:
    """Every stall bottoms out in a syscall, so the deepest frame is worthless.

    A report of `selectors.select:452` is true of every stall this process will
    ever have and points at nothing anyone can change. The frame worth naming
    is the deepest one that belongs to us.
    """
    from therapy.observability.stalls import owned_location

    stack = [
        ("/app/.venv/lib/python3.13/site-packages/uvicorn/server.py", 68, "run"),
        (
            "/app/src/therapy/integrations/pipecat/pipeline.py",
            520,
            "_transcribe_utterance",
        ),
        (
            "/app/.venv/lib/python3.13/site-packages/faster_whisper/transcribe.py",
            1204,
            "decode",
        ),
        ("/usr/lib/python3.13/selectors.py", 452, "select"),
    ]

    assert owned_location(stack) == "pipeline._transcribe_utterance:520"


def test_attribution_falls_back_rather_than_reporting_nothing() -> None:
    """A stall with none of our frames in it is a finding, not a non-event.

    Third-party code can hold the loop on its own — a model load, a DNS
    resolver, a C extension that never yields. Reporting "unknown" there would
    hide the one stall we did not already suspect, so the deepest frame is
    named even when it is not ours. Only a stack we could not sample at all is
    genuinely unknown.
    """
    from therapy.observability.stalls import owned_location

    vendored = [
        ("/app/.venv/lib/python3.13/site-packages/uvicorn/server.py", 68, "run"),
        ("/app/.venv/lib/python3.13/site-packages/ctranslate2/model.py", 88, "decode"),
    ]

    assert owned_location(vendored) == "model.decode:88"
    assert owned_location([]) == "unknown"


def test_a_stall_below_the_launcher_is_not_blamed_on_the_launcher() -> None:
    """The fallback above never fires in production, and this is why.

    `python -m therapy.server` runs the loop from inside `main`, so
    `__main__.main:66` — the `uvicorn.run(...)` call — is on the loop thread's
    stack for the entire life of the process. It is one of ours by path, so
    `owned` is never empty and the deepest-frame fallback is unreachable code:
    every stall with no *other* frame of ours in it reports as the launcher.
    That is what the field log said — `stalled_in="__main__.main:66"` — and it
    named the line that starts the server rather than the C extension that was
    holding the loop, which is the one thing the report existed to tell us.

    The bootstrap frames are structural, not culprits: nobody can act on "the
    server was running". A stall underneath them belongs to whatever is
    underneath them.
    """
    from therapy.observability.stalls import owned_location

    stalled_under_the_launcher = [
        ("/app/src/therapy/server/__main__.py", 66, "main"),
        ("/app/.venv/lib/python3.13/site-packages/uvicorn/server.py", 68, "run"),
        (
            "/app/.venv/lib/python3.13/site-packages/aiortc/rtcsctptransport.py",
            1571,
            "_run",
        ),
        ("/app/.venv/lib/python3.13/site-packages/ctranslate2/model.py", 88, "decode"),
    ]

    assert owned_location(stalled_under_the_launcher) == "model.decode:88"


def test_the_launcher_is_only_ignored_when_something_else_can_be_blamed() -> None:
    """The inverse: ignoring the bootstrap must not turn a stall into silence.

    Suppressing a frame is one line away from suppressing the only frame there
    was. If the launcher is genuinely all we sampled, saying so beats saying
    nothing — the report still has to point somewhere.
    """
    from therapy.observability.stalls import owned_location

    only_the_launcher = [("/app/src/therapy/server/__main__.py", 66, "main")]

    assert owned_location(only_the_launcher) == "__main__.main:66"


def test_a_responsive_loop_is_never_reported_as_stalled(
    observed: tuple[list[MetricCall], list[tuple[str, dict[str, object]]]],
) -> None:
    """The inverse: a watch that cries wolf is worse than no watch.

    A stall report will be read as "this is why the call dropped", so a
    busy-but-healthy loop producing them sends the next investigation somewhere
    false — which is how this cost a field test in the first place.

    The threshold here is the shipped one (`stall_threshold_ms=1000`), and that
    is load-bearing rather than incidental. This test used to run at 200 ms and
    went red, and the watch turned out to be telling the truth: on a loop doing
    nothing but `asyncio.sleep`, the delay between a callback becoming ready and
    running in this container has a p999 of 142.75 ms and a measured maximum of
    298.46 ms over 70,047 samples, and it crossed 200 ms twenty times — about
    one poll in 3500, which at thirty polls a run is a red here roughly once in
    a hundred and twenty. That is idle-vCPU wake-up latency under a nested
    hypervisor, not contention: putting eight spinning processes inside the
    container takes the p999 to 10.98 ms, a fourteen-fold *improvement*. So a
    200 ms budget was asserting that this host can schedule promptly when idle,
    which is both untrue and not what the test is for.

    1000 ms was never crossed in those 70,047 samples, which bounds this test's
    own false-red rate below roughly one run in eight hundred — a bound, not a
    zero, because the distribution is plainly heavy-tailed rather than capped.

    `poll_s` stays finer than the shipped 250 ms so that lengthening the run to
    clear the bigger threshold does not cost the watcher its chances to report
    falsely: thirty polls over 1.5 s, the same thirty the 200 ms version got.
    """
    _, events = observed

    async def scenario() -> None:
        from therapy.observability.stalls import watch_event_loop_stalls

        async with watch_event_loop_stalls(threshold_s=1.0, poll_s=0.05):
            for _ in range(150):
                await asyncio.sleep(0.01)

    asyncio.run(scenario())

    stalls = [name for name, _ in events if name == "event_loop.stalled"]
    assert not stalls, f"a responsive loop was reported as stalled: {stalls}"


def test_the_configured_floor_reaches_the_watch_the_server_actually_starts(
    observed: tuple[list[MetricCall], list[tuple[str, dict[str, object]]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sub-second stall is recorded when the deployment asks for one.

    The dial is worthless if only the watcher knows about it. `start_capture` is
    what the server runs, and it built its watch with no arguments at all, so a
    configured floor would have parsed cleanly, validated cleanly, and changed
    nothing — the failure mode a config test cannot see. This goes through the
    real call site.

    Observation window (G-17): opens when `start_capture` returns and closes
    after the spin plus enough poll intervals for the watcher to see the loop
    recover, which is when it reports. A 300ms block against a 100ms floor is
    three times the floor, so the report does not depend on the boundary.

    The enabled-telemetry state is a real precondition, not scaffolding:
    `start_capture` starts the watch only when telemetry is on, so a deployment
    with `THERAPY_OTEL_ENABLED=0` has no stall attribution at all. The dev `.env`
    sets it to 1 and the E2E servers inherit that, which is why the lane has
    stall records to read.
    """
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    monkeypatch.setenv("THERAPY_STALL_THRESHOLD_MS", "100")
    monkeypatch.setenv("THERAPY_STALL_POLL_MS", "20")
    monkeypatch.setattr(
        "therapy.observability.telemetry.state",
        lambda: TelemetryState(enabled=True),
    )
    _, events = observed

    async def scenario() -> None:
        config = ObservabilityConfig.from_env()
        assert config.stall_threshold_ms == 100, "the config did not take"
        runtime = await start_capture(config, build_version="test")
        try:
            await asyncio.sleep(0.1)  # let the heartbeat establish a baseline
            # Block the loop for 300ms while leaving the sampler thread runnable under CI coverage.
            _block_loop_for_rate_limit_escalation(0.3)
            # Not a wait for a duration: the watcher reports on the first poll
            # that finds the loop beating again, so the loop has to run.
            for _ in range(40):
                await asyncio.sleep(0.02)
        finally:
            await runtime.close()

    asyncio.run(scenario())

    stalls = [fields for name, fields in events if name == "event_loop.stalled"]
    assert stalls, (
        "a 300ms block went unrecorded with the floor configured at 100ms; the "
        "dial does not reach the watch the server starts"
    )
    assert any(
        "test_event_loop_stalls" in str(one.get("stalled_in")) for one in stalls
    ), (
        f"the stall was recorded but blamed on somebody else: "
        f"{[one.get('stalled_in') for one in stalls]}"
    )


def test_a_larger_stall_inside_the_rate_limit_window_keeps_its_attribution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G-14: an escalating stall survives the production rate-limit handler.

    On unchanged product code the two-record assertion fails: the 150 ms stall
    consumes the 30 s window, so the later 600 ms budget breach is suppressed
    with its duration, blocking frame, and sample count.
    """
    from therapy.observability.logging import configure_stdout_json_logging
    from therapy.observability.stalls import watch_event_loop_stalls

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    monkeypatch.setenv("THERAPY_STALL_THRESHOLD_MS", "100")
    monkeypatch.setenv("THERAPY_STALL_POLL_MS", "20")
    config = ObservabilityConfig.from_env()

    root = logging.getLogger()
    previous_handlers, previous_level = list(root.handlers), root.level
    stream = io.StringIO()
    configure_stdout_json_logging(level="DEBUG", environment="test")
    handler = root.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    cast("logging.StreamHandler[io.StringIO]", handler).setStream(stream)

    async def scenario() -> list[dict[str, JsonValue]]:
        async with watch_event_loop_stalls(
            threshold_s=config.stall_threshold_ms / 1000,
            poll_s=config.stall_poll_ms / 1000,
        ):
            _block_loop_for_rate_limit_escalation(0.15)
            first = await _wait_for_logged_stalls(stream, 1)
            assert len(first) == 1, f"the first loop block was not recorded: {first}"

            _block_loop_for_rate_limit_escalation(0.6)
            return await _wait_for_logged_stalls(stream, 2)

    try:
        stalls = asyncio.run(scenario())
    finally:
        root.handlers, root.level = previous_handlers, previous_level
        handler.close()

    assert len(stalls) == 2, (
        f"the two loop blocks produced {len(stalls)} records: {stalls}"
    )
    second = stalls[1]
    duration_ms = second.get("duration_ms")
    assert isinstance(duration_ms, int | float)
    assert not isinstance(duration_ms, bool)
    assert duration_ms >= 550, f"the 600 ms block was reported as {duration_ms} ms"
    assert "test_event_loop_stalls._block_loop_for_rate_limit_escalation:" in str(
        second.get("stalled_in")
    ), f"the larger stall lost its blocking frame: {second}"
    sample_count = second.get("count")
    assert isinstance(sample_count, int)
    assert not isinstance(sample_count, bool)
    assert sample_count >= 1, f"the larger stall lost its stack-sample count: {second}"


def test_the_name_of_what_blocked_the_loop_reaches_the_log() -> None:
    """The point: the one field this whole module exists to produce must survive.

    Everything above proves the watchdog works out which function held the
    loop. None of it proves anyone ever gets told: those tests read the event
    at the point it is raised, one layer above the formatter that writes it
    down. The formatter serialises an allowlist, `stalled_in` was not on it,
    and so every stall reached stdout as a duration with no name attached —
    which is the exact state this module was written to end.

    Found the hard way. Two multi-second stalls in a browser lane, sampled and
    attributed correctly in flight, and all I could read afterwards was that
    the loop stopped for 2.25s somewhere.
    """
    import json
    import logging as stdlib_logging

    from therapy.observability.logging import BroadJsonFormatter

    record = stdlib_logging.LogRecord(
        name="therapy",
        level=stdlib_logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="event_loop.stalled",
        args=(),
        exc_info=None,
    )
    record.event_name = "event_loop.stalled"
    record.stalled_in = "therapy.perception.stt.transcribe:88"

    written = json.loads(BroadJsonFormatter().format(record))

    assert written.get("stalled_in") == "therapy.perception.stt.transcribe:88", (
        f"the loop stalled, the app worked out what stalled it, and then wrote "
        f"down everything except that: {sorted(written)}"
    )


def test_loop_liveness_relays_an_off_loop_fd_count(
    observed: tuple[list[MetricCall], list[tuple[str, dict[str, object]]]],
) -> None:
    """P1-c: the loop emits a pre-sampled count; it never lists `/proc/self/fd`.

    The directory-listing syscall now runs on the watcher thread (off the loop,
    in `_StallWatcher.run`). The loop-side emit only relays the sampled number,
    and a `None` (no `/proc`, or not yet sampled) emits nothing rather than
    guessing — so a stall attributed to the loop can no longer be one this code
    added itself.
    """
    from therapy.observability.stalls import emit_loop_liveness, sample_fd_count

    # The sampler returns an int where /proc exists, None on a host without it;
    # either shape is acceptable, the contract is only that it is not the loop.
    sampled = sample_fd_count()
    assert sampled is None or isinstance(sampled, int)

    emit_loop_liveness(7)
    emit_loop_liveness(None)

    _, events = observed
    emitted = [fields for name, fields in events if name == "server.loop_liveness"]
    assert emitted == [
        {
            "component": "runtime",
            "operation": "liveness",
            "outcome": "watched",
            "count": 7,
        }
    ], (
        "the loop emitted a differing shape than the off-loop sample provides: "
        f"{emitted}"
    )


def test_a_second_stall_dumps_its_own_stacks_rather_than_spending_a_used_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One dump per stall, not one per process.

    The all-thread dump is the only instrument that survives a C-extension hold,
    and every server here takes a long one at startup loading models. A budget
    spent once per watcher lifetime is therefore always spent before the first
    conversation, so the mid-conversation hold the dump exists for could never
    produce one — 45 recorded epochs carried exactly one dump each, all of them
    the startup TTS load.

    Observation window: the whole scripted run. Both stalls clear
    `_DUMP_THRESHOLD_S` and are separated by a beat inside the threshold, so a
    per-stall budget must fire twice and a per-run budget exactly once.
    """
    from therapy.observability import stalls as stalls_module
    from therapy.observability.stalls import (
        _StallWatcher,  # pyright: ignore[reportPrivateUsage]
    )

    fake = _FakeClock(start=1000.0)
    monkeypatch.setattr(stalls_module, "clock", fake)

    dumps: list[float] = []

    # Takes the scheduler snapshots too, because the real `_dump_all_threads`
    # now prints the on-CPU/runqueue split in its header. This test is about
    # the dump BUDGET, so it ignores them — but a stub that cannot be called
    # the way production calls it turns a signature change into a red here
    # rather than into the finding the budget is guarding.
    def record_dump(
        stalled_for: float,
        schedstat_now: tuple[float, float] | None = None,
        schedstat_entry: tuple[float, float] | None = None,
    ) -> None:
        dumps.append(stalled_for)

    monkeypatch.setattr(stalls_module, "_dump_all_threads", record_dump)

    watcher = _StallWatcher(
        loop_thread_id=threading.get_ident(),
        threshold_s=1.0,
        poll_s=0.25,
        on_stall=lambda _stall: None,
    )

    # Two holds well past the dump threshold, with a serviced beat between them.
    script = [6.0, 0.0, 6.0]

    def scripted_wait(_timeout: float) -> bool:
        if not script:
            return True  # stop the watcher
        step = script.pop(0)
        if step == 0.0:
            watcher.beat()  # loop is servicing again: the stall recovered
        else:
            fake.advance(step)
        return False

    monkeypatch.setattr(
        watcher._stopped,  # pyright: ignore[reportPrivateUsage]
        "wait",
        scripted_wait,
    )
    watcher.run()

    assert len(dumps) == 2, (
        "the second stall did not dump its own stacks: the dump budget is spent "
        f"once per watcher rather than once per stall (dumps={dumps})"
    )


def _no_dump(*_args: object, **_kwargs: object) -> None:
    """Silence the all-thread dump: these tests assert on reports, not stderr."""
    return None


def _never_samples(_thread_id: int) -> list[tuple[str, int, str]] | None:
    """A sampler that never gets in -- what GIL starvation looks like here."""
    return None


def _flat_schedstat(_native_id: int) -> tuple[float, float]:
    """A scheduler reading that never moves, so any delta is provably zero."""
    return (0.0, 0.0)


def test_a_sawtooth_episode_reports_its_worst_gap_and_not_its_last_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Beats that arrive late but not late enough must not shrink the report.

    A stall episode is a run of polls, and a heartbeat landing mid-episode can
    still be over threshold, so the readings sawtooth. Reporting the final tooth
    published 106 ms for a real e2e episode whose own scheduler delta covered
    279 ms of CPU — a duration smaller than the time the thread provably spent
    running inside it, which is not a possible measurement.

    Observation window: one episode, gaps 4.0 s then 0.3 s, threshold 0.2 s.
    """
    from therapy.observability import stalls as stalls_module
    from therapy.observability.stalls import (
        _StallWatcher,  # pyright: ignore[reportPrivateUsage]
    )

    fake = _FakeClock(start=1000.0)
    monkeypatch.setattr(stalls_module, "clock", fake)
    monkeypatch.setattr(stalls_module, "_dump_all_threads", _no_dump)

    seen: list[stalls_module.Stall] = []
    watcher = _StallWatcher(
        loop_thread_id=threading.get_ident(),
        threshold_s=0.2,
        poll_s=0.05,
        on_stall=seen.append,
    )

    # (does a beat land first, how long the gap to the next reading is). The
    # beat comes BEFORE the advance: that is what makes the next reading a
    # smaller-but-still-over-threshold gap rather than a recovery.
    script: list[tuple[bool, float]] = [
        (False, 4.0),  # deep in the hold
        (True, 0.3),  # a late beat: still over threshold, far smaller
        (True, 0.01),  # healthy again: the episode closes here
    ]

    def scripted_wait(_timeout: float) -> bool:
        if not script:
            return True
        beat, advance = script.pop(0)
        if beat:
            watcher.beat()
        fake.advance(advance)
        return False

    monkeypatch.setattr(
        watcher._stopped,  # pyright: ignore[reportPrivateUsage]
        "wait",
        scripted_wait,
    )
    watcher.run()

    assert seen, "the episode produced no report at all"
    assert seen[0].seconds >= 4.0, (
        "the episode reported its last tooth instead of its worst gap: "
        f"{seen[0].seconds}s for a hold that reached 4.0s"
    )


def test_the_scheduler_split_says_what_window_it_covers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`seconds` and the split measure different spans, so the split names its own.

    `seconds` is the worst single heartbeat gap; the scheduler delta covers the
    whole episode, last healthy poll to recovery. When an episode is a run of
    near-threshold gaps the second is much longer than the first, and a real
    quiet-host run published `duration_ms=102.494` beside `on_cpu=151.371` —
    which reads as a thread that burned more CPU than the hold lasted. It is
    not; they are two windows. The report has to say so, or it will be
    misread again, having been misread once already.

    Observation window: one episode of two near-threshold gaps.
    """
    from therapy.observability import stalls as stalls_module
    from therapy.observability.stalls import (
        _StallWatcher,  # pyright: ignore[reportPrivateUsage]
    )

    fake = _FakeClock(start=1000.0)
    monkeypatch.setattr(stalls_module, "clock", fake)
    monkeypatch.setattr(stalls_module, "_dump_all_threads", _no_dump)
    monkeypatch.setattr(stalls_module, "read_schedstat", _flat_schedstat)

    seen: list[stalls_module.Stall] = []
    watcher = _StallWatcher(
        loop_thread_id=threading.get_ident(),
        threshold_s=0.2,
        poll_s=0.05,
        loop_native_id=threading.get_native_id(),
        on_stall=seen.append,
    )

    # Healthy, then two over-threshold gaps of 0.3 s, then healthy.
    script: list[tuple[bool, float]] = [
        (True, 0.01),
        (True, 0.3),
        (True, 0.3),
        (True, 0.01),
    ]

    def scripted_wait(_timeout: float) -> bool:
        if not script:
            return True
        beat, advance = script.pop(0)
        if beat:
            watcher.beat()
        fake.advance(advance)
        return False

    monkeypatch.setattr(
        watcher._stopped,  # pyright: ignore[reportPrivateUsage]
        "wait",
        scripted_wait,
    )
    watcher.run()

    assert seen, "the episode produced no report"
    assert seen[0].window_s is not None, (
        f"the split was published without the window it covers: {seen[0]!r}"
    )
    assert seen[0].window_s > seen[0].seconds, (
        "the episode ran longer than its worst gap, and the reported window "
        f"does not show it: {seen[0]!r}"
    )


def test_the_scheduler_split_is_absent_rather_than_zero_without_a_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hold already running when the watcher first looks has nothing to subtract.

    The baseline used to be taken on the first OVER-threshold poll, so a hold
    the watcher met already past `_DUMP_THRESHOLD_S` sampled its baseline and
    its reading in the same iteration and published
    `on_cpu=0.000ms runq_wait=0.000ms`. Zeros there are not a finding, they are
    the instrument measuring itself — and they read exactly like the "asleep on
    a lock" verdict, which is the one conclusion this split exists to license.

    Observation window: one 6 s hold seen on the watcher's very first poll.
    """
    from therapy.observability import stalls as stalls_module
    from therapy.observability.stalls import (
        _StallWatcher,  # pyright: ignore[reportPrivateUsage]
    )

    fake = _FakeClock(start=1000.0)
    monkeypatch.setattr(stalls_module, "clock", fake)

    # A schedstat that always moves, so a zero delta can only come from
    # subtracting a reading from itself.
    ticks = iter(range(1, 10_000))

    def climbing_schedstat(_native_id: int) -> tuple[float, float]:
        return float(next(ticks)), float(next(ticks))

    monkeypatch.setattr(stalls_module, "read_schedstat", climbing_schedstat)

    dumps: list[tuple[float, object, object]] = []

    def record_dump(
        stalled_for: float, now: object = None, entry: object = None
    ) -> None:
        dumps.append((stalled_for, now, entry))

    monkeypatch.setattr(stalls_module, "_dump_all_threads", record_dump)

    seen: list[stalls_module.Stall] = []
    watcher = _StallWatcher(
        loop_thread_id=threading.get_ident(),
        threshold_s=1.0,
        poll_s=0.25,
        loop_native_id=threading.get_native_id(),
        on_stall=seen.append,
    )

    script: list[tuple[float, bool]] = [(6.0, False), (0.01, True)]

    def scripted_wait(_timeout: float) -> bool:
        if not script:
            return True
        advance, beat = script.pop(0)
        fake.advance(advance)
        if beat:
            watcher.beat()
        return False

    monkeypatch.setattr(
        watcher._stopped,  # pyright: ignore[reportPrivateUsage]
        "wait",
        scripted_wait,
    )
    watcher.run()

    assert dumps, "a 6s hold produced no thread dump"
    assert dumps[0][2] is None, (
        "the dump was handed a baseline taken during the hold it is measuring, "
        f"so its split is a subtraction from itself: {dumps[0]!r}"
    )
    assert seen, "the 6s hold produced no stall report"
    assert seen[0].on_cpu_ms is None, (
        f"an on-CPU figure was published with no pre-stall baseline: {seen[0]!r}"
    )
    assert seen[0].runq_wait_ms is None, (
        f"a runqueue figure was published with no pre-stall baseline: {seen[0]!r}"
    )


def test_a_hold_the_sampler_cannot_enter_is_still_reported_at_its_real_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The duration must come off the heartbeat, not off the sample count.

    `Stall.seconds` used to be `samples * poll_s`, and a stack sample needs the
    GIL — so a C-extension hold, the case with no other instrument, published
    the length of its recovery tail: 425 ms for a hold measured at 21.108 s.
    Worse, a hold where no sample landed at all reported nothing, because the
    report was gated on a non-empty counter. Both are the same bug seen from
    two sides, and both make the number lie small exactly when it matters.

    Observation window: one scripted 20 s hold with every sample refused.
    """
    from therapy.observability import stalls as stalls_module
    from therapy.observability.stalls import (
        _StallWatcher,  # pyright: ignore[reportPrivateUsage]
    )

    fake = _FakeClock(start=1000.0)
    monkeypatch.setattr(stalls_module, "clock", fake)
    monkeypatch.setattr(stalls_module, "_dump_all_threads", _no_dump)
    # The whole point: the sampler never gets in, which is what GIL starvation
    # looks like from this thread.
    monkeypatch.setattr(stalls_module, "_sample", _never_samples)

    seen: list[stalls_module.Stall] = []
    watcher = _StallWatcher(
        loop_thread_id=threading.get_ident(),
        threshold_s=1.0,
        poll_s=0.25,
        on_stall=seen.append,
    )

    script = [20.0, 0.0]

    def scripted_wait(_timeout: float) -> bool:
        if not script:
            return True
        step = script.pop(0)
        if step == 0.0:
            watcher.beat()
        else:
            fake.advance(step)
        return False

    monkeypatch.setattr(
        watcher._stopped,  # pyright: ignore[reportPrivateUsage]
        "wait",
        scripted_wait,
    )
    watcher.run()

    assert seen, (
        "a 20 s hold produced no stall report at all, because no stack sample "
        "landed — the report is gated on attribution succeeding"
    )
    assert seen[0].seconds >= 20.0, (
        "the reported duration is the sampler's tail, not the hold: "
        f"{seen[0].seconds}s reported for a 20s hold"
    )
    assert seen[0].samples == 0, (
        f"no sample was allowed to land, so none may be claimed: {seen[0]}"
    )


def test_a_stall_report_says_whether_the_loop_was_running_or_waiting_for_a_core(
    observed: tuple[list[MetricCall], list[tuple[str, dict[str, object]]]],
) -> None:
    """A pin: `duration_ms` cannot say WHICH kind of hold this was.

    Duration alone is a magnitude. The scheduler counters are read off the loop
    and say what the magnitude was spent on: a hold that is nearly all
    runqueue wait was descheduled by the machine, one that is nearly all on-CPU
    never yielded, and one that is neither was asleep on a lock. Those are three
    different defects with three different fixes, and without this split the
    report cannot tell them apart.
    """
    from therapy.observability.stalls import read_schedstat

    metrics, events = observed

    _stall_the_loop_under_observation()

    stalls = [fields for name, fields in events if name == "event_loop.stalled"]
    assert stalls, (
        "the loop was blocked and no stall was reported. "
        f"events: {[name for name, _ in events]}"
    )

    if read_schedstat(threading.get_native_id()) is None:
        # No `/proc` on this host (every macOS run): the split is unavailable
        # and must be left empty rather than invented. `phase_ms` itself may
        # still carry sample-shape offsets, which are timed off the watcher and
        # need no `/proc` -- so the assert names the two scheduler tokens
        # instead of the whole field.
        splits: list[str] = [str(fields.get("phase_ms") or "") for fields in stalls]
        assert all(
            "on_cpu=" not in split and "runq_wait=" not in split for split in splits
        ), (
            "schedstat is unreadable here, so the split must be omitted, not "
            f"guessed at. stalls: {stalls}"
        )
        return

    split = [str(fields.get("phase_ms", "")) for fields in stalls]
    assert any("on_cpu=" in item and "runq_wait=" in item for item in split), (
        "a stall was reported without saying how the thread spent it, so the "
        f"three causes remain indistinguishable. phase_ms seen: {split}"
    )

    # The spin holds the loop on-CPU deliberately, so this run must attribute
    # it that way — the reading that would send anyone chasing host load is the
    # one this assert exists to catch.
    on_cpu = [
        float(item.split("on_cpu=")[1].split(",")[0])
        for item in split
        if "on_cpu=" in item
    ]
    assert max(on_cpu) > 0.0, (
        f"a busy spin reported no on-CPU time at all: {split}. metrics: "
        f"{sorted({name for name, _, _ in metrics})}"
    )


def test_a_stall_report_says_where_in_the_episode_the_samples_landed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sample count alone cannot tell one long hold from a run of short ones.

    Six samples over a 22.7 s episode read as "the sampler kept getting in", but
    the count is silent on WHEN it got in. Bunched at recovery means one
    continuous hold that only released at the end; spread across the episode
    means repeated holds with release windows the loop lost anyway. Those are
    different defects and the adversarial review of the prewarm RCA turned on
    exactly this distinction, which the instrument could not answer.

    Offsets are measured from the first over-threshold reading, so they are
    directly comparable with the episode's own window.

    Observation window: one episode of five over-threshold polls one second
    apart, threshold 0.2 s, with the stack sampler failing for the first three.
    """
    from therapy.observability import stalls as stalls_module
    from therapy.observability.stalls import (
        _StallWatcher,  # pyright: ignore[reportPrivateUsage]
    )

    fake = _FakeClock(start=1000.0)
    monkeypatch.setattr(stalls_module, "clock", fake)
    monkeypatch.setattr(stalls_module, "_dump_all_threads", _no_dump)

    # The sampler cannot enter until the fourth reading: the shape under test.
    reached: list[int] = []

    def sometimes_samples(_thread_id: int) -> object | None:
        reached.append(1)
        if len(reached) <= 3:
            return None
        return [("held.py", 7, "the_holder")]

    monkeypatch.setattr(stalls_module, "_sample", sometimes_samples)

    seen: list[stalls_module.Stall] = []
    watcher = _StallWatcher(
        loop_thread_id=threading.get_ident(),
        threshold_s=0.2,
        poll_s=0.05,
        on_stall=seen.append,
    )

    script: list[tuple[bool, float]] = [
        (False, 1.0),  # reading 1 at t+1.0, sampler shut out
        (False, 1.0),  # reading 2, shut out
        (False, 1.0),  # reading 3, shut out
        (False, 1.0),  # reading 4 at t+4.0, first sample lands
        (False, 1.0),  # reading 5 at t+5.0, last sample lands
        (True, 0.01),  # healthy: the episode closes and reports
    ]

    def scripted_wait(_timeout: float) -> bool:
        if not script:
            return True
        beat, advance = script.pop(0)
        if beat:
            watcher.beat()
        fake.advance(advance)
        return False

    monkeypatch.setattr(
        watcher._stopped,  # pyright: ignore[reportPrivateUsage]
        "wait",
        scripted_wait,
    )
    watcher.run()

    assert seen, "the episode produced no report at all"
    stall = seen[0]
    assert stall.samples == 2
    # First over-threshold reading is t+1.0; samples landed at t+4.0 and t+5.0.
    assert stall.first_sample_s is not None
    assert stall.last_sample_s is not None
    assert abs(stall.first_sample_s - 3.0) < 1e-6
    assert abs(stall.last_sample_s - 4.0) < 1e-6


def test_a_stall_report_says_whether_the_cgroup_was_throttled_through_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runqueue wait does not cover CFS bandwidth throttling.

    When a cgroup exhausts its CPU quota the scheduling entity is not eligible
    to run until quota replenishes, and that wall time need not appear as
    ordinary per-task run delay. So "almost no on-CPU and almost no runqueue
    wait" does NOT exclude "the container was throttled" -- it was read as
    excluding it in the prewarm RCA, and the adversarial review of that RCA
    named the omission. The counters that settle it are `nr_throttled` and
    `throttled_usec`, and they are only an answer as a delta across the hold.

    Observation window: one episode of two over-threshold polls, threshold
    0.2 s, against a throttle counter that advances once per read.

    Fixture arithmetic: reads land at the healthy poll that primes the baseline
    and again at the report, so the deltas are one tick of each counter.
    """
    from therapy.observability import stalls as stalls_module
    from therapy.observability.stalls import (
        _StallWatcher,  # pyright: ignore[reportPrivateUsage]
    )

    fake = _FakeClock(start=1000.0)
    monkeypatch.setattr(stalls_module, "clock", fake)
    monkeypatch.setattr(stalls_module, "_dump_all_threads", _no_dump)
    monkeypatch.setattr(stalls_module, "_sample", _never_samples)

    counts = iter(range(1, 10_000))

    def climbing_throttle() -> tuple[int, float]:
        tick = next(counts)
        return tick, float(tick) * 1000.0

    monkeypatch.setattr(stalls_module, "read_cpu_throttle", climbing_throttle)

    seen: list[stalls_module.Stall] = []
    watcher = _StallWatcher(
        loop_thread_id=threading.get_ident(),
        threshold_s=0.2,
        poll_s=0.05,
        on_stall=seen.append,
    )

    script: list[tuple[bool, float]] = [
        (True, 0.01),  # healthy: primes the throttle baseline
        (False, 1.0),  # into the hold
        (False, 1.0),  # still held
        (True, 0.01),  # healthy again: the episode closes and reports
    ]

    def scripted_wait(_timeout: float) -> bool:
        if not script:
            return True
        beat, advance = script.pop(0)
        if beat:
            watcher.beat()
        fake.advance(advance)
        return False

    monkeypatch.setattr(
        watcher._stopped,  # pyright: ignore[reportPrivateUsage]
        "wait",
        scripted_wait,
    )
    watcher.run()

    assert seen, "the episode produced no report at all"
    stall = seen[0]
    assert stall.throttled_count == 1
    assert stall.throttled_ms is not None
    assert abs(stall.throttled_ms - 1.0) < 1e-6


def test_a_stall_report_names_the_syscall_the_loop_thread_was_sitting_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one reading that separates 'still polling' from 'blocked on a lock'.

    Neither the Python frame nor the scheduler split can do it: `faulthandler`
    reports Python frames, and under uvloop the innermost Python frame is the
    native loop boundary, identical whether the thread is in `epoll_wait` or
    waiting to reacquire the GIL. `/proc/<tid>/syscall` distinguishes them --
    repeated `futex` supports a synchronisation wait, repeated `epoll_wait`
    refutes it outright. It is read for the LOOP thread from the watcher
    thread, so it does not need the loop to be running to answer.

    A distribution and not one sample: one reading of a 20 s hold says nothing
    about the other 19.9 s.

    Observation window: one episode of three over-threshold polls, threshold
    0.2 s, against a reader scripted futex, futex, epoll_wait.
    """
    from therapy.observability import stalls as stalls_module
    from therapy.observability.stalls import (
        _StallWatcher,  # pyright: ignore[reportPrivateUsage]
    )

    fake = _FakeClock(start=1000.0)
    monkeypatch.setattr(stalls_module, "clock", fake)
    monkeypatch.setattr(stalls_module, "_dump_all_threads", _no_dump)
    monkeypatch.setattr(stalls_module, "_sample", _never_samples)

    readings = iter(["futex", "futex", "epoll_wait"])

    def scripted_syscall(_native_id: int) -> str | None:
        return next(readings, None)

    monkeypatch.setattr(stalls_module, "read_syscall", scripted_syscall)

    seen: list[stalls_module.Stall] = []
    watcher = _StallWatcher(
        loop_thread_id=threading.get_ident(),
        threshold_s=0.2,
        poll_s=0.05,
        on_stall=seen.append,
    )
    # The reader is keyed on the loop thread's native id, which the watcher
    # only has when it was given one.
    watcher._loop_native_id = threading.get_native_id()  # pyright: ignore[reportPrivateUsage]

    script: list[tuple[bool, float]] = [
        (False, 1.0),
        (False, 1.0),
        (False, 1.0),
        (True, 0.01),
    ]

    def scripted_wait(_timeout: float) -> bool:
        if not script:
            return True
        beat, advance = script.pop(0)
        if beat:
            watcher.beat()
        fake.advance(advance)
        return False

    monkeypatch.setattr(
        watcher._stopped,  # pyright: ignore[reportPrivateUsage]
        "wait",
        scripted_wait,
    )
    watcher.run()

    assert seen, "the episode produced no report at all"
    assert seen[0].syscalls == "futex:2|epoll_wait:1"
