"""A warm child's answered liveness `hello` is reported with its round trip (C2 H3, U7).

Each role's supervisor asks its warm child `hello` on a cadence. A miss is reported
(`*.unresponsive`); an answered one says how long the answer took, from the moment
it was asked to the moment it was read, so a loaded arm can record hello latency
per role rather than only the misses. The child here is a scripted stand-in behind
the supervisor's own seams (`_spawn`, `_client`); the cadence, the asking and the
reporting are the production code's.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final, Literal, cast

import pytest

from tests.utils.type_contracts import EventRecorder
from therapy import supervision
from therapy.inference import supervisor as inference_module
from therapy.inference.client import InferenceClient, InferenceUnavailable
from therapy.inference.supervisor import InferenceSupervisor
from therapy.observability import clock
from therapy.observability.logging import RateLimitFilter, RootPolicyFilter, emit_event
from therapy.supervision import LivenessSettings
from therapy.voice.workers import supervisor as worker_module
from therapy.voice.workers.client import WorkerClient, WorkerUnavailable
from therapy.voice.workers.supervisor import WorkerSupervisor

type _Role = Literal["inference", "worker"]
type _Events = list[tuple[str, dict[str, object]]]
#: Seconds each liveness `hello` takes to answer; None takes `_MISS_S`, then misses.
type _Script = tuple[float | None, ...]

#: Past any pid the kernel hands out, so no signal can ever reach a real process.
_NO_SUCH_PID: Final = 2**30
_INCARNATION: Final = "a" * 32
_MISS_S: Final = 1.0
#: The slow answer, and the shortest round trip it may be reported as.
_SLOW_S: Final = 0.3
#: `asyncio.sleep` may wake a hair early against `time.monotonic`.
_EARLY_WAKE_S: Final = 0.005
_LIVENESS: Final = LivenessSettings(interval_s=0.01, deadline_s=5.0, misses=3)
_WITHIN_S: Final = 20.0


class _ScriptedProcess:
    """The parts of `asyncio.subprocess.Process` a supervisor reads."""

    def __init__(self) -> None:
        self.pid = _NO_SUCH_PID
        self.returncode: int | None = None
        self._exited = asyncio.Event()

    def exit(self) -> None:
        self.returncode = 0
        self._exited.set()

    async def wait(self) -> int:
        await self._exited.wait()
        return 0


class _ScriptedChild:
    """A warm child's control connection: warm at once, then answers as scripted.

    Past the script the child exits and its supervisor is told to replace nobody,
    so `run()` returns on its own.
    """

    def __init__(
        self,
        process: _ScriptedProcess,
        warm_hello: dict[str, object],
        script: _Script,
        missed: Callable[[], Exception],
        stop_replacing: Callable[[], None],
    ) -> None:
        self._process = process
        self._warm_hello = warm_hello
        self._script = list(script)
        self._missed = missed
        self._stop_replacing = stop_replacing
        self._warm_said = False

    async def hello(self, *, deadline_s: float = 2.0) -> dict[str, object]:
        del deadline_s
        if not self._warm_said:
            self._warm_said = True
            return self._warm_hello
        if not self._script:
            self._stop_replacing()
            self._process.exit()
            await asyncio.Event().wait()
        delay = self._script.pop(0)
        if delay is None:
            await asyncio.sleep(_MISS_S)
            raise self._missed()
        await asyncio.sleep(delay)
        return self._warm_hello

    async def close(self) -> None:
        return None


class _ScriptedInference(InferenceSupervisor):
    def __init__(self, socket_path: Path, script: _Script) -> None:
        super().__init__(
            socket_path, state_changed=lambda _warm: None, liveness=_LIVENESS
        )
        self._child_process = _ScriptedProcess()
        self._script = script

    async def _spawn(self) -> asyncio.subprocess.Process:
        return cast("asyncio.subprocess.Process", self._child_process)

    def _client(self) -> InferenceClient:
        return cast(
            "InferenceClient",
            _ScriptedChild(
                self._child_process,
                {"warm": True},
                self._script,
                lambda: InferenceUnavailable("deadline"),
                self.begin_stopping,
            ),
        )


class _ScriptedWorker(WorkerSupervisor):
    def __init__(self, socket_path: Path, script: _Script) -> None:
        super().__init__(
            socket_path,
            index=1,
            worker_count=1,
            boot_id="b" * 32,
            state_changed=lambda _warm: None,
            liveness=_LIVENESS,
            warm_timeout_s=_WITHIN_S,
        )
        self._child_process = _ScriptedProcess()
        self._script = script

    async def _spawn(self) -> asyncio.subprocess.Process:
        return cast("asyncio.subprocess.Process", self._child_process)

    def _client(self) -> WorkerClient:
        hello: dict[str, object] = {
            "warm": True,
            "index": 1,
            "pid": _NO_SUCH_PID,
            "incarnation": _INCARNATION,
            "boot_id": "b" * 32,
            "checks": {"stt": "ready", "inference": "ready"},
        }
        return cast(
            "WorkerClient",
            _ScriptedChild(
                self._child_process,
                hello,
                self._script,
                lambda: WorkerUnavailable("deadline"),
                self.begin_stopping,
            ),
        )


def _supervise(
    role: _Role, script: _Script, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> _Events:
    """Run one role's supervisor over a scripted child to its end; what it emitted."""
    events: _Events = []

    def record(name: str, **fields: object) -> None:
        events.append((name, fields))

    module = inference_module if role == "inference" else worker_module
    monkeypatch.setattr(module, "emit_event", record)
    socket_path = tmp_path / f"{role}.sock"
    supervisor: InferenceSupervisor | WorkerSupervisor = (
        _ScriptedInference(socket_path, script)
        if role == "inference"
        else _ScriptedWorker(socket_path, script)
    )
    asyncio.run(asyncio.wait_for(supervisor.run(), _WITHIN_S))
    return events


def _hello_event(role: _Role) -> str:
    return (
        inference_module.HELLO_EVENT
        if role == "inference"
        else worker_module.HELLO_EVENT
    )


def _named(events: _Events, name: str) -> list[dict[str, object]]:
    return [fields for event, fields in events if event == name]


@pytest.mark.parametrize("role", ["inference", "worker"])
def test_every_answered_hello_is_reported_with_its_round_trip_per_role(
    role: _Role, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _supervise(role, (0.0, _SLOW_S, 0.0), tmp_path, monkeypatch)

    hellos = _named(events, _hello_event(role))
    assert [(h["component"], h["operation"], h["outcome"]) for h in hellos] == [
        (role, "liveness", "answered")
    ] * 3, events
    durations = [cast(float, h["duration_ms"]) for h in hellos]
    assert durations[1] >= (_SLOW_S - _EARLY_WAKE_S) * 1000, durations
    if role == "worker":
        assert [(h["index"], h["incarnation"]) for h in hellos] == [
            (1, _INCARNATION)
        ] * 3, hellos


@pytest.mark.parametrize("role", ["inference", "worker"])
def test_a_missed_hello_is_no_answer_and_the_next_reports_its_own_round_trip(
    role: _Role, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _supervise(role, (0.0, None, 0.0), tmp_path, monkeypatch)

    module = inference_module if role == "inference" else worker_module
    liveness = _named(events, module.UNRESPONSIVE_EVENT)
    assert [entry["outcome"] for entry in liveness] == ["missed", "recovered"], events
    hellos = _named(events, _hello_event(role))
    assert len(hellos) == 2, events
    # Its own question's round trip, never the time since the last answer, which
    # spans the miss.
    after_the_miss = cast(float, hellos[1]["duration_ms"])
    assert after_the_miss < _MISS_S * 1000, hellos


def test_an_unresponsive_inference_report_names_the_child_the_probe_and_its_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4ft6d item 7a: a missed `hello` says whose it was, how long it took, how it failed.

    The c3r4ft6c hung-batch RED had `inference.unresponsive missed` with the time
    since the last answer only: not which child (a replacement), not the probe's own
    time, not whether it timed out or lost its socket. Reddening values: a report
    without `pid`, without `probe_ms` at the scripted miss (>= 1 s, and below the
    time since the last answer), or whose `error_type` is not the client's kind.
    """
    events = _supervise("inference", (0.0, None, 0.0), tmp_path, monkeypatch)

    missed, recovered = _named(events, inference_module.UNRESPONSIVE_EVENT)
    assert (missed["outcome"], recovered["outcome"]) == ("missed", "recovered"), events
    assert missed["pid"] == recovered["pid"] == _NO_SUCH_PID, events
    assert missed["error_type"] == "deadline", missed
    assert recovered["error_type"] is None, recovered
    miss_ms = cast(float, missed["probe_ms"])
    # Its own question's time: at least the scripted miss, and short of the time since
    # the last answer by the cadence that separates the two questions.
    since_reply_ms = cast(float, missed["duration_ms"])
    assert (_MISS_S - _EARLY_WAKE_S) * 1000 <= miss_ms, missed
    assert miss_ms <= since_reply_ms - _EARLY_WAKE_S * 1000, missed
    # The recovering question's own round trip, not the span of the miss before it.
    assert cast(float, recovered["probe_ms"]) < _MISS_S * 1000, recovered


@pytest.mark.parametrize("phase", ["startup", "steady"])
@pytest.mark.parametrize("entrypoint", ["run", "leaf"])
def test_cancelling_supervision_during_exited_hello_cleanup_never_respawns(
    phase: Literal["startup", "steady"], entrypoint: Literal["run", "leaf"], tmp_path: Path,
) -> None:
    """Window: exited child's held hello cleanup, through caller cancel and run return.

    RED: a second spawn. run() intentionally returns after cancellation cleanup.
    Events prove both cancellations reached hello; no timeout orders the race.
    """
    async def scenario() -> tuple[int, bool, bool, bool]:
        entered, cleaning, cancelled_again, release = (asyncio.Event() for _ in range(4))
        child_cleaned, closed, supervisor_cleaned = (asyncio.Event() for _ in range(3))

        class Child:
            def __init__(self) -> None:
                self.calls = 0

            async def hello(self, *, deadline_s: float = 2.0) -> dict[str, object]:
                del deadline_s
                self.calls += 1
                if phase == "steady" and entrypoint == "run" and self.calls == 1:
                    return {"warm": True}
                entered.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cleaning.set()
                    try:
                        await release.wait()
                    except asyncio.CancelledError:
                        cancelled_again.set()
                        await release.wait()
                    finally:
                        child_cleaned.set()
                    raise
                raise AssertionError("unreachable")

            async def close(self) -> None:
                closed.set()

        class Supervisor(_ScriptedInference):
            spawns = 0

            async def _spawn(self) -> asyncio.subprocess.Process:
                self.spawns += 1
                if self.spawns > 1:
                    self.begin_stopping()
                return await super()._spawn()

            def _client(self) -> InferenceClient:
                return cast("InferenceClient", Child())

            async def _cleanup(self) -> None:
                supervisor_cleaned.set()

        supervisor = Supervisor(tmp_path / "cancel.sock", ())
        exited: asyncio.Task[int] | None = None
        if entrypoint == "run":
            work = supervisor.run()
        elif phase == "startup":
            work = supervisor._start_once()  # pyright: ignore[reportPrivateUsage]
        else:
            exited = asyncio.create_task(supervisor._child_process.wait())  # pyright: ignore[reportPrivateUsage]
            work = supervisor._ask(cast("InferenceClient", Child()), exited)  # pyright: ignore[reportPrivateUsage]
        running = asyncio.ensure_future(work)
        try:
            async with asyncio.timeout(_WITHIN_S):
                await entered.wait()
                supervisor._child_process.exit()  # pyright: ignore[reportPrivateUsage]
                await cleaning.wait()
                running.cancel()
                await cancelled_again.wait()
                release.set()
                if entrypoint == "leaf":
                    with pytest.raises(asyncio.CancelledError):
                        await running
                else:
                    await running
            return (supervisor.spawns, child_cleaned.is_set(), closed.is_set(),
                    supervisor_cleaned.is_set())
        finally:
            release.set()
            supervisor.begin_stopping()
            supervisor._child_process.exit()  # pyright: ignore[reportPrivateUsage]
            if not running.done():
                running.cancel()
            try:
                await running
            except asyncio.CancelledError:
                pass
            if exited is not None:
                exited.cancel()

    spawns, child_cleaned, closed, supervisor_cleaned = asyncio.run(scenario())
    print(f"CANCEL_CLEANUP entrypoint={entrypoint} phase={phase} spawns={spawns} child_cleaned={child_cleaned} "
          f"closed={closed} supervisor_cleaned={supervisor_cleaned}")
    expected_spawns = 0 if entrypoint == "leaf" and phase == "steady" else 1
    assert spawns == expected_spawns, f"{phase} caller cancellation swallowed: spawned {spawns} children"
    assert child_cleaned
    if entrypoint == "run" or phase == "startup":
        assert closed
    assert supervisor_cleaned == (entrypoint == "run")


@pytest.mark.parametrize("failure", ["connection", "deadline"])
@pytest.mark.parametrize("backwards", [False, True], ids=["measurable", "backwards-clock"])
def test_a_failed_probe_reports_question_time_without_the_later_exit_grace(
    failure: str, backwards: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO,
) -> None:
    """Local clock: question 10 -> 10.25, or backwards to 9.999 before exit grace.

    The logged endpoint must survive serialization without including the exit
    grace that moves the report clock. The asyncio loop clock is untouched.
    """
    from tests.utils.r2_evidence import probe_evidence, r2_findings
    from therapy.observability.stall_evidence import GuestPulse, HostReading, LoopPulse

    now = [10.0]
    question_end = 9.999 if backwards else 10.25
    grace: list[float] = []
    events: _Events = []

    class LocalAsyncio:
        def __getattr__(self, name: str) -> Any:
            return getattr(asyncio, name)

        async def wait(self, fs: Any, **kwargs: Any) -> Any:
            if kwargs.get("timeout") == supervision._EXIT_GRACE_S:  # pyright: ignore[reportPrivateUsage]
                grace.append(now[0])
                now[0] += 1.0
                return await asyncio.wait(fs, timeout=0)
            return await asyncio.wait(fs, **kwargs)

    class FailedClient:
        async def hello(self, *, deadline_s: float = 2.0) -> dict[str, object]:
            assert deadline_s == _LIVENESS.deadline_s
            now[0] = question_end
            raise InferenceUnavailable(failure)

    supervisor = _ScriptedInference(tmp_path / "probe.sock", ())
    actual_emit = cast(EventRecorder, inference_module.emit_event)

    def record(name: str, **fields: object) -> None:
        events.append((name, fields))
        actual_emit(name, **fields)
        supervisor.begin_stopping()
        supervisor._child_process.exit()  # pyright: ignore[reportPrivateUsage]

    clock = SimpleNamespace(monotonic=lambda: now[0], monotonic_ns=lambda: round(now[0] * 1e9))
    monkeypatch.setattr(supervision, "time", clock)
    monkeypatch.setattr(inference_module, "time", clock)
    monkeypatch.setattr(supervision, "asyncio", LocalAsyncio())
    monkeypatch.setattr(inference_module, "emit_event", record)
    asyncio.run(supervisor._watch(  # pyright: ignore[reportPrivateUsage]
        cast("asyncio.subprocess.Process", supervisor._child_process),  # pyright: ignore[reportPrivateUsage]
        cast("InferenceClient", FailedClient()),
    ))
    [missed] = _named(events, inference_module.UNRESPONSIVE_EVENT)
    print(f"PROBE_QUESTION_TIME failure={failure} grace={grace} report={missed}")
    assert missed.get("probe_ms") == (None if backwards else 250.0), f"probe published an incoherent duration or included exit grace: {missed}"
    assert missed["error_type"] == failure
    assert grace == ([question_end] if failure == "connection" else [])
    expected_duration = (999.0 if grace else None) if backwards else (1250.0 if grace else 250.0)
    assert missed.get("duration_ms") == expected_duration
    [line] = [
        row for text in broad_log.getvalue().splitlines()
        if (row := cast(dict[str, object], json.loads(text))).get("event.name") == inference_module.UNRESPONSIVE_EVENT
    ]
    assert line.get("probe_end_ns") == round(question_end * 1e9), "the failed probe lost its pre-grace endpoint on the wire"
    assert line["monotonic_ns"] == round((question_end + (1.0 if grace else 0.0)) * 1e9)
    if backwards:
        assert "probe_ms" not in line, "an unmeasurable probe duration reached the formatted event"
        assert line["count"] == 1
        assert line["outcome"] == "missed"
    loop = LoopPulse((_NO_SUCH_PID, 1), 10_000_000_000, None)
    readings = [
        HostReading(20_000_000_000, GuestPulse((2, 1), 1, 10_000_000_000, {"inference": loop}, None, None)),
        HostReading(20_200_000_000, GuestPulse((2, 1), 2, 10_200_000_000, {"inference": loop}, None, None)),
    ]
    # The two 50 ms polls fit inside the failed question, not the delayed report window.
    findings = r2_findings([line], evidence=probe_evidence([line], readings, expected_ns=100_000_000))
    [evidence] = findings.evidence
    assert evidence["label"] == ("unknown" if backwards else "inference_heartbeat_gap"), "the observer paired against report time or an incoherent probe"
    assert findings.misses == [line]
    assert not findings.clear


class _Kept(logging.Handler):
    """The stdout handler's filters, in its order, keeping what passes them."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.addFilter(RootPolicyFilter())
        self.addFilter(RateLimitFilter())
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.parametrize("role", ["inference", "worker"])
def test_answered_hellos_are_rate_limited_and_misses_and_recoveries_never_are(
    role: _Role, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every success is not a line: liveness is told by its changes and a tally.

    The supervisor's own events go through the real `emit_event` and the real
    filters, at one instant, so only the window decides what is kept.
    """
    events = _supervise(role, (0.0, 0.0, None, 0.0, 0.0), tmp_path, monkeypatch)
    hello = _hello_event(role)
    assert len(_named(events, hello)) == 4, events
    instant = [1000.0]
    monkeypatch.setattr(clock, "now", lambda: instant[0])
    kept = _Kept()
    root = logging.getLogger()
    level = root.level
    root.addHandler(kept)
    root.setLevel(logging.INFO)
    try:
        for name, fields in events:
            # One duration for every answer, so no answer passes as an escalation.
            replayed = {**fields, "duration_ms": 1.0} if name == hello else fields
            emit_event(name, **cast("dict[str, Any]", replayed))
        state_changes = [name for name, _ in events if name != hello]
        assert [r.getMessage() for r in kept.records if r.getMessage() != hello] == (
            state_changes
        )
        assert [r.getMessage() for r in kept.records].count(hello) == 1
        instant[0] += 31.0
        emit_event(
            hello,
            **cast("dict[str, Any]", {**_named(events, hello)[-1], "duration_ms": 1.0}),
        )
    finally:
        root.setLevel(level)
        root.removeHandler(kept)
    tally = kept.records[-1]
    assert tally.getMessage() == hello
    assert getattr(tally, "suppressed_count", None) == 3
