"""The configured conversation workers start warm, are replaced, and are reported.

Real processes, stand-in work: each worker is a fresh interpreter running the
production entry point, with the integration lane's stand-in warm-up
(`worker_warmup_fixture.py`) in place of its models, beside a real inference
child running stand-in models. Nothing here loads a model.
"""

from __future__ import annotations

import asyncio
import errno
import io
import json
import os
import signal
import sys
import tempfile
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import cast

import pytest
import uvloop

from tests.utils.hosted_session import NoFinalizer
from therapy import supervision as lifecycle_module
from therapy.inference.protocol import encode_frame as encode_shared_frame
from therapy.inference.supervisor import InferenceSupervisor, LivenessSettings
from therapy.memory.lease import LeaseClock
from therapy.voice.contracts import SessionTarget, VoiceWarming, WebRTCOffer
from therapy.voice.push import PushLedger
from therapy.voice.workers import supervisor as supervisor_module
from therapy.voice.workers.client import WorkerClient, WorkerControl
from therapy.voice.workers.dispatcher import WorkerDispatcher
from therapy.voice.workers.protocol import ControlEnvelope
from therapy.voice.workers.settings import VOICE_WORKERS_ENV, voice_worker_count
from therapy.voice.workers.supervisor import (
    START_EVENT,
    UNRESPONSIVE_EVENT,
    WorkerPoolHealth,
    WorkerPoolSupervisor,
    WorkerProcessState,
    WorkerSupervisor,
)

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

_FAST = LivenessSettings(interval_s=0.05, deadline_s=0.5, misses=3)
#: Hang guard only: events, not elapsed startup/retry time, decide the assertions.
_HANG_GUARD_S = 120.0
#: Far beyond a stand-in warm-up; only the deadline test sets a short one.
_WARM_TIMEOUT_S = 60.0
_BOOT_ID = "b" * 32


def test_a_version_mismatch_ends_the_start_without_polling_until_warm_timeout(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO, tmp_path: Path,
) -> None:
    """A deterministic mismatch is one hello and one ERROR per failed start."""
    async def scenario() -> None:
        socket = tmp_path / "version.sock"
        asks: list[float] = []
        starts: list[float] = []
        children: list[asyncio.subprocess.Process] = []

        async def peer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await reader.read(1024)
                asks.append(time.monotonic())
                writer.write(encode_shared_frame({
                    "type": "hello", "v": 1, "warm": True,
                    "pid": 321, "index": 1, "incarnation": "a" * 32,
                    "boot_id": _BOOT_ID, "checks": {"pipeline": "ready"},
                }, validator=lambda _header, _payload: None))
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        supervisor = WorkerSupervisor(
            socket, index=1, worker_count=1, boot_id=_BOOT_ID,
            state_changed=lambda _warm: None, liveness=_FAST, warm_timeout_s=60.0,
        )

        async def spawn() -> asyncio.subprocess.Process:
            if children:
                assert children[-1].returncode is not None, "mismatched child survived"
            starts.append(time.monotonic())
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-c", "import time; time.sleep(60)", start_new_session=True,
            )
            children.append(child)
            return child

        monkeypatch.setattr(supervisor, "_spawn", spawn)
        server = await asyncio.start_unix_server(peer, path=socket)
        async with server:
            task = asyncio.create_task(supervisor.run())
            try:
                await progress.until(
                    lambda: len(children) == 3 and children[-1].returncode is not None,
                    "version mismatch kept polling the same start",
                )
                supervisor.begin_stopping()
                await asyncio.wait_for(task, _HANG_GUARD_S)
            finally:
                await supervisor.stop()
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        assert len(asks) == len(starts) == 3
        assert starts[1] - asks[0] >= 0.1
        assert starts[2] - asks[1] >= 0.2
        assert supervisor.failed_to_warm
        assert not supervisor.warm
        assert all(child.returncode is not None for child in children)

    asyncio.run(scenario())
    errors = [json.loads(line) for line in broad_log.getvalue().splitlines()
              if json.loads(line).get("severity") == "ERROR"]
    assert len(errors) == 3
    assert all(event["event.name"] == "worker.protocol_version_mismatch" for event in errors)


class _Progress:
    """Wake on completed operations; retain spawns even when their child exits.

    Instrumentation forwards every real operation unchanged. No sampling interval
    can lose a short-lived PID, and no retry is inferred from time passing.
    """

    def __init__(self) -> None:
        self.changed = asyncio.Event()
        self.pids: dict[int, list[int]] = {}
        self.hellos = 0

    async def until(self, predicate: Callable[[], bool], message: str) -> None:
        try:
            async with asyncio.timeout(_HANG_GUARD_S):
                while not predicate():
                    self.changed.clear()
                    await self.changed.wait()
        except TimeoutError:
            raise AssertionError(f"{message} (event hang guard)") from None

    def after[**P, R](self, operation: Callable[P, R]) -> Callable[P, R]:
        def observed(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return operation(*args, **kwargs)
            finally:
                self.changed.set()
        return observed

    def after_async[**P, R](
        self, operation: Callable[P, Awaitable[R]],
    ) -> Callable[P, Awaitable[R]]:
        async def observed(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return await operation(*args, **kwargs)
            finally:
                self.changed.set()
        return observed


@pytest.fixture
def progress(monkeypatch: pytest.MonkeyPatch) -> _Progress:
    progress = _Progress()
    spawn = WorkerSupervisor._spawn  # pyright: ignore[reportPrivateUsage]

    async def spawned(slot: WorkerSupervisor) -> asyncio.subprocess.Process:
        child = await spawn(slot)
        progress.pids.setdefault(slot.index, []).append(child.pid)
        progress.changed.set()
        return child

    end = lifecycle_module._end  # pyright: ignore[reportPrivateUsage]

    async def ending(child: asyncio.subprocess.Process) -> None:
        # _terminate has let go of the handle before it schedules _end.
        progress.changed.set()
        await end(child)
        progress.changed.set()

    answered = WorkerSupervisor._hello_answered  # pyright: ignore[reportPrivateUsage]

    def hello_answered(slot: WorkerSupervisor, asked: float, now: float) -> None:
        answered(slot, asked, now)
        progress.hellos += 1
        progress.changed.set()

    monkeypatch.setattr(WorkerSupervisor, "_spawn", spawned)
    monkeypatch.setattr(lifecycle_module, "_end", ending)
    monkeypatch.setattr(WorkerSupervisor, "_hello_answered", hello_answered)
    monkeypatch.setattr(WorkerSupervisor, "_set_warm", progress.after(
        WorkerSupervisor._set_warm,  # pyright: ignore[reportPrivateUsage]
    ))
    monkeypatch.setattr(InferenceSupervisor, "_set_warm", progress.after(
        InferenceSupervisor._set_warm,  # pyright: ignore[reportPrivateUsage]
    ))
    monkeypatch.setattr(WorkerSupervisor, "_start_once", progress.after_async(
        WorkerSupervisor._start_once,  # pyright: ignore[reportPrivateUsage]
    ))
    monkeypatch.setattr(WorkerDispatcher, "_attach", progress.after_async(
        WorkerDispatcher._attach,  # pyright: ignore[reportPrivateUsage]
    ))
    monkeypatch.setattr(WorkerDispatcher, "_report", progress.after(
        WorkerDispatcher._report,  # pyright: ignore[reportPrivateUsage]
    ))
    monkeypatch.setattr(WorkerDispatcher, "_attach_outcome", progress.after(
        WorkerDispatcher._attach_outcome,  # pyright: ignore[reportPrivateUsage]
    ))
    return progress


type _Events = list[tuple[str, dict[str, object]]]


def _recorded(monkeypatch: pytest.MonkeyPatch) -> _Events:
    """Every event the worker supervisors emit, by name, with its fields."""
    events: _Events = []

    def record(name: str, **fields: object) -> None:
        events.append((name, fields))

    monkeypatch.setattr(supervisor_module, "emit_event", record)
    return events


def _pool(
    worker_count: int,
    state_changed: Callable[[WorkerPoolHealth], None] = lambda _state: None,
    *,
    warm_timeout_s: float = _WARM_TIMEOUT_S,
) -> WorkerPoolSupervisor:
    return WorkerPoolSupervisor(
        worker_count=worker_count,
        state_changed=state_changed,
        liveness=_FAST,
        warm_timeout_s=warm_timeout_s,
    )


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _inference_socket() -> Path:
    """A socket in a directory of its own: short enough to bind, never symlinked."""
    return Path(tempfile.mkdtemp(prefix="therapy-inference-", dir="/tmp")) / "s.sock"


@asynccontextmanager
async def _inference(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncGenerator[InferenceSupervisor]:
    """A warm stand-in inference child that the workers' warm-up says hello to."""
    socket_path = _inference_socket()
    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(socket_path))
    supervisor = InferenceSupervisor(
        socket_path, state_changed=lambda _warm: None, liveness=_FAST
    )
    task = asyncio.create_task(supervisor.run())
    try:
        await asyncio.wait_for(supervisor.wait_warm(), _HANG_GUARD_S)
        yield supervisor
    finally:
        await supervisor.stop()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@asynccontextmanager
async def _running(pool: WorkerPoolSupervisor) -> AsyncGenerator[asyncio.Task[None]]:
    task = asyncio.create_task(pool.run())
    try:
        yield task
    finally:
        await pool.stop()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _warm_records(captured: str) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in io.StringIO(captured):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            payload = cast("dict[str, object]", record)
            if payload.get("event.name") == "worker.warm":
                records.append(payload)
    return records


@pytest.mark.parametrize("configured", [1, 3])
def test_each_configured_worker_is_warm_in_a_process_of_its_own(
    configured: int,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """`THERAPY_VOICE_WORKERS` decides how many; each is its own warm process."""
    monkeypatch.setenv(VOICE_WORKERS_ENV, str(configured))
    states: list[WorkerPoolHealth] = []

    async def exercise() -> tuple[
        tuple[WorkerProcessState, ...], int | None, list[WorkerPoolHealth]
    ]:
        async with _inference(monkeypatch) as inference:
            pool = WorkerPoolSupervisor(
                worker_count=voice_worker_count(),
                state_changed=states.append,
                liveness=_FAST,
                warm_timeout_s=_WARM_TIMEOUT_S,
            )
            async with _running(pool):
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                # Taken before the pool is stopped, which reports it cold.
                return pool.workers, inference.pid, list(states)

    workers, inference_pid, reported = asyncio.run(exercise())
    records = _warm_records(capfd.readouterr().out)

    print(f"[workers] configured={configured} workers={workers} reported={reported}")
    print(f"[workers] inference_pid={inference_pid} warm_records={records}")
    assert [worker.index for worker in workers] == list(range(1, configured + 1))
    assert all(worker.warm and worker.health == "ready" for worker in workers)
    pids = {worker.pid for worker in workers}
    assert len(pids) == configured
    assert not pids & {os.getpid(), inference_pid, None}
    assert len({worker.incarnation for worker in workers} - {None}) == configured
    assert reported == ["ready"], "the pool reported something other than warm"
    assert sorted(
        (record.get("index"), record.get("incarnation"), record.get("outcome"))
        for record in records
    ) == [(worker.index, worker.incarnation, "success") for worker in workers]
    assert all(
        isinstance(rss := record.get("rss_mb"), float) and rss > 0.0
        for record in records
    )
    assert all(
        "stand_in=" in str(record.get("phase_ms"))
        and "inference=" in str(record.get("phase_ms"))
        for record in records
    )


class _WarmInference:
    """The inference line's supervisor, warm throughout."""

    health = "ready"
    models_ready = True
    unresponsive = False


def _state_lines() -> tuple[str, str]:
    """What `/ready` would say for `(workers, models)` now, without asking it.

    Asking it is a database read and a TURN probe on the loop the supervisors
    run on; the two values it reports are these.
    """
    from therapy.server import app as app_mod

    return (
        str(app_mod._worker_health),  # pyright: ignore[reportPrivateUsage]
        str(app_mod._model_warmth),  # pyright: ignore[reportPrivateUsage]
    )


def _ready_lines() -> tuple[str, str]:
    from therapy.server import app as app_mod

    checks = cast("dict[str, object]", app_mod.ready()["checks"])
    return str(checks["workers"]), str(checks["models"])


def _readiness_after_warm_up(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> list[tuple[str, str]]:
    """Point the app's readiness at a pool, as if its own warm-up had finished.

    Returns the distinct `(workers, models)` readiness lines, in the order the
    pool's reports produced them.
    """
    from therapy.server import app as app_mod

    del data_dir  # the fixture's isolation is its effect
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setattr(app_mod, "_inference_supervisor", _WarmInference())
    monkeypatch.setattr(app_mod, "_inference_warm", True)
    monkeypatch.setattr(app_mod, "_local_models_warm", True)
    monkeypatch.setattr(app_mod, "_inference_readiness_active", True)
    monkeypatch.setattr(app_mod, "_worker_health", "starting")
    monkeypatch.setattr(
        app_mod,
        "_model_warmth",
        app_mod._settled_model_warmth(),  # pyright: ignore[reportPrivateUsage]
    )
    return [_state_lines()]


def _following(lines: list[tuple[str, str]]) -> Callable[[WorkerPoolHealth], None]:
    from therapy.server import app as app_mod

    def state_changed(state: WorkerPoolHealth) -> None:
        app_mod._workers_state_changed(state)  # pyright: ignore[reportPrivateUsage]
        current = _state_lines()
        if current != lines[-1]:
            lines.append(current)

    return state_changed


def test_a_killed_worker_is_replaced_by_a_new_incarnation_and_readiness_follows(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Only the dead slot is replaced; readiness is not ready until it is warm."""
    lines = _readiness_after_warm_up(monkeypatch, data_dir)

    async def exercise() -> tuple[
        WorkerProcessState,
        WorkerProcessState,
        tuple[WorkerProcessState, ...],
        list[tuple[str, str]],
    ]:
        async with _inference(monkeypatch):
            pool = WorkerPoolSupervisor(
                worker_count=2,
                state_changed=_following(lines),
                liveness=_FAST,
                warm_timeout_s=_WARM_TIMEOUT_S,
            )
            async with _running(pool):
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                before = pool.workers
                victim = before[0]
                assert victim.pid is not None
                os.kill(victim.pid, signal.SIGKILL)
                await progress.until(
                    lambda: (
                        pool.health == "ready"
                        and pool.workers[0].incarnation
                        not in (None, victim.incarnation)
                    ),
                    "the killed worker was never replaced by a warm new incarnation",
                )
                return victim, before[1], pool.workers, list(lines)

    victim, untouched, after, seen = asyncio.run(exercise())
    reported, followed = _ready_lines(), _state_lines()

    print(f"[workers] victim={victim} untouched={untouched} after={after}")
    print(f"[workers] readiness={seen} /ready={reported} state={followed}")
    replacement = after[0]
    assert replacement.pid not in (None, victim.pid)
    assert victim.pid is not None
    assert not _alive(victim.pid), "the killed worker outlived its replacement"
    assert after[1] == untouched, "a worker that was never killed was replaced too"
    assert seen == [
        ("starting", "warming"),
        ("ready", "ready"),
        ("restarting", "unavailable"),
        ("ready", "ready"),
    ]
    assert reported == followed, "/ready does not report the lines followed here"


def test_readiness_waits_while_a_worker_is_still_warming_and_never_calls_it_failed(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, tmp_path: Path
) -> None:
    """One worker warm and one still warming is a server still starting up."""
    release = tmp_path / "release"
    monkeypatch.setenv("THERAPY_WORKER_FIXTURE_HOLD_INDEX", "2")
    monkeypatch.setenv("THERAPY_WORKER_FIXTURE_RELEASE_PATH", str(release))
    lines = _readiness_after_warm_up(monkeypatch, data_dir)

    async def exercise() -> tuple[
        tuple[WorkerProcessState, ...], tuple[str, str], list[tuple[str, str]]
    ]:
        async with _inference(monkeypatch):
            pool = WorkerPoolSupervisor(
                worker_count=2,
                state_changed=_following(lines),
                liveness=_FAST,
                warm_timeout_s=_WARM_TIMEOUT_S,
            )
            async with _running(pool):
                await progress.until(
                    lambda: pool.workers[0].warm, "the unheld worker never warmed"
                )
                # Observe another real hello while the other warm-up stays held.
                hellos = progress.hellos
                await progress.until(
                    lambda: progress.hellos > hellos, "the warm worker was not watched",
                )
                held = (pool.workers, _state_lines())
                release.touch()
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                return (*held, list(lines))

    held_workers, held_line, seen = asyncio.run(exercise())

    print(f"[workers] held={held_workers} line_while_held={held_line}")
    print(f"[workers] readiness={seen}")
    assert [worker.warm for worker in held_workers] == [True, False]
    assert held_line == ("starting", "warming")
    assert seen == [("starting", "warming"), ("ready", "ready")]


def test_a_worker_that_cannot_warm_is_reported_unavailable_and_retried(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """A failed warm-up is a failure, and only the failing slot is retried."""
    monkeypatch.setenv("THERAPY_WORKER_FIXTURE_FAIL_INDEX", "2")
    lines = _readiness_after_warm_up(monkeypatch, data_dir)
    seen_pids = progress.pids.setdefault(2, [])

    async def exercise() -> tuple[
        WorkerProcessState, WorkerPoolHealth, list[tuple[str, str]]
    ]:
        async with _inference(monkeypatch):
            pool = WorkerPoolSupervisor(
                worker_count=2,
                state_changed=_following(lines),
                liveness=_FAST,
                warm_timeout_s=_WARM_TIMEOUT_S,
            )
            async with _running(pool):

                await progress.until(
                    lambda: len(set(seen_pids)) >= 2,
                    "the failing worker was never started again",
                )
                await progress.until(lambda: pool.workers[0].warm, "worker 1 never warmed")
                return pool.workers[0], pool.health, list(lines)

    healthy, health, seen = asyncio.run(exercise())

    print(f"[workers] healthy={healthy} health={health} retried_pids={seen_pids}")
    print(f"[workers] readiness={seen}")
    assert healthy.warm
    assert health == "unavailable"
    assert ("unavailable", "unavailable") in seen
    assert all(line[0] != "ready" for line in seen)


def test_no_child_is_started_again_once_a_shutdown_signal_has_arrived(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A whole-tree TERM kills the children first; their supervisors must not answer.

    The server's own handler still runs after the children are told, and the
    signal is the real one, delivered to this process's main thread.
    """
    from therapy.server import app as app_mod

    heard: list[int] = []
    term_heard = asyncio.Event()

    def server_handler(signum: int, _frame: FrameType | None) -> None:
        heard.append(signum)
        term_heard.set()

    previous = signal.signal(signal.SIGTERM, server_handler)
    monkeypatch.setattr(app_mod, "_children_stopping", False)

    async def exercise() -> tuple[list[int], list[int | None], bool]:
        async with _inference(monkeypatch) as inference:
            pool = WorkerPoolSupervisor(
                worker_count=2,
                state_changed=lambda _state: None,
                liveness=_FAST,
                warm_timeout_s=_WARM_TIMEOUT_S,
            )
            monkeypatch.setattr(app_mod, "_inference_supervisor", inference)
            monkeypatch.setattr(app_mod, "_worker_pool", pool)
            async with _running(pool) as pool_task:
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                children = [
                    *(cast(int, worker.pid) for worker in pool.workers),
                    cast(int, inference.pid),
                ]
                restore = app_mod._stop_children_on_exit_signals()  # pyright: ignore[reportPrivateUsage]
                try:
                    os.kill(os.getpid(), signal.SIGTERM)
                    await asyncio.wait_for(term_heard.wait(), _HANG_GUARD_S)
                    for pid in children:
                        os.kill(pid, signal.SIGKILL)
                    await asyncio.wait_for(pool_task, _HANG_GUARD_S)
                    await progress.until(
                        lambda: inference.pid is None, "inference never exited",
                    )
                finally:
                    restore()
                after = [*(worker.pid for worker in pool.workers), inference.pid]
                return children, after, pool_task.done()

    try:
        children, after, pool_finished = asyncio.run(exercise())
    finally:
        signal.signal(signal.SIGTERM, previous)

    print(f"[shutdown] heard={heard} children={children} after={after}")
    assert heard == [signal.SIGTERM], "the server's own handler was not chained"
    assert after == [None, None, None], "a child was started after shutdown began"
    assert pool_finished, "the pool kept supervising after shutdown began"


def test_a_slot_that_cannot_be_started_is_retried_while_the_others_run_on(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spawn that fails is that slot's failure: reported, backed off, retried."""
    events = _recorded(monkeypatch)
    refusals = [2]

    async def exercise() -> tuple[WorkerProcessState, tuple[WorkerProcessState, ...]]:
        async with _inference(monkeypatch):
            pool = _pool(2)
            slot = pool._slots[1]  # pyright: ignore[reportPrivateUsage]
            spawn = slot._spawn  # pyright: ignore[reportPrivateUsage]

            async def refusing() -> asyncio.subprocess.Process:
                if refusals[0]:
                    refusals[0] -= 1
                    raise OSError(errno.EMFILE, "no file descriptors left")
                return await spawn()

            monkeypatch.setattr(slot, "_spawn", refusing)
            async with _running(pool):
                await progress.until(lambda: pool.workers[0].warm, "worker 1 never warmed")
                first = pool.workers[0]
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                return first, pool.workers

    first, after = asyncio.run(exercise())
    starts = [fields for name, fields in events if name == START_EVENT]

    print(f"[workers] first={first} after={after} starts={starts}")
    assert [
        (fields["outcome"], fields["error_type"], fields["index"]) for fields in starts
    ] == [("error", "OSError", 2)] * 2
    assert after[0] == first, "the slot that started fine was disturbed"
    assert after[1].warm, "the slot that could not be started was never retried"


def test_once_replacements_stop_the_current_worker_runs_on_until_it_is_stopped(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown begun forbids a replacement; terminating is still `stop`'s job."""

    async def exercise() -> tuple[
        WorkerProcessState, bool, WorkerPoolHealth, WorkerProcessState, bool
    ]:
        async with _inference(monkeypatch):
            pool = _pool(1)
            async with _running(pool) as pool_task:
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                (worker,) = pool.workers
                assert worker.pid is not None
                pool.begin_stopping()
                hellos = progress.hellos
                await progress.until(
                    lambda: progress.hellos > hellos, "the live worker was not watched",
                )
                ran_on = _alive(worker.pid)
                health = pool.health
                with suppress(ProcessLookupError):
                    os.kill(worker.pid, signal.SIGKILL)
                await asyncio.wait_for(pool_task, _HANG_GUARD_S)
                return worker, ran_on, health, pool.workers[0], pool_task.done()

    worker, ran_on, health, after_kill, finished = asyncio.run(exercise())

    print(f"[workers] worker={worker} ran_on={ran_on} health={health}")
    print(f"[workers] after_kill={after_kill} finished={finished}")
    assert ran_on, "the warm worker was terminated before anything stopped it"
    assert health == "ready"
    assert after_kill.pid is None, "the killed worker was replaced"
    assert finished, "the pool kept supervising a slot it may not refill"


def test_a_worker_that_stops_answering_is_reported_killed_and_replaced(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """A frozen worker loop: missed, missed, killed; unavailable from the first miss."""
    events = _recorded(monkeypatch)
    lines = _readiness_after_warm_up(monkeypatch, data_dir)

    async def exercise() -> tuple[
        WorkerProcessState, WorkerProcessState, list[tuple[str, str]]
    ]:
        async with _inference(monkeypatch):
            pool = _pool(1, _following(lines))
            async with _running(pool):
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                (frozen,) = pool.workers
                assert frozen.pid is not None
                os.kill(frozen.pid, signal.SIGSTOP)
                await progress.until(
                    lambda: (
                        pool.health == "ready"
                        and pool.workers[0].incarnation
                        not in (None, frozen.incarnation)
                    ),
                    "the frozen worker was never replaced by a warm new incarnation",
                )
                return frozen, pool.workers[0], list(lines)

    frozen, replacement, seen = asyncio.run(exercise())
    liveness = [fields for name, fields in events if name == UNRESPONSIVE_EVENT]

    print(f"[liveness] frozen={frozen} replacement={replacement}")
    print(f"[liveness] events={liveness} readiness={seen}")
    assert [(fields["outcome"], fields["count"]) for fields in liveness] == [
        ("missed", 1),
        ("missed", 2),
        ("killed", 3),
    ]
    assert {
        (
            fields["component"],
            fields["operation"],
            fields["index"],
            fields["incarnation"],
        )
        for fields in liveness
    } == {("worker", "liveness", 1, frozen.incarnation)}
    assert all(
        isinstance(fields["duration_ms"], float) and fields["duration_ms"] >= 0
        for fields in liveness
    )
    assert replacement.pid not in (None, frozen.pid)
    assert frozen.pid is not None
    assert not _alive(frozen.pid), "the frozen worker outlived its replacement"
    assert seen == [
        ("starting", "warming"),
        ("ready", "ready"),
        ("unavailable", "unavailable"),
        ("restarting", "unavailable"),
        ("ready", "ready"),
    ]


def test_a_worker_stopped_while_a_liveness_hello_is_in_flight_is_not_reported_missed(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopping a worker is not it failing to answer.

    The warm worker answers a liveness hello, and that answer is held until the
    pool's stop has let go of the worker's process: the answer then lands after
    the stop began, as one in flight does. Nothing about the worker's liveness
    may be read from it. Window: from the call to `stop` until the pool has
    finished stopping.
    """
    events = _recorded(monkeypatch)
    answered_hello = WorkerClient.hello
    held = asyncio.Event()
    stop_began = asyncio.Event()
    hold_next = [False]

    async def hello(
        self: WorkerClient, *, deadline_s: float = 2.0
    ) -> dict[str, object]:
        answer = await answered_hello(self, deadline_s=deadline_s)
        if hold_next[0]:
            hold_next[0] = False
            held.set()
            await stop_began.wait()
        return answer

    monkeypatch.setattr(WorkerClient, "hello", hello)

    async def exercise() -> list[dict[str, object]]:
        async with _inference(monkeypatch):
            pool = _pool(1)
            async with _running(pool):
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                hold_next[0] = True
                await asyncio.wait_for(held.wait(), _HANG_GUARD_S)
                stopping_from = len(events)
                stopping = asyncio.create_task(pool.stop())
                await progress.until(
                    lambda: pool.workers[0].pid is None,
                    "the stop never let go of the worker",
                )
                stop_began.set()
                await stopping
                return [
                    fields
                    for name, fields in events[stopping_from:]
                    if name == UNRESPONSIVE_EVENT
                ]

    after_stop = asyncio.run(exercise())

    print(f"[liveness] reported after stop={after_stop}")
    assert after_stop == [], "a deliberate stop was reported as a missed hello"


def test_a_worker_not_warm_by_its_deadline_is_failed_and_started_again(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, tmp_path: Path
) -> None:
    """A warm-up that never ends is a failed one, not a slot that is starting."""
    monkeypatch.setenv("THERAPY_WORKER_FIXTURE_HOLD_INDEX", "1")
    monkeypatch.setenv("THERAPY_WORKER_FIXTURE_RELEASE_PATH", str(tmp_path / "never"))
    events = _recorded(monkeypatch)
    lines = _readiness_after_warm_up(monkeypatch, data_dir)
    pids = progress.pids.setdefault(1, [])

    async def exercise() -> tuple[WorkerPoolHealth, list[tuple[str, str]]]:
        async with _inference(monkeypatch):
            pool = _pool(1, _following(lines), warm_timeout_s=1.0)
            async with _running(pool):

                await progress.until(
                    lambda: len(set(pids)) >= 2,
                    "the stuck worker was never started again",
                )
                return pool.health, list(lines)

    health, seen = asyncio.run(exercise())
    starts = [fields for name, fields in events if name == START_EVENT]

    print(f"[workers] pids={pids} health={health} starts={starts} readiness={seen}")
    assert starts[0]["outcome"] == "timeout"
    assert (starts[0]["index"], starts[0]["duration_ms"]) == (1, 1000.0)
    assert not _alive(pids[0]), "the stuck worker was left running"
    assert health == "unavailable"
    assert seen == [("starting", "warming"), ("unavailable", "unavailable")]


#: A child that ignores TERM, as a wedged worker does; it says when it is armed.
_IGNORES_TERM = (
    "import signal, sys, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "print('armed', flush=True)\n"
    "time.sleep(120)\n"
)


class _AlwaysWarm:
    """A control connection on which the slot's current child is always warm.

    It answers as whatever child the slot holds now, so liveness never kills a
    child on its own: only the ending under test does.
    """

    def __init__(self, slot: WorkerSupervisor) -> None:
        self._slot = slot

    async def hello(self, *, deadline_s: float = 2.0) -> dict[str, object]:
        del deadline_s
        return {
            "type": "hello",
            "warm": True,
            "pid": self._slot.pid,
            "index": self._slot.index,
            "incarnation": "ignores-term",
            "boot_id": self._slot.boot_id,
            "checks": {"stand_in": "ready"},
        }

    async def close(self) -> None:
        return None


def test_a_shutdown_during_a_recycle_still_kills_a_worker_that_ignores_term(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ending a child is TERM, then KILL five seconds on; a shutdown must not cut it.

    The recycle has sent TERM to a child that ignores it, and the pool is stopped
    before the five seconds are up. The stop must still see the child dead.
    """

    async def ignoring_term(self: WorkerSupervisor) -> asyncio.subprocess.Process:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _IGNORES_TERM,
            stdout=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        assert process.stdout is not None
        await process.stdout.readline()
        return process

    monkeypatch.setattr(WorkerSupervisor, "_spawn", ignoring_term)

    def always_warm(self: WorkerSupervisor) -> _AlwaysWarm:
        return _AlwaysWarm(self)

    monkeypatch.setattr(WorkerSupervisor, "_client", always_warm)
    victims: list[int] = []

    async def exercise() -> float:
        pool = _pool(1)
        async with _running(pool):
            await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
            pid = pool.workers[0].pid
            assert pid is not None
            victims.append(pid)
            pool.recycle()
            await progress.until(
                lambda: pool.workers[0].pid is None,
                "the recycle never began ending the worker",
            )
            started = time.monotonic()
            await asyncio.wait_for(pool.stop(), _HANG_GUARD_S)
            return time.monotonic() - started

    try:
        stopped_in = asyncio.run(exercise())
        survivors = [pid for pid in victims if _alive(pid)]
    finally:
        for pid in victims:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)

    print(f"[recycle] victims={victims} survivors={survivors} stop_s={stopped_in}")
    assert survivors == [], "a stop during a recycle left a TERM-ignoring worker"


#: A child that only has to stay alive: the slot's control connection is faked.
_STAYS_ALIVE = "import time\ntime.sleep(120)\n"


class _InferenceNotApplicable:
    """A test-mode worker's control connection: warm, with no inference to ask."""

    def __init__(self, slot: WorkerSupervisor) -> None:
        self._slot = slot
        self.asked = 0

    async def hello(self, *, deadline_s: float = 2.0) -> dict[str, object]:
        del deadline_s
        self.asked += 1
        return {
            "type": "hello",
            "warm": True,
            "pid": self._slot.pid,
            "index": self._slot.index,
            "incarnation": "c" * 32,
            "boot_id": self._slot.boot_id,
            "checks": {"turn_detection": "ready", "inference": "not_applicable"},
        }

    async def close(self) -> None:
        return None


def test_a_worker_with_no_inference_service_to_ask_is_warm_and_kept(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C2 §6.4 (S6): `inference: not_applicable` satisfies warm-up and liveness.

    A test-mode worker reports it, because test mode starts no inference
    service. Observe warm-up and ten answered liveness hellos. The outer
    hang guard only detects a missing event (three misses would kill it).
    RED at 9a246e1: `_hello_is_warm` requires every check `ready`, so the slot
    never turns warm. Mutation: require `ready` again -> RED.
    """

    async def stays_alive(self: WorkerSupervisor) -> asyncio.subprocess.Process:
        del self
        return await asyncio.create_subprocess_exec(
            sys.executable, "-c", _STAYS_ALIVE, start_new_session=True
        )

    clients: list[_InferenceNotApplicable] = []

    def not_applicable(self: WorkerSupervisor) -> _InferenceNotApplicable:
        client = _InferenceNotApplicable(self)
        clients.append(client)
        return client

    monkeypatch.setattr(WorkerSupervisor, "_spawn", stays_alive)
    monkeypatch.setattr(WorkerSupervisor, "_client", not_applicable)

    async def exercise() -> tuple[
        WorkerPoolHealth, WorkerProcessState | None, WorkerProcessState | None
    ]:
        pool = _pool(1)
        async with _running(pool):
            try:
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
            except TimeoutError:
                return pool.health, None, None
            first = pool.workers[0]
            await progress.until(
                lambda: progress.hellos >= 10, "ten liveness hellos never arrived",
            )
            return pool.health, first, pool.workers[0]

    health, first, later = asyncio.run(exercise())
    asked = sum(client.asked for client in clients)

    print(f"[not_applicable] health={health} first={first} later={later} asked={asked}")
    assert first is not None, (
        "a worker whose inference check does not apply never turned warm"
    )
    assert later is not None
    assert health == "ready"
    assert later.pid == first.pid, (
        "liveness replaced a worker that answered every hello"
    )
    assert later.incarnation == "c" * 32
    assert asked > 3, "liveness never asked the warm worker anything"


class _Incarnations:
    """An `IncarnationObserver` that remembers, in order, what it was told."""

    def __init__(self) -> None:
        self.heard: list[tuple[str, int, str]] = []

    def worker_warm(
        self,
        index: int,
        incarnation: str,
        socket_path: Path,
        boot_id: str,
        *,
        said_warm: bool,
    ) -> None:
        assert socket_path.exists()
        assert boot_id
        self.heard.append(("warm", index, incarnation))

    def worker_retiring(self, index: int, incarnation: str) -> None:
        self.heard.append(("retiring", index, incarnation))

    def worker_gone(self, index: int, incarnation: str) -> None:
        self.heard.append(("gone", index, incarnation))


def test_each_incarnation_is_announced_warm_and_gone_whenever_the_observer_came(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R19: a per-incarnation hook, and an observer late to the pool hears the first.

    Mutation: announce nothing on exit -> main holds a dead worker's slots -> RED.
    """
    observer = _Incarnations()

    async def exercise() -> tuple[str, str]:
        async with _inference(monkeypatch):
            pool = _pool(1)
            async with _running(pool):
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                pool.observe(observer)
                first = pool.workers[0]
                assert first.pid is not None
                assert first.incarnation is not None
                os.kill(first.pid, signal.SIGKILL)
                await progress.until(
                    lambda: len(observer.heard) == 4,
                    "the replacement was never announced",
                )
                replacement = pool.workers[0].incarnation
                assert replacement is not None
                return first.incarnation, replacement

    first, second = asyncio.run(exercise())

    print(f"[incarnations] {observer.heard}")
    # The pool's own stop ends the replacement, which is announced too.
    assert observer.heard[:4] == [
        ("warm", 1, first),
        ("retiring", 1, first),
        ("gone", 1, first),
        ("warm", 1, second),
    ]


def test_a_worker_that_only_misses_a_hello_is_not_announced_gone(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LD10: frozen is not dead until the policy kills it. Mutation: announce on
    `_set_warm(False)` -> one missed hello frees a working slot -> RED."""
    observer = _Incarnations()

    async def exercise() -> list[tuple[str, int, str]]:
        async with _inference(monkeypatch):
            pool = WorkerPoolSupervisor(
                worker_count=1,
                state_changed=lambda _state: None,
                liveness=LivenessSettings(
                    interval_s=0.05, deadline_s=0.2, misses=1_000
                ),
                warm_timeout_s=_WARM_TIMEOUT_S,
            )
            async with _running(pool):
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                pool.observe(observer)
                pid = pool.workers[0].pid
                assert pid is not None
                os.kill(pid, signal.SIGSTOP)
                try:
                    await progress.until(
                        lambda: pool.health == "unavailable",
                        "the frozen worker was never noticed",
                    )
                    return list(observer.heard)
                finally:
                    os.kill(pid, signal.SIGCONT)

    heard = asyncio.run(exercise())

    assert [kind for kind, _index, _incarnation in heard] == ["warm"]


def _no_notifications(session_id: str) -> int:
    del session_id
    return 0


def _no_claims(pc_id: str) -> tuple[str, ...]:
    del pc_id
    return ()


def _owes_nothing(session_id: str) -> frozenset[str]:
    """No voice work is ever accepted here."""
    del session_id
    return frozenset()


def _owing_nobody(accepted_since: datetime, after: str | None, limit: int) -> list[str]:
    """No voice work is ever accepted here."""
    del accepted_since, after, limit
    return []


def _dispatcher(*, attach_within_s: float | None = None) -> WorkerDispatcher:
    return WorkerDispatcher(
        worker_count=1,
        leases=LeaseClock(1),
        ledger=PushLedger(_no_notifications),
        resume_grace_s=0.0,
        release_claims=_no_claims,
        owes_work=_owes_nothing,
        owing_sessions=_owing_nobody,
        close_attempts=_no_notifications,
        finalizer=NoFinalizer(),
        attach_within_s=attach_within_s,
    )


def test_a_recycle_takes_every_worker_out_of_assignment_in_its_own_tick(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R22, LD14: the freeze ends in the tick `recycle` runs, so the next offer must
    find no old incarnation, whose keys went stale with the data. The real pool over
    the real dispatcher. Mutation: no retiring signal -> the offer lands on it -> RED."""

    async def exercise() -> None:
        async with _inference(monkeypatch):
            pool = _pool(1)
            dispatcher = _dispatcher()
            async with _running(pool):
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                pool.observe(dispatcher)
                await progress.until(
                    lambda: len(dispatcher.host_lanes()) == 1, "the worker attached"
                )
                pool.recycle()
                with pytest.raises(VoiceWarming):
                    await dispatcher.negotiate(
                        WebRTCOffer(sdp="v=0", type="offer"),
                        SessionTarget(session_id=None, new_session=True),
                    )
                await dispatcher.close()

    asyncio.run(exercise())


def test_a_worker_retired_before_it_warmed_is_never_offered_to_anyone(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R22: warm is not assignable once retired. Mutation: announce it anyway -> main
    attaches an incarnation it can assign until `replace_retired` ends it -> RED."""
    observer = _Incarnations()

    async def exercise() -> str | None:
        async with _inference(monkeypatch):
            pool = _pool(1)
            pool.observe(observer)
            async with _running(pool):
                await progress.until(
                    lambda: pool.workers[0].pid is not None, "no child to retire"
                )
                pool.recycle()
                await progress.until(
                    lambda: pool.health == "ready", "the replacement never warmed"
                )
                return pool.workers[0].incarnation

    fresh = asyncio.run(exercise())

    assert fresh is not None
    assert observer.heard[0] == ("warm", 1, fresh)


def test_a_terminated_worker_ends_while_main_still_holds_its_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R22, review 5: `serve_forever`, cancelled, waits in `wait_closed` for connections
    only main can close, so `run()`'s `finally` never ran and the journal stayed open
    until SIGKILL. A real worker, its control and hello connections held. Mutation:
    `serve_forever` back, or its connections left open -> no exit -> RED."""

    async def exercise() -> int | None:
        async with _inference(monkeypatch):
            pool = _pool(1)
            async with _running(pool):
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                slot = pool._slots[0]  # pyright: ignore[reportPrivateUsage]
                process = slot._process  # pyright: ignore[reportPrivateUsage]
                incarnation = pool.workers[0].incarnation
                assert process is not None
                assert incarnation is not None
                control = WorkerControl(
                    slot.socket_path,
                    envelope=ControlEnvelope(slot.boot_id, 1, incarnation),
                    worker_count=1,
                )
                await control.connect()
                try:
                    process.terminate()
                    await asyncio.wait_for(process.wait(), _HANG_GUARD_S)
                finally:
                    await control.close()
                return process.returncode

    assert asyncio.run(exercise()) == 0


#: No liveness hello inside these tests: only main's own connects meet a hidden socket.
_NO_HELLO = LivenessSettings(interval_s=600.0, deadline_s=5.0, misses=3)


def _hidden(socket_path: Path) -> Path:
    """The socket under another name: a connect to its own finds nobody to accept it."""
    hidden = socket_path.with_name(f"{socket_path.stem}.hidden")
    socket_path.rename(hidden)
    return hidden


def _attach_reports(log: io.StringIO) -> list[dict[str, object]]:
    """Main's own word on each attach that did not simply succeed."""
    return [
        record
        for record in map(json.loads, log.getvalue().splitlines())
        if record.get("event.name") == "voice.dispatch"
        and record.get("operation") == "attach"
    ]


def _quiet_pool(
    state_changed: Callable[[WorkerPoolHealth], None],
) -> WorkerPoolSupervisor:
    return WorkerPoolSupervisor(
        worker_count=1,
        state_changed=state_changed,
        liveness=_NO_HELLO,
        warm_timeout_s=_WARM_TIMEOUT_S,
    )


def test_a_warm_worker_main_cannot_reach_at_first_is_attached_once_it_can(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """R24: an attach that fails while its incarnation is alive is tried again. The real
    pool, worker and dispatcher; the fault is the socket's name, gone when main first
    connects and back once that connect has failed. Window (G-17): from that failure to
    `_HANG_GUARD_S`, past the attach's own bound. RED if the lane never comes:
    `host_lanes() == ()`. Mutation: no retry -> RED."""

    async def exercise() -> tuple[list[dict[str, object]], list[int]]:
        async with _inference(monkeypatch):
            pool = _quiet_pool(lambda _state: None)
            dispatcher = _dispatcher()
            async with _running(pool):
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                socket_path = pool._slots[0].socket_path  # pyright: ignore[reportPrivateUsage]
                try:
                    hidden = _hidden(socket_path)
                    try:
                        pool.observe(dispatcher)
                        await progress.until(
                            lambda: bool(_attach_reports(broad_log)),
                            "main's first connect never failed",
                        )
                    finally:
                        hidden.rename(socket_path)
                    await progress.until(
                        lambda: len(dispatcher.host_lanes()) == 1,
                        "the worker was never attached once it could be reached",
                    )
                    return (
                        _attach_reports(broad_log),
                        [host.index for host in dispatcher.host_lanes()],
                    )
                finally:
                    await dispatcher.close()

    reports, attached = asyncio.run(exercise())

    outcomes = [
        (r.get("outcome"), r.get("count"), r.get("duration_ms")) for r in reports
    ]
    print(f"[r24] attached={attached} reports={outcomes}")
    assert reports[0]["outcome"] == "error", "the first connect did not fail"
    assert attached == [1]


def _liveness_for_main(
    monkeypatch: pytest.MonkeyPatch, liveness: LivenessSettings
) -> None:
    """What main's attach derives its bound from: `THERAPY_WORKER_HELLO_*`."""
    monkeypatch.setenv("THERAPY_WORKER_HELLO_INTERVAL_S", str(liveness.interval_s))
    monkeypatch.setenv("THERAPY_WORKER_HELLO_DEADLINE_S", str(liveness.deadline_s))
    monkeypatch.setenv("THERAPY_WORKER_HELLO_MISSES", str(liveness.misses))


def test_a_warm_worker_main_never_reaches_is_reported_and_not_called_ready(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO, data_dir: Path
) -> None:
    """R24, past the bound: said as an error, and `/ready`'s worker line stops calling
    the pool ready, as for a pool that cannot serve. Its supervisor still has it warm
    and alive: it is not dead (LD10). Window (G-17): the hidden socket, from the pool's
    notice to `_HANG_GUARD_S`, past the attach's own bound. RED if no `unreachable` report,
    or `workers` reads `ready` with the worker unreached."""
    from therapy.server import app as app_mod

    # Main's bound at these, 4.0 s; the pool's own (`_NO_HELLO`) never asks.
    _liveness_for_main(
        monkeypatch, LivenessSettings(interval_s=0.5, deadline_s=0.5, misses=1)
    )
    lines = _readiness_after_warm_up(monkeypatch, data_dir)

    async def exercise() -> tuple[
        tuple[str, str], tuple[str, str], list[dict[str, object]], bool, bool
    ]:
        async with _inference(monkeypatch):
            pool = _quiet_pool(_following(lines))
            dispatcher = _dispatcher()
            monkeypatch.setattr(app_mod, "_voice_gateway", dispatcher)
            async with _running(pool):
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                incarnation = pool.workers[0].incarnation
                socket_path = pool._slots[0].socket_path  # pyright: ignore[reportPrivateUsage]
                try:
                    before = await asyncio.to_thread(_ready_lines)
                    hidden = _hidden(socket_path)
                    try:
                        pool.observe(dispatcher)
                        await progress.until(
                            lambda: any(
                                report.get("outcome") == "unreachable"
                                for report in _attach_reports(broad_log)
                            ),
                            "main never said it could not reach a warm worker",
                        )
                        after = await asyncio.to_thread(_ready_lines)
                        still_warm = pool.workers[0].warm
                        same = pool.workers[0].incarnation == incarnation
                    finally:
                        hidden.rename(socket_path)
                    return before, after, _attach_reports(broad_log), still_warm, same
                finally:
                    await dispatcher.close()

    before, after, reports, still_warm, same = asyncio.run(exercise())

    print(
        f"[r24] before={before} after={after} still_warm={still_warm} "
        f"same_incarnation={same} reports="
        f"{[(r.get('outcome'), r.get('count'), r.get('duration_ms')) for r in reports]}"
    )
    assert before[0] == "ready", "the pool was not ready before the fault"
    assert [report.get("outcome") for report in reports] == ["error", "unreachable"]
    assert after[0] == "unavailable", "a worker nobody can reach passed for ready"
    assert still_warm, "the supervisor stopped calling it warm"
    assert same, "the incarnation was replaced: this is not the case under test"


@pytest.mark.parametrize(
    "liveness",
    [LivenessSettings(interval_s=0.5, deadline_s=1.0, misses=3), LivenessSettings()],
    ids=["short_interval", "defaults"],
)
def test_main_never_calls_a_worker_unreachable_before_its_supervisor_replaces_it(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO, liveness: LivenessSettings
) -> None:
    """R24, R26 (C7b): a worker nobody can reach is the supervisor's to kill and replace,
    so main's bound lies past the supervisor's whole horizon: each `hello` waits out its
    deadline (or the exit grace), not just the interval. The real pool, worker and
    dispatcher; the fault is a frozen loop (the supervisor's `hello` stalls) behind a
    socket whose name is gone (main's connect is refused). Window (G-17): from the pool's
    notice to the replacement's attach, with a hang guard, past the kill
    (~3.5 s, ~17 s) and past main's bound before C7b (2.5 s, 10 s). RED: an
    `unreachable` report, i.e. outcomes `['error', 'unreachable']`. Mutation: the bound
    back to `(misses + 2) * interval_s` -> RED at both cadences."""
    events = _recorded(monkeypatch)
    _liveness_for_main(monkeypatch, liveness)

    async def exercise() -> tuple[
        WorkerProcessState, WorkerProcessState, list[dict[str, object]]
    ]:
        async with _inference(monkeypatch):
            pool = WorkerPoolSupervisor(
                worker_count=1,
                state_changed=lambda _state: None,
                liveness=liveness,
                warm_timeout_s=_WARM_TIMEOUT_S,
            )
            dispatcher = _dispatcher()
            async with _running(pool):
                await asyncio.wait_for(pool.wait_warm(), _HANG_GUARD_S)
                (frozen,) = pool.workers
                assert frozen.pid is not None
                socket_path = pool._slots[0].socket_path  # pyright: ignore[reportPrivateUsage]
                try:
                    _hidden(socket_path)
                    os.kill(frozen.pid, signal.SIGSTOP)
                    pool.observe(dispatcher)
                    await progress.until(
                        lambda: len(dispatcher.host_lanes()) == 1,
                        "the frozen worker's replacement was never attached",
                    )
                    return frozen, pool.workers[0], _attach_reports(broad_log)
                finally:
                    await dispatcher.close()

    frozen, replacement, reports = asyncio.run(exercise())
    kills = [
        fields
        for name, fields in events
        if name == UNRESPONSIVE_EVENT
        and fields["outcome"] == "killed"
        and fields["incarnation"] == frozen.incarnation
    ]
    outcomes = [report.get("outcome") for report in reports]

    print(
        f"[c7b] liveness={liveness} killed_since_reply_ms="
        f"{[fields['duration_ms'] for fields in kills]} attach_reports="
        f"{[(r.get('outcome'), r.get('count'), r.get('duration_ms')) for r in reports]}"
    )
    assert kills, "the supervisor never killed the frozen worker"
    assert replacement.incarnation not in (None, frozen.incarnation)
    assert outcomes == ["error"], "main gave up before the supervisor replaced it"


#: R24's bound, pinned (R26, C7b): the supervisor's horizon (`killed_within_s`), the
#: attach's longest pause and its 1 s margin, at one miss. A longer interval, then a
#: longer deadline; each bound lies between two of the attach's tries, 0.35 s from them.
_BOUND_AT = (
    (LivenessSettings(interval_s=0.8, deadline_s=0.1, misses=1), 3.9),
    (LivenessSettings(interval_s=1.8, deadline_s=0.1, misses=1), 4.9),
    (LivenessSettings(interval_s=0.8, deadline_s=1.1, misses=1), 4.9),
)
#: The attach's longest pause between tries: main gives up within one of its bound.
_LONGEST_PAUSE_S = 1.0


def _nobody_serves(directory: Path) -> Path:
    """A warm worker nobody can reach: its socket's name, with nothing behind it."""
    return directory / "nobody.sock"


def _unreachable_reports(log: io.StringIO) -> list[dict[str, object]]:
    return [
        report
        for report in _attach_reports(log)
        if report.get("outcome") == "unreachable"
    ]


def test_main_gives_up_reaching_a_warm_worker_on_its_supervisors_clock(
    progress: _Progress,
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO, tmp_path: Path
) -> None:
    """R26 (merge review P3-2, P3-3), C7b: the bound follows `THERAPY_WORKER_HELLO_*`, as
    the pool's own watch does, so main gives up no sooner than the supervisor's horizon,
    and a longer interval or deadline lengthens it. Window (G-17): each run, from the
    warm notice to main's `unreachable` report, inside `_HANG_GUARD_S`. RED at
    `(misses + 2) * interval_s`: 2.4 s at the first and last rows, so main gives up at
    ~1.55 s, a pause and more short of 3.9 s. Mutation: that formula back -> RED."""

    async def given_up_after(liveness: LivenessSettings) -> float:
        _liveness_for_main(monkeypatch, liveness)
        dispatcher = _dispatcher()
        before = len(_unreachable_reports(broad_log))
        try:
            dispatcher.worker_warm(
                1, uuid.uuid4().hex, _nobody_serves(tmp_path), _BOOT_ID, said_warm=True
            )
            await progress.until(
                lambda: len(_unreachable_reports(broad_log)) > before,
                "main never gave up reaching a worker nobody serves",
            )
        finally:
            await dispatcher.close()
        report = _unreachable_reports(broad_log)[before]
        return cast(float, report["duration_ms"]) / 1000

    async def exercise() -> list[float]:
        return [await given_up_after(liveness) for liveness, _ in _BOUND_AT]

    gave_up = asyncio.run(exercise())
    print(
        f"[c7b] gave_up_after_s={[round(after, 3) for after in gave_up]} bounds_s="
        f"{[bound for _, bound in _BOUND_AT]} horizons_s="
        f"{[round(liveness.killed_within_s, 3) for liveness, _ in _BOUND_AT]} "
        f"longest_pause_s={_LONGEST_PAUSE_S}"
    )
    for (liveness, bound), after in zip(_BOUND_AT, gave_up, strict=True):
        assert after <= bound, f"main tried past its bound at {liveness}"
        assert after >= bound - _LONGEST_PAUSE_S, f"a pause too soon at {liveness}"
        assert after >= liveness.killed_within_s, f"inside the horizon at {liveness}"
    (_, base_bound), _, _ = _BOUND_AT
    _, longer_interval, longer_deadline = gave_up
    assert longer_interval > base_bound, "a longer interval did not lengthen the bound"
    assert longer_deadline > base_bound, "a longer deadline did not lengthen the bound"


def test_a_warm_worker_gone_during_mains_last_connect_is_not_called_unreachable(
    progress: _Progress,
    broad_log: io.StringIO, tmp_path: Path
) -> None:
    """R26 (merge review P3-1): past the bound, main asks again whether the incarnation
    is still the one to attach. Main runs on uvloop (`uvicorn.run`, loop "auto"), where
    a connect to a socket nobody serves fails a tick later, so `worker_gone` can land
    inside it; stdlib asyncio fails it before yielding. A 3 ms bound, given outright as
    no setting gives one below the exit grace (C7b), makes the first connect the last.
    Window (G-17): from the warm notice to main's report of that connect's failure,
    after which `_reached` has decided. RED if `unreachable_workers()` reads `(1,)`, or an
    `unreachable` report is made. Mutation: no re-check -> RED."""

    async def exercise() -> tuple[tuple[int, ...], list[dict[str, object]]]:
        dispatcher = _dispatcher(attach_within_s=0.003)
        incarnation = uuid.uuid4().hex
        try:
            dispatcher.worker_warm(
                1, incarnation, _nobody_serves(tmp_path), _BOOT_ID, said_warm=True
            )
            # One turn: the attach, queued first, runs into its connect and waits there.
            await asyncio.sleep(0)
            dispatcher.worker_gone(1, incarnation)
            await progress.until(
                lambda: bool(_attach_reports(broad_log)), "main's connect never failed"
            )
            return tuple(dispatcher.unreachable_workers()), _attach_reports(broad_log)
        finally:
            await dispatcher.close()

    unreached, reports = asyncio.run(exercise(), loop_factory=uvloop.new_event_loop)

    outcomes = [report.get("outcome") for report in reports]
    print(f"[r26] unreached={unreached} outcomes={outcomes}")
    assert outcomes[0] == "error", "the connect `worker_gone` landed in did not fail"
    assert unreached == (), "a worker gone during main's last connect read unreachable"
    assert "unreachable" not in outcomes, "a gone worker was reported unreachable"
