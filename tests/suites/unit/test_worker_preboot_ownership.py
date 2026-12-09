"""The pool and server must join a prior boot's exact pinned signalling."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Final, Literal, cast

import pytest

from therapy import supervision
from therapy.dialogue import outreach
from therapy.memory.store import CONNECT_TIMEOUT_S
from therapy.observability import capture, profiling
from therapy.server import app as server
from therapy.voice.workers import boot_record
from therapy.voice.workers import supervisor as workers
from therapy.voice.workers.boot_record import (
    BootRecord,
    DataDirOwnership,
    RecordedWorker,
    RecordHeldElsewhere,
    ownership_lock,
)

_HOST: Final = "fixture-host"
_START: Final = 1234


def _without_unrelated_startup(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> None:
    """Use real lifespan, pool creation and lock ownership; do not start services."""
    async def nothing(*_args: object, **_kwargs: object) -> None:
        return

    def no_profile(*_args: object, **_kwargs: object) -> None:
        return

    class InertScheduler:
        def __init__(self, service: object) -> None:
            return

        async def run(self) -> None:
            return

        def stop(self) -> None:
            return

    class InertReader:
        start = close = nothing

    monkeypatch.setenv("THERAPY_DATA_DIR", str(data_dir))
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_VOICE_WORKERS", "1")
    monkeypatch.setenv("THERAPY_GC_FREEZE", "0")
    monkeypatch.delenv("THERAPY_E2E_WARM_PROGRESS", raising=False)
    monkeypatch.setattr(server, "OfferSnapshotReader", InertReader)
    monkeypatch.setattr(server, "_data_dir_ownership", None)
    monkeypatch.setattr(server, "_worker_pool", None)
    monkeypatch.setattr(server, "_inference_supervisor", None)
    monkeypatch.setattr(server, "_voice_gateway", None)
    monkeypatch.setattr(server, "_stop_children_on_exit_signals", lambda: lambda: None)
    monkeypatch.setattr(server, "_recover_voice_intakes", lambda: None)
    monkeypatch.setattr(server, "_build_the_outbound_tls_context", lambda: None)
    monkeypatch.setattr(server, "_prewarm_test_voice", nothing)
    monkeypatch.setattr(server, "_catch_up_on_finalization", nothing)
    monkeypatch.setattr(server, "_drain_destructive_operations", nothing)
    monkeypatch.setattr(server, "proactivity_service", object)
    monkeypatch.setattr(outreach, "ProactivityScheduler", InertScheduler)
    monkeypatch.setattr(capture, "start_capture", nothing)
    monkeypatch.setattr(profiling, "start_profiling", no_profile)
    monkeypatch.setattr(profiling, "stop_profiling", lambda: None)


@pytest.mark.parametrize(
    ("lifespan", "cancel_lifespan"),
    [(False, False), (True, False), (True, True)],
    ids=["standalone-lock", "lifespan-lock", "cancelled-lifespan"],
)
def test_stop_joins_the_prior_boots_pinned_term_poll_before_releasing_ownership(
    lifespan: bool, cancel_lifespan: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an owned inert subprocess takes signals through the portable pin seam."""
    if lifespan:
        _without_unrelated_startup(monkeypatch, tmp_path)

    async def exercise() -> None:
        earlier = await asyncio.create_subprocess_exec(
            sys.executable, "-c",
            "import signal,sys; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); sys.stdin.buffer.read()",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, start_new_session=True,
        )
        pin = os.open(tmp_path / "owned-pin", os.O_CREAT | os.O_RDONLY, 0o600)
        real_close = os.close
        real_release = BootRecord.release
        real_unlock = DataDirOwnership.release
        record_path = tmp_path / "voice-workers.json"
        lock = ownership_lock(record_path)
        trace: list[str] = []
        pin_closed = False
        late_spawn: list[int] = []
        parked, permit_poll, slots_joined, leave = (
            asyncio.Event(), asyncio.Event(), asyncio.Event(), asyncio.Event(),
        )
        pool_runners: list[asyncio.Task[None]] = []
        pools: list[ProbePool] = []
        tasks: list[asyncio.Task[None]] = []
        clock = 0.0

        class Clock:
            def time(self) -> float:
                return clock

        async def poll(_delay: float) -> None:
            nonlocal clock
            parked.set()
            try:
                await permit_poll.wait()
            except asyncio.CancelledError:
                trace.append("poll-cancelled")
                raise
            clock = boot_record._TERMINATED_WITHIN_S  # pyright: ignore[reportPrivateUsage]

        def deliver(fd: int, signum: signal.Signals) -> None:
            assert fd == pin
            assert earlier.returncode is None
            trace.append(signum.name)
            earlier.send_signal(signum)

        def identity(pid: int) -> tuple[str, int] | None:
            return ("R", _START) if pid == earlier.pid else None

        def pin_owned(pid: int) -> int | Literal["gone"]:
            return pin if pid == earlier.pid else "gone"

        def ended(fd: int) -> bool:
            assert fd == pin
            return earlier.returncode is not None

        def close(fd: int) -> None:
            nonlocal pin_closed
            if fd == pin and not pin_closed:
                pin_closed = True
                trace.append("pin-closed")
            real_close(fd)

        def release(record: BootRecord) -> None:
            trace.append("record-release")
            real_release(record)

        def unlock(ownership: DataDirOwnership) -> None:
            trace.append("unlock")
            real_unlock(ownership)

        class Slot(workers.WorkerSupervisor):
            async def _spawn(self) -> asyncio.subprocess.Process:
                late_spawn.append(self.index)
                raise AssertionError("the pool spawned during shutdown")

            async def stop(self) -> None:
                task = asyncio.current_task()
                assert task is not None
                loop = asyncio.get_running_loop()
                # The pool's gather consumes this empty-slot settlement first.
                task.add_done_callback(lambda _done: loop.call_soon(loop.call_soon, slots_joined.set))
                await super().stop()

        class ProbePool(workers.WorkerPoolSupervisor):
            async def run(self) -> None:
                pools.append(self)
                runner = asyncio.current_task()
                assert runner is not None
                pool_runners.append(cast(asyncio.Task[None], runner))
                await super().run()

        async def serve() -> None:
            async with server.lifespan(server.app):
                await leave.wait()

        def assert_held(witness: str) -> None:
            try:
                contender = DataDirOwnership.take(lock)
            except RecordHeldElsewhere:
                return
            if contender is not None:
                contender.release()
            pytest.fail(witness)

        try:
            async with asyncio.timeout(CONNECT_TIMEOUT_S):
                assert earlier.stdout is not None
                assert await earlier.stdout.readline() == b"ready\n"
                before = BootRecord(record_path, boot_id="fixture-earlier")
                assert before.claim()
                before.start()
                before.remember(RecordedWorker(1, earlier.pid, _START, _HOST))
                before.release()
                monkeypatch.setattr(boot_record, "host_boot_id", lambda: _HOST)
                monkeypatch.setattr(boot_record, "_identity", identity)
                monkeypatch.setattr(boot_record, "_pinned", pin_owned)
                monkeypatch.setattr(boot_record, "_signal", deliver)
                monkeypatch.setattr(boot_record, "_ended", ended)
                monkeypatch.setattr(boot_record, "asyncio", SimpleNamespace(
                    get_running_loop=Clock, sleep=poll, gather=asyncio.gather,
                ))
                monkeypatch.setattr(os, "close", close)
                monkeypatch.setattr(BootRecord, "release", release)
                monkeypatch.setattr(DataDirOwnership, "release", unlock)
                monkeypatch.setattr(workers, "WorkerSupervisor", Slot)
                monkeypatch.setattr(workers, "WorkerPoolSupervisor", ProbePool)
                if lifespan:
                    shutdown = asyncio.create_task(serve())
                    tasks.append(shutdown)
                    await parked.wait()
                    leave.set()
                else:
                    pool = ProbePool(
                        worker_count=1, state_changed=lambda _state: None, record_path=record_path,
                        liveness=supervision.LivenessSettings(), warm_timeout_s=CONNECT_TIMEOUT_S,
                    )
                    tasks.append(asyncio.create_task(pool.run()))
                    await parked.wait()
                    shutdown = asyncio.create_task(pool.stop())
                    tasks.append(shutdown)
                await slots_joined.wait()
                assert trace == ["SIGTERM"], "shutdown released ownership while an earlier boot could still signal"
                assert not shutdown.done()
                assert_held("the preboot lock was not held during shutdown")
                if not lifespan:
                    # Cancelling the run joiner must not cancel the actual pinned operation.
                    [runner] = pool_runners
                    runner.cancel()
                if cancel_lifespan:
                    shutdown.cancel()
                    [cancelled] = await asyncio.gather(shutdown, return_exceptions=True)
                    assert isinstance(cancelled, asyncio.CancelledError)
                    assert_held("cancelling the lifespan opened the lock before the preboot actor settled")
                    [owner] = pools
                    shutdown = asyncio.create_task(owner.stop())
                    tasks.append(shutdown)
                permit_poll.set()
                [stop_result] = await asyncio.gather(shutdown, return_exceptions=True)
                assert "poll-cancelled" not in trace, (
                    "the run joiner abandoned the exact preboot actor or released its lock early"
                )
                if isinstance(stop_result, BaseException):
                    raise stop_result
                expected = ["SIGTERM", "SIGKILL", "pin-closed", "record-release", "unlock"]
                if cancel_lifespan:
                    expected.insert(1, "unlock")
                elif lifespan:
                    expected.append("unlock")
                assert trace == expected, (
                    "the run joiner abandoned the exact preboot actor or released its lock early"
                )
                assert await earlier.wait() == -signal.SIGKILL
                assert late_spawn == []
                successor = DataDirOwnership.take(lock)
                assert successor is not None
                successor.release()
        finally:
            permit_poll.set()
            leave.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            if cancel_lifespan:
                await asyncio.gather(*(pool.stop() for pool in pools), return_exceptions=True)
            if earlier.stdin is not None:
                earlier.stdin.close()
            await earlier.wait()
            if not pin_closed:
                real_close(pin)

    asyncio.run(exercise())


def test_preboot_cannot_return_on_one_fault_while_another_pin_can_still_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even an exceptional preboot operation owns every sibling to settlement."""
    record_path = tmp_path / "voice-workers.json"
    earlier = BootRecord(record_path, boot_id="previous")
    assert earlier.claim()
    try:
        earlier.start()
        earlier.remember(RecordedWorker(1, os.getpid(), _START, _HOST))
        earlier.remember(RecordedWorker(2, os.getpid(), _START, _HOST))
    finally:
        earlier.release()
    record = BootRecord(record_path, boot_id="current")

    async def exercise() -> None:
        first_entered, finish_first, second_settled = asyncio.Event(), asyncio.Event(), asyncio.Event()
        order: list[str] = []
        fault = OSError("first failed signalling operation")

        async def end(worker: RecordedWorker) -> None:
            if worker.index == 1:
                first_entered.set()
                await finish_first.wait()
                order.append("other-actor-settled")
                return
            await first_entered.wait()
            task = asyncio.current_task()
            assert task is not None
            asyncio_loop = asyncio.get_running_loop()
            # The real gather receives this actor's exception before the test proceeds.
            task.add_done_callback(lambda _done: asyncio_loop.call_soon(second_settled.set))
            raise fault

        async def settle() -> Exception | None:
            try:
                await boot_record.end_earlier_boots(record)
            except Exception as error:
                return error
            finally:
                order.append("preboot-returned")
                record.release()
            return None

        monkeypatch.setattr(boot_record, "_end", end)
        running = asyncio.create_task(settle())
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT_S):
                await second_settled.wait()
                assert not running.done(), "one failed action abandoned another earlier-boot actor"
                with pytest.raises(RecordHeldElsewhere):
                    DataDirOwnership.take(ownership_lock(record_path))
                finish_first.set()
                assert await running is fault
                assert order == ["other-actor-settled", "preboot-returned"]
        finally:
            first_entered.set()
            finish_first.set()
            await running

    asyncio.run(exercise())
