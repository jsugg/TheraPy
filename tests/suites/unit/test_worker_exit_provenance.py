"""Only a reaped child may authorize death-tagged release of its peer's claim."""

from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path
from typing import Final, cast
from unittest.mock import Mock
from uuid import uuid4

import pytest

from therapy import supervision
from therapy.memory.store import CONNECT_TIMEOUT_S, MemoryStore
from therapy.voice.workers import recovery
from therapy.voice.workers import supervisor as workers
from therapy.voice.workers.boot_record import (
    BootRecord,
    DataDirOwnership,
    RecordHeldElsewhere,
    ownership_lock,
)
from therapy.voice.workers.client import WorkerClient
from therapy.voice.workers.dispatch_state import AccountId, PcId

_EXIT_EVENT: Final = "worker.process_exited"
# One store wait bounds the observation; the owned process only reads its pipe.
_GUARD_S: Final = CONNECT_TIMEOUT_S
_INCARNATION: Final = "a" * 32
_BOOT: Final = "b" * 32


@pytest.mark.parametrize(
    "end",
    ["normal", "watch-error", "cancel", "cancel-during-stop", "cancel-again", "cancel-both-joins", "pool-joins-notification"],
)
def test_worker_death_release_waits_for_its_exact_child(
    end: str, data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hold termination before signalling a live, inert child; then reap it."""
    store = MemoryStore(data_dir)
    session, turn = uuid4().hex, uuid4().hex
    peer = PcId("original-peer")
    store.accept_voice_intake(session, turn, b"\x10\x00", 16_000)
    first = store.claim_voice_intake(turn, claimant=f"{peer}:original")
    assert first is not None

    async def exercise() -> None:
        child: asyncio.subprocess.Process | None = None
        watching, break_watch, control_closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        ending, allow_end, released = asyncio.Event(), asyncio.Event(), asyncio.Event()
        settling = asyncio.Event()
        pool_joined_slot = asyncio.Event()
        reaped, awaiting_notice, allow_notice = asyncio.Event(), asyncio.Event(), asyncio.Event()
        lose_watcher = end in {"cancel-both-joins", "pool-joins-notification"}
        retired: list[str] = []
        notices: list[tuple[str, dict[str, object], int | None]] = []
        failures: list[tuple[str, Exception]] = []
        end_child = supervision._end  # pyright: ignore[reportPrivateUsage]

        class Control:
            def __init__(self, process: asyncio.subprocess.Process, boot_id: str) -> None:
                self.process = process
                self.boot_id = boot_id
                self.warm = False

            async def hello(self, *, deadline_s: float) -> dict[str, object]:
                if self.warm:
                    watching.set()
                    await break_watch.wait()
                    raise RuntimeError("injected watch error")
                self.warm = True
                return {
                    "warm": True, "index": 1, "pid": self.process.pid,
                    "incarnation": _INCARNATION, "boot_id": self.boot_id,
                    "checks": {"stt": "ready"},
                }

            async def close(self) -> None:
                control_closed.set()

        class Slot(workers.WorkerSupervisor):
            async def _spawn(self) -> asyncio.subprocess.Process:
                nonlocal child
                self.socket_path.touch()
                child = await asyncio.create_subprocess_exec(
                    sys.executable, "-c", "import sys; sys.stdin.buffer.read()",
                    stdin=asyncio.subprocess.PIPE, start_new_session=True,
                )
                real_wait = child.wait

                async def wait() -> int:
                    status = await real_wait()
                    if end == "pool-joins-notification" and reaped.is_set():
                        awaiting_notice.set()
                        await allow_notice.wait()
                    return status

                monkeypatch.setattr(child, "wait", wait)
                return child

            def _client(self) -> WorkerClient:
                assert child is not None
                return cast(WorkerClient, Control(child, self.boot_id))

            async def stop(self) -> None:
                pool_joined_slot.set()
                await super().stop()

        async def hold_end(process: asyncio.subprocess.Process) -> None:
            ending.set()
            await allow_end.wait()
            await end_child(process)
            reaped.set()

        def observer_event(name: str, **fields: object) -> None:
            if name == _EXIT_EVENT:
                notices.append(("exit", fields, None if child is None else child.returncode))

        def recovery_event(_name: str, **fields: object) -> None:
            if fields.get("operation") == "death_release":
                notices.append(("release", fields, None if child is None else child.returncode))
            if fields.get("operation") == "release" and fields.get("outcome") == "released":
                released.set()

        def report(operation: str, error: Exception) -> None:
            failures.append((operation, error))

        def changed(warm: bool) -> None:
            if not warm and watching.is_set():
                settling.set()

        coordinator = recovery.SessionRecoveries(
            release_claims=store.release_voice_intake_claims_with_ids,
            owes_work=store.session_owes_voice_work,
            workers=Mock(spec=recovery.RecoveryWorkers),
            changed=lambda: None, report=report,
        )

        class Observer:
            def worker_warm(
                self, index: int, incarnation: str, socket_path: Path, boot_id: str, *, said_warm: bool,
            ) -> None:
                return

            def worker_retiring(self, index: int, incarnation: str) -> None:
                retired.append(incarnation)

            def worker_gone(self, index: int, incarnation: str) -> None:
                notices.append(("gone", {"incarnation": incarnation}, None if child is None else child.returncode))
                coordinator.claimant_ended(AccountId("default"), None, peer, died=True)

        monkeypatch.setattr(supervision, "_end", hold_end)
        monkeypatch.setattr(workers, "emit_event", observer_event)
        monkeypatch.setattr(recovery, "emit_event", recovery_event)
        pool: workers.WorkerPoolSupervisor | None = None
        if lose_watcher:
            monkeypatch.setattr(workers, "WorkerSupervisor", Slot)
            pool = workers.WorkerPoolSupervisor(
                worker_count=1, state_changed=lambda health: changed(health == "ready"),
                liveness=supervision.LivenessSettings(), warm_timeout_s=_GUARD_S,
            )
            [slot] = pool._slots  # pyright: ignore[reportPrivateUsage]
        else:
            slot = Slot(
                data_dir / "unused.sock", index=1, worker_count=1, boot_id=_BOOT,
                state_changed=changed, liveness=supervision.LivenessSettings(),
                warm_timeout_s=_GUARD_S,
            )
        slot.observe(Observer())
        running = asyncio.create_task(slot.run())
        stopping: asyncio.Task[None] | None = None
        try:
            async with asyncio.timeout(_GUARD_S):
                await watching.wait()
                slot.begin_stopping()
                assert child is not None
                assert child.stdin is not None
                if end == "normal":
                    child.stdin.close()
                else:
                    if end == "watch-error":
                        break_watch.set()
                    elif end == "cancel" or end == "cancel-again" or lose_watcher:
                        running.cancel()
                    else:
                        stopping = asyncio.create_task(slot.stop())
                    await ending.wait()
                    if end == "cancel-during-stop":
                        running.cancel()
                        await control_closed.wait()
                    elif end == "cancel-again" or lose_watcher:
                        running.cancel()
                        await settling.wait()
                    if lose_watcher:
                        # The first join was cancelled while TERM was parked. Now
                        # cancel run's final join too; no watcher survives the reap.
                        running.cancel()
                        [result] = await asyncio.gather(running, return_exceptions=True)
                        assert isinstance(result, asyncio.CancelledError)
                        assert pool is not None
                        stopping = asyncio.create_task(pool.stop())
                        await pool_joined_slot.wait()
                        assert not stopping.done(), "pool shutdown did not join the parked exact child"
                    assert child.returncode is None
                    assert not notices, "death was announced while the exact child was still alive"
                    current = store.voice_intake(turn)
                    assert current is not None
                    assert current.claim_token == first.claim_token
                    assert not slot.assignable, "an ending child may not receive another assignment"
                    assert retired == [_INCARNATION], "assignment was not fenced before the child wait"
                    allow_end.set()
                if lose_watcher:
                    assert stopping is not None
                    if end == "pool-joins-notification":
                        parked_notice = asyncio.create_task(awaiting_notice.wait())
                        try:
                            await asyncio.wait({parked_notice, stopping}, return_when=asyncio.FIRST_COMPLETED)
                            assert awaiting_notice.is_set(), "pool shutdown bypassed the exact child's notification join"
                            assert child.returncode is not None
                            assert not notices, "death was notified before the exact wait returned"
                            assert not stopping.done(), "pool shutdown completed before the exact death notice"
                        finally:
                            allow_notice.set()
                            parked_notice.cancel()
                            await asyncio.gather(parked_notice, return_exceptions=True)
                    await stopping
                    assert not slot.socket_path.exists(), "pool shutdown did not clean up the retired socket"
                else:
                    await running
            try:
                await asyncio.wait_for(released.wait(), timeout=_GUARD_S)
            except TimeoutError as error:
                raise AssertionError("the reaped child's actual claim was never released") from error
            assert failures == []
            assert [kind for kind, _value, _code in notices] == ["exit", "gone", "release"]
            assert child is not None
            assert child.returncode is not None
            assert all(code == child.returncode for _kind, _value, code in notices)
            exit_fields = notices[0][1]
            assert (exit_fields.get("pid"), exit_fields.get("incarnation")) == (child.pid, _INCARNATION)
            assert notices[1][1]["incarnation"] == _INCARNATION
            receipt = notices[2][1]
            assert (receipt.get("pc_id"), receipt.get("turn_ids")) == (peer, (turn,))
            successor = store.claim_voice_intake(turn, claimant="successor-peer")
            assert successor is not None
            assert successor.claim_token != first.claim_token
        finally:
            allow_end.set()
            allow_notice.set()
            if child is not None and child.stdin is not None:
                child.stdin.close()
            if not running.done():
                running.cancel()
            await asyncio.gather(*(task for task in (running, stopping) if task is not None), return_exceptions=True)
            if child is not None:
                await child.wait()
            if pool is not None:
                await pool.stop()
            coordinator.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("work_fails", [False, True], ids=["unlink-only", "work-and-unlink"])
def test_pool_retains_the_final_settlement_of_a_watcher_between_attempts(
    work_fails: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def exercise() -> None:
        between_attempts, finish_watcher, tried_unlink = asyncio.Event(), asyncio.Event(), asyncio.Event()
        child: asyncio.subprocess.Process | None = None
        unlink = Path.unlink
        cleanup = PermissionError("watcher socket unlink failed")
        primary = RuntimeError("watcher could not leave its previous attempt")
        watcher_results: list[Exception] = []

        class Control:
            def __init__(self, slot: Slot) -> None:
                self.slot = slot

            async def hello(self, *, deadline_s: float) -> dict[str, object]:
                return {
                    "warm": True, "index": 1, "pid": self.slot.pid,
                    "incarnation": _INCARNATION, "boot_id": self.slot.boot_id,
                    "checks": {"stt": "ready"},
                }

            async def close(self) -> None:
                return

        class Slot(workers.WorkerSupervisor):
            async def run(self) -> None:
                try:
                    await super().run()
                except Exception as failure:
                    watcher_results.append(failure)
                    raise

            async def _spawn(self) -> asyncio.subprocess.Process:
                nonlocal child
                self.socket_path.touch()
                child = await asyncio.create_subprocess_exec(
                    sys.executable, "-c", "import sys; sys.stdin.buffer.read()",
                    stdin=asyncio.subprocess.PIPE, start_new_session=True,
                )
                return child

            def _client(self) -> WorkerClient:
                return cast(WorkerClient, Control(self))

            async def _start_once(self) -> bool:
                result = await super()._start_once()
                assert child is not None
                assert child.returncode is not None
                between_attempts.set()
                await finish_watcher.wait()
                if work_fails:
                    raise primary
                return result

        def fail_unlink(path: Path, missing_ok: bool = False) -> None:
            if path == slot.socket_path:
                tried_unlink.set()
                raise cleanup
            unlink(path, missing_ok=missing_ok)

        monkeypatch.setattr(workers, "WorkerSupervisor", Slot)
        pool = workers.WorkerPoolSupervisor(
            worker_count=1, state_changed=lambda _state: None,
            liveness=supervision.LivenessSettings(), warm_timeout_s=_GUARD_S,
        )
        [slot] = pool._slots  # pyright: ignore[reportPrivateUsage]
        running = asyncio.create_task(pool.run())

        async def stop_result() -> Exception | None:
            try:
                await pool.stop()
            except Exception as error:
                return error
            return None

        try:
            async with asyncio.timeout(_GUARD_S):
                await pool.wait_warm()
                assert child is not None
                assert child.stdin is not None
                child.stdin.close()
                await between_attempts.wait()
                assert slot.socket_path.is_file()
                assert slot.pid is None
                monkeypatch.setattr(Path, "unlink", fail_unlink)
                if work_fails:
                    finish_watcher.set()
                    await tried_unlink.wait()
                failure = await stop_result()
                assert tried_unlink.is_set()
                if work_fails:
                    assert watcher_results == [primary], "final cleanup masked the original watcher failure"
                assert failure is not None, "watcher final cleanup failure was not returned by stop"
                if work_fails:
                    assert failure is primary, "final cleanup masked the original watcher failure"
                    notes = cast(list[str], getattr(failure, "__notes__", []))
                    assert any(str(cleanup) in note for note in notes), "lost the watcher's cleanup diagnostic"
                else:
                    assert failure.__cause__ is cleanup
                assert not slot.socket_path.parent.exists(), "safe pool cleanup was skipped after watcher failure"
                assert await stop_result() is failure
        finally:
            finish_watcher.set()
            if child is not None and child.stdin is not None:
                child.stdin.close()
            running.cancel()
            await asyncio.gather(running, pool.stop(), return_exceptions=True)
            if child is not None:
                await child.wait()

    asyncio.run(exercise())


def test_pool_keeps_release_failure_primary_and_does_not_skip_safe_directory_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def exercise() -> None:
        real_release = BootRecord.release
        rmtree = shutil.rmtree
        release_fault = OSError("injected record release failure")
        directory_fault = OSError("injected pool directory cleanup failure")
        calls: list[str] = []
        path = tmp_path / "workers.json"
        pool = workers.WorkerPoolSupervisor(
            worker_count=1, state_changed=lambda _state: None, record_path=path,
            liveness=supervision.LivenessSettings(), warm_timeout_s=_GUARD_S,
        )
        record = pool._record  # pyright: ignore[reportPrivateUsage]
        assert record is not None
        assert record.claim()
        [slot] = pool._slots  # pyright: ignore[reportPrivateUsage]
        directory = slot.socket_path.parent

        def fail_release(current: BootRecord) -> None:
            assert current is record
            calls.append("release")
            real_release(current)
            raise release_fault

        def fail_rmtree(dropped: Path) -> None:
            assert dropped == directory
            calls.append("rmtree")
            raise directory_fault

        try:
            with monkeypatch.context() as injected:
                injected.setattr(BootRecord, "release", fail_release)
                injected.setattr(shutil, "rmtree", fail_rmtree)
                for _ in range(2):
                    with pytest.raises(OSError, match=str(release_fault)) as caught:
                        await pool.stop()
                    assert caught.value is release_fault
                    assert calls == ["release", "rmtree"], "record release error skipped safe directory cleanup"
                    notes = cast(list[str], getattr(caught.value, "__notes__", []))
                    assert any(str(directory_fault) in note for note in notes), "directory cleanup diagnostic was lost"
            successor = DataDirOwnership.take(ownership_lock(path))
            assert successor is not None
            successor.release()
        finally:
            real_release(record)
            rmtree(directory, ignore_errors=True)

    asyncio.run(exercise())


def test_a_launch_not_yet_entered_obeys_the_pool_no_start_fence(monkeypatch: pytest.MonkeyPatch) -> None:
    async def exercise() -> None:
        tried: list[int] = []
        fenced = asyncio.Event()

        class Slot(workers.WorkerSupervisor):
            async def _start_process(self) -> asyncio.subprocess.Process | None:
                pool.begin_stopping()
                fenced.set()
                return await super()._start_process()

            async def _spawn(self) -> asyncio.subprocess.Process:
                tried.append(self.index)
                raise AssertionError("sent an OS spawn after the fence")

        monkeypatch.setattr(workers, "WorkerSupervisor", Slot)
        pool = workers.WorkerPoolSupervisor(
            worker_count=1, state_changed=lambda _health: None,
            liveness=supervision.LivenessSettings(), warm_timeout_s=_GUARD_S,
        )
        async with asyncio.timeout(_GUARD_S):
            await pool.run()
        assert fenced.is_set(), "the watcher never reached the launch boundary"
        assert tried == [], "launch crossed the synchronous no-start fence"

    asyncio.run(exercise())


@pytest.mark.parametrize("replacement", [False, True], ids=["initial", "replacement"])
@pytest.mark.parametrize("end_fails", [False, True], ids=["cancel-joins", "end-fails"])
def test_pool_owns_a_launched_child_during_spawn_handoff(
    replacement: bool, end_fails: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An in-flight launch is owned even with no published process handle."""
    async def exercise() -> None:
        launch_parked, publish_child, launch_cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()
        slot_stopping, end_parked, finish_end = asyncio.Event(), asyncio.Event(), asyncio.Event()
        stop_entered = asyncio.Event()
        children: list[asyncio.subprocess.Process] = []
        late_child: asyncio.subprocess.Process | None = None
        warm: list[str] = []
        gone: list[str] = []
        trace: list[str] = []
        record_path = tmp_path / "workers.json"
        primary = OSError("injected inability to end the exact late child")
        end_child = supervision._end  # pyright: ignore[reportPrivateUsage]
        record_release = BootRecord.release

        class Control:
            def __init__(self, slot: Slot) -> None:
                self.slot = slot

            async def hello(self, *, deadline_s: float) -> dict[str, object]:
                return {
                    "warm": True, "index": 1, "pid": self.slot.pid,
                    "incarnation": _INCARNATION, "boot_id": self.slot.boot_id,
                    "checks": {"stt": "ready"},
                }

            async def close(self) -> None:
                return

        class Slot(workers.WorkerSupervisor):
            async def _spawn(self) -> asyncio.subprocess.Process:
                nonlocal late_child
                self.socket_path.touch()
                process = await asyncio.create_subprocess_exec(
                    sys.executable, "-c", "import sys; sys.stdin.buffer.read()",
                    stdin=asyncio.subprocess.PIPE, start_new_session=True,
                )
                children.append(process)
                if not replacement or len(children) == 2:
                    late_child = process
                    launch_parked.set()
                    try:
                        await publish_child.wait()
                    except asyncio.CancelledError:
                        launch_cancelled.set()
                        raise
                return process

            def _client(self) -> WorkerClient:
                return cast(WorkerClient, Control(self))

            async def stop(self) -> None:
                slot_stopping.set()
                await super().stop()
                # Expose a stale empty result only after the late end has begun.
                await end_parked.wait()

        class Observer:
            def worker_warm(
                self, index: int, incarnation: str, socket_path: Path, boot_id: str, *, said_warm: bool,
            ) -> None:
                warm.append(incarnation)

            def worker_retiring(self, index: int, incarnation: str) -> None:
                return

            def worker_gone(self, index: int, incarnation: str) -> None:
                assert children[0].returncode is not None
                gone.append(incarnation)

        async def end(process: asyncio.subprocess.Process) -> None:
            assert process in children, "termination was not for this test's child"
            if process is not late_child:
                await end_child(process)
                return
            end_parked.set()
            await finish_end.wait()
            if end_fails:
                trace.append("end-failed")
                raise primary
            await end_child(process)
            trace.append("reaped")

        def release(record: BootRecord) -> None:
            trace.append("record-released")
            record_release(record)

        monkeypatch.setattr(workers, "WorkerSupervisor", Slot)
        monkeypatch.setattr(supervision, "_end", end)
        monkeypatch.setattr(BootRecord, "release", release)
        pool = workers.WorkerPoolSupervisor(
            worker_count=1, state_changed=lambda _health: None, record_path=record_path,
            liveness=supervision.LivenessSettings(), warm_timeout_s=_GUARD_S,
        )
        [slot] = pool._slots  # pyright: ignore[reportPrivateUsage]
        pool.observe(Observer())
        running = asyncio.create_task(pool.run())
        joins: list[asyncio.Task[Exception | None]] = []

        async def stop() -> Exception | None:
            stop_entered.set()
            try:
                await pool.stop()
            except Exception as result:
                return result
            return None

        try:
            async with asyncio.timeout(_GUARD_S):
                if replacement:
                    await pool.wait_warm()
                    pool.recycle()
                await launch_parked.wait()
                assert slot.pid is None, "spawn was not parked before handle publication"
                assert late_child is not None
                assert late_child.returncode is None
                incumbent = [_INCARNATION] if replacement else []
                assert warm == incumbent
                assert gone == incumbent
                [watcher] = pool._tasks  # pyright: ignore[reportPrivateUsage]
                first = asyncio.create_task(stop())
                joins.append(first)
                await slot_stopping.wait()
                first.cancel()
                [cancelled] = await asyncio.gather(first, return_exceptions=True)
                assert isinstance(cancelled, asyncio.CancelledError)
                stop_entered.clear()
                second = asyncio.create_task(stop())
                joins.append(second)
                await stop_entered.wait()
                assert not second.done()
                assert not trace
                with pytest.raises(RecordHeldElsewhere):
                    DataDirOwnership.take(ownership_lock(record_path))
                if not end_fails:
                    watcher.cancel()
                publish_child.set()
                end_started = asyncio.create_task(end_parked.wait())
                cancelled_start = asyncio.create_task(launch_cancelled.wait())
                try:
                    await asyncio.wait({end_started, cancelled_start, second}, return_when=asyncio.FIRST_COMPLETED)
                    assert not launch_cancelled.is_set(), "watcher cancellation abandoned an already launched child"
                    assert end_parked.is_set(), "shutdown did not join the late child's end"
                finally:
                    end_started.cancel()
                    cancelled_start.cancel()
                    await asyncio.gather(end_started, cancelled_start, return_exceptions=True)
                assert not second.done(), "shutdown settled before the late child's exact end"
                assert not trace
                assert slot.socket_path.parent.is_dir()
                assert late_child.returncode is None
                finish_end.set()
                result = await second
                if end_fails:
                    assert result is primary, "shutdown lost the late child's exact end failure"
                    assert slot.socket_path.parent.is_dir(), "unconfirmed child lost its socket directory"
                    assert trace == ["end-failed", "record-released"]
                else:
                    assert result is None
                    assert late_child.returncode is not None
                    assert not slot.socket_path.parent.exists()
                    assert trace == ["reaped", "record-released"]
                assert await stop() is result, "repeated shutdown did not keep its terminal result"
                assert slot.pid is None, "a child handle was published after shutdown"
                assert len(children) == (2 if replacement else 1)
                assert warm == incumbent
                assert gone == incumbent
        finally:
            publish_child.set()
            end_parked.set()
            finish_end.set()
            for child in children:
                if child.stdin is not None:
                    child.stdin.close()
            if not joins:
                running.cancel()
            await asyncio.gather(running, *joins, return_exceptions=True)
            await asyncio.gather(*(child.wait() for child in children))
            if slot.socket_path.parent.exists():
                slot.socket_path.unlink(missing_ok=True)
                slot.socket_path.parent.rmdir()

    asyncio.run(exercise())


@pytest.mark.parametrize("wait_fails", [False, True], ids=["cleanup-only", "wait-and-cleanup"])
def test_pool_joins_other_exact_child_after_one_slots_cleanup_fails(
    wait_fails: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def exercise() -> None:
        end_child = supervision._end  # pyright: ignore[reportPrivateUsage]
        remove_socket = Path.unlink
        children: dict[int, asyncio.subprocess.Process] = {}
        child_waits: dict[int, asyncio.Event] = {i: asyncio.Event() for i in (1, 2)}
        warm: list[int] = []
        gone: list[int] = []
        trace: list[str] = []
        both_warm, b_parked, a_settled = asyncio.Event(), asyncio.Event(), asyncio.Event()
        allow_a, allow_b = asyncio.Event(), asyncio.Event()
        wait_error = RuntimeError("A exact wait failed")
        cleanup_error = PermissionError("A socket unlink failed")

        class Control:
            def __init__(self, slot: Slot) -> None:
                self.slot = slot

            async def hello(self, *, deadline_s: float) -> dict[str, object]:
                slot = self.slot
                return {
                    "warm": True, "index": slot.index, "pid": children[slot.index].pid,
                    "incarnation": f"{slot.index:032x}", "boot_id": slot.boot_id,
                    "checks": {"stt": "ready"},
                }

            async def close(self) -> None:
                return

        class Slot(workers.WorkerSupervisor):
            async def _spawn(self) -> asyncio.subprocess.Process:
                self.socket_path.touch()
                child = children[self.index] = await asyncio.create_subprocess_exec(
                    sys.executable, "-c", "import sys; sys.stdin.buffer.read()",
                    stdin=asyncio.subprocess.PIPE, start_new_session=True,
                )
                real_wait = child.wait

                async def wait() -> int:
                    exact_wait = child_waits[self.index].is_set()
                    status = await real_wait()
                    if exact_wait and self.index == 2:
                        b_parked.set()
                        await allow_b.wait()
                    if exact_wait and self.index == 1 and wait_fails:
                        raise wait_error
                    return status

                monkeypatch.setattr(child, "wait", wait)
                return child

            def _client(self) -> WorkerClient:
                return cast(WorkerClient, Control(self))

            async def stop(self) -> None:
                if self.index == 1:
                    join = asyncio.current_task()
                    assert join is not None
                    loop = asyncio.get_running_loop()
                    # Drain the gather completion and its shield callback before releasing B.
                    join.add_done_callback(lambda _done: loop.call_soon(loop.call_soon, a_settled.set))
                await super().stop()

        class Observer:
            def worker_warm(
                self, index: int, incarnation: str, socket_path: Path, boot_id: str, *, said_warm: bool,
            ) -> None:
                warm.append(index)
                if len(warm) == 2:
                    both_warm.set()

            def worker_retiring(self, index: int, incarnation: str) -> None:
                return

            def worker_gone(self, index: int, incarnation: str) -> None:
                assert children[index].returncode is not None
                gone.append(index)
                trace.append(f"gone:{index}")

        async def end(process: asyncio.subprocess.Process) -> None:
            index = next(i for i, child in children.items() if child is process)
            if index == 1:
                await allow_a.wait()
            await end_child(process)
            child_waits[index].set()

        def unlink(path: Path, missing_ok: bool = False) -> None:
            if path == a_socket:
                trace.append("unlink:1")
                assert children[1].returncode is not None
                raise cleanup_error
            remove_socket(path, missing_ok=missing_ok)

        monkeypatch.setattr(supervision, "_end", end)
        monkeypatch.setattr(workers, "WorkerSupervisor", Slot)
        pool = workers.WorkerPoolSupervisor(
            worker_count=2, state_changed=lambda _health: None,
            liveness=supervision.LivenessSettings(), warm_timeout_s=_GUARD_S,
        )
        a, b = pool._slots  # pyright: ignore[reportPrivateUsage]
        a_socket, b_socket = a.socket_path, b.socket_path
        pool.observe(Observer())
        monkeypatch.setattr(Path, "unlink", unlink)
        running = asyncio.create_task(pool.run())
        stopping: asyncio.Task[BaseException | None] | None = None

        async def stop() -> BaseException | None:
            try:
                await pool.stop()
            except Exception as error:
                return error
            finally:
                trace.append("stop returned")
            return None

        try:
            async with asyncio.timeout(_GUARD_S):
                await both_warm.wait()
                assert set(warm) == {1, 2}
                stopping = asyncio.create_task(stop())
                await b_parked.wait()
                assert children[2].returncode is not None
                assert 2 not in gone, "B was notified before its exact wait returned"
                allow_a.set()
                await a_settled.wait()
                if not wait_fails:
                    assert not stopping.done(), "pool stop returned before B's exact death notice"
                assert not a.assignable
                assert not b.assignable
                allow_b.set()
                result = await stopping
                assert result is not None
                if wait_fails:
                    assert result is wait_error, "socket cleanup masked A's exact wait failure"
                    notes = cast(list[str], getattr(result, "__notes__", []))
                    assert any(str(cleanup_error) in note for note in notes), "secondary cleanup fault was lost"
                    assert gone == [2], "unconfirmed wait fabricated A's death notice"
                else:
                    assert result.__cause__ is cleanup_error, "unlink fault lost its cleanup classification"
                    assert trace.index("gone:1") < trace.index("unlink:1")
                    assert gone == [1, 2]
                    assert not a_socket.parent.exists(), "pool directory cleanup was skipped after child cleanup fault"
                assert trace.index("gone:2") < trace.index("stop returned"), "pool stop returned before B's exact death notice"
                assert not b_socket.exists(), "B's stopped socket was not cleaned up"
                assert await stop() is result, "repeated stop discarded the original shutdown result"
                assert trace.count("unlink:1") == 1, "repeated shutdown retried already settled slot cleanup"
                assert gone == ([2] if wait_fails else [1, 2])
        finally:
            allow_a.set()
            allow_b.set()
            for child in children.values():
                if child.stdin is not None:
                    child.stdin.close()
            if stopping is None:
                running.cancel()
            await asyncio.gather(*(task for task in (running, stopping) if task is not None), return_exceptions=True)

    asyncio.run(exercise())
