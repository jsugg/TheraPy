"""Start, watch and replace the pool of warm conversation workers.

`THERAPY_VOICE_WORKERS` of them (`settings.voice_worker_count`), each in a slot
numbered from 1 and supervised on its own, with the inference service's
mechanics (`WarmProcessSupervisor`). A slot's process is identified by its
index and the incarnation it reports, never by a user; a replacement is a new
incarnation, and it is not counted warm until it says so itself.

A recycle (C2 LD14, after a restore or a delete-all) retires every process
started so far: none of them is assignable again, and each is replaced by a
fresh incarnation, one slot at a time.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import signal
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol, cast, runtime_checkable

from therapy.observability.logging import emit_event
from therapy.supervision import (
    ChildHealth,
    LivenessOutcome,
    LivenessProbe,
    LivenessSettings,
    WarmProcessSupervisor,
)
from therapy.voice.workers.boot_record import (
    BootRecord,
    DataDirOwnership,
    end_earlier_boots,
)
from therapy.voice.workers.client import WorkerClient, WorkerUnavailable

#: The server's pid, handed to each worker so it can tell whether it outlived it.
PARENT_PID_ENV: Final = "THERAPY_WORKER_PARENT_PID"
UNRESPONSIVE_EVENT: Final = "worker.unresponsive"
#: One answered liveness `hello` and its round trip (C2 H3).
HELLO_EVENT: Final = "worker.hello"
EXIT_EVENT: Final = "worker.process_exited"
#: One start attempt that failed before the worker was warm: it could not be
#: spawned or spoken to, or answered for another boot (`error`), or was not warm in
#: time (`timeout`).
START_EVENT: Final = "worker.start"
#: A slot whose supervision itself ended in an exception; nothing replaces it.
POOL_EVENT: Final = "worker.pool"
#: Every worker retired for a fresh incarnation (`started`), then each slot's
#: fresh incarnation warm (`success`).
RECYCLE_EVENT: Final = "worker.recycle"

#: How often a slot being recycled looks at its child; its warm-up is seconds.
_REPLACEMENT_POLL_S: Final = 0.05

#: The check states a warm worker may report: done, or nothing to wait for (a
#: test-mode worker's `inference`, C2 §6.4).
_SATISFIED_CHECKS: Final = frozenset({"ready", "not_applicable"})

#: The pool as readiness reports it: `ready` only while every slot's current
#: incarnation is warm and not retired; `starting` while some slot has never
#: been warm and none has failed; `restarting` while a slot that was warm is
#: being replaced, a retired one included; `unavailable` once a slot has
#: stopped answering or failed to warm.
type WorkerPoolHealth = Literal["starting", "ready", "unavailable", "restarting"]


#: One slot's state decides the pool's, the first of these any slot is in.
_BY_PRECEDENCE: Final[tuple[WorkerPoolHealth, ...]] = (
    "unavailable",
    "restarting",
    "starting",
)


@runtime_checkable
class IncarnationObserver(Protocol):
    """Who hears of each incarnation, as `_slot_changed` cannot say (R19).

    Health is a pool-wide summary, and one missed `hello` lowers it: a worker is
    gone only when its process is (LD10).
    """

    def worker_warm(
        self,
        index: int,
        incarnation: str,
        socket_path: Path,
        boot_id: str,
        *,
        said_warm: bool,
    ) -> None:
        """This incarnation can take conversations.

        `said_warm` is the incarnation's own word on its warm-up, in the hello it
        was accepted on: what an assignment to it rests on (C2 S12).
        """

    def worker_retiring(self, index: int, incarnation: str) -> None:
        """Never assign to this incarnation again; its process ends in its own time."""

    def worker_gone(self, index: int, incarnation: str) -> None:
        """This incarnation's process has ended."""


@dataclass(frozen=True, slots=True)
class WorkerProcessState:
    """One slot as its supervisor sees it now."""

    index: int
    pid: int | None
    incarnation: str | None
    health: ChildHealth
    warm: bool
    #: Warm, answering, and not retired by a recycle: a conversation may go here.
    assignable: bool


@dataclass(frozen=True, slots=True)
class _AnnouncedChild:
    """Bind the announced incarnation to the child it belongs to until reap."""

    incarnation: str
    process: asyncio.subprocess.Process


class _WorkerSocketCleanupError(RuntimeError):
    """Socket cleanup failed independently of the child's exit."""


class WorkerSupervisor(WarmProcessSupervisor[WorkerClient]):
    """Supervise one slot; a `hello` from anyone but its current child is not warm."""

    def __init__(
        self,
        socket_path: Path,
        *,
        index: int,
        worker_count: int,
        boot_id: str,
        state_changed: Callable[[bool], None],
        liveness: LivenessSettings,
        warm_timeout_s: float,
        spawned: Callable[[int, int], None] | None = None,
    ) -> None:
        """`spawned` hears each process's slot and pid as it starts (`BootRecord`)."""
        if not 1 <= index <= worker_count:
            raise ValueError(f"worker index must be between 1 and {worker_count}")
        self.socket_path = socket_path
        self.index = index
        self.boot_id = boot_id
        self._worker_count = worker_count
        self._spawned_hook = spawned
        self._incarnation: str | None = None
        #: What the current incarnation's accepted hello said of its warm-up.
        self._said_warm = False
        self._observer: IncarnationObserver | None = None
        self._announced: _AnnouncedChild | None = None
        self._launching: asyncio.Task[asyncio.subprocess.Process | None] | None = None
        self._reaping: asyncio.Task[None] | None = None
        # Processes are numbered from 1 as they are spawned; every one numbered
        # up to `_retired_through` is retired, whether or not it was warm yet.
        self._spawned = 0
        self._current_spawn = 0
        self._retired_through = 0
        super().__init__(
            state_changed=state_changed,
            liveness=liveness,
            warm_deadline_s=warm_timeout_s,
        )

    @property
    def incarnation(self) -> str | None:
        """The incarnation the current child reported when it was warm."""
        return self._incarnation

    @property
    def retired(self) -> bool:
        """Whether the current process was started before the last recycle."""
        return 0 < self._current_spawn <= self._retired_through

    @property
    def assignable(self) -> bool:
        """Warm, answering, and started since the last recycle."""
        return self.warm and self.health == "ready" and not self.retired

    @property
    def state(self) -> WorkerProcessState:
        return WorkerProcessState(
            index=self.index,
            pid=self.pid,
            incarnation=self._incarnation,
            health=self.health,
            warm=self.warm,
            assignable=self.assignable,
        )

    def observe(self, observer: IncarnationObserver) -> None:
        """Tell `observer` of every incarnation from now on, this one included."""
        self._observer = observer
        if self.pid is not None:
            self._announce_warm()

    def _announce_warm(self) -> None:
        incarnation = self._incarnation
        process = self._process
        if (
            self._observer is not None
            and incarnation is not None
            and process is not None
            and process.returncode is None
            and self._announced is None
            and not self.retired
        ):
            self._announced = _AnnouncedChild(incarnation, process)
            self._observer.worker_warm(
                self.index,
                incarnation,
                self.socket_path,
                self.boot_id,
                said_warm=self._said_warm,
            )

    async def _terminate(self) -> None:
        """Join this child's reap and notification without owning their cancellation."""
        if (launching := self._launching) is not None:
            # Startup reports launch errors; any handle it acquired must still be reaped.
            await asyncio.gather(asyncio.shield(launching), return_exceptions=True)
        reaping = self._reaping
        if reaping is None:
            announced = self._announced
            process = announced.process if announced is not None else self._process
            if process is None:
                return
            if not self.retired:
                self.retire()
            reaping = self._reaping = asyncio.create_task(
                self._reap_child(process, announced), name=f"worker-{self.index}-reap-{process.pid}",
            )
        await asyncio.shield(reaping)

    async def _reap_child(
        self, process: asyncio.subprocess.Process, announced: _AnnouncedChild | None,
    ) -> None:
        """End the child and deliver its exact exit even if every watcher leaves."""
        try:
            await super()._terminate()
            returncode = await process.wait()
            if announced is not None:
                self._announce_exit(announced, returncode)
        except BaseException as error:
            if not self.replacing and process.returncode is not None:
                try:
                    self._unlink_socket()
                except _WorkerSocketCleanupError as cleanup:
                    error.add_note(str(cleanup))
            raise
        if not self.replacing and process.returncode is not None:
            self._unlink_socket()

    def _announce_exit(self, announced: _AnnouncedChild, returncode: int) -> None:
        """Report the result of waiting on the exact announced process."""
        self._announced = None
        emit_event(
            EXIT_EVENT, component="worker", operation="reap",
            outcome="killed" if returncode == -signal.SIGKILL else "exited",
            pid=announced.process.pid, index=self.index, incarnation=announced.incarnation,
        )
        if self._observer is not None:
            self._observer.worker_gone(self.index, announced.incarnation)

    def _unlink_socket(self) -> None:
        try:
            self.socket_path.unlink(missing_ok=True)
        except OSError as error:
            raise _WorkerSocketCleanupError(f"slot {self.index} socket cleanup: {error!r}") from error

    def retire(self) -> None:
        """Make every process started so far unassignable, for good, in this tick."""
        self._retired_through = self._spawned
        if self._observer is not None and self._announced is not None:
            self._observer.worker_retiring(self.index, self._announced.incarnation)

    async def replace_retired(self) -> None:
        """End the retired child once it is warm; return once a fresh one is.

        A child still warming is left to finish first, so that ending it is
        never read as a failed warm-up; one that never warms is ended by the
        usual liveness and warm-up deadlines. Returns early once the slot
        replaces no child.
        """
        while self.replacing:
            if self.warm and not self.retired:
                return
            process = self._process
            if self.warm and process is not None and process.returncode is None:
                # Its supervision sees the exit and starts the fresh one.
                await self._terminate()
            await asyncio.sleep(_REPLACEMENT_POLL_S)

    async def _start_process(self) -> asyncio.subprocess.Process | None:
        """Register launch before awaiting it; the launcher alone publishes its handle."""
        launch = self._launching = asyncio.create_task(
            self._launch_child(), name=f"worker-{self.index}-spawn",
        )
        return await asyncio.shield(launch)

    async def _launch_child(self) -> asyncio.subprocess.Process | None:
        """Transfer the launch to the slot even if its watcher has been cancelled."""
        try:
            if not self.replacing:
                return None
            process = self._process = await self._spawn()
            if self._spawned_hook is not None:
                self._spawned_hook(self.index, process.pid)
            return process
        finally:
            self._launching = None

    async def _spawn(self) -> asyncio.subprocess.Process:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        self.socket_path.unlink(missing_ok=True)
        self._incarnation = None
        environment = os.environ.copy()
        environment[PARENT_PID_ENV] = str(os.getpid())
        if environment.get("THERAPY_OLLAMA_REMOTE_BASE_URL", "").strip():
            from therapy.dialogue.remote_ollama import CIRCUIT_FILE_ENV

            environment[CIRCUIT_FILE_ENV] = str(self.socket_path.parent / "ollama-breaker")
        # Its own group, so a replacement kills everything the child started.
        return await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "therapy.voice.workers",
            "--index",
            str(self.index),
            "--socket",
            str(self.socket_path),
            "--boot-id",
            self.boot_id,
            env=environment,
            start_new_session=True,
        )

    def _client(self) -> WorkerClient:
        return WorkerClient(self.socket_path, worker_count=self._worker_count)

    async def _start_once(self) -> bool:
        """One attempt; one that raises is a failed start, reported and retried.

        A slot whose spawn fails (no memory, no file descriptors) is the slot's
        failure alone: it backs off and tries again, and the others run on.
        """
        self._reaping = None
        self._spawned += 1
        self._current_spawn = self._spawned
        try:
            return await super()._start_once()
        except Exception as exc:
            emit_event(
                START_EVENT,
                severity=logging.ERROR,
                component="worker",
                operation="startup",
                outcome="error",
                error_type=type(exc).__name__,
                index=self.index,
            )
            return False
        finally:
            await self._terminate()

    def _warm_deadline_passed(self, deadline_s: float) -> None:
        emit_event(
            START_EVENT,
            severity=logging.ERROR,
            component="worker",
            operation="startup",
            outcome="timeout",
            duration_ms=round(deadline_s * 1000, 3),
            index=self.index,
        )

    def _is_current_child(self, hello: dict[str, object]) -> bool:
        incarnation = hello.get("incarnation")
        return (
            hello.get("index") == self.index
            and hello.get("pid") == self.pid
            and hello.get("boot_id") == self.boot_id
            and isinstance(incarnation, str)
            and self._incarnation in (None, incarnation)
        )

    def _serves_another_boot(self, hello: dict[str, object]) -> bool:
        """This slot's own child, by pid, answering for a main that is not this one."""
        return (
            hello.get("index") == self.index
            and hello.get("pid") == self.pid
            and hello.get("boot_id") != self.boot_id
        )

    def _hello_is_warm(self, hello: dict[str, object]) -> bool:
        checks = cast(dict[object, object], hello.get("checks") or {})
        return (
            hello.get("warm") is True
            and self._is_current_child(hello)
            and bool(checks)
            and all(state in _SATISFIED_CHECKS for state in checks.values())
        )

    def _warmup_failed(self, hello: dict[str, object]) -> bool:
        """A failed check, or a child of another boot: either is ended and replaced."""
        if self._serves_another_boot(hello):
            emit_event(
                START_EVENT,
                severity=logging.ERROR,
                component="worker",
                operation="startup",
                outcome="error",
                error_type="ForeignBoot",
                index=self.index,
                pid=self.pid,
            )
            return True
        checks = cast(dict[object, object], hello.get("checks") or {})
        return "failed" in checks.values()

    def _accept_ready_hello(self, hello: dict[str, object]) -> None:
        self._incarnation = cast(str, hello["incarnation"])
        self._said_warm = hello.get("warm") is True
        self._announce_warm()

    def _liveness_hello_is_healthy(self, hello: dict[str, object]) -> bool:
        return self._hello_is_warm(hello)

    def _unavailable_kind(self, exc: Exception) -> str | None:
        return exc.kind if isinstance(exc, WorkerUnavailable) else None

    def _report(
        self,
        misses: int,
        since_reply_s: float,
        outcome: LivenessOutcome,
        probe: LivenessProbe,
    ) -> None:
        del probe  # the inference supervisor's report carries it; this one's is unchanged
        emit_event(
            UNRESPONSIVE_EVENT,
            severity=(
                logging.ERROR
                if outcome == "killed"
                else logging.INFO
                if outcome == "recovered"
                else logging.WARNING
            ),
            component="worker",
            operation="liveness",
            outcome=outcome,
            count=misses,
            # Since the last answered `hello` (or the child's warm-up).
            duration_ms=round(since_reply_s * 1000, 3),
            index=self.index,
            incarnation=self._incarnation,
        )

    def _report_hello(self, round_trip_s: float) -> None:
        emit_event(
            HELLO_EVENT,
            severity=logging.INFO,
            component="worker",
            operation="liveness",
            outcome="answered",
            duration_ms=round(round_trip_s * 1000, 3),
            # A success every interval would bury the misses: one line a window,
            # its tally of the rest, and any answer twice as slow as the last kept.
            rate_limited=True,
            rate_limit_escalation=True,
            index=self.index,
            incarnation=self._incarnation,
        )

    async def _cleanup(self) -> None:
        """Remove the socket even when there was no child to reap."""
        self._unlink_socket()


def _slot_health(slot: WorkerSupervisor) -> WorkerPoolHealth:
    if slot.warm and slot.health == "ready" and not slot.retired:
        return "ready"
    # Includes a slot whose supervision died: it is not `replacing` any more.
    if not slot.replacing:
        return "unavailable"
    if slot.failed_to_warm or slot.health == "unresponsive":
        return "unavailable"
    # Includes the moment between a warm child's exit and its replacement.
    if slot.health == "restarting" or slot.ever_warm:
        return "restarting"
    return "starting"


class WorkerPoolSupervisor:
    """Run `worker_count` slots, each supervised on its own, and report them as one.

    The control sockets live in a private directory of their own, short enough
    to bind wherever the data directory is, and removed with the pool.
    """

    def __init__(
        self,
        *,
        worker_count: int,
        state_changed: Callable[[WorkerPoolHealth], None],
        liveness: LivenessSettings,
        warm_timeout_s: float,
        record_path: Path | None = None,
        ownership: DataDirOwnership | None = None,
        boot_id: str | None = None,
        skip_earlier_cleanup: bool = False,
        active_slot_limit: int | None = None,
        slot_released: Callable[[int], None] | None = None,
    ) -> None:
        """With `record_path`, each worker spawned is recorded there (`BootRecord`),
        under `ownership`, main's hold on the data (R31), or one the pool takes."""
        if worker_count < 1:
            raise ValueError("a worker pool has at least one worker")
        if active_slot_limit is not None and not 1 <= active_slot_limit <= worker_count:
            raise ValueError(f"active_slot_limit must be between 1 and {worker_count}")
        self._state_changed = state_changed
        self._liveness = liveness
        self._warm_timeout_s = warm_timeout_s
        self._worker_count = worker_count
        self._skip_earlier_cleanup = skip_earlier_cleanup
        self._slot_released = slot_released
        self._observers: list[IncarnationObserver] = []
        self._reported: WorkerPoolHealth = "starting"
        #: This boot of the server; every worker it spawns carries it (C2 §3).
        self.boot_id = boot_id or uuid.uuid4().hex
        self._record = (
            None
            if record_path is None
            else BootRecord(record_path, boot_id=self.boot_id, ownership=ownership)
        )
        self._socket_dir = Path(tempfile.mkdtemp(prefix="therapy-workers-"))
        self._slots: list[WorkerSupervisor] = [
            self._make_slot(index) for index in range(1, worker_count + 1)
        ]
        limit = worker_count if active_slot_limit is None else active_slot_limit
        self._deferred: set[int] = set(range(limit + 1, worker_count + 1))
        self._slot_tasks: dict[int, asyncio.Task[Exception | None]] = {}
        self._tasks: tuple[asyncio.Task[Exception | None], ...] = ()
        self._running = False
        self._preboot: asyncio.Task[None] | None = None
        self._recycling: asyncio.Task[Exception | None] | None = None
        self._shutdown: asyncio.Task[None] | None = None

    def _make_slot(self, index: int) -> WorkerSupervisor:
        slot = WorkerSupervisor(
            self._socket_dir / f"worker-{index}.sock",
            index=index,
            worker_count=self._worker_count,
            boot_id=self.boot_id,
            state_changed=self._slot_changed,
            liveness=self._liveness,
            warm_timeout_s=self._warm_timeout_s,
            spawned=None if self._record is None else self._record.spawned,
        )
        for observer in self._observers:
            slot.observe(observer)
        return slot

    def _deferred_indices(self) -> frozenset[int]:
        if "_deferred" not in self.__dict__:
            return frozenset()
        return frozenset(self._deferred)

    def _active_slots(self) -> tuple[WorkerSupervisor, ...]:
        deferred = self._deferred_indices()
        if not deferred:
            return tuple(self._slots)
        return tuple(slot for slot in self._slots if slot.index not in deferred)

    @property
    def deferred_slots(self) -> frozenset[int]:
        """Slot indices waiting for an external worker-budget grant."""
        return self._deferred_indices()

    @property
    def active_slot_count(self) -> int:
        return len(self._slots) - len(self._deferred_indices())

    @property
    def health(self) -> WorkerPoolHealth:
        """Every active (non-deferred) slot's current incarnation, summed up for readiness."""
        active = self._active_slots()
        if not active:
            return "starting"
        states = {_slot_health(slot) for slot in active}
        for state in _BY_PRECEDENCE:
            if state in states:
                return state
        return "ready"

    @property
    def workers(self) -> tuple[WorkerProcessState, ...]:
        """Each active slot now, in index order."""
        return tuple(slot.state for slot in self._active_slots())

    def observe(self, observer: IncarnationObserver) -> None:
        """Tell `observer` of every slot's incarnations, from each current one on."""
        self._observers.append(observer)
        for slot in self._slots:
            slot.observe(observer)

    def grant_slot(self, index: int | None = None) -> int | None:
        """Activate a deferred slot once global worker budget is granted."""
        if self._shutdown is not None:
            return None
        target = min(self._deferred) if index is None and self._deferred else index
        if target is None or target not in self._deferred:
            return None
        self._deferred.discard(target)
        slot = self._slots[target - 1]
        if not slot.replacing:
            slot = self._make_slot(target)
            self._slots[target - 1] = slot
        if self._running and (
            target not in self._slot_tasks or self._slot_tasks[target].done()
        ):
            task = asyncio.create_task(
                self._supervise(slot), name=f"worker-{slot.index}-supervisor"
            )
            self._slot_tasks[target] = task
            self._tasks = tuple(self._slot_tasks.values())
        self._slot_changed(False)
        return target

    async def release_slot(self, index: int) -> bool:
        """Stop an idle slot, wait for verified child reap, and mark it deferred."""
        if not 1 <= index <= self._worker_count or index in self._deferred:
            return False
        slot = self._slots[index - 1]
        slot.begin_stopping()
        await slot.stop()
        task = self._slot_tasks.pop(index, None)
        if task is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self._tasks = tuple(self._slot_tasks.values())
        self._deferred.add(index)
        if self._record is not None:
            self._record.forget(index)
        self._slot_changed(False)
        if self._slot_released is not None:
            self._slot_released(index)
        return True

    def _slot_changed(self, _warm: bool) -> None:
        current = self.health
        if current != self._reported:
            self._reported = current
            self._state_changed(current)

    def recycle(self) -> None:
        """Retire every worker now, and replace each by a fresh incarnation.

        From this call no process started so far is assignable again. They are
        replaced one slot at a time, each only once the previous replacement is
        warm, so the fresh warm-ups never contend with each other; readiness
        reads `restarting` until the last is warm. A recycle asked for while one
        runs retires the fresh ones too, and the same pass carries on to them.
        """
        active = self._active_slots()
        for slot in active:
            slot.retire()
        self._slot_changed(False)
        emit_event(
            RECYCLE_EVENT,
            component="worker",
            operation="recycle",
            outcome="started",
            count=len(active),
        )
        if self._recycling is None or self._recycling.done():
            self._recycling = asyncio.create_task(
                self._replace_retired(), name="worker-pool-recycle"
            )

    async def _replace_retired(self) -> Exception | None:
        """Replace each retired slot in index order, one after the other.

        A replacement that fails is reported and leaves its slot retired, never
        assignable; the slot's own supervision still replaces a child that dies.
        """
        while True:
            slot = next(
                (slot for slot in self._active_slots() if slot.retired and slot.replacing),
                None,
            )
            if slot is None:
                return None
            started = time.monotonic()
            try:
                await slot.replace_retired()
            except Exception as exc:
                emit_event(
                    RECYCLE_EVENT,
                    severity=logging.ERROR,
                    component="worker",
                    operation="recycle",
                    outcome="error",
                    error_type=type(exc).__name__,
                    index=slot.index,
                )
                return exc
            if slot.assignable:
                emit_event(
                    RECYCLE_EVENT,
                    component="worker",
                    operation="recycle",
                    outcome="success",
                    duration_ms=round((time.monotonic() - started) * 1000, 3),
                    index=slot.index,
                    incarnation=slot.incarnation,
                )

    async def wait_warm(self) -> None:
        """Wait until every active (non-deferred) slot's current incarnation is warm at once."""
        while True:
            active = self._active_slots()
            if active and all(slot.warm for slot in active):
                return
            if not active:
                await asyncio.sleep(_REPLACEMENT_POLL_S)
                continue
            await asyncio.gather(*(slot.wait_warm() for slot in active))

    async def run(self) -> None:
        """Supervise every active slot until the pool is stopped or cancelled."""
        if self._tasks or self._preboot is not None:
            raise RuntimeError("the worker pool is already running")
        if self._shutdown is not None:
            raise RuntimeError("the worker pool has stopped")
        try:
            if not any(slot.replacing for slot in self._slots):
                return
            if self._record is not None:
                if not self._skip_earlier_cleanup:
                    # An earlier boot can still signal until this owned operation settles.
                    preboot = self._preboot = asyncio.create_task(
                        end_earlier_boots(self._record), name="worker-pool-preboot",
                    )
                    await asyncio.shield(preboot)
                    if not any(slot.replacing for slot in self._slots):
                        return
                else:
                    self._record.claim()
                if self._record.claimed:
                    self._record.start()
            self._running = True
            self._slot_tasks = {
                slot.index: asyncio.create_task(
                    self._supervise(slot), name=f"worker-{slot.index}-supervisor"
                )
                for slot in self._active_slots()
            }
            self._tasks = tuple(self._slot_tasks.values())
            while self._shutdown is None:
                pending = tuple(task for task in self._slot_tasks.values() if not task.done())
                if not pending:
                    if self._deferred and any(slot.replacing for slot in self._slots):
                        await asyncio.sleep(_REPLACEMENT_POLL_S)
                        continue
                    break
                await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        finally:
            self._running = False
            try:
                await self.stop()
            except Exception as error:
                emit_event(
                    POOL_EVENT,
                    severity=logging.ERROR,
                    component="worker",
                    operation="shutdown",
                    outcome="error",
                    error_type=type(error).__name__,
                )

    async def _supervise(self, slot: WorkerSupervisor) -> Exception | None:
        """Retain this slot's final result without stopping its siblings."""
        try:
            await slot.run()
        except Exception as exc:
            slot.begin_stopping()
            try:
                emit_event(
                    POOL_EVENT,
                    severity=logging.ERROR,
                    component="worker",
                    operation="supervision",
                    outcome="error",
                    error_type=type(exc).__name__,
                    index=slot.index,
                )
                self._slot_changed(False)
            except Exception as reporting:
                exc.add_note(f"worker supervision reporting failed: {reporting!r}")
            return exc
        return None

    def begin_stopping(self) -> None:
        """Start no further worker in any slot; safe from a signal handler."""
        for slot in self._slots:
            slot.begin_stopping()

    async def stop(self) -> None:
        """Join all slot and pool cleanup, then report any shutdown failure."""
        if self._shutdown is None:
            self.begin_stopping()
            self._shutdown = asyncio.create_task(self._finish_shutdown(), name="worker-pool-shutdown")
        await asyncio.shield(self._shutdown)

    async def _finish_shutdown(self) -> None:
        """Own the shutdown barrier independently of any one caller."""
        errors: list[BaseException] = []
        cleanup_errors: list[BaseException] = []
        seen: set[int] = set()

        def remember(result: BaseException | None) -> None:
            if result is None or id(result) in seen:
                return
            seen.add(id(result))
            target = cleanup_errors if isinstance(result, _WorkerSocketCleanupError) else errors
            target.append(result)

        recycling, self._recycling = self._recycling, None
        if recycling is not None:
            recycling.cancel()
            [result] = await asyncio.gather(recycling, return_exceptions=True)
            if isinstance(result, Exception):
                remember(result)
        # Under the no-start fence these results include the final launch and reap.
        slots = await asyncio.gather(*(slot.stop() for slot in self._slots), return_exceptions=True)
        for result in slots:
            remember(result)
        tasks, self._tasks = self._tasks, ()
        for task in tasks:
            task.cancel()
        watchers = await asyncio.gather(*tasks, return_exceptions=True)
        for result in watchers:
            if isinstance(result, Exception):
                remember(result)
        if self._preboot is not None:
            [preboot] = await asyncio.gather(self._preboot, return_exceptions=True)
            if isinstance(preboot, BaseException):
                remember(preboot)
        if self._record is not None:
            try:
                self._record.release()
            except OSError as error:
                error.add_note("releasing the worker boot record")
                cleanup_errors.append(error)
        # An unconfirmed child may still own its socket; leave the directory intact then.
        if all(result is None or isinstance(result, _WorkerSocketCleanupError) for result in slots):
            try:
                shutil.rmtree(self._socket_dir)
            except FileNotFoundError:
                pass
            except OSError as error:
                error.add_note("removing the worker socket directory")
                cleanup_errors.append(error)
        failures = errors + cleanup_errors
        if failures:
            first, *other = failures
            for error in other:
                first.add_note(f"additional worker shutdown failure: {error!r}")
            raise first
