from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable, Coroutine, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import FrameType, ModuleType
from typing import Any, NoReturn, Self, cast

import httpx
import pytest
from fastapi import HTTPException
from starlette.datastructures import UploadFile
from starlette.types import Message, Receive, Scope, Send

from tests.suites.integration.test_one_destructive_data_operation_runs_at_a_time import (
    _OFFER,  # pyright: ignore[reportPrivateUsage]
    _WITHIN_S,  # pyright: ignore[reportPrivateUsage]
    _client,  # pyright: ignore[reportPrivateUsage]
    _Gateway,  # pyright: ignore[reportPrivateUsage]
    _Pool,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_one_destructive_data_operation_runs_at_a_time import (
    served as inherited_served,
)
from therapy.data import DataSovereignty
from therapy.server import app as app_mod
from therapy.voice.workers.supervisor import WorkerPoolSupervisor


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> Iterator[tuple[_Gateway, _Pool]]:
    defaults: dict[str, object] = {"_voice_recycle_failed": False, "_voice_reload_reason": None,
                "_WORKER_RELOAD_RETRY_S": 0.01, "_WORKER_RELOAD_MAX_PAUSE_S": 0.04}
    for name, value in defaults.items():
        if not hasattr(app_mod, name):
            monkeypatch.setattr(app_mod, name, value, raising=False)
    yield from cast(Any, inherited_served).__wrapped__(monkeypatch, data_dir)


@pytest.fixture(autouse=True)
def isolated_operations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_mod, "_destructive_operations", set[asyncio.Future[object]]())


class KnownRestoreFault(AssertionError):
    pass


def unresolved(fault: str, step: int) -> pytest.MarkDecorator:
    return pytest.mark.xfail(
        strict=True, raises=KnownRestoreFault,
        reason=f"{fault}: fixed by design step {step}",
    )


@dataclass
class Archive:
    service: DataSovereignty
    payload: bytes
    archived: str
    later: str
    turn: int
    wav: bytes

    def assert_committed(self) -> None:
        rows = {row["id"] for row in self.service.store.sessions()}
        assert self.archived in rows
        assert self.later not in rows
        assert self.service.store.session_transcript(self.archived)[0]["text"] == "rstb archive"
        audio = self.service.store.turn_audio_path(self.archived, self.turn)
        assert audio is not None
        assert audio.read_bytes() == self.wav
        with sqlite3.connect(self.service.db_path) as reader:
            assert reader.execute("SELECT token FROM owner_restore_generation").fetchone()[0]


@pytest.fixture
def archive(served: tuple[_Gateway, _Pool]) -> Archive:
    service = app_mod._data()  # pyright: ignore[reportPrivateUsage]
    session = service.store.create_session()
    turn = service.store.add_turn(session, "user", "voice", "en", "rstb archive", audio=b"\x00\x00" * 80)
    audio = service.store.turn_audio_path(session, turn)
    assert audio is not None
    wav = audio.read_bytes()
    payload = service.export_json()
    later = service.store.create_session()
    return Archive(service, payload, session, later, turn, wav)


class Incarnations(_Pool):
    def __init__(self) -> None:
        super().__init__()
        self.incarnation = 1

    def recycle(self) -> None:
        super().recycle()
        self.incarnation += 1


class SelectingGateway(_Gateway):
    def __init__(self, pool: Incarnations) -> None:
        super().__init__()
        self.pool = pool
        self.selected: list[int] = []

    async def negotiate(self, *args: Any, **kwargs: Any) -> Any:
        self.selected.append(self.pool.incarnation)
        return await super().negotiate(*args, **kwargs)


async def restore(archive: Archive) -> httpx.Response:
    async with _client(raise_app_exceptions=False) as client:
        return await client.post(
            "/api/data/restore", files={"file": ("snapshot.json", archive.payload)}
        )


def test_same_size_spool_substitution_is_rejected(archive: Archive) -> None:
    substituted = archive.payload.replace(b"rstb archive", b"other source")
    assert len(substituted) == len(archive.payload)
    with pytest.raises(HTTPException) as refused:
        app_mod._prepare_restore(substituted, sha256(archive.payload).digest())  # pyright: ignore[reportPrivateUsage]
    assert refused.value.status_code == 422
    assert archive.later in {row["id"] for row in archive.service.store.sessions()}


def test_admission_exception_does_not_strand_voice(served: tuple[_Gateway, _Pool], monkeypatch: pytest.MonkeyPatch) -> None:
    def fault() -> NoReturn:
        raise RuntimeError("liveness lookup")
    monkeypatch.setattr(app_mod, "_voice_is_in_use", fault)
    with pytest.raises(RuntimeError, match="liveness lookup"):
        app_mod._freeze_for_destructive_operation()  # pyright: ignore[reportPrivateUsage]
    assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]
    app_mod._require_no_destructive_operation()  # pyright: ignore[reportPrivateUsage]


def test_apply_registration_fault_does_not_strand_freeze(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingSet(set[asyncio.Future[object]]):
        def add(self, value: asyncio.Future[object]) -> NoReturn:
            raise MemoryError("registration")
    monkeypatch.setattr(app_mod, "_destructive_operations", FailingSet())
    asyncio.run(restore(archive))
    archive.assert_committed()
    assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]


@unresolved("R57c stale admission after ambiguous completion", 11)
@pytest.mark.parametrize("fault", ["commit_ack", "executor_completion", "prepared_return", "profiling_exit"])
def test_postcommit_completion_keeps_stale_workers_out(archive: Archive, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    from therapy.observability import telemetry

    pool = Incarnations()
    gateway = SelectingGateway(pool)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    monkeypatch.setattr(app_mod, "_voice_gateway", gateway)
    injected: list[str] = []
    if fault == "commit_ack":
        connect = archive.service._connect  # pyright: ignore[reportPrivateUsage]
        class LostAck:
            def __init__(self, connection: sqlite3.Connection) -> None:
                self.connection = connection
            def __getattr__(self, name: str) -> Any:
                return getattr(self.connection, name)
            def __enter__(self) -> Self:
                self.connection.__enter__()
                return self
            def __exit__(self, *args: Any) -> bool:
                return self.connection.__exit__(*args)
            def commit(self) -> NoReturn:
                self.connection.commit()
                injected.append(fault)
                raise RuntimeError("lost commit acknowledgement")
        @contextmanager
        def lost_ack() -> Generator[LostAck]:
            with connect() as connection:
                yield LostAck(connection)
        monkeypatch.setattr(archive.service, "_connect", lost_ack)
    elif fault == "executor_completion":
        run = telemetry.run_in_thread
        async def completion(*args: Any, **kwargs: Any) -> Any:
            result = await run(*args, **kwargs)
            if getattr(args[1], "__name__", "") == "restore":
                injected.append(fault)
                raise RuntimeError("completion metric")
            return result
        monkeypatch.setattr(telemetry, "run_in_thread", completion)
    elif fault == "profiling_exit":
        profile = telemetry.profiled
        @contextmanager
        def profiled(*args: Any, **kwargs: Any) -> Generator[None]:
            with profile(*args, **kwargs):
                yield
            if not archive.service.store.has_session(archive.later) and not injected:
                injected.append(fault)
                raise RuntimeError("profiling context exit")
        monkeypatch.setattr(telemetry, "profiled", profiled)
    else:
        prepare = archive.service.prepare_restore
        def prepared(snapshot: Mapping[str, object]) -> Callable[[], NoReturn]:
            apply = prepare(snapshot)
            def returning() -> NoReturn:
                apply()
                injected.append(fault)
                raise RuntimeError("prepared callable return")
            return returning
        monkeypatch.setattr(archive.service, "prepare_restore", prepared)

    async def scenario() -> None:
        assert (await restore(archive)).status_code == 500
        archive.assert_committed()
        assert injected == [fault]
        async with _client(raise_app_exceptions=False) as client:
            offered = await client.post("/api/offer?new_session=1", json=_OFFER)
        if offered.status_code == 200 and gateway.selected == [1]:
            raise KnownRestoreFault("committed archive admitted worker incarnation 1")
        async with asyncio.timeout(1):
            while offered.status_code == 503:
                await asyncio.sleep(0.005)
                async with _client(raise_app_exceptions=False) as client:
                    offered = await client.post("/api/offer?new_session=1", json=_OFFER)
        assert offered.status_code == 200
        assert gateway.selected == [2]
    asyncio.run(scenario())


@unresolved("R57c retry owner dies in reporter or sleep", 13)
@pytest.mark.parametrize("fault", ["reporter", "sleep", "cancellation"])
def test_reporter_sleep_and_cancellation_do_not_end_recovery(archive: Archive, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    from therapy.observability import logging as broad_logging
    pool = Incarnations()
    injected: list[str] = []
    failures = 0
    recycle = pool.recycle
    def fails_once() -> None:
        nonlocal failures
        failures += 1
        if failures == 1:
            raise RuntimeError("temporary restart fault")
        recycle()
    monkeypatch.setattr(pool, "recycle", fails_once)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    event = broad_logging.emit_event
    sleep = asyncio.sleep
    def report(name: str, *args: Any, **kwargs: Any) -> None:
        if name == "data.worker_reload" and fault == "reporter" and not injected:
            injected.append(fault)
            raise RuntimeError("reporter failed once")
        return event(name, *args, **kwargs)
    async def delay(seconds: float, *args: Any, **kwargs: Any) -> Any:
        if seconds == app_mod._WORKER_RELOAD_RETRY_S and fault != "reporter" and not injected:  # pyright: ignore[reportPrivateUsage]
            injected.append(fault)
            if fault == "cancellation":
                cast("asyncio.Task[object]", asyncio.current_task()).cancel()
                await sleep(0)
            raise RuntimeError("retry sleep failed once")
        return await sleep(seconds, *args, **kwargs)
    monkeypatch.setattr(broad_logging, "emit_event", report)
    monkeypatch.setattr(asyncio, "sleep", delay)
    async def scenario() -> None:
        with suppress(asyncio.CancelledError):
            await restore(archive)
        archive.assert_committed()
        assert injected == [fault]
        await sleep(0.08)
        async with _client(raise_app_exceptions=False) as client:
            offered = await client.post("/api/offer?new_session=1", json=_OFFER)
        if offered.status_code == 503 and not app_mod._destructive_operations:  # pyright: ignore[reportPrivateUsage]
            raise KnownRestoreFault("fault cleared, no recovery owner remains, voice is still refused")
        assert offered.status_code == 200
    asyncio.run(scenario())


@dataclass
class Slot:
    index: int
    failures: int = 0
    incarnation: str = "old"
    generation: int = 1
    retired: bool = False
    replacing: bool = True
    ever_warm: bool = True
    failed_to_warm: bool = False
    health: str = "ready"
    warm: bool = True
    runs: int = 0

    @property
    def assignable(self) -> bool:
        return self.warm and not self.retired and self.replacing
    def retire(self) -> None:
        self.retired = True
    def begin_stopping(self) -> None:
        self.replacing = False
    async def replace_retired(self) -> None:
        if self.failures:
            self.failures -= 1
            raise RuntimeError("second slot restart failed once")
        self.generation += 1
        self.incarnation = f"fresh-{self.index}-{self.generation}"
        self.retired = False
    async def run(self) -> None:
        self.runs += 1
        if self.runs == 1:
            raise RuntimeError("supervisor failed once")
        self.replacing = True


def pool_with(slots: tuple[Slot, ...]) -> Any:
    pool: Any = object.__new__(WorkerPoolSupervisor)
    pool._slots = slots
    pool._recycling = None
    pool._reported = "ready"
    def state_changed(_: object) -> None:
        return None
    pool._state_changed = state_changed
    return pool


class ControlledRecoveryClock:
    def __init__(self, _monkeypatch: pytest.MonkeyPatch) -> None:
        self.elapsed = 0.0
        self.original = asyncio.sleep

    async def attempt_budget(self, request: asyncio.Task[httpx.Response]) -> bool:
        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = started + 1.0
        while not request.done() and (remaining := deadline - loop.time()) > 0:
            await asyncio.wait({request}, timeout=remaining)
        self.elapsed = loop.time() - started
        return request.done()


@unresolved("R57c completed second-slot failure is never retried", 12)
def test_second_slot_async_failure_retries(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    slots = (Slot(1), Slot(2, failures=1))
    pool = pool_with(slots)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    clock = ControlledRecoveryClock(monkeypatch)
    async def scenario() -> None:
        request = asyncio.create_task(restore(archive))
        try:
            async with asyncio.timeout(2):
                while pool._recycling is None or not pool._recycling.done():
                    await asyncio.sleep(0.005)
            assert isinstance(pool._recycling.result(), RuntimeError)
            archive.assert_committed()
            assert slots[0].generation == 2
            assert slots[1].failures == 0
            if not await clock.attempt_budget(request):
                assert clock.elapsed >= 1.0
                assert pool._recycling.done()
                async with _client() as client:
                    assert (await client.post("/api/offer?new_session=1", json=_OFFER)).status_code == 503
                raise KnownRestoreFault("second-slot fault cleared but the one-second recovery deadline expired")
            assert (await request).status_code == 200
            assert slots[1].generation >= 2
            assert slots[0].generation == 2

        finally:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            if pool._recycling:
                await asyncio.gather(pool._recycling, return_exceptions=True)
    asyncio.run(scenario())


@unresolved("R57c stopped slot supervisor is never recreated", 12)
def test_dead_slot_supervisor_is_replaced(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    slots = (Slot(1), Slot(2))
    pool = pool_with(slots)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    clock = ControlledRecoveryClock(monkeypatch)
    async def scenario() -> None:
        assert isinstance(await pool._supervise(slots[1]), RuntimeError)
        request = asyncio.create_task(restore(archive))
        try:
            async with asyncio.timeout(_WITHIN_S):
                while slots[0].generation < 2:
                    await asyncio.sleep(0.005)
            archive.assert_committed()
            assert slots[1].runs == 1
            assert not slots[1].replacing
            if not await clock.attempt_budget(request):
                assert clock.elapsed >= 1.0
                assert slots[1].runs == 1
                async with _client() as client:
                    assert (await client.post("/api/offer?new_session=1", json=_OFFER)).status_code == 503
                raise KnownRestoreFault("stopped supervisor was not recreated within ten healthy retry intervals")
            assert (await request).status_code == 200
            assert slots[1].runs >= 2

        finally:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            if pool._recycling:
                await asyncio.gather(pool._recycling, return_exceptions=True)
    asyncio.run(scenario())


@unresolved("R57c release failure strands voice after commit", 13)
def test_freeze_release_failure_cannot_strand_committed_voice(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    release = app_mod._destructive_freeze.release  # pyright: ignore[reportPrivateUsage]
    injected: list[bool] = []
    def fail_once(token: Any) -> bool:
        if not injected:
            injected.append(True)
            raise RuntimeError("release failed once")
        return release(token)
    monkeypatch.setattr(app_mod._destructive_freeze, "release", fail_once)  # pyright: ignore[reportPrivateUsage]
    async def scenario() -> None:
        await restore(archive)
        archive.assert_committed()
        assert injected == [True]
        async with _client() as client:
            offered = await client.post("/api/offer?new_session=1", json=_OFFER)
        if offered.status_code == 503 and app_mod._destructive_freeze.held:  # pyright: ignore[reportPrivateUsage]
            raise KnownRestoreFault("archive committed, operation ended, freeze still blocks offers")
        assert offered.status_code == 200
    asyncio.run(scenario())


@unresolved("R60 local spool I/O has no watchdog", 10)
@pytest.mark.parametrize("phase", ["read", "close"])
def test_spool_io_remains_bounded_after_network_receipt(archive: Archive, monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    method = getattr(UploadFile, phase)
    async def scenario() -> None:
        entered, release = asyncio.Event(), asyncio.Event()
        async def held(self: UploadFile, *args: Any, **kwargs: Any) -> Any:
            entered.set()
            await release.wait()
            return await method(self, *args, **kwargs)
        monkeypatch.setattr(UploadFile, phase, held)
        monkeypatch.setenv("THERAPY_RESTORE_PREPARE_TIMEOUT_S", "0.02")
        request = asyncio.create_task(restore(archive))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            loop = asyncio.get_running_loop()
            now = loop.time()
            with monkeypatch.context() as clock:
                clock.setattr(loop, "time", lambda: now)
                now += 0.05
                for _ in range(10):
                    await asyncio.sleep(0)
            async with _client() as client:
                assert (await client.post("/api/offer?new_session=1", json=_OFFER)).status_code == 200
            assert archive.later in {row["id"] for row in archive.service.store.sessions()}
            if not request.done() and app_mod._restore_upload_slot.held:  # pyright: ignore[reportPrivateUsage]
                raise KnownRestoreFault(f"local spool {phase} still owns receipt after the preparation budget")
            assert (await request).status_code in {408, 422, 503, 504}
        finally:
            release.set()
            await asyncio.wait_for(request, 1)
        assert archive.later in {row["id"] for row in archive.service.store.sessions()}
        assert cast(Path, archive.service.store.turn_audio_path(archive.archived, archive.turn)).read_bytes() == archive.wav
    asyncio.run(scenario())


def test_legacy_restore_does_not_activate_control(archive: Archive) -> None:
    assert asyncio.run(restore(archive)).status_code == 200
    archive.assert_committed()
    with sqlite3.connect(archive.service.db_path) as connection:
        assert not connection.execute("SELECT 1 FROM sqlite_schema WHERE name='data_control'").fetchone()
    assert not (archive.service.data_dir / ".data-control-format.json").exists()


@pytest.mark.parametrize("fault", ["truncated", "same_size", "suffix"])
def test_public_restore_checks_all_receipt_bytes(archive: Archive, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    read = UploadFile.read
    injected: list[bool] = []
    async def substituted(self: UploadFile, *args: Any, **kwargs: Any) -> bytes:
        payload = await read(self, *args, **kwargs)
        if payload and not injected:
            injected.append(True)
            if fault == "truncated":
                return payload[:-1]
            return payload.replace(b"rstb archive", b"other source") if fault == "same_size" else payload.replace(b"archive", b"altered")
        return payload
    monkeypatch.setattr(UploadFile, "read", substituted)
    response = asyncio.run(restore(archive))
    assert injected == [True]
    observed = (
        archive.later in {row["id"] for row in archive.service.store.sessions()},
        archive.service.store.session_transcript(archive.archived)[0]["text"],
        cast(Path, archive.service.store.turn_audio_path(archive.archived, archive.turn)).read_bytes(),
    )
    assert observed == (True, "rstb archive", archive.wav)
    assert response.status_code == 422
    assert archive.later in {row["id"] for row in archive.service.store.sessions()}
    assert archive.service.store.session_transcript(archive.archived)[0]["text"] == "rstb archive"
    assert cast(Path, archive.service.store.turn_audio_path(archive.archived, archive.turn)).read_bytes() == archive.wav


def test_public_admission_exception_keeps_owner_data_and_reopens_voice(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    target = "_voice_is_in_use" if hasattr(app_mod, "_voice_is_in_use") else "_assert_no_live_sessions"
    injected: list[bool] = []
    original = getattr(app_mod, target)
    def fault() -> Any:
        if app_mod._destructive_freeze.held:  # pyright: ignore[reportPrivateUsage]
            injected.append(True)
            raise RuntimeError("liveness lookup")
        return original()
    async def scenario() -> None:
        with monkeypatch.context() as patch:
            patch.setattr(app_mod, target, fault)
            assert (await restore(archive)).status_code == 500
        assert injected
        assert archive.later in {row["id"] for row in archive.service.store.sessions()}
        async with _client() as client:
            assert (await client.post("/api/offer?new_session=1", json=_OFFER)).status_code == 200
        assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]
    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["set", "callback", "sync_recycle"])
def test_public_registration_and_recycle_faults_eventually_reopen(archive: Archive, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    pool = Incarnations()
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    injected: list[bool] = []
    if fault == "set":
        class RegistrationSet(set[asyncio.Future[object]]):
            def add(self, value: asyncio.Future[object]) -> NoReturn:
                injected.append(True)
                raise MemoryError("registration")
        monkeypatch.setattr(app_mod, "_destructive_operations", RegistrationSet())
    elif fault == "callback":
        create = asyncio.create_task
        class Registration(asyncio.Task[Any]):
            def add_done_callback(self, callback: Callable[[asyncio.Task[Any]], object], *, context: Any = None) -> None:
                if getattr(callback, "__name__", "") == "ended" and not injected:
                    injected.append(True)
                    raise MemoryError("callback registration")
                return super().add_done_callback(callback, context=context)
        def create_task(coroutine: Coroutine[Any, Any, Any], *args: Any, **kwargs: Any) -> asyncio.Task[Any]:
            if getattr(coroutine, "__name__", "") == "apply_and_recycle":
                return Registration(coroutine, loop=asyncio.get_running_loop())
            return create(coroutine, *args, **kwargs)
        monkeypatch.setattr(asyncio, "create_task", create_task)
        ensure = asyncio.ensure_future
        def ensure_future(coroutine: Any, *args: Any, **kwargs: Any) -> asyncio.Future[Any]:
            if getattr(coroutine, "__name__", "") == "run_in_thread":
                return Registration(coroutine, loop=asyncio.get_running_loop())
            return ensure(coroutine, *args, **kwargs)
        monkeypatch.setattr(asyncio, "ensure_future", ensure_future)
    else:
        recycle = pool.recycle
        def fail_once() -> None:
            if not injected:
                injected.append(True)
                raise RuntimeError("synchronous recycle")
            recycle()
        monkeypatch.setattr(pool, "recycle", fail_once)
    async def scenario() -> None:
        await restore(archive)
        async with asyncio.timeout(1):
            while not archive.service.store.has_session(archive.archived) or archive.service.store.has_session(archive.later):
                await asyncio.sleep(0.005)
            while app_mod._destructive_operations and any(not task.done() for task in app_mod._destructive_operations):  # pyright: ignore[reportPrivateUsage]
                await asyncio.sleep(0.005)
        archive.assert_committed()
        # New task-owned cleanup has no request callback to register.
        if fault != "callback" or injected:
            assert injected
        async with _client() as client:
            assert (await client.post("/api/offer?new_session=1", json=_OFFER)).status_code == 200
        assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]
        assert pool.incarnation >= 2
    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["activation_exit", "connection_exit", "refresh_enter", "refresh_exit", "row_count", "key_read", "model_invalidate", "store_invalidate"])
def test_distinct_postcommit_paths_recover_the_committed_archive(archive: Archive, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    import builtins

    from therapy import data as data_mod
    pool = Incarnations()
    gateway = SelectingGateway(pool)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    monkeypatch.setattr(app_mod, "_voice_gateway", gateway)
    injected: list[str] = []
    def fail_once() -> None:
        if not injected:
            injected.append(fault)
            raise RuntimeError(fault)
    if fault in {"activation_exit", "refresh_enter", "refresh_exit"}:
        stage = data_mod._sovereignty_stage  # pyright: ignore[reportPrivateUsage]
        @contextmanager
        def staged(operation: Any, name: str) -> Generator[None]:
            if name == "refresh_keys" and fault == "refresh_enter":
                fail_once()
            with stage(operation, name):
                yield
            if (name == "activate" and fault == "activation_exit") or (name == "refresh_keys" and fault == "refresh_exit"):
                fail_once()
        monkeypatch.setattr(data_mod, "_sovereignty_stage", staged)
    elif fault == "connection_exit":
        connect = archive.service._connect  # pyright: ignore[reportPrivateUsage]
        @contextmanager
        def connected() -> Generator[sqlite3.Connection]:
            with connect() as connection:
                yield connection
            if not archive.service.store.has_session(archive.later):
                fail_once()
        monkeypatch.setattr(archive.service, "_connect", connected)
    elif fault == "row_count":
        def counted(values: Iterable[int]) -> int:
            fail_once()
            return builtins.sum(values)
        monkeypatch.setattr(data_mod, "sum", counted, raising=False)
    else:
        target, name = ((archive.service.model, "reload_tombstone_key") if fault == "key_read" else (archive.service.model, "invalidate_connections") if fault == "model_invalidate" else (archive.service.store, "invalidate_connections"))
        original = getattr(target, name)
        def invalidated() -> Any:
            fail_once()
            return original()
        monkeypatch.setattr(target, name, invalidated)
    async def scenario() -> None:
        response = await restore(archive)
        assert response.status_code == 500
        assert injected == [fault]
        archive.assert_committed()
        async with _client() as client:
            assert (await client.post("/api/offer?new_session=1", json=_OFFER)).status_code == 200
        assert gateway.selected == [2]
        assert app_mod._voice_reload_reason is None  # pyright: ignore[reportPrivateUsage]
    asyncio.run(scenario())


@unresolved("R57c recovery import can admit a stale worker", 11)
def test_recovery_import_failure_still_requires_fresh_workers(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    original = builtins.__import__
    pool = Incarnations()
    gateway = SelectingGateway(pool)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    monkeypatch.setattr(app_mod, "_voice_gateway", gateway)
    injected: list[object] = []
    def importing(name: str, *args: Any, **kwargs: Any) -> ModuleType:
        if name == "therapy.voice.workers.supervisor" and not injected:
            injected.append(True)
            raise ImportError("recovery import")
        return original(name, *args, **kwargs)
    async def scenario() -> None:
        with monkeypatch.context() as patch:
            patch.setattr(builtins, "__import__", importing)
            assert (await restore(archive)).status_code == 500
        archive.assert_committed()
        assert injected == [True]
        async with _client() as client:
            offered = await client.post("/api/offer?new_session=1", json=_OFFER)
        if offered.status_code == 200 and gateway.selected == [1]:
            raise KnownRestoreFault("recovery import failed after commit and old worker answered")
        assert offered.status_code == 200
        assert gateway.selected == [2]
    asyncio.run(scenario())


@unresolved("R57c cancellation releases a still-writing committed thread", 13)
def test_operation_cancel_while_committed_thread_is_running_keeps_exclusion(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    held, release = threading.Event(), threading.Event()
    refresh = archive.service._refresh_keys  # pyright: ignore[reportPrivateUsage]
    pool = Incarnations()
    gateway = SelectingGateway(pool)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    monkeypatch.setattr(app_mod, "_voice_gateway", gateway)
    def refresh_held() -> None:
        held.set()
        assert release.wait(2)
        return refresh()
    monkeypatch.setattr(archive.service, "_refresh_keys", refresh_held)
    async def scenario() -> None:
        request = asyncio.create_task(restore(archive))
        try:
            async with asyncio.timeout(1):
                while not held.is_set():
                    await asyncio.sleep(0.001)
            archive.assert_committed()
            operations = tuple(app_mod._destructive_operations)  # pyright: ignore[reportPrivateUsage]
            assert len(operations) == 1
            operations[0].cancel()
            await asyncio.gather(*operations, return_exceptions=True)
            async with _client() as client:
                response = await client.post("/api/offer?new_session=1", json=_OFFER)
            if response.status_code == 200 and gateway.selected == [1]:
                raise KnownRestoreFault("operation cancelled while committed thread still writes, old worker admitted")
            assert response.status_code == 503
        finally:
            release.set()
            await asyncio.gather(request, return_exceptions=True)
            await asyncio.sleep(0.02)
    asyncio.run(scenario())


@unresolved("R57c missing pool is treated as reload success", 12)
def test_missing_pool_with_serving_gateway_cannot_certify_reload(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = Incarnations()
    gateway = SelectingGateway(pool)
    monkeypatch.setattr(app_mod, "_voice_gateway", gateway)
    monkeypatch.setattr(app_mod, "_worker_pool", None)
    async def scenario() -> None:
        await restore(archive)
        archive.assert_committed()
        async with _client() as client:
            offered = await client.post("/api/offer?new_session=1", json=_OFFER)
        if offered.status_code == 200 and gateway.selected == [1]:
            raise KnownRestoreFault("missing pool certified old gateway as fresh")
        assert offered.status_code == 503
    asyncio.run(scenario())


@unresolved("R57c log between slots terminates replacement traversal", 12)
def test_async_log_between_slots_is_retried(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy.voice.workers import supervisor
    slots = (Slot(1), Slot(2))
    pool = pool_with(slots)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    event = supervisor.emit_event
    injected: list[object] = []
    def logged(name: str, *args: Any, **kwargs: Any) -> None:
        if name == supervisor.RECYCLE_EVENT and kwargs.get("outcome") == "success" and kwargs.get("index") == 1 and not injected:
            injected.append(True)
            raise RuntimeError("slot-one log")
        return event(name, *args, **kwargs)
    monkeypatch.setattr(supervisor, "emit_event", logged)
    clock = ControlledRecoveryClock(monkeypatch)
    async def scenario() -> None:
        request = asyncio.create_task(restore(archive))
        try:
            completed = await clock.attempt_budget(request)
            archive.assert_committed()
            assert injected == [True]
            assert slots[0].generation >= 2
            if not completed and slots[1].generation == 1:
                raise KnownRestoreFault("async logging stopped replacement and healthy retry budget expired")
            assert (await request).status_code == 200
            assert slots[1].generation >= 2
        finally:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            await asyncio.gather(pool._recycling, return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["retire", "state_publish", "start_log", "task_create", "health_getter", "poll_sleep", "unavailable"])
def test_each_pool_restart_boundary_recovers_without_another_restore(archive: Archive, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    from therapy.voice.workers import supervisor
    pool = pool_with((Slot(1), Slot(2)))
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    injected: list[object] = []
    def fail_once() -> None:
        if not injected:
            injected.append(fault)
            raise RuntimeError(fault)
    if fault == "retire":
        retire = pool._slots[1].retire
        def retiring() -> None:
            fail_once()
            retire()
        monkeypatch.setattr(pool._slots[1], "retire", retiring)
    elif fault == "state_publish":
        changed = pool._slot_changed
        def changing(*args: Any) -> Any:
            fail_once()
            return changed(*args)
        monkeypatch.setattr(pool, "_slot_changed", changing)
    elif fault == "start_log":
        event = supervisor.emit_event
        def logged(name: str, *args: Any, **kwargs: Any) -> None:
            if name == supervisor.RECYCLE_EVENT and kwargs.get("outcome") == "started":
                fail_once()
            return event(name, *args, **kwargs)
        monkeypatch.setattr(supervisor, "emit_event", logged)
    elif fault == "task_create":
        create = asyncio.create_task
        def creating(coroutine: Coroutine[Any, Any, Any], *args: Any, **kwargs: Any) -> asyncio.Task[Any]:
            if kwargs.get("name") == "worker-pool-recycle" and not injected:
                coroutine.close()
                fail_once()
            return create(coroutine, *args, **kwargs)
        monkeypatch.setattr(asyncio, "create_task", creating)
    elif fault in {"health_getter", "unavailable"}:
        getter = cast(Callable[[WorkerPoolSupervisor], str], WorkerPoolSupervisor.health.fget)
        def health(self: WorkerPoolSupervisor) -> str:
            if fault == "health_getter":
                fail_once()
            elif len(injected) < 2:
                injected.append(fault)
                return "unavailable"
            return getter(self)
        monkeypatch.setattr(WorkerPoolSupervisor, "health", property(health))
    else:
        sleep = asyncio.sleep
        async def sleeping(seconds: float, *args: Any, **kwargs: Any) -> Any:
            if seconds == 0.1:
                fail_once()
            return await sleep(min(seconds, 0.005), *args, **kwargs)
        monkeypatch.setattr(asyncio, "sleep", sleeping)
    async def scenario() -> None:
        response = await asyncio.wait_for(restore(archive), 2)
        assert response.status_code == 200
        archive.assert_committed()
        assert injected
        assert all(slot.generation >= 2 for slot in pool._slots)
        assert app_mod._voice_reload_reason is None  # pyright: ignore[reportPrivateUsage]
        assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]
        if pool._recycling:
            await pool._recycling
    asyncio.run(scenario())


def test_ninth_restart_attempt_and_capped_backoff_recover_and_clear_reason(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = Incarnations()
    attempts: list[int] = []
    delays: list[float] = []
    recycle, sleep = pool.recycle, asyncio.sleep
    def restarting() -> None:
        attempts.append(len(attempts) + 1)
        if len(attempts) <= 8:
            raise RuntimeError("eight transient faults")
        recycle()
    async def sleeping(seconds: float, *args: Any, **kwargs: Any) -> Any:
        if seconds in {0.01, 0.02, 0.04}:
            delays.append(seconds)
            return await sleep(0)
        return await sleep(seconds, *args, **kwargs)
    monkeypatch.setattr(pool, "recycle", restarting)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    monkeypatch.setattr(asyncio, "sleep", sleeping)
    async def scenario() -> None:
        assert (await restore(archive)).status_code == 200
        archive.assert_committed()
        assert len(attempts) == 9
        assert delays == [0.01, 0.02, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04]
        async with _client() as client:
            assert (await client.post("/api/offer?new_session=1", json=_OFFER)).status_code == 200
            readiness = (await client.get("/ready")).json()
        assert readiness["checks"]["voice"] == "ready"
        assert readiness.get("voice_reload_reason") is None
    asyncio.run(scenario())


@unresolved("R57c held first key read is reported voice ready", 13)
def test_held_first_key_read_is_unavailable_before_it_throws(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    entered, release = threading.Event(), threading.Event()
    key = archive.service.model.reload_tombstone_key
    injected: list[object] = []
    def held():
        if not injected:
            injected.append(True)
            entered.set()
            assert release.wait(2)
            raise RuntimeError("initial key read")
        return key()
    monkeypatch.setattr(archive.service.model, "reload_tombstone_key", held)
    async def scenario() -> None:
        request = asyncio.create_task(restore(archive))
        try:
            async with asyncio.timeout(1):
                while not entered.is_set():
                    await asyncio.sleep(0.001)
            archive.assert_committed()
            async with _client() as client:
                assert (await client.post("/api/offer?new_session=1", json=_OFFER)).status_code == 503
                ready = (await client.get("/ready")).json()
            if ready["checks"]["voice"] == "ready":
                raise KnownRestoreFault("real commit is refreshing keys but readiness certifies voice")
            assert ready["checks"]["voice"] == "unavailable"
            assert ready.get("voice_reload_reason")
        finally:
            release.set()
            await request
    asyncio.run(scenario())


@unresolved("R57c row count failure is misreported as key reload", 13)
def test_row_count_failure_reports_its_actual_committed_failure(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy import data as data_mod
    injected: list[object] = []
    def counted(values: Iterable[int]) -> NoReturn:
        injected.append(True)
        raise RuntimeError("row count")
    monkeypatch.setattr(data_mod, "sum", counted, raising=False)
    async def scenario() -> None:
        response = await restore(archive)
        archive.assert_committed()
        assert injected == [True]
        async with _client() as client:
            assert (await client.post("/api/offer?new_session=1", json=_OFFER)).status_code == 200
        if "key reload failure" in response.text:
            raise KnownRestoreFault("committed row-count failure is labeled key reload failure")
        assert response.status_code == 500
    asyncio.run(scenario())


@unresolved("R57c delay calculation can end the only retry owner", 13)
def test_retry_delay_calculation_failure_keeps_a_recovery_owner(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = Incarnations()
    injected: list[bool] = []
    attempts: list[bool] = []
    recycle = pool.recycle
    def once() -> None:
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError("restart once")
        recycle()
    def delay(*args: object) -> NoReturn:
        injected.append(True)
        raise RuntimeError("delay calculation")
    monkeypatch.setattr(pool, "recycle", once)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    monkeypatch.setattr(app_mod, "min", delay, raising=False)
    async def scenario() -> None:
        await restore(archive)
        archive.assert_committed()
        assert injected == [True]
        async with _client() as client:
            offered = await client.post("/api/offer?new_session=1", json=_OFFER)
        if offered.status_code == 503 and not app_mod._destructive_operations:  # pyright: ignore[reportPrivateUsage]
            raise KnownRestoreFault("delay failed once and no owner remains to retry")
        assert offered.status_code == 200
        assert pool.incarnation >= 2
    asyncio.run(scenario())


@unresolved("R57c finished-task bookkeeping leaves an obsolete owner", 13)
@pytest.mark.parametrize("fault", ["lookup", "discard"])
def test_finished_task_bookkeeping_cannot_leave_an_obsolete_owner(archive: Archive, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    import inspect
    injected: list[object] = []
    if fault == "discard":
        class Tasks(set[asyncio.Future[object]]):
            def discard(self, task: object) -> None:
                if not injected:
                    injected.append(True)
                    raise RuntimeError("discard")
                return super().discard(task)
        monkeypatch.setattr(app_mod, "_destructive_operations", Tasks())
    else:
        current = asyncio.current_task
        def current_task(*args: Any, **kwargs: Any) -> asyncio.Task[Any] | None:
            if cast(FrameType, cast(FrameType, inspect.currentframe()).f_back).f_code.co_name == "apply_and_recycle" and not injected:
                injected.append(True)
                raise RuntimeError("finished-task lookup")
            return current(*args, **kwargs)
        monkeypatch.setattr(asyncio, "current_task", current_task)
    async def scenario() -> None:
        await restore(archive)
        archive.assert_committed()
        assert injected == [True]
        async with _client() as client:
            assert (await client.post("/api/offer?new_session=1", json=_OFFER)).status_code == 200
        if app_mod._destructive_operations and all(task.done() for task in app_mod._destructive_operations):  # pyright: ignore[reportPrivateUsage]
            raise KnownRestoreFault("recovered operation left only obsolete finished-task ownership")
        assert not app_mod._destructive_operations  # pyright: ignore[reportPrivateUsage]
    asyncio.run(scenario())


@unresolved("R57b direct final writer is invisible to liveness counts", 6)
def test_independent_physical_final_write_cannot_land_in_restored_session(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    entered, release, committed = threading.Event(), threading.Event(), threading.Event()
    refresh = archive.service._refresh_keys  # pyright: ignore[reportPrivateUsage]
    def observed_commit() -> None:
        committed.set()
        return refresh()
    monkeypatch.setattr(archive.service, "_refresh_keys", observed_commit)
    monkeypatch.setenv("THERAPY_RESTORE_VOICE_WAIT_S", "0.05")
    async def scenario() -> None:
        def final_write() -> None:
            entered.set()
            assert release.wait(5)
            archive.service.store.set_title(archive.archived, "old finalizer")
        job = asyncio.create_task(asyncio.to_thread(final_write))
        try:
            async with asyncio.timeout(1):
                while not entered.is_set():
                    await asyncio.sleep(0.001)
            request = asyncio.create_task(restore(archive))
            async with asyncio.timeout(2):
                while not committed.is_set() and not request.done():
                    await asyncio.sleep(0.001)
            release.set()
            await job
            response = await request
            if response.status_code == 409:
                assert not committed.is_set()
                assert archive.later in {row["id"] for row in archive.service.store.sessions()}
                return
            assert response.status_code == 200
            assert committed.is_set()
            archive.assert_committed()
            title = next(row["title"] for row in archive.service.store.sessions() if row["id"] == archive.archived)
            if title == "old finalizer":
                raise KnownRestoreFault("old physical finalizer changed the restored session after commit")
            assert title != "old finalizer"
        finally:
            release.set()
            await job
    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["audit_exit", "response_start", "encode"])
def test_terminal_response_fault_preserves_commit_and_fresh_voice(archive: Archive, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    pool = Incarnations()
    gateway = SelectingGateway(pool)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    monkeypatch.setattr(app_mod, "_voice_gateway", gateway)
    injected: list[object] = []
    if fault == "audit_exit":
        audit = app_mod._audit  # pyright: ignore[reportPrivateUsage]
        @contextmanager
        def audited(*args: Any, **kwargs: Any) -> Generator[None]:
            with audit(*args, **kwargs):
                yield
            if args[0] == "restore_owner_data":
                injected.append(True)
                raise RuntimeError("terminal audit")
        monkeypatch.setattr(app_mod, "_audit", audited)
    elif fault == "encode":
        from fastapi import routing
        serialize = routing.serialize_response
        async def serialized(*args: Any, **kwargs: Any) -> Any:
            value = kwargs.get("response_content")
            if isinstance(value, dict) and "restored" in value and not injected:
                injected.append(True)
                raise RuntimeError("response encoding")
            return await serialize(*args, **kwargs)
        monkeypatch.setattr(routing, "serialize_response", serialized)
    async def scenario() -> None:
        if fault == "response_start":
            import httpx
            async def failing_app(scope: Scope, receive: Receive, send: Send) -> None:
                async def sent(message: Message) -> None:
                    if message["type"] == "http.response.start" and not injected:
                        injected.append(True)
                        raise RuntimeError("response delivery")
                    await send(message)
                await app_mod.app(scope, receive, sent)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=failing_app, raise_app_exceptions=False), base_url="http://synthetic") as client:
                response = await client.post("/api/data/restore", files={"file":("snapshot.json",archive.payload)})
        else:
            response = await restore(archive)
        assert injected == [True]
        assert response.status_code == 500
        archive.assert_committed()
        async with _client() as client:
            assert (await client.post("/api/offer?new_session=1", json=_OFFER)).status_code == 200
        assert gateway.selected == [2]
        assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]
    asyncio.run(scenario())


@pytest.mark.parametrize("boundary", ["before", "equal_end_first", "equal_check_first", "zero_idle", "zero_busy"])
def test_public_wait_deadline_uses_the_last_published_call_state(archive: Archive, monkeypatch: pytest.MonkeyPatch, boundary: str) -> None:
    monkeypatch.setenv("THERAPY_RESTORE_VOICE_WAIT_S", "0" if boundary.startswith("zero") else "0.05")
    active = boundary != "zero_idle"
    at_deadline = False
    observations: list[bool] = []
    def in_use() -> bool:
        nonlocal active
        result = active
        observations.append(result)
        if at_deadline and boundary == "equal_check_first":
            active = False
        return result
    monkeypatch.setattr(app_mod,"_voice_is_in_use",in_use)
    wait = asyncio.wait
    async def deadline(futures: Iterable[asyncio.Future[Any]], *, timeout: float | None = None, **kwargs: Any) -> tuple[set[asyncio.Future[Any]], set[asyncio.Future[Any]]]:
        nonlocal active, at_deadline
        if timeout == 0.1:
            at_deadline = True
            if boundary in {"before","equal_end_first"}:
                active = False
            raise TimeoutError
        return await wait(futures,timeout=timeout,**kwargs)
    monkeypatch.setattr(asyncio,"wait",deadline)
    response = asyncio.run(restore(archive))
    if boundary in {"zero_busy","equal_check_first"}:
        assert response.status_code == 409
        assert "voice call" in response.json()["detail"]
        assert archive.later in {row["id"] for row in archive.service.store.sessions()}
    else:
        assert response.status_code == 200
        archive.assert_committed()
    assert observations
    assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]


@unresolved("R57b invalid drain setting is not rejected at startup", 13)
@pytest.mark.parametrize("setting", ["-1","nan","inf"])
def test_invalid_restore_wait_is_refused_before_outer_startup(archive: Archive, monkeypatch: pytest.MonkeyPatch, setting: str) -> None:
    monkeypatch.setenv("THERAPY_RESTORE_VOICE_WAIT_S",setting)
    reached: list[bool] = []
    class StartupReached(RuntimeError):
        pass
    def own() -> NoReturn:
        reached.append(True)
        raise StartupReached
    monkeypatch.setattr(app_mod,"_own_the_data_dir",own)
    async def scenario() -> None:
        try:
            async with app_mod.lifespan(app_mod.app):
                raise AssertionError("invalid configuration reached listener")
        except ValueError:
            assert reached == []
        except StartupReached:
            assert archive.later in {row["id"] for row in archive.service.store.sessions()}
            raise KnownRestoreFault("invalid drain setting reached data-directory election") from None
    asyncio.run(scenario())


@pytest.mark.parametrize("stage", ["after_checking","during_staging"])
def test_checked_archive_survives_retained_spool_descriptor_changes(archive: Archive, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    import os
    descriptors: list[int] = []
    injected: list[bool] = []
    read = UploadFile.read
    async def reading(self: UploadFile,*args: Any,**kwargs: Any) -> bytes:
        payload = await read(self,*args,**kwargs)
        if payload and not descriptors:
            descriptors.append(os.dup(self.file.fileno()))
        return payload
    monkeypatch.setattr(UploadFile,"read",reading)
    def change() -> None:
        assert descriptors
        altered = archive.payload.replace(b"rstb archive",b"other source")
        assert len(altered) == len(archive.payload)
        os.pwrite(descriptors[0],altered,0)
        injected.append(True)
    if stage == "after_checking":
        prepare = archive.service.prepare_restore
        def prepared(snapshot: Mapping[str, object]) -> Callable[[], dict[str, int | str]]:
            apply = prepare(snapshot)
            change()
            return apply
        monkeypatch.setattr(archive.service,"prepare_restore",prepared)
    else:
        staging = archive.service._stage_restore_files  # pyright: ignore[reportPrivateUsage]
        def staged(*args: Any,**kwargs: Any) -> None:
            change()
            return staging(*args,**kwargs)
        monkeypatch.setattr(archive.service,"_stage_restore_files",staged)
    try:
        assert asyncio.run(restore(archive)).status_code == 200
        assert injected == [True]
        archive.assert_committed()
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize("fault", ["service_lookup", "refresh_dispatch", "refresh_body"])
def test_recovery_lookup_dispatch_and_body_retry_without_reapplying(archive: Archive, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    from functools import wraps

    from therapy.observability import telemetry
    factory = app_mod._data  # pyright: ignore[reportPrivateUsage]
    pool = Incarnations()
    gateway = SelectingGateway(pool)
    monkeypatch.setattr(app_mod,"_worker_pool",pool)
    monkeypatch.setattr(app_mod,"_voice_gateway",gateway)
    injected: list[object] = []
    in_recovery = False
    if fault == "service_lookup":
        def lookup() -> DataSovereignty:
            if not archive.service.store.has_session(archive.later) and not injected:
                injected.append(fault)
                raise RuntimeError("recovery lookup")
            return factory()
        monkeypatch.setattr(app_mod,"_data",lookup)
    else:
        run = telemetry.run_in_thread
        refresh = archive.service._refresh_keys  # pyright: ignore[reportPrivateUsage]
        @wraps(refresh)
        def refreshing() -> None:
            if fault == "refresh_body" and in_recovery and not injected:
                injected.append(fault)
                raise RuntimeError("recovery refresh body")
            return refresh()
        monkeypatch.setattr(archive.service,"_refresh_keys",refreshing)
        async def dispatch(*args: Any,**kwargs: Any) -> Any:
            nonlocal in_recovery
            if getattr(args[1],"__name__","") == "_refresh_keys":
                in_recovery = True
                if fault == "refresh_dispatch" and not injected:
                    injected.append(fault)
                    raise RuntimeError("recovery refresh dispatch")
            return await run(*args,**kwargs)
        monkeypatch.setattr(telemetry,"run_in_thread",dispatch)
    async def scenario() -> None:
        assert (await restore(archive)).status_code == 200
        assert injected == [fault]
        archive.assert_committed()
        async with _client() as client:
            assert (await client.post("/api/offer?new_session=1",json=_OFFER)).status_code == 200
        assert gateway.selected == [2]
        assert app_mod._voice_reload_reason is None  # pyright: ignore[reportPrivateUsage]
    try:
        asyncio.run(scenario())
    finally:
        factory.cache_clear()
