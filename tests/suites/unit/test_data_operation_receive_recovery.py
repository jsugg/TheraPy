from __future__ import annotations

import fcntl
import json
import multiprocessing
import os
import signal
import sqlite3
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from dataclasses import replace
from io import BytesIO
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event
from pathlib import Path
from typing import Any, BinaryIO, NoReturn, cast
from uuid import uuid4

import pytest

from therapy import data_operations as ops
from therapy.data import DataSovereignty
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

PROCESS = multiprocessing.get_context("fork")
WAIT = 12
ACK = "verified-local-v1"


def feature(value: object, name: str) -> Any:
    entry = getattr(value, name, None)
    assert callable(entry), f"B0c+B1 is missing {name}"
    return entry


@pytest.fixture
def archive(tmp_path: Path) -> tuple[DataSovereignty, bytes]:
    path = tmp_path / "saved"
    path.mkdir()
    service = DataSovereignty(path)
    service.store.create_session()
    return service, service.export_json()


def proofs(state: ops.Control) -> tuple[dict[str, object], ...]:
    return tuple(
        dict(slot=slot, installation=state.installation_id, epoch=state.active_epoch,
             boot=state.main_boot_id, protocol=1, incarnation=f"worker-{slot}", key_digest="current")
        for slot in ("1", "2")
    )


def configure(root: Path, now: list[float], validator: DataSovereignty, *, settle_hook: Callable[[], None] | None = None) -> ops.DataOperations:
    RecoveryActions = feature(ops, "RecoveryActions")
    RecoveryProofs = feature(ops, "RecoveryProofs")

    def validate(source: BinaryIO) -> None:
        validator.prepare_restore(json.load(source))

    def apply_restore(writer: ops.OwnerWriter, source: BinaryIO) -> ops.OperationBundle:
        payload = json.load(source)
        archived_session = payload["tables"]["sessions"][0]["id"]
        writer.execute("UPDATE owner_probe SET value=?, calls=calls+1", (archived_session,))
        return ops.OperationBundle(external_work={}, accepted_work={}, retention={})

    def apply_local(writer: ops.OwnerWriter, state: ops.Control, intent: dict[str, object]) -> ops.OperationBundle:
        assert state.kind == "erase"
        assert intent["table"] is None
        writer.execute("UPDATE owner_probe SET value='erased', calls=calls+1")
        return ops.OperationBundle(external_work={}, accepted_work={}, retention={})

    def settle(state: ops.Control, work: dict[str, object]) -> ops.RecoveryProofs:
        if settle_hook is not None:
            settle_hook()
        return RecoveryProofs(proofs(state), work)

    def verify_ack(receipt: dict[str, object]) -> None:
        if receipt.get("receipt") != ACK:
            raise ops.StateConflict("Offline authentication failed")

    def verify_store(reader: sqlite3.Connection, state: ops.Control, work: dict[str, object]) -> None:
        assert reader.execute("SELECT calls FROM owner_probe").fetchone()[0] == 1
        assert reader.execute("SELECT active_epoch FROM data_control").fetchone()[0] == state.active_epoch

    return ops.DataOperations(
        root, clock=lambda: now[0], backup_server="fixture-backup", verify_backup=verify_ack,
        verify_recovery=verify_store, verify_workers=lambda state, rows: {cast(str, row["slot"]) for row in rows},
        recovery_actions=RecoveryActions(validate, apply_restore, apply_local, settle),
    )


def owner_at(root: Path) -> DataDirOwnership:
    owner = DataDirOwnership.take(ownership_lock(root / "voice-workers.json"))
    assert owner is not None
    return owner


@pytest.fixture
def root(tmp_path: Path) -> Path:
    directory = tmp_path / "active"
    directory.mkdir()
    return directory


def initialize(store: ops.DataOperations, owner: DataDirOwnership) -> None:
    boot = store.initialize(owner, boot_id=str(uuid4()))
    assert boot.phase == "BOOT"
    store.transition(boot, phase="OPEN")
    with closing(sqlite3.connect(store.db_path)) as sql, sql:
        sql.execute("CREATE TABLE owner_probe (value TEXT NOT NULL, calls INTEGER NOT NULL)")
        sql.execute("INSERT INTO owner_probe VALUES ('old', 0)")


@contextmanager
def enrolled(root: Path, archive: tuple[DataSovereignty, bytes], *, settle_hook: Callable[[], None] | None = None) -> Generator[tuple[ops.DataOperations, DataDirOwnership, list[float]]]:
    now = [100.0]
    store = configure(root, now, archive[0], settle_hook=settle_hook)
    owner = owner_at(root)
    try:
        initialize(store, owner)
        yield store, owner, now
    finally:
        owner.release()


def begin(store: ops.DataOperations, kind: str = "restore", mode: str = "all") -> ops.Control:
    state = store.read()
    intent: dict[str, object] = dict(installation=state.installation_id, epoch=state.active_epoch,
                  table=None, key=None, incarnation=None, key_column=None,
                  incarnation_column=None, mode=mode, policy="default-v1")
    if mode == "single":
        intent.update(table="owner_probe", key="old", incarnation=0,
                      key_column="value", incarnation_column="calls")
    key = store.issue_id(kind=kind, intent=intent)
    return store.begin(key, kind=kind, expected=state)


def accept(store: ops.DataOperations, state: ops.Control, owner: DataDirOwnership, contents: bytes) -> ops.Control:
    return feature(store, "accept_restore")(state, BytesIO(contents), ownership=owner)


def abort(store: ops.DataOperations, state: ops.Control, owner: DataDirOwnership) -> ops.Control:
    return feature(store, "abort_receiving")(state, owner)


def resume(store: ops.DataOperations, state: ops.Control, owner: DataDirOwnership) -> ops.Control:
    return feature(store, "recover_owner")(feature(ops, "ResumeOperation")(state), owner)


def source_path(root: Path, key: str | None) -> Path:
    return root / f".restore-{key}.json"


def partial_path(root: Path, key: str | None) -> Path:
    return root / f".restore-{key}.part"


def owner_effect(store: ops.DataOperations) -> tuple[str, int]:
    with closing(sqlite3.connect(store.db_path)) as sql:
        return sql.execute("SELECT value, calls FROM owner_probe").fetchone()


def detail(store: ops.DataOperations, state: ops.Control) -> dict[str, object]:
    return store.read_operation(cast(str, state.operation_id))


def assert_released(store: ops.DataOperations, previous: ops.Control) -> None:
    assert store.read().phase == "OPEN"
    receipt = store.lookup(cast(str, previous.operation_id))
    assert receipt.outcome == "not_applied"
    assert receipt.committed_epoch is None
    assert store.read().active_epoch == 0
    row = detail(store, previous)
    assert row["phase"] == "NOT_APPLIED"
    assert all(row[field] is None for field in ("deadline", "deadline_stage", "stage_started", "next_retry"))
    assert owner_effect(store) == ("old", 0)
    assert begin(store).phase == "RECEIVING"


@contextmanager
def process(job: Callable[..., object], *args: object) -> Generator[tuple[BaseProcess, Connection[Any, Any]]]:
    receiver, sender = PROCESS.Pipe(duplex=False)
    child = PROCESS.Process(target=job, args=(*args, sender))
    child.start()
    sender.close()
    try:
        yield child, receiver
    finally:
        if child.is_alive():
            child.kill()
        child.join(WAIT)
        receiver.close()
        assert not child.is_alive()


def message(receiver: Connection[Any, Any]) -> Any:
    assert receiver.poll(WAIT), "Child did not reach its checkpoint"
    return receiver.recv()


def finish_process(child: BaseProcess, expected: int = 0) -> None:
    child.join(WAIT)
    assert child.exitcode == expected


def update_connections(store: ops.DataOperations, observer: Callable[[sqlite3.Connection], Any]) -> None:
    connect = store._connect  # pyright: ignore[reportPrivateUsage]

    def observed(*, readonly: bool = False) -> Any:
        connection = connect(readonly=readonly)
        if not readonly:
            return observer(connection)
        return connection

    store._connect = observed  # pyright: ignore[reportPrivateUsage]


class CommitCut:
    def __init__(self, connection: sqlite3.Connection, point: str, signal_pipe: Connection[Any, Any], unblock: Event, *, selected: Callable[[sqlite3.Connection], bool]) -> None:
        self.connection = connection
        self.point = point
        self.signal_pipe = signal_pipe
        self.unblock = unblock
        self.selected = selected

    def __getattr__(self, attribute: str) -> Any:
        return getattr(self.connection, attribute)

    def commit(self) -> None:
        selected = self.selected(self.connection)
        if selected and self.point == "before":
            self.checkpoint()
        self.connection.commit()
        if selected and self.point == "after":
            self.checkpoint()

    def checkpoint(self) -> None:
        self.signal_pipe.send(("cut", self.point))
        assert self.unblock.wait(WAIT)


def child_cut(store: ops.DataOperations, owner: DataDirOwnership, state: ops.Control, contents: bytes, point: str, unblock: Event, signal_pipe: Connection[Any, Any]) -> None:
    if point == "staging":
        def checkpoint(source: BinaryIO) -> None:
            signal_pipe.send(("cut", point))
            assert unblock.wait(WAIT)

        store.recovery_actions = replace(cast(ops.RecoveryActions, store.recovery_actions), validate_restore=checkpoint)

    def relevant(sql: sqlite3.Connection) -> bool:
        return sql.execute("SELECT phase FROM data_control").fetchone()[0] == "CHECKING"

    update_connections(store, lambda sql: CommitCut(sql, point, signal_pipe, unblock, selected=relevant))
    result = accept(store, state, owner, contents)
    signal_pipe.send(("accepted", result))


def child_held_receiving(root: Path, kind: str, mode: str, requester: str, signal_pipe: Connection[Any, Any]) -> None:
    store = ops.DataOperations(root, clock=lambda: 100.0)
    owner = owner_at(root)
    try:
        initialize(store, owner)
        state = begin(store, kind, mode)
        with partial_path(root, state.operation_id).open("wb") as pending:
            pending.write(b"incomplete upload")
            pending.flush()
            os.fsync(pending.fileno())
        signal_pipe.send(("receiving", requester, state))
        signal.pause()
    finally:
        owner.release()


def no_clock() -> NoReturn:
    raise AssertionError("RECEIVING abort must not sample the clock")


def test_failed_upload_aborts_without_a_stage_clock_or_owner_apply(root: Path) -> None:
    store = ops.DataOperations(root, clock=no_clock)
    owner = owner_at(root)
    try:
        initialize(store, owner)
        state = begin(store)
        partial_path(root, state.operation_id).write_bytes(b"incomplete upload")
        assert abort(store, state, owner).phase == "OPEN"
        assert not partial_path(root, state.operation_id).exists()
        assert_released(store, state)
    finally:
        owner.release()


@pytest.mark.parametrize("kind", ["restore", "export"])
@pytest.mark.parametrize("mode", ["all", "single"])
@pytest.mark.parametrize("requester", ["A", "B"])
def test_receiving_sigkill_startup_aborts_directly(root: Path, kind: str, mode: str, requester: str) -> None:
    with process(child_held_receiving, root, kind, mode, requester) as (child, receiver):
        event, actor, previous = message(receiver)
        assert (event, actor) == ("receiving", requester)
        assert partial_path(root, previous.operation_id).exists()
        child.kill()
        finish_process(child, -signal.SIGKILL)

    restarted = ops.DataOperations(root, clock=no_clock)
    owner = owner_at(root)
    try:
        assert restarted.initialize(owner, boot_id=str(uuid4())).phase == "OPEN", "Startup must abort RECEIVING directly"
        assert not partial_path(root, previous.operation_id).exists()
        assert_released(restarted, previous)
    finally:
        owner.release()


@pytest.mark.parametrize("point", ["staging", "before", "after"])
def test_acceptance_sigkill_around_checking_commit(root: Path, archive: tuple[DataSovereignty, bytes], point: str) -> None:
    with enrolled(root, archive) as (store, owner, now):
        state = begin(store)
        unblock = PROCESS.Event()
        with process(child_cut, store, owner, state, archive[1], point, unblock) as (child, receiver):
            assert message(receiver) == ("cut", point)
            if point == "staging":
                [staged] = root.glob(f".restore-{state.operation_id}-*.part")
            else:
                staged = source_path(root, state.operation_id)
            assert staged.read_bytes() == archive[1]
            assert store.read().phase == ("CHECKING" if point == "after" else "RECEIVING")
            # There can be no successful response at this cut.
            assert not receiver.poll()
            child.kill()
            finish_process(child, -signal.SIGKILL)

    restarted = configure(root, now, archive[0])
    owner = owner_at(root)
    try:
        new = restarted.initialize(owner, boot_id=str(uuid4()))
        if point != "after":
            assert new.phase == "OPEN"
            assert not source_path(root, state.operation_id).exists()
            assert not list(root.glob(f".restore-{state.operation_id}*.part"))
            assert_released(restarted, state)
        else:
            assert new.phase == "CHECKING"
            assert source_path(root, state.operation_id).read_bytes() == archive[1]
            assert resume(restarted, new, owner).phase == "DRAINING"
    finally:
        owner.release()


def race_worker(store: ops.DataOperations, owner: DataDirOwnership, state: ops.Control, contents: bytes, action: str, first: bool, locked: Event, contender: Event, reply: Connection[Any, Any]) -> None:
    writer_number = 0

    def install_trace(sql: sqlite3.Connection) -> sqlite3.Connection:
        nonlocal writer_number
        writer_number += 1
        # Acceptance's first writer claims the spool. The second decides the race.
        deciding_writer = first and (action != "accept" or writer_number == 2)

        def trace(statement: str) -> None:
            if deciding_writer and sql.in_transaction and not locked.is_set():
                locked.set()
                contender.wait(WAIT)
            elif not first and statement == "BEGIN IMMEDIATE":
                contender.set()

        sql.set_trace_callback(trace)
        return sql

    update_connections(store, install_trace)
    try:
        if action == "accept":
            result = accept(store, state, owner, contents)
        elif action == "abort":
            result = abort(store, state, owner)
        elif action == "timeout":
            result = store.record_proved_unapplied(state, ownership=owner)
        else:
            result = resume(store, state, owner)
    except ops.StorageUnavailable:
        reply.send((action, "busy"))
    except ops.StateConflict:
        reply.send((action, "stale"))
    else:
        reply.send((action, result.phase))


def race(store: ops.DataOperations, owner: DataDirOwnership, state: ops.Control, contents: bytes, first: str, second: str) -> dict[str, str]:
    locked, contender = PROCESS.Event(), PROCESS.Event()
    arguments = store, owner, state, contents
    with process(race_worker, *arguments, first, True, locked, contender) as (a, read_a):
        assert locked.wait(WAIT), "First process never acquired the write transaction"
        with process(race_worker, *arguments, second, False, locked, contender) as (b, read_b):
            results: dict[str, str] = dict((message(read_a), message(read_b)))
            finish_process(a)
            finish_process(b)
    assert contender.is_set()
    if results[second] == "busy":
        contenders = {
            "accept": lambda: accept(store, state, owner, contents),
            "abort": lambda: abort(store, state, owner),
            "timeout": lambda: store.record_proved_unapplied(state, ownership=owner),
            "continue": lambda: resume(store, state, owner),
        }
        with pytest.raises(ops.StateConflict):
            contenders[second]()
        results[second] = "stale"
    return results


@pytest.mark.parametrize("first", ["accept", "abort"])
def test_accept_abort_process_writer_orders(root: Path, archive: tuple[DataSovereignty, bytes], first: str) -> None:
    with enrolled(root, archive) as (store, owner, _):
        state = begin(store)
        source_path(root, state.operation_id).write_bytes(archive[1])
        second = "abort" if first == "accept" else "accept"
        result = race(store, owner, state, archive[1], first, second)
        assert result[second] == "stale"
        if first == "accept":
            assert result[first] == store.read().phase == "CHECKING"
            assert source_path(root, state.operation_id).read_bytes() == archive[1]
        else:
            assert result[first] == "OPEN"
            assert not source_path(root, state.operation_id).exists()
            assert_released(store, state)


def test_delayed_abort_leaves_accepted_archive_unchanged(root: Path, archive: tuple[DataSovereignty, bytes]) -> None:
    with enrolled(root, archive) as (store, owner, _):
        receiving = begin(store)
        current = accept(store, receiving, owner, archive[1])
        with pytest.raises(ops.StateConflict):
            abort(store, receiving, owner)
        assert source_path(root, current.operation_id).read_bytes() == archive[1]
        assert store.read() == current
        assert store.lookup(cast(str, current.operation_id)).outcome is None


@pytest.mark.parametrize("first", ["timeout", "continue"])
def test_expired_accepted_checking_timeout_continuation_orders(root: Path, archive: tuple[DataSovereignty, bytes], first: str) -> None:
    with enrolled(root, archive) as (store, owner, now):
        state = accept(store, begin(store), owner, archive[1])
        now[0] = 130
        second = "continue" if first == "timeout" else "timeout"
        assert race(store, owner, state, archive[1], first, second) == {
            first: "DRAINING", second: "stale"
        }
        row = detail(store, state)
        assert (row["stage_started"], row["deadline"], row["deadline_stage"]) == (130, 430, "DRAINING")
        assert source_path(root, state.operation_id).read_bytes() == archive[1]
        assert store.lookup(cast(str, state.operation_id)).outcome is None
        assert owner_effect(store) == ("old", 0)


@contextmanager
def busy_lease(root: Path) -> Generator[None]:
    with (root / ".data-operation.lock").open("rb") as writer:
        fcntl.flock(writer, fcntl.LOCK_SH | fcntl.LOCK_NB)
        yield


@pytest.mark.parametrize("first", ["recover", "timeout"])
def test_busy_accepted_source_stays_resolving_until_lease_is_free(root: Path, archive: tuple[DataSovereignty, bytes], first: str) -> None:
    with enrolled(root, archive) as (store, owner, now):
        checking = accept(store, begin(store), owner, archive[1])
        draining = resume(store, checking, owner)
        with busy_lease(root):
            with pytest.raises(ops.StateConflict):
                store.transition(draining, phase="APPLYING")
            with pytest.raises(BlockingIOError):
                resume(store, draining, owner)
            assert store.read() == draining
            now[0] = cast(float, detail(store, draining)["deadline"])
            if first == "timeout":
                resolving = store.record_proved_unapplied(draining, ownership=owner)
            else:
                resolving = resume(store, draining, owner)
            assert resolving.phase == "RESOLVING"
            with pytest.raises(BlockingIOError):
                resume(store, resolving, owner)
            assert store.read() == resolving
            assert owner_effect(store) == ("old", 0)
            assert store.capabilities() == {"text": False, "voice": False}
            assert detail(store, resolving)["deadline"] is None
            assert source_path(root, resolving.operation_id).read_bytes() == archive[1]
        with pytest.raises(ops.StateConflict):
            store.transition(resolving, phase="APPLYING")
        assert resume(store, resolving, owner).phase == "OPEN"
        assert store.lookup(cast(str, resolving.operation_id)).committed_epoch == 1
        assert store.lookup(cast(str, resolving.operation_id)).outcome == "complete"
        assert owner_effect(store) == (json.loads(archive[1])["tables"]["sessions"][0]["id"], 1)


def test_known_source_less_legacy_resolving_prefix_is_visible_and_held(root: Path, archive: tuple[DataSovereignty, bytes]) -> None:
    with enrolled(root, archive) as (store, owner, _):
        state = store.begin_checking(begin(store))
        state = store.transition(state, phase="DRAINING")
        state = store.transition(state, phase="RESOLVING")
        with pytest.raises(feature(ops, "SourceUnavailable"), match="source_unavailable"):
            resume(store, state, owner)
        with pytest.raises(ops.StateConflict):
            store.record_proved_unapplied(state, ownership=owner)
        assert store.read() == state
        assert store.lookup(cast(str, state.operation_id)).committed_epoch is None
        assert store.lookup(cast(str, state.operation_id)).outcome is None
        assert owner_effect(store) == ("old", 0)


def accepted_erase(store: ops.DataOperations) -> ops.Control:
    state = begin(store, "erase")
    binding = detail(store, state)
    return store.record_backup_receipt(
        state, dict(server="fixture-backup", installation=state.installation_id,
                    operation_id=state.operation_id, binding_digest=binding["binding_digest"],
                    receipt=ACK),
    )


def test_offline_recovery_adopts_one_lease_and_ignores_unrelated_control_orphan(root: Path, archive: tuple[DataSovereignty, bytes]) -> None:
    lease_observations: list[bool] = []

    def observe() -> None:
        with pytest.raises(BlockingIOError), busy_lease(root):
            pytest.fail("Recovery released the physical lease before settling")
        lease_observations.append(True)

    with enrolled(root, archive, settle_hook=observe) as (store, owner, now):
        state = accepted_erase(store)
        with closing(sqlite3.connect(store.db_path)) as sql, sql:
            sql.execute("INSERT INTO data_issued_intents VALUES (?, '{}')", (str(uuid4()),))
        restarted = configure(root, now, archive[0], settle_hook=observe)
        state = restarted.initialize(owner, boot_id=str(uuid4()))
        assert resume(restarted, state, owner).phase == "OPEN"
        assert lease_observations == [True]
        assert restarted.lookup(cast(str, state.operation_id)).outcome == "complete"
        assert owner_effect(restarted) == ("erased", 1)
        with pytest.raises(ops.ControlDamaged):
            restarted.check_integrity()


@pytest.mark.parametrize("damage", ["owner-fk", "split-witness", "private-group", "authentication", "busy"])
def test_elected_recovery_refuses_without_owner_effect_or_evidence(root: Path, archive: tuple[DataSovereignty, bytes], damage: str) -> None:
    with enrolled(root, archive) as (store, owner, _):
        state = accepted_erase(store)
        with closing(sqlite3.connect(store.db_path)) as sql, sql:
            if damage == "owner-fk":
                sql.execute("CREATE TABLE parent_probe (id INTEGER PRIMARY KEY)")
                sql.execute("CREATE TABLE child_probe (parent INTEGER REFERENCES parent_probe(id))")
                sql.execute("INSERT INTO child_probe VALUES (7)")
            elif damage == "split-witness":
                sql.execute("UPDATE data_operation_ids SET committed_epoch=0 WHERE id=?", (state.operation_id,))
            elif damage == "private-group":
                sql.execute("UPDATE data_issued_intents SET intent_json='{}' WHERE id=?", (state.operation_id,))
            elif damage == "authentication":
                row = json.loads(cast(str, detail(store, state)["backup_receipt_json"]))
                row["receipt"] = "bad-authentication"
                sql.execute("UPDATE data_operations SET backup_receipt_json=?", (json.dumps(row),))
        if damage == "busy":
            with busy_lease(root), pytest.raises(BlockingIOError):
                resume(store, state, owner)
        else:
            expected = ops.StateConflict if damage == "authentication" else ops.ControlDamaged
            with pytest.raises(expected):
                resume(store, state, owner)
        assert owner_effect(store) == ("old", 0)
        with closing(sqlite3.connect(store.db_path)) as sql:
            assert sql.execute("SELECT count(*) FROM data_recovery_evidence").fetchone() == (0,)


def test_publication_refuses_replaced_physical_lock_inode(root: Path, archive: tuple[DataSovereignty, bytes]) -> None:
    def replace_lock() -> None:
        current = root / ".data-operation.lock"
        current.rename(root / "old.lock")
        current.touch()

    with enrolled(root, archive, settle_hook=replace_lock) as (store, owner, _):
        state = accepted_erase(store)
        with pytest.raises(ops.StateConflict):
            resume(store, state, owner)
        assert owner_effect(store) == ("erased", 1)
        assert store.lookup(cast(str, state.operation_id)).committed_epoch == 0
        assert store.lookup(cast(str, state.operation_id)).outcome is None
        assert store.capabilities() == {"text": False, "voice": False}


def child_owner_cut(store: ops.DataOperations, owner: DataDirOwnership, state: ops.Control, point: str, unblock: Event, signal_pipe: Connection[Any, Any]) -> None:
    def relevant(sql: sqlite3.Connection) -> bool:
        return sql.execute("SELECT phase FROM data_control").fetchone()[0] == "RELOADING"

    update_connections(store, lambda sql: CommitCut(sql, point, signal_pipe, unblock, selected=relevant))
    signal_pipe.send(("reply", resume(store, state, owner)))


@pytest.mark.parametrize("point", ["before", "after"])
def test_owner_sql_commit_cut_resumes_exactly_once(root: Path, archive: tuple[DataSovereignty, bytes], point: str) -> None:
    with enrolled(root, archive) as (store, owner, now):
        state = resume(store, accept(store, begin(store), owner, archive[1]), owner)
        with process(child_owner_cut, store, owner, state, point, PROCESS.Event()) as (child, receiver):
            assert message(receiver) == ("cut", point)
            child.kill()
            finish_process(child, -signal.SIGKILL)
        assert (store.lookup(cast(str, state.operation_id)).committed_epoch, owner_effect(store)[1]) == (
            (None, 0) if point == "before" else (1, 1)
        )

    restarted = configure(root, now, archive[0])
    owner = owner_at(root)
    try:
        observed = restarted.initialize(owner, boot_id=str(uuid4()))
        assert resume(restarted, observed, owner).phase == "OPEN"
        assert owner_effect(restarted)[1] == 1
        assert restarted.lookup(cast(str, state.operation_id)).outcome == "complete"
    finally:
        owner.release()


def test_accept_refuses_wrong_fence_before_any_filesystem_touch(root: Path, archive: tuple[DataSovereignty, bytes]) -> None:
    with enrolled(root, archive) as (store, owner, _):
        state = begin(store)
        pending = partial_path(root, state.operation_id)
        pending.write_bytes(b"original partial")
        stale = replace(state, attempt_id=str(uuid4()))
        with pytest.raises(ops.StateConflict):
            accept(store, stale, owner, archive[1])
        assert pending.read_bytes() == b"original partial"
        assert not source_path(root, state.operation_id).exists()
        assert store.read() == state


def test_abort_cleanup_failure_leaves_receiving_retryable(root: Path) -> None:
    store = ops.DataOperations(root, clock=no_clock)
    owner = owner_at(root)
    try:
        initialize(store, owner)
        state = begin(store)
        pending = partial_path(root, state.operation_id)
        pending.mkdir()
        with pytest.raises(IsADirectoryError):
            abort(store, state, owner)
        assert store.read() == state
        assert store.lookup(cast(str, state.operation_id)).outcome is None
        pending.rmdir()
        assert abort(store, state, owner).phase == "OPEN"
        assert_released(store, state)
    finally:
        owner.release()


@pytest.mark.parametrize("entry", ["accept", "abort", "recover", "timeout"])
def test_elected_entry_returns_typed_busy_at_stock_sqlite_timeout(root: Path, archive: tuple[DataSovereignty, bytes], entry: str) -> None:
    with enrolled(root, archive) as (store, owner, now):
        waiting = begin(store)
        state = accept(store, waiting, owner, archive[1]) if entry in {"recover", "timeout"} else waiting
        now[0] = 130.0
        before = store.db_path.read_bytes()
        calls = {
            "accept": lambda: accept(store, state, owner, archive[1]),
            "abort": lambda: abort(store, state, owner),
            "recover": lambda: resume(store, state, owner),
            "timeout": lambda: store.record_proved_unapplied(state, ownership=owner),
        }
        with closing(sqlite3.connect(store.db_path, isolation_level=None)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            with pytest.raises(ops.StorageUnavailable, match="busy"):
                calls[entry]()
        assert store.db_path.read_bytes() == before
        assert store.read() == state


def test_legacy_checking_without_archive_is_not_timeout_cancellable(root: Path, archive: tuple[DataSovereignty, bytes]) -> None:
    with enrolled(root, archive) as (store, owner, now):
        state = store.begin_checking(begin(store))
        now[0] = 131.0
        with pytest.raises(ops.SourceUnavailable, match="source_unavailable"):
            store.record_proved_unapplied(state, ownership=owner)
        assert store.read() == state
        assert store.lookup(cast(str, state.operation_id)).outcome is None
