from __future__ import annotations

import ast
import dataclasses
import fcntl
import inspect
import json
import multiprocessing
import os
import shutil
import signal
import sqlite3
import stat
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from dataclasses import replace
from hashlib import sha256
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, BinaryIO, Literal, NoReturn, TypedDict, cast
from uuid import UUID, uuid4, uuid5

import pytest

from tests.utils.historical_source import historical_text
from therapy import control_format
from therapy import data_operations as ops
from therapy.data import DataSovereignty
from therapy.database import LEGACY_DATABASE_NAME, database_path
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

PROCESS = multiprocessing.get_context("fork")
WAIT = 15


def entry(owner: object, name: str) -> Any:
    call = getattr(owner, name, None)
    assert callable(call), f"B0b must provide {name}"
    return call


@contextmanager
def elected(root: Path) -> Generator[DataDirOwnership]:
    main = DataDirOwnership.take(ownership_lock(root / "voice-workers.json"))
    assert main is not None
    try:
        yield main
    finally:
        main.release()


@contextmanager
def child_process(
    target: Callable[..., object], *args: object
) -> Generator[tuple[BaseProcess, Connection[Any, Any]]]:
    read, send = PROCESS.Pipe(duplex=False)
    worker = PROCESS.Process(target=target, args=(*args, send))
    worker.start()
    send.close()
    try:
        yield worker, read
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join(WAIT)
        read.close()
        assert not worker.is_alive()


def receive(pipe: Connection[Any, Any]) -> Any:
    assert pipe.poll(WAIT), "Publisher did not reach its expected durable cut"
    return pipe.recv()


def kill(worker: BaseProcess) -> None:
    worker.kill()
    worker.join(WAIT)
    assert worker.exitcode == -signal.SIGKILL


def inode(value: int | Path) -> tuple[int, int]:
    stat = os.fstat(value) if isinstance(value, int) else value.stat()
    return stat.st_dev, stat.st_ino


def source_fence(
    root: Path, main: DataDirOwnership, control: ops.Control | None = None
) -> ops.PublicationSource:
    fd, = main.subprocess_fds(ownership_lock(root / "voice-workers.json"))
    barrier = root / ".data-operation.lock"
    generation = None
    if control is not None:
        with closing(sqlite3.connect(database_path(root))) as sql:
            generation = sql.execute("SELECT evidence_generation FROM data_control").fetchone()[0]
    return entry(ops, "PublicationSource")(
        root=inode(root), main_lock=inode(fd), physical_lock=inode(barrier) if barrier.exists() else None,
        expected=control, evidence_generation=generation,
    )


def chosen(
    root: Path, main: DataDirOwnership, archive: Path, control: ops.Control
) -> ops.RestoreChosenFile:
    return entry(ops, "RestoreChosenFile")(
        source=source_fence(root, main, control), archive=archive,
        archive_sha256=sha256(archive.read_bytes()).hexdigest(), boot_id=str(uuid4()),
    )


def enrollment(root: Path, main: DataDirOwnership) -> ops.RecoverEnrollment:
    return entry(ops, "RecoverEnrollment")(source=source_fence(root, main), boot_id=str(uuid4()))


def unsuspend(root: Path, *, store: ops.DataOperations | None = None) -> ops.Control:
    store = store or ops.DataOperations(root)
    with elected(root) as main:
        state = store.initialize(main, boot_id=str(uuid4()))
    return store.transition(state, phase="OPEN")


def owner_root(root: Path, title: str) -> DataSovereignty:
    store = DataSovereignty(root)
    session = store.store.create_session()
    store.store.add_turn(session, "user", "text", "en", title)
    store.store.invalidate_connections()
    return store


def saved_file(tmp_path: Path, title: str = "restored from the chosen file") -> Path:
    archive = tmp_path / (title.replace(" ", "-") + ".json")
    archive.write_bytes(owner_root(tmp_path / archive.stem, title).export_json())
    return archive


def owner_texts(root: Path) -> set[str]:
    with closing(sqlite3.connect(database_path(root))) as sql:
        return {row[0] for row in sql.execute("SELECT text FROM turns")}


def enroll_source(root: Path, shape: str) -> Path:
    root.mkdir()
    if shape == "empty-db":
        with closing(sqlite3.connect(database_path(root))) as sql:
            sql.execute("VACUUM")
    elif shape == "populated":
        owner_root(root, "original owner data")
    return root


def evidence_directory(root: Path) -> Path:
    return root / ".recovery-evidence"


@contextmanager
def sealed_database(
    root: Path, *, before_settlement: bool = False
) -> Generator[sqlite3.Connection]:
    filename = "before-settlement.sqlite3" if before_settlement else "root.sqlite3"
    path = evidence_directory(root) / filename
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as sql:
        yield sql


def preserved_receipt(root: Path, operation_id: str | None) -> tuple[int, str | None] | None:
    with sealed_database(root) as sql:
        return sql.execute(
            "SELECT consumed,outcome FROM data_operation_ids WHERE id=?", (operation_id,)
        ).fetchone()


def enrollment_parts(root: Path) -> tuple[str | None, str | None]:
    path = database_path(root)
    sql_id: str | None = None
    if path.exists():
        with closing(sqlite3.connect(path)) as sql:
            tables = {name for (name,) in sql.execute("SELECT name FROM sqlite_schema")}
            if "data_control" in tables:
                sql_id = sql.execute("SELECT installation_id FROM data_control").fetchone()[0]
    marker = root / ops.FORMAT_MARKER
    marker_id = json.loads(marker.read_text())["installation_id"] if marker.exists() else None
    return sql_id, marker_id


def assert_boot(root: Path, installation: str, epoch: int) -> None:
    store = ops.DataOperations(root)
    state = store.read()
    assert (state.installation_id, state.active_epoch, state.phase) == (installation, epoch, "BOOT")
    assert enrollment_parts(root) == (installation, installation)
    assert store.capabilities() == {"text": False, "voice": False}


def observe_marker_cut(root: Path, point: str, signal_pipe: Connection[Any, Any]) -> None:
    publish = ops.DataOperations._publish_format  # pyright: ignore[reportPrivateUsage]

    def pause(self: ops.DataOperations, installation: str) -> None:
        if point == "marker-durable":
            publish(self, installation)
        signal_pipe.send((str(self.root), installation))
        signal.pause()

    ops.DataOperations._publish_format = pause  # pyright: ignore[reportPrivateUsage]
    with elected(root) as main:
        ops.DataOperations(root).initialize(main, boot_id=str(uuid4()))


@pytest.mark.parametrize("shape", ["empty-root", "empty-db", "populated"])
@pytest.mark.parametrize("point", ["sql-committed", "marker-durable"])
def test_bootstrap_sql_and_marker_are_staged_away_from_active_root(
    tmp_path: Path, shape: str, point: str
) -> None:
    root = enroll_source(tmp_path / "active", shape)
    original = inode(root)
    with child_process(observe_marker_cut, root, point) as (worker, pipe):
        staging, installation = receive(pipe)
        kill(worker)
    assert inode(root) == original
    assert enrollment_parts(root) == (None, None), "The active root acquired a partial or unpublished enrollment"
    assert Path(staging).parent == root.parent
    assert enrollment_parts(Path(staging)) == (
        installation, installation if point == "marker-durable" else None
    )
    if shape == "populated":
        assert owner_texts(root) == {"original owner data"}


def observe_exchange(
    root: Path, request: ops.RestoreChosenFile | None, point: str, signal_pipe: Connection[Any, Any]
) -> None:
    exchange = ops._exchange_roots  # pyright: ignore[reportPrivateUsage]
    sync = os.fsync
    origin = inode(root)
    parent = inode(root.parent)
    former: Path | None = None

    def checkpoint(parent_fd: int, active: str, sibling: str) -> None:
        nonlocal former
        if (Path(active).name, inode(parent_fd)) != (root.name, parent):
            return exchange(parent_fd, active, sibling)
        if point == "before-exchange":
            signal_pipe.send((point, sibling))
            signal.pause()
        exchange(parent_fd, active, sibling)
        former = root.parent / sibling
        if point == "after-exchange":
            signal_pipe.send((point, sibling))
            signal.pause()

    def sync_checkpoint(fd: int) -> None:
        sync(fd)
        if point == "parent-durable" and inode(fd) == parent and inode(root) != origin and former is not None:
            manifest = evidence_directory(former) / "manifest.json"
            if manifest.exists() and json.loads(manifest.read_text())["sealed"]:
                signal_pipe.send((point, former.name))
                signal.pause()

    ops._exchange_roots = checkpoint  # pyright: ignore[reportPrivateUsage]
    os.fsync = sync_checkpoint
    with elected(root) as main:
        store = ops.DataOperations(root)
        if request is None:
            store.initialize(main, boot_id=str(uuid4()))
        else:
            store.recover_owner(request, main)
    signal_pipe.send(("reply", None))


@pytest.mark.parametrize("shape", ["empty-root", "empty-db", "populated"])
@pytest.mark.parametrize("point", ["before-exchange", "after-exchange", "parent-durable"])
def test_bootstrap_exchange_cuts_leave_one_coherent_active_incarnation(
    tmp_path: Path, shape: str, point: str
) -> None:
    entry(ops, "_exchange_roots")
    root = enroll_source(tmp_path / "active", shape)
    original = inode(root)
    with child_process(observe_exchange, root, None, point) as (worker, pipe):
        observed, sibling = receive(pipe)
        assert observed == point
        kill(worker)
    if point == "before-exchange":
        assert inode(root) == original
        assert enrollment_parts(root) == (None, None)
        assert inode(root.parent / sibling) != original
        state = unsuspend(root)
        assert state.active_epoch == 0
    else:
        assert inode(root) != original
        if sibling is not None:
            assert inode(root.parent / sibling) == original
        if point == "after-exchange":
            with elected(root) as main:
                state = ops.DataOperations(root).initialize(main, boot_id=str(uuid4()))
        else:
            state = ops.DataOperations(root).read()
        assert_boot(root, state.installation_id, 0)
    if shape == "populated":
        assert owner_texts(root) == {"original owner data"}


@pytest.mark.parametrize("operation", ["read", "issue", "integrity", "initialize"])
def test_ordinary_access_refuses_sql_only_enrollment(tmp_path: Path, operation: str) -> None:
    root = enroll_source(tmp_path / "active", "empty-root")
    unsuspend(root)
    (root / ops.FORMAT_MARKER).unlink()
    store = ops.DataOperations(root)
    before = store.db_path.read_bytes()
    with elected(root) as main:
        actions = {
            "read": store.read, "issue": store.issue_id, "integrity": store.check_integrity,
            "initialize": lambda: store.initialize(main, boot_id=str(uuid4())),
        }
        with pytest.raises(ops.ControlDamaged):
            actions[operation]()
    assert not (root / ops.FORMAT_MARKER).exists()
    assert store.db_path.read_bytes() == before


class NonceRequest(TypedDict):
    nonce: str
    kind: str
    intent: dict[str, object]


def nonce_request(store: ops.DataOperations, kind: str = "restore") -> NonceRequest:
    state = store.read()
    return NonceRequest(nonce=str(uuid4()), kind=kind, intent={
        "installation": state.installation_id, "epoch": state.active_epoch,
        "table": None, "key": None, "incarnation": None, "key_column": None,
        "incarnation_column": None, "mode": "all", "policy": "default-v1",
    })


@pytest.mark.parametrize("shape", ["marker-empty", "marker-owner-copy", "sql-only", "partial-control"])
def test_explicit_enrollment_repair_never_reuses_ambiguous_namespace(tmp_path: Path, shape: str) -> None:
    root = enroll_source(tmp_path / "active", "empty-root" if shape == "marker-empty" else "populated")
    pre_enrollment = None
    if shape == "marker-owner-copy":
        pre_enrollment = tmp_path / "owner-before-enrollment.db"
        with closing(sqlite3.connect(database_path(root))) as source, closing(sqlite3.connect(pre_enrollment)) as dest:
            source.backup(dest)
    old = unsuspend(root)
    before = ops.DataOperations(root)
    nonce = nonce_request(before)
    receipt = before.issue_reservation(**nonce)
    if shape == "marker-empty":
        before.db_path.unlink()
    elif shape == "marker-owner-copy":
        os.replace(cast(Path, pre_enrollment), before.db_path)
    elif shape == "sql-only":
        (root / ops.FORMAT_MARKER).unlink()
    else:
        with closing(sqlite3.connect(before.db_path)) as sql, sql:
            sql.execute("DROP TABLE data_issued_intents")

    with elected(root) as main:
        with pytest.raises(ops.ControlDamaged):
            before.initialize(main, boot_id=str(uuid4()))
        restored = cast(ops.RootPublication, before.recover_owner(enrollment(root, main), main))
    assert restored.installation_id != old.installation_id
    assert_boot(root, restored.installation_id, 0)
    after = ops.DataOperations(root)
    with pytest.raises(ops.UnknownOperation):
        after.lookup(receipt.id)
    with pytest.raises(ops.IntentConflict):
        after.issue_reservation(**nonce)
    with closing(sqlite3.connect(after.db_path)) as sql:
        assert sql.execute("SELECT count(*) FROM data_operation_ids").fetchone() == (0,)
    assert restored.preserved_root.is_dir()
    if shape != "marker-empty":
        assert owner_texts(root) == {"original owner data"}


def write_uncheckpointed_wal(root: Path, signal_pipe: Connection[Any, Any]) -> None:
    with closing(sqlite3.connect(database_path(root))) as sql:
        sql.execute("PRAGMA journal_mode=WAL")
        sql.execute("PRAGMA wal_autocheckpoint=0")
        sql.execute("UPDATE turns SET text='latest committed WAL content'")
        sql.commit()
        signal_pipe.send(Path(str(database_path(root)) + "-wal").stat().st_size)
        signal.pause()


def pending_choice(root: Path, archive: Path) -> ops.RestoreChosenFile:
    store = ops.DataOperations(root)
    with elected(root) as main:
        return chosen(root, main, archive, store.read())


@pytest.mark.parametrize("point", ["before-exchange", "after-exchange", "parent-durable"])
def test_chosen_file_replay_uses_publication_cut_and_leaves_newer_work(tmp_path: Path, point: str) -> None:
    entry(ops, "_exchange_roots")
    root = enroll_source(tmp_path / "active", "populated")
    current = unsuspend(root)
    store = ops.DataOperations(root)
    old_reservation = store.issue_reservation(**nonce_request(store))
    archive = saved_file(tmp_path)
    request = pending_choice(root, archive)
    before = inode(root)
    with child_process(observe_exchange, root, request, point) as (worker, pipe):
        observed, _ = receive(pipe)
        assert observed == point
        kill(worker)

    if point == "before-exchange":
        assert inode(root) == before
        assert owner_texts(root) == {"original owner data"}
    else:
        assert inode(root) != before
        assert owner_texts(root) == {"restored from the chosen file"}
        assert enrollment_parts(root) == (current.installation_id, current.installation_id)

    with elected(root) as main:
        result = cast(ops.RootPublication, store.recover_owner(request, main))
    assert_boot(root, current.installation_id, current.active_epoch + 1)
    assert result.epoch == current.active_epoch + 1
    assert inode(result.preserved_root) == before
    assert store.lookup(old_reservation.id) == old_reservation
    new = store.transition(store.read(), phase="OPEN")
    with pytest.raises(ops.IntentConflict):
        store.begin(old_reservation.id, kind="restore", expected=new)
    later_id = store.issue_id()
    active_id, active_bytes = inode(root), store.db_path.read_bytes()
    with elected(root) as main:
        assert store.recover_owner(request, main) == result
    assert inode(root) == active_id
    assert store.db_path.read_bytes() == active_bytes
    assert store.lookup(later_id).issued_epoch == result.epoch


def test_missing_history_publishes_saved_rows_and_preserves_committed_wal(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    previous = unsuspend(root)
    store = ops.DataOperations(root)
    nonce = nonce_request(store)
    old = store.issue_reservation(**nonce)
    store.abandon_id(old.id)
    with closing(sqlite3.connect(store.db_path)) as sql, sql:
        sql.execute("INSERT INTO data_issued_intents VALUES (?, '{}')", (str(uuid4()),))
    archive = saved_file(tmp_path)
    request = pending_choice(root, archive)
    with child_process(write_uncheckpointed_wal, root) as (worker, pipe):
        assert receive(pipe) > 32
        kill(worker)
    old_wal = store.db_path.with_name(store.db_path.name + "-wal")
    wal_bytes = old_wal.read_bytes()
    with elected(root) as main:
        result = cast(ops.RootPublication, store.recover_owner(request, main))
    assert owner_texts(root) == {"restored from the chosen file"}
    evidence = evidence_directory(result.preserved_root)
    manifest = json.loads((evidence / "manifest.json").read_text())
    before = manifest["before_settlement"]
    old_wal_evidence = evidence / before["directory"] / old_wal.name
    assert old_wal_evidence.read_bytes() == wal_bytes
    assert before["files"][old_wal.name] == sha256(wal_bytes).hexdigest()
    with sealed_database(result.preserved_root, before_settlement=True) as backup:
        assert backup.execute("SELECT text FROM turns").fetchall() == [("latest committed WAL content",)]
    assert result.incomplete == ()
    assert result.installation_id != previous.installation_id
    assert_boot(root, result.installation_id, 0)
    with pytest.raises(ops.UnknownOperation):
        store.lookup(old.id)
    assert preserved_receipt(result.preserved_root, old.id) == (1, "not_applied")
    with pytest.raises(ops.IntentConflict):
        store.issue_reservation(**nonce)


def accepted_erase(store: ops.DataOperations, *, verifier: str = "fixture-local-v1") -> ops.Control:
    state = store.read()
    key = store.issue_id(kind="erase")
    checking = store.begin(key, kind="erase", expected=state)
    digest = store.lookup(key).binding_digest
    return store.record_backup_receipt(
        checking, dict(server="backup", installation=state.installation_id,
                       operation_id=key, binding_digest=digest, receipt=verifier),
    )


def recovery_store(
    root: Path, calls: list[str | None], availability: str, *,
    before_settle: Callable[[ops.Control], None] | None = None,
) -> ops.DataOperations:
    def validate_ack(receipt: dict[str, object]) -> None:
        if receipt["receipt"] != "fixture-local-v1":
            raise ops.StateConflict("Local ACK authentication failed")

    def unused(*args: object) -> NoReturn:
        pytest.fail("The old restore adapter must not apply the chosen file")

    def apply(writer: ops.OwnerWriter, state: ops.Control, intent: dict[str, object]) -> ops.OperationBundle:
        calls.append(state.operation_id)
        if availability == "before-commit":
            raise ops.SourceUnavailable("source_unavailable: accepted erase payload lost")
        writer.execute("UPDATE turns SET text='settled old accepted erase'")
        return ops.OperationBundle(external_work={}, accepted_work={}, retention={})

    def settle(state: ops.Control, work: dict[str, object]) -> ops.RecoveryProofs:
        if before_settle is not None:
            before_settle(state)
        if availability == "after-commit":
            raise ops.SourceUnavailable("source_unavailable: old cleanup provider lost")
        workers: tuple[dict[str, object], ...] = tuple(dict(slot=s, installation=state.installation_id, epoch=state.active_epoch,
                             boot=state.main_boot_id, protocol=1, incarnation=s, key_digest="fixture")
                        for s in ("1", "2"))
        return ops.RecoveryProofs(workers, work)

    return ops.DataOperations(
        root, clock=lambda: 100.0, backup_server="backup", verify_backup=validate_ack,
        verify_workers=lambda state, workers: {cast(str, worker["slot"]) for worker in workers},
        verify_recovery=lambda reader, state, work: None,
        recovery_actions=ops.RecoveryActions(unused, unused, apply, settle),
    )


@pytest.mark.parametrize("availability", ["available", "before-commit", "after-commit"])
def test_settle_old_authenticated_work_once_and_retry_published_result(tmp_path: Path, availability: str) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    calls: list[str | None] = []
    store = recovery_store(root, calls, availability)
    old_state = unsuspend(root, store=store)
    old_nonce = nonce_request(store)
    old = store.issue_reservation(**old_nonce)
    store.abandon_id(old.id)
    accepted = accepted_erase(store)
    archive = saved_file(tmp_path)
    with elected(root) as main:
        request = chosen(root, main, archive, accepted)
        result = cast(ops.RootPublication, store.recover_owner(request, main))
    assert calls == [accepted.operation_id]
    assert owner_texts(root) == {"restored from the chosen file"}
    old_receipt = preserved_receipt(result.preserved_root, accepted.operation_id)
    if availability == "available":
        assert old_receipt == (1, "complete")
        assert result.incomplete == ()
        assert_boot(root, old_state.installation_id, 1)
        assert store.lookup(cast(str, accepted.operation_id)).outcome == "complete"
        assert store.lookup(old.id).outcome == "not_applied"
    else:
        assert old_receipt == (1, None)
        [notice] = result.incomplete
        assert (notice.operation_id, notice.kind) == (accepted.operation_id, "erase")
        assert "did not complete" in notice.message
        assert "must be asked again" in notice.message
        assert notice.owner_effect == ("committed" if availability == "after-commit" else "not_committed")
        assert result.installation_id != old_state.installation_id
        assert_boot(root, result.installation_id, 0)
        for old_key in (cast(str, accepted.operation_id), old.id):
            with pytest.raises(ops.UnknownOperation):
                store.lookup(old_key)
        with pytest.raises(ops.IntentConflict):
            store.issue_reservation(**old_nonce)
        with elected(root) as main:
            status = entry(store, "inspect_status")(main)
            assert result in status.published_recoveries

    latest = store.transition(store.read(), phase="OPEN")
    newer_id = store.issue_id()
    new_inode, new_bytes = inode(root), store.db_path.read_bytes()
    with elected(root) as main:
        assert store.recover_owner(request, main) == result
    assert calls == [accepted.operation_id]
    assert (inode(root), store.db_path.read_bytes()) == (new_inode, new_bytes)
    assert store.lookup(newer_id).issued_epoch == latest.active_epoch


@pytest.mark.parametrize("damage", ["split-witness", "broken-owner-fk", "bad-ack", "stale-source"])
def test_recovery_refuses_scoped_damage_and_stale_source_before_exchange(tmp_path: Path, damage: str) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    calls: list[str | None] = []
    store = recovery_store(root, calls, "available")
    unsuspend(root, store=store)
    state = accepted_erase(store)
    archive = saved_file(tmp_path)
    origin = inode(root)
    with elected(root) as main:
        request = chosen(root, main, archive, state)
        with closing(sqlite3.connect(store.db_path)) as sql, sql:
            if damage == "split-witness":
                sql.execute("UPDATE data_operation_ids SET committed_epoch=0 WHERE id=?", (state.operation_id,))
            elif damage == "broken-owner-fk":
                sql.execute("CREATE TABLE fk_probe (session TEXT REFERENCES sessions(id))")
                sql.execute("INSERT INTO fk_probe VALUES ('missing session')")
            elif damage == "bad-ack":
                detail = store.read_operation(cast(str, state.operation_id))
                ack = json.loads(cast(str, detail["backup_receipt_json"]))
                ack["receipt"] = "invalid-authentication"
                sql.execute("UPDATE data_operations SET backup_receipt_json=?", (json.dumps(ack),))
            else:
                request = replace(request, source=replace(request.source, root=(origin[0], origin[1] + 1)))
        old = store.db_path.read_bytes()
        with pytest.raises((ops.ControlDamaged, ops.StateConflict)):
            store.recover_owner(request, main)
    assert inode(root) == origin
    assert store.db_path.read_bytes() == old
    assert owner_texts(root) == {"original owner data"}
    assert calls == []


@pytest.mark.parametrize("blocker", ["sqlite", "physical"])
def test_publication_busy_refusal_keeps_source_and_candidate_inactive(tmp_path: Path, blocker: str) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    state = unsuspend(root)
    store = ops.DataOperations(root)
    archive = saved_file(tmp_path)
    origin = inode(root)
    with elected(root) as main:
        request = chosen(root, main, archive, state)
        if blocker == "sqlite":
            with closing(sqlite3.connect(store.db_path, isolation_level=None)) as sql:
                sql.execute("BEGIN IMMEDIATE")
                with pytest.raises(ops.StorageUnavailable):
                    store.recover_owner(request, main)
        else:
            with (root / ".data-operation.lock").open("rb") as fd:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                with pytest.raises((BlockingIOError, ops.StorageUnavailable)):
                    store.recover_owner(request, main)
    assert inode(root) == origin
    assert store.read() == state
    assert owner_texts(root) == {"original owner data"}


def legacy_publish(root: Path, pin: str) -> bytes:
    source = historical_text(f"{pin}:src/therapy/data.py")
    tree = ast.parse(source)
    model = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "_EraseIntent")
    store = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "DataSovereignty")
    method = "_write_erase_intent" if pin == "c99d04b5" else "_publish_erase_intents"
    writer = next(item for item in store.body if isinstance(item, ast.FunctionDef) and item.name == method)

    def pending_path(root: Path) -> Path:
        return root / ".erase-pending.json"

    namespace: dict[str, Any] = dict(
        dataclass=dataclasses.dataclass, field=dataclasses.field, asdict=dataclasses.asdict,
        Literal=Literal, uuid4=uuid4, Path=Path, os=os, json=json,
        _fsync_directory=ops._sync_directory,  # pyright: ignore[reportPrivateUsage]
        erase_fence=SimpleNamespace(pending_path=pending_path),
    )
    exec(compile(ast.Module(body=[model, writer], type_ignores=[]), f"{pin}:publisher", "exec"), namespace)
    intent = namespace["_EraseIntent"](
        scope="node", claim_id=7, remove_derived=True, client_turn_ids=("old-input",),
    )
    if pin != "c99d04b5":
        intent = [intent, namespace["_EraseIntent"](
            scope="restore", database_done=True, journal_done=True, media_paths=("audio/kept.wav",),
        )]
    namespace[method](SimpleNamespace(data_dir=root), intent)
    return (root / ".erase-pending.json").read_bytes()


@pytest.mark.parametrize("pin", ["c99d04b5", "49579ebb"])
def test_bootstrap_keeps_both_native_legacy_publisher_shapes(tmp_path: Path, pin: str) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    before = inode(root)
    raw = legacy_publish(root, pin)
    with elected(root) as main:
        state = ops.DataOperations(root).initialize(main, boot_id=str(uuid4()))
    assert inode(root) != before
    assert state.phase == "OTHER"
    assert enrollment_parts(root) == (state.installation_id, state.installation_id)
    digest = sha256(raw).hexdigest()
    assert state.operation_id == str(uuid5(UUID(state.installation_id), "legacy-erase:" + digest))
    detail = ops.DataOperations(root).read_operation(cast(str, state.operation_id))
    assert (json.loads(cast(str, detail["plan_json"])), detail["plan_digest"]) == (json.loads(raw), digest)
    assert not (root / ".erase-pending.json").exists()


def test_unsupported_exchange_refuses_before_changing_active_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry(ops, "_preflight_exchange")
    root = enroll_source(tmp_path / "active", "populated")
    state = unsuspend(root)
    store = ops.DataOperations(root)
    archive = saved_file(tmp_path)
    original = inode(root), store.db_path.read_bytes()

    def unsupported(parent_fd: int) -> NoReturn:
        raise NotImplementedError("atomic directory exchange unavailable")

    monkeypatch.setattr(ops, "_preflight_exchange", unsupported)
    with elected(root) as main:
        request = chosen(root, main, archive, state)
        with pytest.raises((ops.StateConflict, ops.StorageUnavailable)):
            store.recover_owner(request, main)
    assert (inode(root), store.db_path.read_bytes()) == original


def run_competing_publication(
    root: Path, main: DataDirOwnership, request: ops.RestoreChosenFile, pause: bool, reply: Connection[Any, Any]
) -> None:
    if pause:
        exchange = ops._exchange_roots  # pyright: ignore[reportPrivateUsage]

        def wait_before_exchange(parent_fd: int, active: str, sibling: str) -> None:
            if Path(active).name == root.name:
                reply.send("fenced")
                signal.pause()
            return exchange(parent_fd, active, sibling)

        ops._exchange_roots = wait_before_exchange  # pyright: ignore[reportPrivateUsage]
    try:
        ops.DataOperations(root).recover_owner(request, main)
    except (BlockingIOError, ops.StorageUnavailable):
        reply.send("busy")
    else:
        reply.send("published")


@pytest.mark.parametrize("first", [0, 1])
def test_two_real_publishers_cannot_both_own_the_same_source(tmp_path: Path, first: int) -> None:
    entry(ops, "_exchange_roots")
    root = enroll_source(tmp_path / "active", "populated")
    state = unsuspend(root)
    old = inode(root)
    files = saved_file(tmp_path, "first archive"), saved_file(tmp_path, "second archive")
    with elected(root) as main:
        requests = [chosen(root, main, file, state) for file in files]
        with child_process(run_competing_publication, root, main, requests[first], True) as (a, pipe_a):
            assert receive(pipe_a) == "fenced"
            with child_process(run_competing_publication, root, main, requests[1-first], False) as (b, pipe_b):
                assert receive(pipe_b) == "busy"
                b.join(WAIT)
                assert b.exitcode == 0
            assert inode(root) == old
            assert owner_texts(root) == {"original owner data"}
            kill(a)
    with elected(root) as main:
        result = cast(ops.RootPublication, ops.DataOperations(root).recover_owner(requests[first], main))
    assert owner_texts(root) == ({"first archive"} if first == 0 else {"second archive"})
    assert inode(result.preserved_root) == old
    assert_boot(root, state.installation_id, 1)


def observe_retirement(root: Path, point: str, reply: Connection[Any, Any]) -> None:
    unlink = os.unlink

    def retirement(path: str, *args: Any, **kwargs: Any) -> None:
        if Path(path).name != ".erase-pending.json":
            return unlink(path, *args, **kwargs)
        if point == "unlinked":
            unlink(path, *args, **kwargs)
        reply.send(point)
        signal.pause()

    os.unlink = retirement
    with elected(root) as main:
        ops.DataOperations(root).initialize(main, boot_id=str(uuid4()))


@pytest.mark.parametrize("pin", ["c99d04b5", "49579ebb"])
@pytest.mark.parametrize("point", ["before-unlink", "unlinked"])
def test_legacy_retirement_restart_keeps_the_same_published_identity(tmp_path: Path, pin: str, point: str) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    inode_before = inode(root)
    raw = legacy_publish(root, pin)
    with child_process(observe_retirement, root, point) as (worker, pipe):
        assert receive(pipe) == point
        kill(worker)
    assert inode(root) != inode_before, "Retirement began before coherent root publication"
    sql, marker = enrollment_parts(root)
    assert sql
    assert sql == marker
    assert (root / ".erase-pending.json").exists() == (point == "before-unlink")
    store = ops.DataOperations(root)
    new_inode = inode(root)
    with elected(root) as main:
        state = store.initialize(main, boot_id=str(uuid4()))
    assert (state.installation_id, inode(root), state.phase) == (sql, new_inode, "OTHER")
    assert state.operation_id == str(uuid5(UUID(sql), "legacy-erase:" + sha256(raw).hexdigest()))
    assert json.loads(cast(str, store.read_operation(cast(str, state.operation_id))["plan_json"])) == json.loads(raw)
    assert not (root / ".erase-pending.json").exists()
    with closing(sqlite3.connect(store.db_path)) as sql_connection:
        assert sql_connection.execute("SELECT legacy_retired FROM data_control").fetchone() == (1,)


def test_replay_original_request_after_another_chosen_file_preserves_current_root(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    calls: list[str | None] = []
    store = recovery_store(root, calls, "before-commit")
    old = unsuspend(root, store=store)
    accepted = accepted_erase(store)
    one, two = saved_file(tmp_path, "first archive"), saved_file(tmp_path, "second archive")
    with elected(root) as main:
        first = chosen(root, main, one, accepted)
        result_one = cast(ops.RootPublication, store.recover_owner(first, main))
    assert result_one.installation_id != old.installation_id
    assert calls == [accepted.operation_id]
    with elected(root) as main:
        second = chosen(root, main, two, store.read())
        result_two = cast(ops.RootPublication, store.recover_owner(second, main))
    assert result_two.incomplete == ()
    assert result_two.installation_id == result_one.installation_id
    assert result_two.epoch == result_one.epoch + 1
    newer = inode(root), store.db_path.read_bytes()
    with elected(root) as main:
        assert store.recover_owner(first, main) == result_one
    assert (inode(root), store.db_path.read_bytes()) == newer
    assert owner_texts(root) == {"second archive"}
    assert calls == [accepted.operation_id]


def test_certified_history_carries_evicted_receipt_without_old_readiness(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    calls: list[str | None] = []
    store = recovery_store(root, calls, "available")
    old = unsuspend(root, store=store)
    accepted = accepted_erase(store)
    with elected(root) as main:
        store.recover_owner(ops.ResumeOperation(accepted), main)
    store.forget_details(cast(str, accepted.operation_id))
    terminal = store.lookup(cast(str, accepted.operation_id))
    assert terminal.outcome == "complete"
    assert terminal.detail_expired
    archive = saved_file(tmp_path)
    with elected(root) as main:
        result = cast(ops.RootPublication, store.recover_owner(chosen(root, main, archive, store.read()), main))
    assert calls == [accepted.operation_id]
    assert result.incomplete == ()
    assert_boot(root, old.installation_id, 1)
    assert store.lookup(cast(str, accepted.operation_id)) == terminal


def cut_after_old_owner_commit(root: Path, request: ops.RestoreChosenFile, reply: Connection[Any, Any]) -> None:
    calls: list[str | None] = []

    def pause(state: ops.Control) -> None:
        reply.send((state.phase, state.operation_id, calls))
        signal.pause()

    with elected(root) as main:
        recovery_store(root, calls, "available", before_settle=pause).recover_owner(request, main)


def test_interrupted_settle_and_fresh_attempt_use_the_same_committed_ack(tmp_path: Path) -> None:
    entry(ops, "RestoreChosenFile")
    root = enroll_source(tmp_path / "active", "populated")
    calls: list[str | None] = []
    store = recovery_store(root, calls, "available")
    state = unsuspend(root, store=store)
    accepted = accepted_erase(store)
    original_ack = store.read_operation(cast(str, accepted.operation_id))["backup_receipt_json"]
    archive = saved_file(tmp_path)
    original_root = inode(root)
    with elected(root) as main:
        request = chosen(root, main, archive, accepted)
    with child_process(cut_after_old_owner_commit, root, request) as (child, pipe):
        assert receive(pipe) == ("RELOADING", accepted.operation_id, [accepted.operation_id])
        kill(child)
    assert inode(root) == original_root
    assert owner_texts(root) == {"settled old accepted erase"}
    assert store.lookup(cast(str, accepted.operation_id)).committed_epoch == state.active_epoch
    assert store.read_operation(cast(str, accepted.operation_id))["backup_receipt_json"] == original_ack

    with elected(root) as main:
        fresh = chosen(root, main, archive, store.read())
        result = cast(ops.RootPublication, store.recover_owner(fresh, main))
    assert calls == []
    assert result.incomplete == ()
    assert_boot(root, state.installation_id, state.active_epoch + 1)
    assert store.lookup(cast(str, accepted.operation_id)).outcome == "complete"


def restore_controller(
    root: Path, calls: list[str | None], *, validate: Callable[[BinaryIO], None] = json.load
) -> ops.DataOperations:
    store = recovery_store(root, calls, "available")

    def apply(writer: ops.OwnerWriter, archive: BinaryIO) -> NoReturn:
        calls.append("restore")
        pytest.fail("The publisher must not apply an unaccepted or damaged old restore")

    store.recovery_actions = replace(
        cast(ops.RecoveryActions, store.recovery_actions), validate_restore=validate, apply_restore=apply
    )
    return store


def begin_restore(store: ops.DataOperations) -> ops.Control:
    return store.begin(store.issue_id(), kind="restore", expected=store.read())


def die_during_acceptance(
    root: Path, expected: ops.Control, upload: Path, point: str, signal_pipe: Connection[Any, Any]
) -> None:
    def pause() -> None:
        signal_pipe.send(point)
        signal.pause()

    def validate(archive: BinaryIO) -> None:
        json.load(archive)
        if point == "staging":
            pause()

    sync = os.fsync

    def pause_at_directory_sync(fd: int) -> None:
        if point == "renamed" and stat.S_ISDIR(os.fstat(fd).st_mode):
            pause()
        sync(fd)

    os.fsync = pause_at_directory_sync
    with elected(root) as main, upload.open("rb") as source:
        restore_controller(root, [], validate=validate).accept_restore(expected, source, ownership=main)


@pytest.mark.parametrize("point", ["staging", "renamed"])
def test_publisher_aborts_unacknowledged_staging_without_adopting_it(tmp_path: Path, point: str) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    calls: list[str | None] = []
    store = restore_controller(root, calls)
    first = unsuspend(root, store=store)
    receiving = begin_restore(store)
    upload = saved_file(tmp_path, "unacknowledged upload")
    selected = saved_file(tmp_path, "owner selected")
    with child_process(die_during_acceptance, root, receiving, upload, point) as (worker, pipe):
        assert receive(pipe) == point
        kill(worker)
    [abandoned] = list(root.glob(f".restore-{receiving.operation_id}*"))
    assert abandoned.read_bytes() == upload.read_bytes()
    assert abandoned.suffix == (".part" if point == "staging" else ".json")
    assert store.read() == receiving
    assert store.lookup(cast(str, receiving.operation_id)).outcome is None

    with elected(root) as main:
        result = cast(ops.RootPublication, store.recover_owner(chosen(root, main, selected, receiving), main))
    assert calls == []
    assert owner_texts(root) == {"owner selected"}
    assert result.incomplete == ()
    assert_boot(root, first.installation_id, first.active_epoch + 1)
    assert store.lookup(cast(str, receiving.operation_id)).outcome == "not_applied"
    assert preserved_receipt(result.preserved_root, receiving.operation_id) == (1, "not_applied")
    for directory in (root, result.preserved_root):
        assert not list(directory.glob(f".restore-{receiving.operation_id}*"))


@pytest.mark.parametrize("archive_present", [True, False])
def test_publisher_refuses_damaged_derived_restore_attempt_before_exchange(
    tmp_path: Path, archive_present: bool
) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    calls: list[str | None] = []
    store = restore_controller(root, calls)
    unsuspend(root, store=store)
    upload = saved_file(tmp_path, "old accepted upload")
    selected = saved_file(tmp_path, "owner selected")
    with elected(root) as main, upload.open("rb") as contents:
        accepted = store.accept_restore(begin_restore(store), contents, ownership=main)
        wrong = str(uuid5(UUID(accepted.installation_id), "different attempt"))
        assert wrong != accepted.attempt_id
        with closing(sqlite3.connect(store.db_path)) as sql, sql:
            sql.execute("UPDATE data_operations SET attempt_id=?", (wrong,))
        retained = root / f".restore-{accepted.operation_id}.json"
        if not archive_present:
            retained.unlink()
        before = inode(root), store.db_path.read_bytes(), (root / ops.FORMAT_MARKER).read_bytes()
        with pytest.raises(ops.ControlDamaged, match="Invalid accepted restore attempt"):
            store.read()
        with pytest.raises(ops.ControlDamaged, match="Invalid accepted restore attempt"):
            store.recover_owner(chosen(root, main, selected, accepted), main)
    assert (inode(root), store.db_path.read_bytes(), (root / ops.FORMAT_MARKER).read_bytes()) == before
    assert retained.exists() == archive_present
    assert owner_texts(root) == {"original owner data"}
    assert calls == []


def tree_payloads(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def runtime_paths(root: Path) -> set[Path]:
    filenames = (database_path(root).name, LEGACY_DATABASE_NAME)
    return {
        root / f"{filename}{suffix}"
        for filename in filenames for suffix in ("", "-wal", "-shm", "-journal")
    } | {root / ops.FORMAT_MARKER}


def unsealed_payloads(root: Path) -> dict[str, str]:
    return {path.name: sha256(path.read_bytes()).hexdigest() for path in runtime_paths(root) if path.exists()}


def observe_seal(
    root: Path, request: ops.RestoreChosenFile, point: str, reply: Connection[Any, Any]
) -> None:
    if point == "after-exchange":
        observe_exchange(root, request, point, reply)
        return

    exchange = ops._exchange_roots  # pyright: ignore[reportPrivateUsage]
    move = os.replace
    former: Path | None = None
    recorded: dict[str, str] | None = None

    def observe_exchange_before_seal(parent_fd: int, active: str, sibling: str) -> None:
        nonlocal former, recorded
        exchange(parent_fd, active, sibling)
        if Path(active).name == root.name and inode(parent_fd) == inode(root.parent):
            former = root.parent / sibling
            recorded = unsealed_payloads(former)

    def observe_first_evidence_payload(source: str, destination: str, *args: Any, **kwargs: Any) -> None:
        move(source, destination, *args, **kwargs)
        if former is not None and Path(destination).name == "root.sqlite3":
            reply.send((point, former.name, recorded))
            signal.pause()

    ops._exchange_roots = observe_exchange_before_seal  # pyright: ignore[reportPrivateUsage]
    os.replace = observe_first_evidence_payload
    with elected(root) as main:
        ops.DataOperations(root).recover_owner(request, main)


@pytest.mark.parametrize("point", ["after-exchange", "half-sealed"])
def test_restart_finishes_sealing_before_admission_and_preserves_every_recorded_byte(
    tmp_path: Path, point: str
) -> None:
    entry(ops, "_exchange_roots")
    root = enroll_source(tmp_path / "active", "populated")
    previous = unsuspend(root)
    store = ops.DataOperations(root)
    with closing(sqlite3.connect(store.db_path)) as sql, sql:
        sql.execute("INSERT INTO data_issued_intents VALUES (?, '{}')", (str(uuid4()),))
    archive = saved_file(tmp_path)
    request = pending_choice(root, archive)
    old_inode = inode(root)
    with child_process(write_uncheckpointed_wal, root) as (worker, pipe):
        assert receive(pipe) > 32
        kill(worker)
    with child_process(observe_seal, root, request, point) as (worker, pipe):
        observed = receive(pipe)
        assert observed[0] == point
        preserved = root.parent / observed[1]
        before_seal = unsealed_payloads(preserved) if point == "after-exchange" else observed[2]
        kill(worker)

    assert inode(preserved) == old_inode
    pending = evidence_directory(preserved) / "manifest.json"
    assert json.loads(pending.read_text())["sealed"] is False
    relocated = evidence_directory(preserved) / "root.sqlite3"
    assert relocated.exists() == (point == "half-sealed")
    if relocated.exists():
        assert sha256(relocated.read_bytes()).hexdigest() == before_seal[store.db_path.name]
        assert not database_path(preserved).exists()
    exchanged = inode(root)
    assert exchanged != old_inode
    assert owner_texts(root) == {"restored from the chosen file"}
    with pytest.raises(ops.StateConflict, match="seal"):
        store.read()
    with pytest.raises(ops.StateConflict, match="seal"):
        store.issue_id()

    startup_boot = str(uuid4())
    with elected(root) as main:
        startup = store.initialize(main, boot_id=startup_boot)
    assert startup.installation_id != previous.installation_id
    assert_boot(root, startup.installation_id, 0)
    assert inode(root) == exchanged
    assert not any(path.exists() for path in runtime_paths(preserved))

    sealed = evidence_directory(preserved)
    manifest = json.loads((sealed / "manifest.json").read_text())
    assert manifest["sealed"] is True
    assert {name: item["sha256"] for name, item in manifest["files"].items()} == before_seal
    for item in manifest["files"].values():
        assert sha256((sealed / item["sealed"]).read_bytes()).hexdigest() == item["sha256"]
    backup = sealed / "before-settlement.sqlite3"
    assert sha256(backup.read_bytes()).hexdigest() == manifest["before_settlement_sha256"]
    with closing(sqlite3.connect(f"{backup.as_uri()}?mode=ro&immutable=1", uri=True)) as sql:
        assert sql.execute("SELECT text FROM turns").fetchall() == [("latest committed WAL content",)]

    stable_evidence = tree_payloads(preserved)
    with elected(root) as main:
        assert store.initialize(main, boot_id=startup_boot) == startup
        result = cast(ops.RootPublication, store.recover_owner(request, main))
    assert result.preserved_root == preserved
    assert inode(root) == exchanged
    assert tree_payloads(preserved) == stable_evidence


def test_sealed_evidence_cannot_be_started_reenrolled_or_used_for_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parameters = inspect.signature(control_format.launch_rollback).parameters
    assert {"active_root", "executable_revision"} <= parameters.keys(), "B0b must provide the rollback authority check"
    root = enroll_source(tmp_path / "active", "populated")
    calls: list[str | None] = []
    store = restore_controller(root, calls)
    unsuspend(root, store=store)
    upload = saved_file(tmp_path, "old accepted upload")
    selected = saved_file(tmp_path, "owner selected")
    with elected(root) as main, upload.open("rb") as contents:
        accepted = store.accept_restore(begin_restore(store), contents, ownership=main)
        (root / f".restore-{accepted.operation_id}.json").unlink()
        result = cast(ops.RootPublication, store.recover_owner(chosen(root, main, selected, accepted), main))
    assert result.incomplete[0].operation_id == accepted.operation_id
    assert not any(path.exists() for path in runtime_paths(result.preserved_root))
    proof = tree_payloads(result.preserved_root)
    with elected(result.preserved_root) as main:
        evidence_store = ops.DataOperations(result.preserved_root)
        with pytest.raises(ops.StateConflict, match="preserved"):
            evidence_store.initialize(main, boot_id=str(uuid4()))
        with pytest.raises(ops.StateConflict, match="preserved"):
            evidence_store.recover_owner(enrollment(result.preserved_root, main), main)
    assert all(tree_payloads(result.preserved_root)[name] == digest for name, digest in proof.items())
    assert calls == []

    def unexpected(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail("The rollback launcher authorized an unsupported root or executable")

    monkeypatch.setattr(control_format.subprocess, "call", unexpected)
    floor = "363ab6207040af7ad3e8be18d541b8bf9f547c6e"
    below_floor = "4d851429f61df6c703238726fe2869e39751eeec"
    with pytest.raises(control_format.ControlFormatError, match="preserved|active root"):
        control_format.launch_rollback(
            result.preserved_root, ["fixture"], executable_format=3, active_root=root, executable_revision=floor
        )
    with pytest.raises(control_format.ControlFormatError, match="floor|older"):
        control_format.launch_rollback(
            root, ["fixture"], executable_format=3, active_root=root, executable_revision=below_floor
        )


def test_complete_unpublished_candidate_refuses_ordinary_startup(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    with child_process(observe_marker_cut, root, "marker-durable") as (child, reply):
        staging, _ = receive(reply)
        kill(child)
    candidate = Path(staging)
    assert enrollment_parts(candidate)[0] == enrollment_parts(candidate)[1]
    attempted = ops.DataOperations(candidate)
    with pytest.raises(ops.StateConflict, match="candidate"):
        attempted.read()
    with elected(candidate) as main, pytest.raises(ops.StateConflict, match="candidate"):
        attempted.initialize(main, boot_id=str(uuid4()))
    assert enrollment_parts(root) == (None, None)


def test_relocating_sealed_evidence_to_the_canonical_name_does_not_reenroll_it(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    original = inode(root)
    unsuspend(root)
    [preserved] = [item for item in tmp_path.glob(".active.recovery-*") if inode(item) == original]
    root.rename(tmp_path / "displaced")
    preserved.rename(root)

    with elected(root) as main, pytest.raises(ops.StateConflict, match="preserved"):
        ops.DataOperations(root).initialize(main, boot_id=str(uuid4()))
    assert inode(root) == original
    assert not any(path.exists() for path in runtime_paths(root))


def test_pre_ack_work_is_preserved_without_inventing_an_accepted_outcome(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    calls: list[str | None] = []
    store = recovery_store(root, calls, "available")
    source = unsuspend(root, store=store)
    key = store.issue_id(kind="erase")
    checking = store.begin(key, kind="erase", expected=source)
    archive = saved_file(tmp_path)
    with elected(root) as main:
        result = cast(ops.RootPublication, store.recover_owner(chosen(root, main, archive, checking), main))

    assert result.installation_id != source.installation_id
    assert result.incomplete == ()
    assert preserved_receipt(result.preserved_root, key) == (1, None)
    assert calls == []
    with pytest.raises(ops.UnknownOperation):
        store.lookup(key)


def test_missing_history_does_not_allow_replay_against_an_unverified_installation(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    state = unsuspend(root)
    archive = saved_file(tmp_path)
    store = ops.DataOperations(root)
    with elected(root) as main:
        request = chosen(root, main, archive, state)
        store.recover_owner(request, main)
    marker = root / ops.FORMAT_MARKER
    marker.unlink()
    active = inode(root), store.db_path.read_bytes()
    with elected(root) as main, pytest.raises(ops.ControlDamaged, match="marker"):
        store.recover_owner(request, main)
    assert (inode(root), store.db_path.read_bytes()) == active
    assert not marker.exists()


def _hold_publication_fence(root: Path, reply: Connection[Any, Any]) -> None:
    from therapy import root_publication as publication

    with publication.lock_directory(root, exclusive=True):
        reply.send("fenced")
        signal.pause()


def _crash_after_outgoing_before_exchange(
    root: Path, request: ops.RestoreChosenFile, reply: Connection[Any, Any]
) -> None:
    exchange = ops._exchange_roots  # pyright: ignore[reportPrivateUsage]

    def pause_before_exchange(parent_fd: int, active: str, sibling: str) -> None:
        if Path(active).name == root.name and inode(parent_fd) == inode(root.parent):
            reply.send("outgoing-written")
            signal.pause()
        return exchange(parent_fd, active, sibling)

    ops._exchange_roots = pause_before_exchange  # pyright: ignore[reportPrivateUsage]
    with elected(root) as main:
        ops.DataOperations(root).recover_owner(request, main)


def test_live_root_remains_admissible_after_preserved_root_is_deleted(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    root = enroll_source(parent / "active", "populated")
    state = unsuspend(root)
    archive = saved_file(tmp_path, "first chosen")
    store = ops.DataOperations(root)
    with elected(root) as main:
        first = cast(ops.RootPublication, store.recover_owner(chosen(root, main, archive, state), main))
    published = store.transition(store.read(), phase="OPEN")

    shutil.rmtree(first.preserved_root)

    assert store.read() == published
    assert control_format.check_compatibility(root, supported=3) == 3
    with elected(root) as main:
        restarted = store.initialize(main, boot_id=str(uuid4()))
        assert restarted.installation_id == published.installation_id
        status = store.inspect_status(main)
        assert any(issue.category == "publication_unavailable" for issue in status.issues)
        second_archive = saved_file(tmp_path, "second chosen")
        reopened = store.transition(restarted, phase="OPEN")
        second = cast(ops.RootPublication, store.recover_owner(chosen(root, main, second_archive, reopened), main))
    assert second.epoch == published.active_epoch + 1
    assert owner_texts(root) == {"second chosen"}


@pytest.mark.parametrize("copy_mode", ["whole-parent", "renamed-root"])
def test_live_root_remains_admissible_after_copy_or_migration(tmp_path: Path, copy_mode: str) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    root = enroll_source(parent / "active", "populated")
    state = unsuspend(root)
    archive = saved_file(tmp_path, "published data")
    store = ops.DataOperations(root)
    with elected(root) as main:
        store.recover_owner(chosen(root, main, archive, state), main)
    published = store.transition(store.read(), phase="OPEN")

    if copy_mode == "whole-parent":
        copied_parent = tmp_path / "restored-parent"
        shutil.copytree(parent, copied_parent, symlinks=True)
        migrated = copied_parent / root.name
    else:
        migrated = tmp_path / "migrated-data"
        shutil.copytree(root, migrated, symlinks=True)

    migrated_store = ops.DataOperations(migrated)
    assert migrated_store.read() == published
    assert control_format.check_compatibility(migrated, supported=3) == 3
    with elected(migrated) as main:
        restarted = migrated_store.initialize(main, boot_id=str(uuid4()))
        assert restarted.installation_id == published.installation_id
        status = migrated_store.inspect_status(main)
        assert any(issue.category == "publication_unavailable" for issue in status.issues)
        next_archive = saved_file(tmp_path, "post migration")
        reopened = migrated_store.transition(restarted, phase="OPEN")
        result = cast(ops.RootPublication, migrated_store.recover_owner(chosen(migrated, main, next_archive, reopened), main))
    assert result.epoch == published.active_epoch + 1
    assert owner_texts(migrated) == {"post migration"}


@pytest.mark.parametrize("failure_mode", ["refused-exchange", "crashed-before-exchange"])
def test_live_root_after_failed_or_crashed_pre_exchange_attempt_survives_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    root = enroll_source(parent / "active", "populated")
    state = unsuspend(root)
    archive = saved_file(tmp_path, "failed attempt")
    store = ops.DataOperations(root)

    if failure_mode == "refused-exchange":
        def fail_exchange(*args: object) -> NoReturn:
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(ops, "_exchange_roots", fail_exchange)
        with elected(root) as main, pytest.raises(ops.StorageUnavailable):
            store.recover_owner(chosen(root, main, archive, state), main)
        assert not (evidence_directory(root) / "publication.json").exists()
    else:
        request = pending_choice(root, archive)
        with child_process(_crash_after_outgoing_before_exchange, root, request) as (worker, pipe):
            assert receive(pipe) == "outgoing-written"
            kill(worker)
        assert (evidence_directory(root) / "publication.json").exists()

    copied_parent = tmp_path / "copied-parent"
    shutil.copytree(parent, copied_parent, symlinks=True)
    copied = copied_parent / root.name
    copied_store = ops.DataOperations(copied)
    assert copied_store.read() == state
    assert control_format.check_compatibility(copied, supported=3) == 3
    with elected(copied) as main:
        restarted = copied_store.initialize(main, boot_id=str(uuid4()))
    assert restarted.installation_id == state.installation_id
    assert not (evidence_directory(copied) / "publication.json").exists()


def test_ordinary_write_is_excluded_while_publication_is_fenced(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    unsuspend(root)
    store = ops.DataOperations(root)
    with child_process(_hold_publication_fence, root) as (worker, pipe):
        assert receive(pipe) == "fenced"
        with pytest.raises(ops.StorageUnavailable):
            store.issue_id()
        kill(worker)
    assert UUID(store.issue_id())


def test_replay_identity_binds_the_archive_bytes(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    state = unsuspend(root)
    archive_a = saved_file(tmp_path, "archive alpha")
    archive_b = saved_file(tmp_path, "archive beta")
    store = ops.DataOperations(root)
    with elected(root) as main:
        request_a = chosen(root, main, archive_a, state)
        first = cast(ops.RootPublication, store.recover_owner(request_a, main))
        request_b = replace(
            request_a,
            archive=archive_b,
            archive_sha256=sha256(archive_b.read_bytes()).hexdigest(),
        )
        with pytest.raises(ops.StateConflict):
            store.recover_owner(request_b, main)
        assert store.recover_owner(request_a, main) == first


def test_seal_resumption_refuses_a_replaced_preserved_lock(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    unsuspend(root)
    archive = saved_file(tmp_path, "seal lock test")
    request = pending_choice(root, archive)
    with child_process(observe_seal, root, request, "after-exchange") as (worker, pipe):
        observed = receive(pipe)
        preserved = root.parent / observed[1]
        kill(worker)

    lock = preserved / ".data-operation.lock"
    replacement = preserved / ".data-operation.lock.replacement"
    replacement.write_bytes(b"")
    assert inode(replacement) != inode(lock)
    replacement.replace(lock)

    store = ops.DataOperations(root)
    with elected(root) as main, pytest.raises(ops.StateConflict, match="locks"):
        store.initialize(main, boot_id=str(uuid4()))
    assert json.loads((evidence_directory(preserved) / "manifest.json").read_text())["sealed"] is False


def test_seal_resumption_verifies_the_new_installation_before_moving_files(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    unsuspend(root)
    archive = saved_file(tmp_path, "seal install test")
    request = pending_choice(root, archive)
    with child_process(observe_seal, root, request, "after-exchange") as (worker, pipe):
        observed = receive(pipe)
        preserved = root.parent / observed[1]
        kill(worker)

    marker = root / ops.FORMAT_MARKER
    payload = json.loads(marker.read_text())
    payload["installation_id"] = str(uuid4())
    marker.write_text(json.dumps(payload))

    store = ops.DataOperations(root)
    with elected(root) as main, pytest.raises(ops.ControlDamaged):
        store.initialize(main, boot_id=str(uuid4()))
    assert database_path(preserved).exists()
    assert not (evidence_directory(preserved) / "root.sqlite3").exists()


def test_seal_refuses_a_runtime_file_absent_from_its_manifest(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    unsuspend(root)
    archive = saved_file(tmp_path, "unrecorded runtime test")
    request = pending_choice(root, archive)
    with child_process(observe_seal, root, request, "after-exchange") as (worker, pipe):
        observed = receive(pipe)
        preserved = root.parent / observed[1]
        kill(worker)

    (preserved / "therapy-v2.db-journal").write_bytes(b"stray journal")

    store = ops.DataOperations(root)
    with elected(root) as main, pytest.raises(ops.StateConflict, match="unrecorded"):
        store.initialize(main, boot_id=str(uuid4()))
    assert json.loads((evidence_directory(preserved) / "manifest.json").read_text())["sealed"] is False


def test_missing_restore_witness_takes_the_fresh_namespace(tmp_path: Path) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    state = unsuspend(root)
    store = ops.DataOperations(root)
    archive_a = saved_file(tmp_path, "epoch one")
    with elected(root) as main:
        first = cast(ops.RootPublication, store.recover_owner(chosen(root, main, archive_a, state), main))
    assert first.installation_id == state.installation_id
    assert first.epoch == 1
    reopened = store.transition(store.read(), phase="OPEN")

    with closing(sqlite3.connect(store.db_path)) as sql, sql:
        ids = [
            row[0]
            for row in sql.execute(
                "SELECT id FROM data_operation_ids WHERE kind='restore' AND committed_epoch=1"
            ).fetchall()
        ]
        assert ids
        for op_id in ids:
            sql.execute("DELETE FROM data_issued_intents WHERE id=?", (op_id,))
            sql.execute("DELETE FROM data_operations WHERE id=?", (op_id,))
            sql.execute("DELETE FROM data_operation_ids WHERE id=?", (op_id,))
    store.check_integrity()

    archive_b = saved_file(tmp_path, "epoch fresh")
    with elected(root) as main:
        second = cast(ops.RootPublication, store.recover_owner(chosen(root, main, archive_b, reopened), main))
    assert second.installation_id != state.installation_id
    assert second.epoch == 0
    assert owner_texts(root) == {"epoch fresh"}


def _kill_at_finalize_entry(root: Path, request: ops.RestoreChosenFile, reply: Connection[Any, Any]) -> None:
    from therapy import root_publication as publication

    exchange = ops._exchange_roots  # pyright: ignore[reportPrivateUsage]
    finalize = publication.finalize
    former: Path | None = None

    def track_exchange(parent_fd: int, active: str, sibling: str) -> None:
        nonlocal former
        exchange(parent_fd, active, sibling)
        if Path(active).name == root.name and inode(parent_fd) == inode(root.parent):
            former = root.parent / sibling

    def pause_before_finalize(target: Path) -> None:
        if target == root and former is not None:
            reply.send(former.name)
            signal.pause()
        return finalize(target)

    ops._exchange_roots = track_exchange  # pyright: ignore[reportPrivateUsage]
    publication.finalize = pause_before_finalize
    with elected(root) as main:
        ops.DataOperations(root).recover_owner(request, main)


def test_kill_after_seal_before_marker_unlink_recovers_after_sibling_archived(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    root = enroll_source(parent / "active", "populated")
    state = unsuspend(root)
    archive = saved_file(tmp_path, "sealed before unlink")
    request = pending_choice(root, archive)

    with child_process(_kill_at_finalize_entry, root, request) as (worker, pipe):
        preserved_name = receive(pipe)
        kill(worker)

    preserved = parent / preserved_name
    assert (root / ".publication-candidate").exists()
    assert json.loads((evidence_directory(preserved) / "manifest.json").read_text())["sealed"] is True

    store = ops.DataOperations(root)
    # Ordinary admission must not succeed before the active-root completion witness is persisted.
    with pytest.raises(ops.StateConflict, match="seal"):
        store.read()
    with pytest.raises(control_format.ControlFormatError):
        control_format.check_compatibility(root, supported=3)

    # Archive the already-sealed sibling before elected restart.
    archived = tmp_path / "archived-preserved"
    preserved.rename(archived)

    # Direct read still refuses cleanly (no FileNotFoundError), and elected restart finalizes the live root.
    with pytest.raises(ops.StateConflict, match="seal"):
        store.read()
    with pytest.raises(control_format.ControlFormatError):
        control_format.check_compatibility(root, supported=3)

    with elected(root) as main:
        restarted = store.initialize(main, boot_id=str(uuid4()))
        status = store.inspect_status(main)
    assert restarted.installation_id == state.installation_id
    assert restarted.active_epoch == state.active_epoch + 1
    assert not (root / ".publication-candidate").exists()
    assert store.read() == restarted
    assert control_format.check_compatibility(root, supported=3) == 3
    assert any(issue.category == "publication_unavailable" for issue in status.issues)
    assert owner_texts(root) == {"sealed before unlink"}


@pytest.mark.parametrize("relocation", ["same-parent-rename", "copy-different-name", "copy-same-name"])
def test_unsealed_former_root_cannot_be_admitted_after_rename_or_copy(tmp_path: Path, relocation: str) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    root = enroll_source(parent / "active", "populated")
    unsuspend(root)
    archive = saved_file(tmp_path, "post exchange live")
    request = pending_choice(root, archive)

    with child_process(observe_seal, root, request, "after-exchange") as (worker, pipe):
        observed = receive(pipe)
        preserved = parent / observed[1]
        kill(worker)

    assert json.loads((evidence_directory(preserved) / "manifest.json").read_text())["sealed"] is False

    if relocation == "same-parent-rename":
        target = parent / "relocated-former"
        preserved.rename(target)
    elif relocation == "copy-different-name":
        target = tmp_path / "copied-former"
        shutil.copytree(preserved, target, symlinks=True)
    else:
        target = tmp_path / "detached" / "active"
        target.parent.mkdir()
        shutil.copytree(preserved, target, symlinks=True)

    former_store = ops.DataOperations(target)
    with pytest.raises(ops.StateConflict, match="preserved"):
        former_store.read()
    with pytest.raises(control_format.ControlFormatError):
        control_format.check_compatibility(target, supported=3)
    with elected(target) as main, pytest.raises(ops.StateConflict, match="preserved"):
        former_store.initialize(main, boot_id=str(uuid4()))
    assert (evidence_directory(target) / "publication.json").exists()

    if relocation != "same-parent-rename":
        # The canonical live root still completes sealing and starts normally.
        with elected(root) as main:
            live = ops.DataOperations(root).initialize(main, boot_id=str(uuid4()))
        assert live.phase == "BOOT"
        assert owner_texts(root) == {"post exchange live"}


@pytest.mark.parametrize("point", ["after-exchange", "half-sealed"])
def test_missing_unsealed_sibling_keeps_admission_closed(tmp_path: Path, point: str) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    unsuspend(root)
    request = pending_choice(root, saved_file(tmp_path, "missing unsealed evidence"))

    with child_process(observe_seal, root, request, point) as (worker, pipe):
        observed = receive(pipe)
        assert observed[0] == point
        preserved = root.parent / observed[1]
        kill(worker)

    archived = preserved.rename(tmp_path / "unsealed-archive")
    manifest = evidence_directory(archived) / "manifest.json"
    assert json.loads(manifest.read_text())["sealed"] is False
    assert (evidence_directory(archived) / "root.sqlite3").exists() == (point == "half-sealed")

    store = ops.DataOperations(root)
    with pytest.raises(ops.StateConflict, match="seal"):
        store.read()
    with pytest.raises(control_format.ControlFormatError, match="seal"):
        control_format.check_compatibility(root, supported=3)
    with elected(root) as main, pytest.raises(ops.StateConflict, match="seal"):
        store.initialize(main, boot_id=str(uuid4()))
    assert (root / ".publication-candidate").exists()
    assert json.loads(manifest.read_text())["sealed"] is False
    with pytest.raises(ops.StateConflict, match="seal"):
        store.read()
    with pytest.raises(control_format.ControlFormatError, match="seal"):
        control_format.check_compatibility(root, supported=3)


def test_same_name_former_copy_with_candidate_copy_refuses_admission(tmp_path: Path) -> None:
    from therapy import root_publication as publication

    parent = tmp_path / "parent"
    parent.mkdir()
    root = enroll_source(parent / "active", "populated")
    state = unsuspend(root)
    request = pending_choice(root, saved_file(tmp_path, "detached copy replacement"))

    with child_process(observe_seal, root, request, "after-exchange") as (worker, pipe):
        observed = receive(pipe)
        assert observed[0] == "after-exchange"
        former = parent / observed[1]
        kill(worker)

    detached = tmp_path / "detached"
    detached.mkdir()
    target = Path(shutil.copytree(former, detached / root.name))
    peer = Path(shutil.copytree(root, detached / former.name))
    record = evidence_directory(target) / publication.OUTGOING
    manifest = evidence_directory(target) / publication.MANIFEST
    record_bytes, manifest_bytes = record.read_bytes(), manifest.read_bytes()
    assert json.loads(manifest_bytes)["sealed"] is False
    assert record_bytes == (peer / publication.INCOMING).read_bytes()
    assert (peer / publication.CANDIDATE).exists()

    store = ops.DataOperations(target)
    with pytest.raises(ops.StateConflict, match="preserved"):
        store.read()
    with pytest.raises(control_format.ControlFormatError, match="preserved"):
        control_format.check_compatibility(target, supported=3)
    publication.clear_unexchanged(target)
    assert (record.read_bytes(), manifest.read_bytes()) == (record_bytes, manifest_bytes)
    with elected(target) as main, pytest.raises(ops.StateConflict, match="preserved"):
        store.initialize(main, boot_id=str(uuid4()))
    assert (record.read_bytes(), manifest.read_bytes()) == (record_bytes, manifest_bytes)

    with elected(root) as main:
        live = ops.DataOperations(root).initialize(main, boot_id=str(uuid4()))
    assert live.installation_id == state.installation_id
    assert live.active_epoch == state.active_epoch + 1
    assert owner_texts(root) == {"detached copy replacement"}


def _kill_after_seal_returns(
    root: Path, request: ops.RestoreChosenFile | None, reply: Connection[Any, Any]
) -> None:
    from therapy import root_publication as publication

    seal = publication.seal

    def pause_after_seal(former: Path) -> None:
        seal(former)
        reply.send(former.name)
        signal.pause()

    publication.seal = pause_after_seal
    with elected(root) as main:
        store = ops.DataOperations(root)
        if request is None:
            store.initialize(main, boot_id=str(uuid4()))
        else:
            store.recover_owner(request, main)


@pytest.mark.parametrize("publisher", ["chosen-file", "elected-sealer"])
def test_archived_sibling_after_seal_returns_allows_elected_startup(tmp_path: Path, publisher: str) -> None:
    root = enroll_source(tmp_path / "active", "populated")
    state = unsuspend(root)
    request = pending_choice(root, saved_file(tmp_path, "sealed atomic completion"))

    if publisher == "elected-sealer":
        with child_process(observe_seal, root, request, "after-exchange") as (worker, pipe):
            observed = receive(pipe)
            assert observed[0] == "after-exchange"
            kill(worker)
        request = None

    with child_process(_kill_after_seal_returns, root, request) as (worker, pipe):
        preserved = root.parent / receive(pipe)
        kill(worker)

    archived = preserved.rename(tmp_path / "sealed-archive")
    assert json.loads((evidence_directory(archived) / "manifest.json").read_text())["sealed"] is True
    store = ops.DataOperations(root)
    with pytest.raises(ops.StateConflict, match="seal"):
        store.read()
    with pytest.raises(control_format.ControlFormatError, match="seal"):
        control_format.check_compatibility(root, supported=3)

    with elected(root) as main:
        restarted = store.initialize(main, boot_id=str(uuid4()))
        status = store.inspect_status(main)
    assert restarted.installation_id == state.installation_id
    assert restarted.active_epoch == state.active_epoch + 1
    assert restarted.phase == "BOOT"
    assert not (root / ".publication-candidate").exists()
    assert store.read() == restarted
    assert control_format.check_compatibility(root, supported=3) == 3
    assert owner_texts(root) == {"sealed atomic completion"}
    assert any(issue.category == "publication_unavailable" for issue in status.issues)
