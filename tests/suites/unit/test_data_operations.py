from __future__ import annotations

import json
import os
import sqlite3
import stat
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import pytest

from tests.utils.historical_source import historical_text
from therapy import data_operations as operations
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

if TYPE_CHECKING:
    from therapy.data import DataSovereignty

BOOT = str(uuid4())


@pytest.fixture
def ownership(tmp_path: Path) -> Iterator[DataDirOwnership]:
    owner = DataDirOwnership.take(ownership_lock(tmp_path / "voice-workers.json"))
    assert owner is not None
    try:
        yield owner
    finally:
        owner.release()


def verify_model_store(reader: sqlite3.Connection, state: operations.Control, remaining: dict[str, object]) -> None:
    assert reader.execute("SELECT active_epoch,main_boot_id FROM data_control WHERE id=1").fetchone()[:] == (state.active_epoch, state.main_boot_id)
    assert reader.execute("SELECT committed_epoch FROM data_operation_ids WHERE id=?", (state.operation_id,)).fetchone()[0] == state.active_epoch


def synthetic_proofs(state: operations.Control, slots: tuple[str, ...] = ("1", "2")) -> tuple[dict[str, object], ...]:
    return tuple(dict(slot=slot, installation=state.installation_id, epoch=state.active_epoch,
                      boot=state.main_boot_id, incarnation=f"worker-{slot}", protocol=1,
                      key_digest="synthetic-key") for slot in slots)


def verify_model_workers(state: operations.Control, proofs: tuple[dict[str, object], ...]) -> set[str]:
    for proof in proofs:
        assert (proof["installation"], proof["epoch"], proof["boot"]) == (state.installation_id, state.active_epoch, state.main_boot_id)
        assert proof["protocol"] == 1
        assert proof["key_digest"] == "synthetic-key"
    return {cast(str, proof["slot"]) for proof in proofs}


@pytest.fixture
def control(tmp_path: Path, ownership: DataDirOwnership) -> operations.DataOperations:
    from therapy.data_operations import DataOperations
    store = DataOperations(tmp_path, backup_server="backup", verify_backup=lambda receipt: None, required_workers=("1", "2"), verify_workers=verify_model_workers, verify_recovery=verify_model_store, clock=lambda: 100.0)
    boot = store.initialize(ownership, boot_id=BOOT)
    assert boot.phase == "BOOT"
    assert boot.active_epoch == 0
    store.transition(boot, phase="OPEN")
    return store


def applying(control: operations.DataOperations) -> operations.Control:
    state = control.begin(control.issue_id(), kind="restore", expected=control.read())
    for phase in ["CHECKING", "DRAINING", "APPLYING"]:
        state = control.begin_checking(state) if phase == "CHECKING" else control.transition(state, phase=phase)
    return state


def recovered(control: operations.DataOperations, ownership: DataDirOwnership) -> operations.Control:
    return control.record_recovery(control.read(), ownership=ownership, worker_proofs=synthetic_proofs(control.read()), external_work={})


def maintenance_commit(control: operations.DataOperations, state: operations.Control) -> operations.Control:
    state = control.begin_checking(state) if state.phase == "RECEIVING" else state
    detail = control.read_operation(cast(str, state.operation_id))
    state = control.record_backup_receipt(state, dict(server="backup", installation=state.installation_id, operation_id=state.operation_id, binding_digest=detail["binding_digest"], receipt="durable-ack"))
    state = control.transition(state, phase="DRAINING") if state.phase != "DRAINING" else state
    state = control.transition(state, phase="APPLYING")
    def owner_action_10(writer: operations.OwnerWriter) -> operations.OperationBundle:
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
    control.transaction(state, owner_action_10)
    return control.read()


class InjectedCrash(RuntimeError):
    pass


@contextmanager
def commit_fault(store: operations.DataOperations, monkeypatch: pytest.MonkeyPatch, point: str) -> Generator[list[bool]]:
    connect = store._connect  # pyright: ignore[reportPrivateUsage]
    injected: list[bool] = []
    class CommitProxy:
        def __init__(self, connection: sqlite3.Connection) -> None:
            self.connection = connection
        def __getattr__(self, name: str) -> Any:
            return getattr(self.connection, name)
        def commit(self) -> None:
            if not injected:
                injected.append(True)
                if point == "before":
                    raise InjectedCrash(point)
                self.connection.commit()
                raise InjectedCrash(point)
            return self.connection.commit()
    def failing(*, readonly: bool = False) -> sqlite3.Connection | CommitProxy:
        connection = connect(readonly=readonly)
        return connection if readonly else CommitProxy(connection)
    with monkeypatch.context() as patch:
        patch.setattr(store, "_connect", failing)
        yield injected


@pytest.mark.parametrize("point", ["before", "after", "none"])
def test_rows_epoch_and_reload_commit_together(control: operations.DataOperations, monkeypatch: pytest.MonkeyPatch, point: str) -> None:
    with sqlite3.connect(control.db_path) as writer:
        writer.execute("CREATE TABLE owner_probe(value TEXT)")
        writer.execute("INSERT INTO owner_probe VALUES ('old')")
        writer.execute("CREATE TABLE owner_restore_generation(id INTEGER PRIMARY KEY, token TEXT)")
        writer.execute("INSERT INTO owner_restore_generation VALUES (1, 'old-key')")
    expected = applying(control)
    def apply() -> None:
        def owner_action_9(writer: operations.OwnerWriter) -> operations.OperationBundle:
            writer.execute("UPDATE owner_probe SET value='new'")
            writer.execute("UPDATE owner_restore_generation SET token='new-key'")
            return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
        control.transaction(expected, owner_action_9)
    if point == "none":
        apply()
    else:
        with commit_fault(control, monkeypatch, point) as injected, pytest.raises(InjectedCrash):
            apply()
        assert injected == [True]
    observed = control.read()
    with sqlite3.connect(control.db_path) as reader:
        rows = reader.execute("SELECT value FROM owner_probe").fetchone()
        key = reader.execute("SELECT token FROM owner_restore_generation").fetchone()
    if point == "before":
        assert (rows, key, observed.active_epoch, observed.phase) == (("old",), ("old-key",), 0, "APPLYING")
    else:
        assert (rows, key, observed.active_epoch, observed.phase) == (("new",), ("new-key",), 1, "RELOADING")
        assert observed.operation_id == expected.operation_id
        assert observed.revision == expected.revision + 1
        from therapy.data_operations import StateConflict
        def owner_action_8(writer: operations.OwnerWriter) -> operations.OperationBundle:
            pass
            return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
        with pytest.raises(StateConflict):
            control.transaction(expected, owner_action_8)
        assert control.read() == observed


LEGACY = {
    "scope": "session", "session_id": "a" * 32, "remove_derived": True,
    "client_turn_ids": ["turn-before-maintenance"], "claim_id": None,
    "journal": "/synthetic/journal.sqlite3", "dump_directory": "/synthetic/dumps",
    "journal_since": "2026-11-30T00:00:00+00:00", "cleanup": {"remaining": ["synthetic.wav"]},
}


@pytest.mark.parametrize("cut", [
    "before_commit", "after_commit", "before_marker", "after_marker", "marker_fsync",
    "before_unlink", "after_unlink", "unlink_fsync",
])
def test_import_pending_erase_is_idempotent_at_each_crash_cut(tmp_path: Path, ownership: DataDirOwnership, monkeypatch: pytest.MonkeyPatch, cut: str) -> None:
    from therapy.control_format import ControlFormatError, check_compatibility
    from therapy.data import DataSovereignty
    from therapy.data_operations import DataOperations
    legacy_service = DataSovereignty(tmp_path)
    legacy_service.store.invalidate_connections()
    pending = tmp_path / ".erase-pending.json"
    pending.write_text(json.dumps(LEGACY))
    lock = tmp_path / ".data-operation.lock"
    lock.touch()
    inode = lock.stat().st_ino
    store = DataOperations(tmp_path)
    replaced, unlink, fsync = os.replace, Path.unlink, os.fsync
    initialize_locked = DataOperations._initialize_locked  # pyright: ignore[reportPrivateUsage]
    injected: list[bool] = []

    def replacement(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
        if Path(destination).name == ".data-control-format.json" and not injected:
            if cut == "before_marker":
                injected.append(True)
                raise InjectedCrash(cut)
            replaced(source, destination)
            if cut == "after_marker":
                injected.append(True)
                raise InjectedCrash(cut)
            return None
        return replaced(source, destination)

    def retirement(path: Path, *args: Any, **kwargs: Any) -> None:
        if path == pending and not injected:
            if cut == "before_unlink":
                injected.append(True)
                raise InjectedCrash(cut)
            if cut == "after_unlink":
                injected.append(True)
                unlink(path, *args, **kwargs)
                raise InjectedCrash(cut)
        return unlink(path, *args, **kwargs)

    def sync(descriptor: int) -> None:
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            directory = Path(os.readlink(f"/proc/self/fd/{descriptor}"))
            at_marker = (
                directory != tmp_path
                and (directory / ".data-control-format.json").exists()
                and not (directory / ".root-publication.json").exists()
            )
            if not injected and ((cut == "marker_fsync" and at_marker)
                                 or (cut == "unlink_fsync" and directory == tmp_path and not pending.exists())):
                injected.append(True)
                raise InjectedCrash(cut)
        return fsync(descriptor)

    def initialize_staged(candidate: DataOperations, boot_id: str, ownership: DataDirOwnership) -> operations.Control:
        if not candidate._staging:  # pyright: ignore[reportPrivateUsage]
            return initialize_locked(candidate, boot_id, ownership)
        with commit_fault(candidate, monkeypatch, cut.split("_")[0]) as faults:
            try:
                return initialize_locked(candidate, boot_id, ownership)
            finally:
                injected.extend(faults)

    with monkeypatch.context() as patch:
        if cut.endswith("commit"):
            patch.setattr(DataOperations, "_initialize_locked", initialize_staged)
        else:
            patch.setattr(os, "replace", replacement)
            patch.setattr(Path, "unlink", retirement)
            patch.setattr(os, "fsync", sync)
        with pytest.raises(InjectedCrash):
            store.initialize(ownership, boot_id=BOOT)
    assert injected == [True]

    before_publication = cut in {"before_commit", "after_commit", "before_marker", "after_marker", "marker_fsync"}
    if before_publication:
        assert pending.exists()
        assert check_compatibility(tmp_path) == 0
        assert lock.stat().st_ino == inode
    else:
        with pytest.raises(ControlFormatError):
            check_compatibility(tmp_path)
        assert lock.stat().st_ino != inode

    resumed = store.initialize(ownership, boot_id=BOOT)
    assert resumed.phase == "OTHER"
    assert resumed.kind == "erase"
    assert resumed.active_epoch == 0
    assert json.loads(cast(str, store.read_operation(cast(str, resumed.operation_id))["plan_json"])) == LEGACY
    with sqlite3.connect(store.db_path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM data_operations").fetchone() == (1,)
        assert reader.execute("SELECT COUNT(*) FROM data_operation_ids").fetchone() == (1,)
    assert not pending.exists()
    assert lock.stat().st_ino != inode
    [preserved] = list(tmp_path.parent.glob(f".{tmp_path.name}.recovery-*"))
    assert (preserved / lock.name).stat().st_ino == inode
    assert store.initialize(ownership, boot_id=BOOT) == resumed
    with pytest.raises(ControlFormatError):
        check_compatibility(tmp_path)


@pytest.mark.parametrize("damage", ["missing_singleton", "bad_identity", "missing_migration"])
def test_missing_initialized_control_is_damage(control: operations.DataOperations, ownership: DataDirOwnership, damage: str) -> None:
    from therapy.data_operations import ControlDamaged
    with sqlite3.connect(control.db_path) as writer:
        if damage == "missing_singleton":
            writer.execute("DELETE FROM data_control")
        elif damage == "bad_identity":
            writer.execute("UPDATE data_control SET installation_id='broken'")
        else:
            writer.execute("DELETE FROM schema_migrations WHERE component='data_control'")
    with pytest.raises(ControlDamaged):
        control.initialize(ownership, boot_id=BOOT)
    with sqlite3.connect(control.db_path) as reader:
        if damage == "missing_singleton":
            assert reader.execute("SELECT COUNT(*) FROM data_control").fetchone() == (0,)
        elif damage == "bad_identity":
            assert reader.execute("SELECT installation_id FROM data_control").fetchone() == ("broken",)
        else:
            assert not reader.execute("SELECT 1 FROM schema_migrations WHERE component='data_control'").fetchone()


def test_migration_requires_ownership_of_this_root(tmp_path: Path, ownership: DataDirOwnership) -> None:
    from therapy.data_operations import DataOperations, OwnershipRequired
    other = tmp_path / "other"
    other.mkdir()
    for root, proof in [(tmp_path, None), (other, ownership)]:
        with pytest.raises(OwnershipRequired):
            DataOperations(root).initialize(proof, boot_id=BOOT)
        assert not (root / ".data-operation.lock").exists()
        assert not (root / "therapy-v2.db").exists()


def test_consumed_id_cannot_reapply_after_history_eviction(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    from therapy.data_operations import AlreadyConsumed
    expected = applying(control)
    def owner_action_7(writer: operations.OwnerWriter) -> operations.OperationBundle:
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
    control.transaction(expected, owner_action_7)
    recovered(control, ownership)
    completed = control.finish(control.read(), outcome="complete")
    request_id = cast(str, expected.operation_id)
    control.forget_details(request_id)
    receipt = control.lookup(request_id)
    assert receipt.detail_expired
    assert receipt.outcome == "complete"
    assert receipt.committed_epoch == 1
    with pytest.raises(AlreadyConsumed):
        control.begin(request_id, kind="restore", expected=completed)
    assert control.read() == completed
    assert control.lookup(request_id) == receipt


@pytest.mark.parametrize("fault", ["before_release", "lost_ack"])
def test_terminal_result_and_release_are_atomic(control: operations.DataOperations, ownership: DataDirOwnership, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    from therapy.data_operations import StateConflict
    expected = control.begin(control.issue_id(), kind="erase", expected=control.read())
    maintenance_commit(control, expected)
    expected = recovered(control, ownership)
    if fault == "before_release":
        with sqlite3.connect(control.db_path) as writer:
            writer.execute("CREATE TRIGGER deny_release BEFORE UPDATE OF active_operation ON data_control WHEN NEW.active_operation IS NULL BEGIN SELECT RAISE(ABORT,'release fault'); END")
        with pytest.raises(sqlite3.IntegrityError):
            control.finish(expected, outcome="complete")
        assert control.lookup(cast(str, expected.operation_id)).outcome is None
        assert control.read() == expected
        with sqlite3.connect(control.db_path) as writer:
            writer.execute("DROP TRIGGER deny_release")
        result = control.finish(expected, outcome="complete")
    else:
        with commit_fault(control, monkeypatch, "after"), pytest.raises(InjectedCrash):
            control.finish(expected, outcome="complete")
        result = control.read()
    assert result.phase == "OPEN"
    assert result.operation_id is None
    assert control.lookup(cast(str, expected.operation_id)).outcome == "complete"
    with pytest.raises(StateConflict):
        control.finish(expected, outcome="complete")
    assert control.read() == result


def test_another_operation_kind_uses_the_same_control_record(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    from therapy.data_operations import StateConflict
    first, second = control.issue_id(), control.issue_id()
    opened = control.read()
    entered = control.begin(first, kind="erase", expected=opened)
    assert entered.phase == "CHECKING"
    assert entered.kind == "erase"
    with pytest.raises(StateConflict):
        control.begin(second, kind="restore", expected=opened)
    assert not control.lookup(second).consumed
    maintenance_commit(control, entered)
    entered = recovered(control, ownership)
    left = control.finish(entered, outcome="complete")
    assert left.operation_id is None
    assert left.active_epoch == opened.active_epoch
    assert control.lookup(first).outcome == "complete"


def test_stale_revision_and_attempt_cannot_finish_a_new_attempt(control: operations.DataOperations) -> None:
    from therapy.data_operations import StateConflict
    old = control.begin(control.issue_id(), kind="restore", expected=control.read())
    current = control.begin_checking(old)
    assert old.attempt_id != current.attempt_id
    assert current.revision == old.revision + 1
    with pytest.raises(StateConflict):
        control.finish(old, outcome="complete")
    assert control.read() == current


def test_unissued_uuid_cannot_become_an_operation(control: operations.DataOperations) -> None:
    from therapy.data_operations import UnknownOperation
    before = control.read()
    with pytest.raises(UnknownOperation):
        control.begin(str(uuid4()), kind="restore", expected=before)
    assert control.read() == before


def test_legacy_rows_survive_control_import(tmp_path: Path, ownership: DataDirOwnership) -> None:
    from therapy.data import DataSovereignty
    from therapy.data_operations import DataOperations
    legacy = DataSovereignty(tmp_path)
    session = legacy.store.create_session()
    legacy.store.add_turn(session, "user", "text", "en", "kept legacy words")
    legacy.store.invalidate_connections()
    control = DataOperations(tmp_path)
    state = control.initialize(ownership, boot_id=BOOT)
    assert state.phase == "BOOT"
    with sqlite3.connect(control.db_path) as reader:
        from therapy.knowledge.schema import SCHEMA_VERSION

        assert reader.execute("SELECT text FROM turns WHERE session_id=?", (session,)).fetchall() == [("kept legacy words",)]
        assert reader.execute("SELECT version FROM schema_migrations WHERE component='knowledge'").fetchone() == (SCHEMA_VERSION,)


def test_unknown_legacy_layout_does_not_initialize_open(tmp_path: Path, ownership: DataDirOwnership) -> None:
    from therapy.data_operations import ControlDamaged, DataOperations
    with sqlite3.connect(tmp_path / "therapy-v2.db") as writer:
        writer.execute("CREATE TABLE unrelated(value TEXT)")
    with pytest.raises(ControlDamaged):
        DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)
    with sqlite3.connect(tmp_path / "therapy-v2.db") as reader:
        assert not reader.execute("SELECT 1 FROM sqlite_schema WHERE name='data_control'").fetchone()


def test_legacy_intent_conflict_is_not_overwritten(control: operations.DataOperations, ownership: DataDirOwnership, tmp_path: Path) -> None:
    from therapy.data_operations import ControlDamaged
    pending = tmp_path / ".erase-pending.json"
    pending.write_text(json.dumps(LEGACY))
    before = control.read()
    with pytest.raises(ControlDamaged):
        control.initialize(ownership, boot_id=BOOT)
    assert pending.exists()
    assert control.read() == before


def test_module_construction_does_not_activate_control(tmp_path: Path) -> None:
    from therapy.data_operations import DataOperations
    store = DataOperations(tmp_path)
    assert store.db_path == tmp_path / "therapy-v2.db"
    assert list(tmp_path.iterdir()) == []



def test_pending_intent_with_missing_database_is_damage(tmp_path: Path, ownership: DataDirOwnership) -> None:
    from therapy.data_operations import ControlDamaged, DataOperations
    pending = tmp_path / ".erase-pending.json"
    pending.write_text(json.dumps(LEGACY))
    with pytest.raises(ControlDamaged):
        DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)
    assert pending.exists()
    assert not (tmp_path / "therapy-v2.db").exists()


@pytest.mark.parametrize("session", ["safe.session", "kept words", "datos_ñ"])
def test_import_preserves_every_legacy_safe_session_name(tmp_path: Path, ownership: DataDirOwnership, session: str) -> None:
    from therapy.data import DataSovereignty
    from therapy.data_operations import DataOperations
    service = DataSovereignty(tmp_path)
    service.store.invalidate_connections()
    intent = {**LEGACY, "session_id": session}
    (tmp_path / ".erase-pending.json").write_text(json.dumps(intent))
    control = DataOperations(tmp_path)
    imported = control.initialize(ownership, boot_id=BOOT)
    assert json.loads(cast(str, control.read_operation(cast(str, imported.operation_id))["plan_json"])) == intent


def test_wrong_marker_identity_does_not_mutate_control(control: operations.DataOperations, ownership: DataDirOwnership, tmp_path: Path) -> None:
    from therapy.data_operations import ControlDamaged
    marker = tmp_path / ".data-control-format.json"
    marker.write_text(json.dumps({"format_version": 3, "installation_id": str(uuid4())}))
    before = control.db_path.read_bytes(), marker.read_bytes()
    with pytest.raises(ControlDamaged, match="marker"):
        control.read()
    with pytest.raises(ControlDamaged, match="marker"):
        control.initialize(ownership, boot_id=str(uuid4()))
    assert (control.db_path.read_bytes(), marker.read_bytes()) == before


def test_boot_rejects_previous_attempt_without_losing_commit_obligation(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    from therapy.data_operations import StateConflict
    previous = applying(control)
    current = control.initialize(ownership, boot_id=str(uuid4()))
    assert current.main_boot_id != previous.main_boot_id
    assert current.attempt_id != previous.attempt_id
    assert current.phase == "APPLYING"
    def owner_action_6(writer: operations.OwnerWriter) -> operations.OperationBundle:
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
    with pytest.raises(StateConflict):
        control.transaction(previous, owner_action_6)
    def owner_action_5(writer: operations.OwnerWriter) -> operations.OperationBundle:
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
    control.transaction(current, owner_action_5)
    assert control.read().phase == "RELOADING"
    assert control.read().active_epoch == 1


def test_abandoned_issued_id_is_permanently_consumed(control: operations.DataOperations) -> None:
    from therapy.data_operations import AlreadyConsumed
    operation_id = control.issue_id()
    before = control.read()
    control.abandon_id(operation_id)
    receipt = control.lookup(operation_id)
    assert receipt.consumed
    assert receipt.outcome == "not_applied"
    assert receipt.kind is None
    with pytest.raises(AlreadyConsumed):
        control.begin(operation_id, kind="restore", expected=before)
    assert control.read() == before


@pytest.mark.parametrize("wrong", ["outside_transaction", "different_database"])
def test_restore_witness_requires_the_actual_owner_transaction(control: operations.DataOperations, tmp_path: Path, wrong: str) -> None:
    from therapy.data_operations import StateConflict
    expected = applying(control)
    writer = sqlite3.connect(control.db_path if wrong == "outside_transaction" else tmp_path / "different.db")
    writer.row_factory = sqlite3.Row
    try:
        if wrong == "different_database":
            source = sqlite3.connect(control.db_path)
            try:
                source.backup(writer)
            finally:
                source.close()
            writer.execute("BEGIN IMMEDIATE")
        with pytest.raises(StateConflict):
            control._record_restore_commit(writer, expected)  # pyright: ignore[reportPrivateUsage]
    finally:
        writer.close()
    assert control.read() == expected
    def owner_action_4(writer: operations.OwnerWriter) -> operations.OperationBundle:
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
    control.transaction(expected, owner_action_4)
    assert control.read().active_epoch == 1


def test_duplicate_legacy_fields_are_damage(tmp_path: Path, ownership: DataDirOwnership) -> None:
    from therapy.data import DataSovereignty
    from therapy.data_operations import ControlDamaged, DataOperations
    service = DataSovereignty(tmp_path)
    service.store.invalidate_connections()
    payload = json.dumps(LEGACY).replace('"scope": "session"', '"scope": "all", "scope": "session"')
    pending = tmp_path / ".erase-pending.json"
    pending.write_text(payload)
    with pytest.raises(ControlDamaged):
        DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)
    assert pending.read_text() == payload


def test_committed_receipt_is_visible_before_voice_finishes_reload(control: operations.DataOperations) -> None:
    expected = applying(control)
    def owner_action_3(writer: operations.OwnerWriter) -> operations.OperationBundle:
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
    control.transaction(expected, owner_action_3)
    receipt = control.lookup(cast(str, expected.operation_id))
    assert receipt.committed_epoch == 1
    assert receipt.outcome is None
    assert control.read().phase == "RELOADING"


def test_import_waits_for_the_existing_operation_lock(tmp_path: Path, ownership: DataDirOwnership) -> None:
    import fcntl

    from therapy.data_operations import DataOperations
    lock = tmp_path / ".data-operation.lock"
    descriptor = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)
        assert not (tmp_path / "therapy-v2.db").exists()
    finally:
        os.close(descriptor)


def test_legacy_restore_path_does_not_import_or_start_control(tmp_path: Path) -> None:
    import ast
    import sys

    from therapy.data import DataSovereignty
    root = Path(__file__).resolve().parents[3]
    for path in (root / "src/therapy").rglob("*.py"):
        if path.name == "data_operations.py":
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "therapy.data_operations", path
            elif isinstance(node, ast.Import):
                assert all(alias.name != "therapy.data_operations" for alias in node.names), path
    module = sys.modules.pop("therapy.data_operations", None)
    try:
        service = DataSovereignty(tmp_path)
        session = service.store.create_session()
        apply = service.prepare_restore(service.export_snapshot())
        apply()
        assert session in {row["id"] for row in service.store.sessions()}
        assert "therapy.data_operations" not in sys.modules
        with sqlite3.connect(service.db_path) as reader:
            assert not reader.execute("SELECT 1 FROM sqlite_schema WHERE name='data_control'").fetchone()
        assert not (tmp_path / ".data-control-format.json").exists()
        service.store.invalidate_connections()
    finally:
        if module is not None:
            sys.modules["therapy.data_operations"] = module



def test_control_preserves_existing_hex_main_boot_identity(tmp_path: Path, ownership: DataDirOwnership) -> None:
    from therapy.data_operations import DataOperations
    boot_id = uuid4().hex
    control = DataOperations(tmp_path)
    state = control.initialize(ownership, boot_id=boot_id)
    assert state.main_boot_id == boot_id
    assert control.read() == state


@pytest.mark.parametrize("damage", ["plan", "receipt", "identity"])
def test_import_does_not_retire_the_only_plan_on_contradiction(tmp_path: Path, ownership: DataDirOwnership, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    from therapy.data import DataSovereignty
    from therapy.data_operations import ControlDamaged, DataOperations
    service = DataSovereignty(tmp_path)
    service.store.invalidate_connections()
    pending = tmp_path / ".erase-pending.json"
    pending.write_text(json.dumps(LEGACY))
    store = DataOperations(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(store, "_retire_import", lambda: (_ for _ in ()).throw(InjectedCrash()))
        with pytest.raises(InjectedCrash):
            store.initialize(ownership, boot_id=BOOT)
    with sqlite3.connect(store.db_path) as writer:
        if damage == "plan":
            writer.execute("UPDATE data_operations SET plan_json=NULL,plan_digest=NULL")
        elif damage == "receipt":
            writer.execute("UPDATE data_operation_ids SET outcome='complete'")
        else:
            writer.execute("UPDATE data_control SET legacy_operation_id=?", (str(uuid4()),))
    with pytest.raises(ControlDamaged):
        store.initialize(ownership, boot_id=BOOT)
    assert json.loads(pending.read_text()) == LEGACY


def test_import_cannot_finish_before_source_retirement(tmp_path: Path, ownership: DataDirOwnership, monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy.data import DataSovereignty
    from therapy.data_operations import DataOperations, StateConflict
    service = DataSovereignty(tmp_path)
    service.store.invalidate_connections()
    pending = tmp_path / ".erase-pending.json"
    pending.write_text(json.dumps(LEGACY))
    store = DataOperations(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(store, "_retire_import", lambda: (_ for _ in ()).throw(InjectedCrash()))
        with pytest.raises(InjectedCrash):
            store.initialize(ownership, boot_id=BOOT)
    with pytest.raises(StateConflict):
        DataOperations(tmp_path).finish(store.read(), outcome="complete")
    assert pending.exists()
    assert store.read().phase == "OTHER"


def test_retired_import_does_not_silently_consume_reappearing_source(tmp_path: Path, ownership: DataDirOwnership) -> None:
    from therapy.data import DataSovereignty
    from therapy.data_operations import ControlDamaged, DataOperations
    service = DataSovereignty(tmp_path)
    service.store.invalidate_connections()
    pending = tmp_path / ".erase-pending.json"
    pending.write_text(json.dumps(LEGACY))
    store = DataOperations(tmp_path)
    store.initialize(ownership, boot_id=BOOT)
    pending.write_text(json.dumps(LEGACY))
    with pytest.raises(ControlDamaged):
        store.initialize(ownership, boot_id=BOOT)
    assert json.loads(pending.read_text()) == LEGACY


@pytest.mark.parametrize("terminal", [False, True])
def test_fresh_reader_refuses_opposite_commit_answers(control: operations.DataOperations, ownership: DataDirOwnership, terminal: bool) -> None:
    from therapy.data_operations import ControlDamaged
    expected = applying(control)
    def owner_action_2(writer: operations.OwnerWriter) -> operations.OperationBundle:
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
    control.transaction(expected, owner_action_2)
    if terminal:
        recovered(control, ownership)
        control.finish(control.read(), outcome="complete")
    with sqlite3.connect(control.db_path) as writer:
        writer.execute("UPDATE data_operation_ids SET outcome='not_applied',committed_epoch=NULL WHERE id=?", (expected.operation_id,))
    read = getattr(control, "check_integrity", control.read) if terminal else control.read
    with pytest.raises(ControlDamaged):
        read()
    with pytest.raises(ControlDamaged):
        control.lookup(cast(str, expected.operation_id))


@pytest.mark.parametrize("damage", ["orphan_audio", "fake_schema", "empty_db_with_audio"])
def test_damaged_owner_layout_cannot_get_a_new_identity(tmp_path: Path, ownership: DataDirOwnership, damage: str) -> None:
    from therapy.data_operations import ControlDamaged, DataOperations
    if damage in {"orphan_audio", "empty_db_with_audio"}:
        (tmp_path / "audio").mkdir()
        (tmp_path / "audio" / "kept.wav").write_bytes(b"synthetic owner data")
        if damage == "empty_db_with_audio":
            (tmp_path / "therapy-v2.db").touch()
    else:
        with sqlite3.connect(tmp_path / "therapy-v2.db") as writer:
            writer.executescript("CREATE TABLE schema_migrations(component TEXT PRIMARY KEY,version INTEGER,applied_at TEXT); INSERT INTO schema_migrations VALUES('knowledge',7,'now'); CREATE TABLE sessions(junk); CREATE TABLE turns(junk);")
    with pytest.raises(ControlDamaged):
        DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)
    if damage in {"orphan_audio", "empty_db_with_audio"}:
        assert (tmp_path / "audio" / "kept.wav").read_bytes() == b"synthetic owner data"
        if damage == "orphan_audio":
            assert not (tmp_path / "therapy-v2.db").exists()
    assert not (tmp_path / ".data-control-format.json").exists()


@pytest.mark.parametrize(("pin", "count"), [("c99d04b5", 1), ("49579ebb", 1), ("49579ebb", 2)])
def test_import_accepts_the_actual_legacy_publishers(tmp_path: Path, ownership: DataDirOwnership, pin: str, count: int) -> None:
    import ast
    import dataclasses
    from types import SimpleNamespace
    from typing import Literal

    from therapy.data import DataSovereignty
    from therapy.data_operations import DataOperations
    source = historical_text(f"{pin}:src/therapy/data.py")
    tree = ast.parse(source)
    intent_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_EraseIntent")
    data_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DataSovereignty")
    method_name = "_write_erase_intent" if pin == "c99d04b5" else "_publish_erase_intents"
    publish = next(node for node in data_class.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    namespace: dict[str, Any] = dict(dataclass=dataclasses.dataclass, field=dataclasses.field, asdict=dataclasses.asdict, Literal=Literal, uuid4=uuid4, Path=Path, os=os, json=json)
    def pending_path(root: Path) -> Path:
        return root / ".erase-pending.json"
    namespace["erase_fence"] = SimpleNamespace(pending_path=pending_path)
    from therapy.data_operations import (
        _sync_directory,  # pyright: ignore[reportPrivateUsage]
    )
    namespace["_fsync_directory"] = _sync_directory
    code = ast.Module(body=[intent_class, publish], type_ignores=[])
    exec(compile(code, f"{pin}:publisher", "exec"), namespace)
    legacy = DataSovereignty(tmp_path)
    legacy.store.invalidate_connections()
    intent = namespace["_EraseIntent"](scope="node", claim_id=7, remove_derived=True, client_turn_ids=("old-input",))
    intents = [intent]
    if pin == "49579ebb":
        intents[0] = dataclasses.replace(intent, database_done=True, media_paths=("audio/owned.wav",), error_path="audio/owned.wav", error_reason="unlink failed")
        if count == 2:
            intents.append(namespace["_EraseIntent"](scope="restore", database_done=True, journal_done=True, media_paths=("research/sources/old.txt",)))
    namespace[method_name](SimpleNamespace(data_dir=tmp_path), intent if pin == "c99d04b5" else intents)
    pending = tmp_path / ".erase-pending.json"
    original = json.loads(pending.read_text())
    control = DataOperations(tmp_path)
    state = control.initialize(ownership, boot_id=BOOT)
    assert state.phase == "OTHER"
    assert json.loads(cast(str, control.read_operation(cast(str, state.operation_id))["plan_json"])) == original
    assert not pending.exists()
    assert control.initialize(ownership, boot_id=BOOT) == state


def test_unused_delete_key_cannot_follow_restore_into_reused_id(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    from therapy.data_operations import StateConflict
    with sqlite3.connect(control.db_path) as writer:
        writer.execute("CREATE TABLE selected_rows(id INTEGER PRIMARY KEY, incarnation TEXT, words TEXT)")
        writer.execute("INSERT INTO selected_rows VALUES(7,'original','selected')")
    stale_key = control.issue_id()
    expected = applying(control)
    def owner_action_1(writer: operations.OwnerWriter) -> operations.OperationBundle:
        writer.execute("UPDATE selected_rows SET incarnation='replacement',words='restored' WHERE id=7")
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
    control.transaction(expected, owner_action_1)
    recovered(control, ownership)
    control.finish(control.read(), outcome="complete")
    try:
        control.begin(stale_key, kind="delete", expected=control.read())
    except StateConflict:
        pass
    else:
        with sqlite3.connect(control.db_path) as writer:
            writer.execute("DELETE FROM selected_rows WHERE id=7")
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute("SELECT incarnation,words FROM selected_rows WHERE id=7").fetchall() == [("replacement", "restored")]
    assert not control.lookup(stale_key).consumed


def test_unwitnessed_delete_cannot_be_reported_not_applied(control: operations.DataOperations) -> None:
    from therapy.data_operations import DataOperations, StateConflict
    with sqlite3.connect(control.db_path) as writer:
        writer.execute("CREATE TABLE selected_rows(id INTEGER PRIMARY KEY, words TEXT)")
        writer.execute("INSERT INTO selected_rows VALUES(7,'selected')")
    state = control.begin(control.issue_id(), kind="delete", expected=control.read())
    with sqlite3.connect(control.db_path) as writer:
        writer.execute("DELETE FROM selected_rows WHERE id=7")
    fresh = DataOperations(control.root)
    try:
        fresh.finish(fresh.read(), outcome="not_applied")
    except StateConflict:
        pass
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM selected_rows").fetchone() == (0,)
    assert fresh.read().operation_id == state.operation_id
    assert fresh.lookup(cast(str, state.operation_id)).outcome is None


@pytest.fixture
def legacy_owner_layout(tmp_path: Path) -> tuple[DataSovereignty, str]:
    from therapy.data import DataSovereignty
    service = DataSovereignty(tmp_path)
    session = service.store.create_session()
    service.store.add_turn(session,"user","text","en","kept for repair")
    service.store.invalidate_connections()
    service.model.invalidate_connections()
    return service, session


@pytest.mark.parametrize("table", ["nodes","research_documents","owner_restore_generation","privacy_purge_events"])
def test_supported_owner_schema_checks_all_record_tables_before_enrollment(tmp_path: Path, ownership: DataDirOwnership, legacy_owner_layout: tuple[DataSovereignty, str], table: str) -> None:
    from therapy.data_operations import ControlDamaged, DataOperations
    service, session = legacy_owner_layout
    with sqlite3.connect(service.db_path) as writer:
        if table != "owner_restore_generation":
            writer.execute(f"DROP TABLE {table}")
        writer.execute(f"CREATE TABLE {table}(id PRIMARY KEY,junk TEXT)")
    with pytest.raises(ControlDamaged):
        DataOperations(tmp_path).initialize(ownership,boot_id=BOOT)
    assert service.store.session_transcript(session)[0]["text"] == "kept for repair"
    assert not (tmp_path/".data-control-format.json").exists()
    with sqlite3.connect(service.db_path) as reader:
        assert not reader.execute("SELECT 1 FROM sqlite_schema WHERE name='data_control'").fetchone()


def test_knowledge_ten_enrolls_before_check_in_action_columns_are_migrated(
    tmp_path: Path, ownership: DataDirOwnership, legacy_owner_layout: tuple[DataSovereignty, str],
) -> None:
    service, _ = legacy_owner_layout
    with sqlite3.connect(service.db_path) as writer:
        for column in ("disposition", "snoozed_until", "discussed_session_id"):
            writer.execute(f"ALTER TABLE in_app_messages DROP COLUMN {column}")
    assert operations.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT).phase == "BOOT"


@pytest.mark.parametrize("withdrawal_column", [False, True], ids=["original", "with-withdrawal"])
def test_knowledge_seven_enrolls_with_or_without_purge_withdrawal_column(
    tmp_path: Path, ownership: DataDirOwnership, legacy_owner_layout: tuple[DataSovereignty, str],
    withdrawal_column: bool,
) -> None:
    service, _ = legacy_owner_layout
    with sqlite3.connect(service.db_path) as writer:
        from therapy.knowledge.schema import SCHEMA_VERSION

        if not withdrawal_column:
            writer.execute("ALTER TABLE privacy_purge_events DROP COLUMN withdrawn_at")
        assert writer.execute(
            "SELECT version FROM schema_migrations WHERE component='knowledge'"
        ).fetchone() == (SCHEMA_VERSION,)
    assert operations.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT).phase == "BOOT"


@pytest.mark.parametrize("damage", ["missing_plan","altered_plan","altered_digest"])
def test_retired_import_still_requires_its_frozen_recovery_plan(tmp_path: Path, ownership: DataDirOwnership, legacy_owner_layout: tuple[DataSovereignty, str], damage: str) -> None:
    from therapy.data_operations import ControlDamaged, DataOperations
    pending = tmp_path/".erase-pending.json"
    pending.write_text(json.dumps(LEGACY))
    control = DataOperations(tmp_path)
    state = control.initialize(ownership,boot_id=BOOT)
    assert not pending.exists()
    with sqlite3.connect(control.db_path) as writer:
        if damage == "missing_plan":
            writer.execute("UPDATE data_operations SET plan_json=NULL")
        elif damage == "altered_plan":
            writer.execute("UPDATE data_operations SET plan_json='{}'")
        else:
            writer.execute("UPDATE data_operations SET plan_digest='different'")
    with pytest.raises(ControlDamaged):
        control.read()
    with pytest.raises(ControlDamaged):
        control.initialize(ownership,boot_id=BOOT)
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute("SELECT active_operation FROM data_control").fetchone() == (state.operation_id,)
