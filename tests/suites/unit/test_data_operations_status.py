"""Contract for the elected, read-only data control status view."""
from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import FrozenInstanceError, asdict
from io import BytesIO
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any, NoReturn, Protocol, cast
from uuid import UUID

import pytest

from tests.suites.unit import test_data_operations_explorer as explorer
from tests.suites.unit.data_operations_explorer import Action, Edge, Outcome, Snapshot
from tests.utils import disk_bytes
from therapy import data_operations as product
from therapy.data import TABLES, DataSovereignty
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

STOCK_SQLITE_TIMEOUT = 0.1
WRITER_BOUND_SECONDS = 1.0
UNKNOWN_KEY = str(UUID(int=999))
# A NULL kind is legal for an unused legacy key. A lost accepted bundle and a
# formerly observed deadline are likewise impossible to reconstruct from rows.
INDISTINGUISHABLE_FIELDS = {"new-data_operation_ids-kind"}


class World(Protocol):
    root: Path
    store: product.DataOperations
    owner: DataDirOwnership
    model: Any
    clean: Snapshot

    def seed(self, phase: str = ..., *, kind: str = ...) -> Snapshot: ...
    def restore(self, snapshot: Snapshot) -> None: ...
    def snapshot(self, path: tuple[Action, ...] = ...) -> Snapshot: ...
    def step(self, snapshot: Snapshot, action: Action, *, cached: bool = ...) -> Edge: ...
    def call(self, callback: Callable[[], object]) -> Outcome: ...
    def progress(self, snapshot: Snapshot, actions: list[Action]) -> Snapshot: ...
    def alphabet(self) -> tuple[Action, ...]: ...
    def recovery_payload(self, action: Action, state: product.Control) -> dict[str, Any]: ...


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    engine = explorer.Explorer(tmp_path / "world")
    try:
        yield cast(World, engine)
    finally:
        engine.close()


def guarded_files(root: Path) -> dict[str, tuple[int, bytes]]:
    paths = [
        path for path in root.rglob("*") if path.is_file() and not path.name.endswith("-shm")
        and not (path.name.endswith("-wal") and path.stat().st_size == 0)
    ]
    payloads = disk_bytes.files_under(*paths)
    return {str(path.relative_to(root)): (path.stat().st_ino, payloads[path]) for path in paths}


def inspect_unchanged(world: World, key: str | None = None, **kwargs: Any) -> product.RecoveryStatus:
    before = guarded_files(world.root)
    status = world.store.inspect_status(world.owner, key, **kwargs)
    assert guarded_files(world.root) == before
    return status


def no_admission(*args: object, **kwargs: object) -> NoReturn:
    pytest.fail("Recovery status called the admission loader")


def test_status_reports_healthy_identity_in_one_snapshot(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.seed("CHECKING", kind="delete")
    ordinary = world.store.read()
    receipt = world.store.lookup(cast(str, ordinary.operation_id))
    monkeypatch.setattr(world.store, "_load", no_admission)
    status = inspect_unchanged(world, ordinary.operation_id)
    assert status.format_version == 3
    assert asdict(cast(product.RecoveryControl, status.control)) == asdict(ordinary)
    assert type(status.control) is not product.Control
    assert len(status.operations) == 1
    operation = status.operations[0]
    assert operation.receipt == receipt
    assert operation.commit == "not_committed"
    assert operation.ack == "absent"
    assert status.issues == ()
    assert status.next_actions
    with pytest.raises(FrozenInstanceError):
        status.format_version = 4  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(FrozenInstanceError):
        status.control.phase = "OPEN"  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]


def image(world: World, entry: dict[str, Any]) -> Any:
    node = world.clean
    field: Any = None
    for step in entry["sequence"]:
        action = Action(**step)
        if action.name == "field_probe":
            field = json.loads(action.argument)
            table, identity, column, value = field
            assert table in {"data_control", "data_operations", "data_operation_ids", "data_issued_intents", "data_recovery_evidence"}
            world.restore(node)
            with closing(sqlite3.connect(world.store.db_path)) as db:
                assert db.execute(f'UPDATE "{table}" SET "{column}"=? WHERE id=?', (value, identity)).rowcount == 1
                db.commit()
            node = world.snapshot(node.path)
        else:
            node = world.step(node, action, cached=False).successor
    world.restore(node)
    return field


def ordinary_outcomes(world: World) -> tuple[Outcome, Outcome]:
    return world.call(world.store.read), world.call(world.store.check_integrity)


@pytest.mark.parametrize("entry", explorer.KNOWN_FINDINGS, ids=lambda entry: entry["id"])
def test_status_on_each_registered_primary_image(world: World, monkeypatch: pytest.MonkeyPatch, entry: dict[str, Any]) -> None:
    field = image(world, entry)
    before = ordinary_outcomes(world)
    with monkeypatch.context() as patch:
        patch.setattr(world.store, "_load", no_admission)
        status = inspect_unchanged(world)
    assert status.format_version == 3
    assert ordinary_outcomes(world) == before
    finding = entry["id"]
    if field and finding not in INDISTINGUISHABLE_FIELDS:
        table, row_id, column, value = field
        if column == "id":
            row_id = value
        assert any(
            (issue.category, issue.table, issue.row, issue.field) == ("malformed", table, row_id, column)
            for issue in status.issues
        ), status
    elif finding == "checking-ack-stage":
        assert any(issue.table == "data_operations" and issue.field == "backup_receipt_json" for issue in status.issues)
        assert status.operations[0].ack == "unknown"
    elif finding in {"accepted-incarnation", "external-store"}:
        expected = "accepted_work_json" if finding == "accepted-incarnation" else "external_work_json"
        assert any(issue.table == "data_operations" and issue.field == expected for issue in status.issues)
    elif finding == "configured-workers":
        assert any(issue.table == "data_control" and issue.field == "required_workers_json" for issue in status.issues)
    elif finding in {"backward-lookup", "backward-validation"}:
        assert any(issue.table == "data_operations" and issue.field == "stage_started" for issue in status.issues)
    elif finding == "resolving":
        assert status.operations[0].commit == "not_committed"
        assert cast(product.RecoveryControl, status.control).phase == entry["context"]["phase"]
    elif finding == "receiving-direct-exit":
        assert cast(product.RecoveryControl, status.control).phase == "OPEN"
        assert status.operations[0].commit == "not_committed"
        assert cast(product.Receipt, status.operations[0].receipt).outcome == "not_applied"


def test_status_distinguishes_missing_busy_io_and_malformed(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = inspect_unchanged(world, UNKNOWN_KEY)
    assert [(issue.category, issue.table, issue.row) for issue in missing.issues] == [
        ("missing_key", "data_operation_ids", UNKNOWN_KEY)
    ]
    with closing(sqlite3.connect(world.store.db_path, isolation_level=None, timeout=STOCK_SQLITE_TIMEOUT)) as blocker:
        blocker.execute("BEGIN EXCLUSIVE")
        busy = inspect_unchanged(world)
        assert [issue.category for issue in busy.issues] == ["busy"]
    with monkeypatch.context() as patch:
        def failing_connect(**kw: object) -> NoReturn:
            _raise_io()

        patch.setattr(world.store, "_connect", failing_connect)
        unavailable = inspect_unchanged(world)
        assert [issue.category for issue in unavailable.issues] == ["io"]
    with closing(sqlite3.connect(world.store.db_path)) as writer:
        writer.execute("UPDATE data_control SET phase='bad-phase'")
        writer.commit()
    damaged = inspect_unchanged(world)
    assert [(issue.category, issue.table, issue.field) for issue in damaged.issues] == [
        ("malformed", "data_control", "phase")
    ]
    assert cast(product.RecoveryControl, damaged.control).phase is None


def _raise_io() -> NoReturn:
    raise OSError("simulated status I/O failure")


def test_status_requires_ownership_of_this_root(world: World, tmp_path: Path) -> None:
    other = cast(DataDirOwnership, DataDirOwnership.take(ownership_lock(tmp_path / "elsewhere" / "voice-workers.json")))
    try:
        with pytest.raises(product.OwnershipRequired):
            world.store.inspect_status(other)
    finally:
        other.release()


def test_status_pages_history_and_keeps_owner_export_readable(world: World) -> None:
    world.progress(world.clean, [Action("transition", "OPEN")])
    with closing(sqlite3.connect(world.store.db_path)) as db:
        for table in TABLES:
            db.execute(f'CREATE TABLE "{table}" (id INTEGER, title TEXT)')
        db.execute("INSERT INTO sessions VALUES (7, 'owner content')")
        db.commit()
    keys = sorted(world.store.issue_id(kind="export") for _ in range(53))
    with closing(sqlite3.connect(world.store.db_path)) as db:
        db.execute("UPDATE data_issued_intents SET intent_json='[' WHERE id=?", (keys[-1],))
        db.commit()

    start = inspect_unchanged(world)
    assert start.next_after
    later = inspect_unchanged(world, after=start.next_after)
    assert later.next_after is None
    observed = [record.key for status in (start, later) for record in status.operations]
    assert observed == keys
    assert any(issue.table == "data_issued_intents" and issue.row == keys[-1]
               and issue.field == "intent_json" for issue in later.issues)

    # Use the existing export allowlist without constructing its ordinary
    # format-0 opener against an isolated format-3 database.
    manager = object.__new__(DataSovereignty)
    manager.data_dir, manager.db_path = world.root, world.store.db_path
    content = cast(dict[str, Any], manager.export_snapshot()["tables"])
    assert content["sessions"] == [{"id": 7, "title": "owner content"}]
    assert set(content) == set(TABLES)


def test_status_reads_committed_wal_without_changing_guarded_files(world: World) -> None:
    with closing(sqlite3.connect(world.store.db_path, timeout=STOCK_SQLITE_TIMEOUT)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("SELECT revision FROM data_control").fetchone()
        state = world.store.transition(world.store.read(), phase="OPEN")
        assert world.store.db_path.with_name(world.store.db_path.name + "-wal").stat().st_size
        status = inspect_unchanged(world)
        assert asdict(cast(product.RecoveryControl, status.control)) == asdict(state)


@pytest.mark.parametrize("sidecars", [False, True], ids=["missing-sidecars", "existing-sidecars"])
def test_status_under_read_only_directory_and_sidecars(world: World, sidecars: bool) -> None:
    root = world.root
    writer = sqlite3.connect(world.store.db_path, timeout=STOCK_SQLITE_TIMEOUT)
    try:
        writer.execute("PRAGMA journal_mode=WAL").fetchone()
        writer.execute("SELECT revision FROM data_control").fetchone()
        world.store.transition(world.store.read(), phase="OPEN")
        if not sidecars:
            writer.close()
        paths = (root, *root.iterdir())
        modes = {path: path.stat().st_mode & 0o777 for path in paths}
        try:
            for path in paths:
                path.chmod(0o500 if path.is_dir() else 0o400)
            result = inspect_unchanged(world)
            if result.control is not None:
                assert result.control.phase == "OPEN"
                assert result.issues == ()
            else:
                assert not sidecars
                assert {issue.category for issue in result.issues} <= {"busy", "io"}
                assert result.issues
        finally:
            for path, mode in modes.items():
                path.chmod(mode)
    finally:
        writer.close()


def test_status_snapshot_allows_writer_and_races_wal_truncate(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    store = product.DataOperations(world.root, clock=lambda: 100.0)
    snap_open, release = Event(), Event()
    raw_connect = store._connect  # pyright: ignore[reportPrivateUsage]

    def paused_connection(*, readonly: bool = False) -> sqlite3.Connection:
        assert readonly
        db = raw_connect(readonly=readonly)
        selects = 0
        def pause(sql: str) -> None:
            nonlocal selects
            if sql.startswith("SELECT"):
                selects += 1
                if selects == 2:
                    snap_open.set()
                    release.wait(10)
        db.set_trace_callback(pause)
        return db

    with closing(sqlite3.connect(store.db_path, timeout=STOCK_SQLITE_TIMEOUT)) as writer:
        writer.execute("PRAGMA journal_mode=WAL").fetchone()
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("SELECT revision FROM data_control").fetchone()
        world.store.transition(world.store.read(), phase="OPEN")
        monkeypatch.setattr(store, "_connect", paused_connection)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(store.inspect_status, world.owner)
            try:
                assert snap_open.wait(10)
                start = monotonic()
                writer.execute("UPDATE data_control SET revision=revision+1")
                writer.commit()
                elapsed = monotonic() - start
                assert elapsed < WRITER_BOUND_SECONDS
                assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 1
                new_revision = writer.execute("SELECT revision FROM data_control").fetchone()[0]
                print(f"status WAL writer elapsed={elapsed:.6f}s bound={WRITER_BOUND_SECONDS:.1f}s")
            finally:
                release.set()
            result = future.result(timeout=10)
        assert cast(product.RecoveryControl, result.control).revision == new_revision - 1
        assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        monkeypatch.setattr(store, "_connect", raw_connect)
        assert cast(product.RecoveryControl, store.inspect_status(world.owner).control).revision == new_revision


def test_status_cannot_authorize_any_mutation(world: World) -> None:
    world.seed("CHECKING", kind="delete")
    status = inspect_unchanged(world, world.model.active)
    store = world.store
    store.recovery_actions = product.RecoveryActions(no_admission, no_admission, no_admission, no_admission)
    called: set[str] = set()

    def invoke(name: str, *args: Any, **kwargs: Any) -> None:
        called.add(name)
        before = guarded_files(world.root)
        refusals = (product.StateConflict, product.OwnershipRequired, TypeError, AttributeError)
        if name == "forget_details":
            # This existing entry wraps SQLite's parameter type refusal.
            with pytest.raises(product.ControlDamaged) as caught:
                getattr(store, name)(*args, **kwargs)
            assert isinstance(caught.value.__cause__, sqlite3.ProgrammingError)
        else:
            with pytest.raises(refusals):
                getattr(store, name)(*args, **kwargs)
        assert guarded_files(world.root) == before

    for value in (status, status.control):
        invoke("initialize", value, boot_id=world.model.boot)
        invoke("issue_id", kind="export", intent=value)
        invoke("issue_reservation", nonce=str(UUID(int=46)), kind="export", intent=value)
        invoke("accept_restore", value, BytesIO(), ownership=world.owner)
        invoke("abort_receiving", value, world.owner)
        invoke("recover_owner", value, world.owner)
        invoke("recover_owner", product.ResumeOperation(cast(Any, value)), world.owner)
        invoke("begin", world.model.active, kind="delete", expected=value)
        invoke("begin_checking", value)
        invoke("transition", value, phase="DRAINING")
        invoke("transaction", value, no_admission)
        invoke("record_backup_receipt", value, {})
        invoke("record_proved_unapplied", value, ownership=world.owner)
        invoke("record_recovery", value, ownership=world.owner, worker_proofs=(), external_work={})
        invoke("finish", value, outcome="complete")
        invoke("abandon_id", value)
        invoke("forget_details", value)
    public = {name for name in vars(product.DataOperations) if not name.startswith("_")}
    assert public - called == {"read", "read_operation", "lookup", "capabilities", "check_integrity", "inspect_status"}


@pytest.mark.parametrize("kind", ["restore", "delete", "erase"])
def test_healthy_operation_finishes_with_status_view_available(world: World, kind: str) -> None:
    world.seed("APPLYING", kind=kind)
    key = world.model.active
    source = world.root / "accepted-restore.json"
    if kind == "restore":
        with source.open("w") as handle:
            handle.write(json.dumps({"value": "saved owner bytes"}))
            handle.flush()
            os.fsync(handle.fileno())
        directory = os.open(world.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        assert inspect_unchanged(world, key).operations[0].ack == "absent"
    else:
        assert inspect_unchanged(world, key).operations[0].ack == "retained"

    def apply(writer: product.OwnerWriter) -> product.OperationBundle:
        value = json.loads(source.read_text())["value"] if kind == "restore" else kind
        writer.execute("INSERT INTO owner_events VALUES (?, ?, ?)", (key, value, int(kind == "restore")))
        return product.OperationBundle(external_work={}, accepted_work={}, retention={})

    committed = world.store.transaction(world.store.read(), apply)
    assert inspect_unchanged(world, key).operations[0].commit == "committed"
    world.model.epoch += int(kind == "restore")
    payload = world.recovery_payload(Action("recovery", "full"), committed)
    recovered = world.store.record_recovery(committed, ownership=world.owner, **payload)
    finished = world.store.finish(recovered, outcome="complete")
    assert finished.phase == "OPEN"
    assert world.store.lookup(key).outcome == "complete"
    assert cast(product.Receipt, inspect_unchanged(world, key).operations[0].receipt).outcome == "complete"


def test_explorer_covers_stock_status_and_damage(world: World) -> None:
    source = world.seed("CHECKING", kind="delete")
    key = world.model.active
    damage = Action("damage", json.dumps(["data_operations", "id", key, "external_work_json", "[]"]))
    corrupt = world.step(source, damage, cached=False).successor
    for action in (Action("inspect_status"), Action("inspect_status", "key"), Action("inspect_status", "key", reference="unknown")):
        assert action in world.alphabet()
        for starting in (source, corrupt):
            edge = world.step(starting, action, cached=False)
            assert edge.outcome.exception is None
            assert edge.findings == ()
            assert edge.boundaries == ()


@pytest.mark.parametrize("violation", ["write", "authority"])
def test_explorer_catches_status_mutating_or_returning_authority(world: World, monkeypatch: pytest.MonkeyPatch, violation: str) -> None:
    from dataclasses import replace

    original = world.store.inspect_status.__func__
    def unsafe(
        store: product.DataOperations, ownership: DataDirOwnership, K: str | None = None, **kwargs: Any
    ) -> product.RecoveryStatus:
        report = original(store, ownership, K, **kwargs)
        if violation == "authority":
            return replace(report, control=store.read())
        with store._transaction() as writer:  # pyright: ignore[reportPrivateUsage]
            writer.execute("UPDATE data_control SET revision=revision+1")
        return report

    monkeypatch.setattr(product.DataOperations, "inspect_status", unsafe)
    edge = world.step(world.clean, Action("inspect_status"), cached=False)
    message = ("status inspection returned mutation authority" if violation == "authority"
               else "status inspection mutated state or entered a write transaction")
    assert ("R_STATUS", message) in edge.findings


def test_history_does_not_verify_mutually_agreeing_malformed_keys(world: World) -> None:
    world.progress(world.clean, [Action("transition", "OPEN")])
    issued = world.store.issue_id(kind="export")
    with closing(sqlite3.connect(world.store.db_path)) as writer:
        writer.execute("UPDATE data_operation_ids SET id='not-a-uuid' WHERE id=?", (issued,))
        writer.execute("UPDATE data_issued_intents SET id='not-a-uuid' WHERE id=?", (issued,))
        writer.commit()

    status = inspect_unchanged(world)
    assert cast(product.RecoveryControl, status.control).phase == "OPEN"
    assert len(status.operations) == 1
    operation = status.operations[0]
    assert (operation.key, operation.receipt, operation.commit, operation.ack) == (None, None, "unknown", "unknown")
    assert {(issue.category, issue.table, issue.row, issue.field) for issue in status.issues} == {
        ("malformed", "data_operation_ids", "not-a-uuid", "id"),
        ("malformed", "data_issued_intents", "not-a-uuid", "id"),
    }


@pytest.mark.parametrize(
    ("case", "table", "field"),
    [
        ("invalid-receipt-id", "data_operation_ids", "id"),
        ("invalid-intent-id", "data_issued_intents", "id"),
        ("different-valid-id", "data_issued_intents", "id"),
        ("malformed-json", "data_issued_intents", "intent_json"),
        ("different-binding", "data_issued_intents", "intent_json"),
        ("different-installation", "data_issued_intents", "intent_json"),
        ("different-epoch", "data_issued_intents", "intent_json"),
        ("different-kind-policy", "data_issued_intents", "intent_json"),
        ("different-kind-mode", "data_issued_intents", "intent_json"),
    ],
)
def test_status_verifies_receipt_and_issued_intent_together(world: World, case: str, table: str, field: str) -> None:
    from hashlib import sha256

    world.progress(world.clean, [Action("transition", "OPEN")])
    state = world.store.read()
    intent: dict[str, object] = {
        "installation": state.installation_id, "epoch": state.active_epoch,
        "mode": "all", "policy": "export-v1",
        "table": None, "key": None, "key_column": None,
        "incarnation": None, "incarnation_column": None,
    }
    key = world.store.issue_id(kind="export", intent=intent)
    assert inspect_unchanged(world, key).operations[0].receipt == world.store.lookup(key)

    with closing(sqlite3.connect(world.store.db_path)) as db:
        if field == "id":
            moved = str(UUID(int=45)) if case == "different-valid-id" else "not-a-uuid"
            db.execute(f'UPDATE "{table}" SET id=? WHERE id=?', (moved, key))
        elif case == "malformed-json":
            db.execute("UPDATE data_issued_intents SET intent_json='[' WHERE id=?", (key,))
        elif case == "different-kind-policy":
            db.execute("UPDATE data_operation_ids SET kind='restore' WHERE id=?", (key,))
        elif case == "different-kind-mode":
            db.execute("UPDATE data_operation_ids SET kind='conversation_delete' WHERE id=?", (key,))
            intent["policy"] = "default-v1"
        else:
            field_name, value = {
                "different-binding": ("policy", "default-v1"),
                "different-installation": ("installation", str(UUID(int=45))),
                "different-epoch": ("epoch", state.active_epoch + 1),
            }[case]
            intent[field_name] = value

        if case in {"different-binding", "different-installation", "different-epoch", "different-kind-mode"}:
            encoded = json.dumps(intent, sort_keys=True, separators=(",", ":"))
            db.execute("UPDATE data_issued_intents SET intent_json=? WHERE id=?", (encoded, key))
            if case != "different-binding":
                # Keep the digest valid to exercise the independent binding checks.
                db.execute("UPDATE data_operation_ids SET binding_digest=? WHERE id=?", (sha256(encoded.encode()).hexdigest(), key))
        db.commit()

    for status in (inspect_unchanged(world, key), inspect_unchanged(world)):
        assert status.operations
        assert all((item.receipt, item.commit, item.ack) == (None, "unknown", "unknown") for item in status.operations)
    history = inspect_unchanged(world)
    issue_row = moved if case == "invalid-receipt-id" else key  # pyright: ignore[reportPossiblyUnboundVariable]
    assert ("malformed", table, issue_row, field) in {
        (issue.category, issue.table, issue.row, issue.field) for issue in history.issues
    }


def test_status_keeps_valid_receipt_after_private_intent_is_evicted(world: World) -> None:
    world.progress(world.clean, [Action("transition", "OPEN")])
    key = world.store.issue_id(kind="export")
    world.store.abandon_id(key)
    status = inspect_unchanged(world, key)
    assert status.issues == ()
    assert status.operations[0].receipt == world.store.lookup(key)
    assert cast(product.Receipt, status.operations[0].receipt).detail_expired


def test_status_withholds_consumed_receipt_if_its_present_intent_is_damaged(world: World) -> None:
    world.seed("CHECKING", kind="delete")
    key = world.model.active
    with closing(sqlite3.connect(world.store.db_path)) as db:
        db.execute("UPDATE data_issued_intents SET intent_json='[]' WHERE id=?", (key,))
        db.commit()
    status = inspect_unchanged(world, key)
    assert status.operations[0].receipt is None
    assert ("malformed", "data_issued_intents", key, "intent_json") in {
        (issue.category, issue.table, issue.row, issue.field) for issue in status.issues
    }


def test_status_verifies_an_imported_legacy_receipt_without_private_intent(tmp_path: Path) -> None:
    from tests.suites.unit.test_data_operations import BOOT, LEGACY

    legacy = DataSovereignty(tmp_path)
    legacy.store.invalidate_connections()
    (tmp_path / ".erase-pending.json").write_text(json.dumps(LEGACY))
    store = product.DataOperations(tmp_path)
    owner = cast(DataDirOwnership, DataDirOwnership.take(ownership_lock(tmp_path / "voice-workers.json")))
    try:
        state = store.initialize(owner, boot_id=BOOT)
        assert state.phase == "OTHER"
        before = guarded_files(tmp_path)
        status = store.inspect_status(owner, state.operation_id)
        assert guarded_files(tmp_path) == before
        assert status.issues == ()
        assert status.operations[0].receipt == store.lookup(cast(str, state.operation_id))
    finally:
        owner.release()


@pytest.mark.parametrize("category", ["marker_missing", "marker_unreadable", "marker_malformed"])
def test_status_identifies_format_marker_failure(world: World, category: str) -> None:
    world.seed("APPLYING", kind="delete")
    key = world.model.active
    marker = world.root / product.FORMAT_MARKER
    assert inspect_unchanged(world).issues == ()
    if category == "marker_missing":
        marker.unlink()
    elif category == "marker_unreadable":
        marker.unlink()
        marker.mkdir()
    else:
        marker.write_bytes(b"{")

    result = inspect_unchanged(world)
    assert result.format_version == 3
    assert cast(product.RecoveryControl, result.control).installation_id is None
    assert [(issue.category, issue.table, issue.field) for issue in result.issues] == [
        (category, None, None)
    ]
    assert result.issues[0].path == product.FORMAT_MARKER
    assert [(item.key, item.receipt, item.commit, item.ack) for item in result.operations] == [
        (key, None, "unknown", "unknown")
    ]


@pytest.mark.parametrize("position", ["before", "at", "after"])
def test_status_requires_restart_if_history_changes_between_pages(world: World, monkeypatch: pytest.MonkeyPatch, position: str) -> None:
    world.progress(world.clean, [Action("transition", "OPEN")])

    def issue(number: int) -> str:
        monkeypatch.setattr(product, "uuid4", lambda: UUID(int=number))
        return world.store.issue_id(kind="export")

    keys = [issue(number) for number in range(200, 304, 2)]
    first = inspect_unchanged(world)
    assert [item.key for item in first.operations] == keys[:50]
    assert first.next_after is not None
    assert [item.key for item in inspect_unchanged(world, after=first.next_after).operations] == keys[50:]

    if position == "at":
        # The key is unique. Replace its two rows in one commit so the new
        # reservation sorts exactly where the old one did.
        inserted = keys[49]
        with closing(sqlite3.connect(world.store.db_path)) as db:
            db.execute("DELETE FROM data_issued_intents WHERE id=?", (inserted,))
            db.execute("DELETE FROM data_operation_ids WHERE id=?", (inserted,))
            db.execute(
                "INSERT INTO data_operation_ids SELECT ?,installation_id,kind,consumed,outcome,committed_epoch,issued_epoch,binding_digest "
                "FROM data_operation_ids WHERE id=?", (inserted, keys[0]),
            )
            db.execute("INSERT INTO data_issued_intents SELECT ?, intent_json FROM data_issued_intents WHERE id=?", (inserted, keys[0]))
            db.execute("UPDATE data_operation_ids SET kind='restore' WHERE id=?", (inserted,))
            db.commit()
    else:
        inserted = issue(201 if position == "before" else 305)

    stale = inspect_unchanged(world, after=first.next_after)
    assert [issue.category for issue in stale.issues] == ["history_changed"]
    assert stale.operations == ()
    assert stale.next_after is None
    assert "restart_history" in stale.next_actions

    restart = inspect_unchanged(world)
    final = inspect_unchanged(world, after=restart.next_after)
    assert [item.key for page in (restart, final) for item in page.operations] == sorted(set(keys) | {inserted})
    assert cast(product.Receipt, inspect_unchanged(world, inserted).operations[0].receipt).kind == ("restore" if position == "at" else "export")
