from __future__ import annotations

import json
import os
import sqlite3
import stat
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from io import BytesIO
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Event
from pathlib import Path
from typing import Any, NoReturn, cast
from uuid import UUID, uuid4, uuid5

import pytest

from tests.suites.unit import test_data_operation_receive_recovery as rig
from tests.utils import disk_bytes
from therapy import data_operations as ops
from therapy.data import DataSovereignty
from therapy.voice.workers.boot_record import DataDirOwnership

archive = rig.archive
root = rig.root


# Finding 1


def stored_attempt(state: ops.Control) -> str:
    fields = (
        state.installation_id, state.operation_id, state.active_epoch,
        state.main_boot_id, state.revision, state.phase,
    )
    name = "accepted-restore-v1:" + json.dumps(fields, separators=(",", ":"))
    return str(uuid5(UUID(state.installation_id), name))


@pytest.mark.parametrize("phase", ["CHECKING", "DRAINING", "RESOLVING"])
@pytest.mark.parametrize("source", [True, False], ids=["source", "missing"])
@pytest.mark.parametrize("adapter", [True, False], ids=["adapter", "bare"])
def test_accepted_restore_disposition_survives_boot_without_adapter(
    root: Path, archive: tuple[DataSovereignty, bytes], phase: str, source: bool, adapter: bool
) -> None:
    with rig.enrolled(root, archive) as (store, owner, now):
        state = rig.accept(store, rig.begin(store), owner, archive[1])
        if phase != "CHECKING":
            state = rig.resume(store, state, owner)
        if phase == "RESOLVING":
            with rig.busy_lease(root):
                now[0] = cast(float, rig.detail(store, state)["deadline"])
                state = rig.resume(store, state, owner)
        assert state.phase == phase
        if not source:
            rig.source_path(root, state.operation_id).unlink()

        restarted = rig.configure(root, now, archive[0]) if adapter else ops.DataOperations(root, clock=lambda: now[0])
        state = restarted.initialize(owner, boot_id=str(uuid4()))
        attempted: list[bool] = []

        def generic(writer: ops.OwnerWriter) -> ops.OperationBundle:
            attempted.append(True)
            writer.execute("UPDATE owner_probe SET calls=calls+1")
            return ops.OperationBundle(external_work={}, accepted_work={}, retention={})

        with rig.busy_lease(root):
            with pytest.raises(ops.StateConflict):
                restarted.transition(state, phase="APPLYING")
            with pytest.raises(ops.StateConflict):
                restarted.transaction(state, generic)
        assert attempted == []
        assert state.attempt_id == stored_attempt(state)
        assert rig.owner_effect(restarted) == ("old", 0)

        if not source:
            with pytest.raises(ops.SourceUnavailable, match="source_unavailable"):
                rig.resume(restarted, state, owner)
            assert restarted.read() == state
            assert restarted.lookup(cast(str, state.operation_id)).committed_epoch is None
        elif phase == "CHECKING":
            draining = rig.resume(restarted, state, owner)
            assert draining.phase == "DRAINING"
            assert draining.attempt_id == stored_attempt(draining)
        elif adapter:
            assert rig.resume(restarted, state, owner).phase == "OPEN"
            assert rig.owner_effect(restarted)[1] == 1
        else:
            with pytest.raises(ops.StateConflict, match="provider"):
                rig.resume(restarted, state, owner)
            assert restarted.read() == state


def test_review_missing_accepted_archive_and_adapter_cannot_apply_under_held_lease(root: Path, archive: tuple[DataSovereignty, bytes]) -> None:
    with rig.enrolled(root, archive) as (store, owner, now):
        state = rig.resume(store, rig.accept(store, rig.begin(store), owner, archive[1]), owner)
        rig.source_path(root, state.operation_id).unlink()
        restarted = ops.DataOperations(root, clock=lambda: now[0])
        recovered = restarted.initialize(owner, boot_id=str(uuid4()))
        with pytest.raises(ops.SourceUnavailable, match="source_unavailable"):
            rig.resume(restarted, recovered, owner)
        with rig.busy_lease(root):
            with pytest.raises(ops.StateConflict, match="accepted restore"):
                restarted.transition(recovered, phase="APPLYING")
            with pytest.raises(ops.SourceUnavailable, match="source_unavailable"):
                rig.resume(restarted, recovered, owner)
        assert restarted.read() == recovered
        assert restarted.lookup(cast(str, recovered.operation_id)).committed_epoch is None
        assert rig.owner_effect(restarted) == ("old", 0)


@pytest.mark.parametrize("phase", ["CHECKING", "DRAINING", "RESOLVING"])
@pytest.mark.parametrize("source", [True, False], ids=["precommit-file", "missing"])
@pytest.mark.parametrize("adapter", [True, False], ids=["adapter", "bare"])
def test_unrelated_version_five_restore_attempt_is_damage(
    root: Path, archive: tuple[DataSovereignty, bytes], phase: str, source: bool, adapter: bool
) -> None:
    with rig.enrolled(root, archive) as (store, _, now):
        state = store.begin_checking(rig.begin(store))
        if phase in {"DRAINING", "RESOLVING"}:
            state = store.transition(state, phase="DRAINING")
        if phase == "RESOLVING":
            state = store.transition(state, phase="RESOLVING")
        if source:
            rig.source_path(root, state.operation_id).write_bytes(archive[1])
        with closing(sqlite3.connect(store.db_path)) as writer, writer:
            writer.execute("UPDATE data_operations SET attempt_id=?", (str(uuid5(UUID(state.operation_id), "wrong")),))
        restarted = rig.configure(root, now, archive[0]) if adapter else ops.DataOperations(root, clock=lambda: now[0])
        with pytest.raises(ops.ControlDamaged):
            restarted.read()
        assert rig.owner_effect(restarted) == ("old", 0)


@pytest.mark.parametrize("phase", ["CHECKING", "DRAINING", "RESOLVING"])
@pytest.mark.parametrize("source", [True, False], ids=["precommit-file", "missing"])
@pytest.mark.parametrize("adapter", [True, False], ids=["adapter", "bare"])
def test_legacy_uuid4_requires_no_uncommitted_acceptance_artifact(
    root: Path, archive: tuple[DataSovereignty, bytes], phase: str, source: bool, adapter: bool
) -> None:
    with rig.enrolled(root, archive) as (store, owner, now):
        state = store.begin_checking(rig.begin(store))
        if phase in {"DRAINING", "RESOLVING"}:
            state = store.transition(state, phase="DRAINING")
        if phase == "RESOLVING":
            state = store.transition(state, phase="RESOLVING")
        if source:
            rig.source_path(root, state.operation_id).write_bytes(archive[1])
        restarted = rig.configure(root, now, archive[0]) if adapter else ops.DataOperations(root, clock=lambda: now[0])
        if source:
            with pytest.raises(ops.ControlDamaged):
                restarted.read()
            assert rig.owner_effect(restarted) == ("old", 0)
            return
        assert UUID(restarted.read().attempt_id).version == 4
        with pytest.raises(ops.SourceUnavailable, match="source_unavailable"):
            rig.resume(restarted, state, owner)
        assert restarted.read() == state
        assert rig.owner_effect(restarted) == ("old", 0)
        if phase == "DRAINING":
            applying = restarted.transition(state, phase="APPLYING")
            assert UUID(applying.attempt_id).version == 4

            def legacy_apply(writer: ops.OwnerWriter) -> ops.OperationBundle:
                writer.execute("UPDATE owner_probe SET calls=calls+1")
                return ops.OperationBundle(external_work={}, accepted_work={}, retention={})

            assert restarted.transaction(applying, legacy_apply).phase == "RELOADING"
            assert rig.owner_effect(restarted)[1] == 1


@contextmanager
def fresh_owner(root: Path) -> Generator[DataDirOwnership]:
    owner = rig.owner_at(root)
    try:
        yield owner
    finally:
        owner.release()


@pytest.mark.parametrize("artifact", ["published", "fixed-stage", "unique-stage"])
@pytest.mark.parametrize("restart", [False, True], ids=["adapter", "bare-restart"])
def test_review_uuid4_downgrade_with_acceptance_artifact_refuses_apply(
    root: Path, archive: tuple[DataSovereignty, bytes], artifact: str, restart: bool
) -> None:
    with rig.enrolled(root, archive) as (store, owner, now):
        state = rig.resume(store, rig.accept(store, rig.begin(store), owner, archive[1]), owner)
        assert state.attempt_id == stored_attempt(state)
        installed = rig.source_path(root, state.operation_id)
        assert installed.read_bytes() == archive[1]
        witness = {
            "published": installed,
            "fixed-stage": rig.partial_path(root, state.operation_id),
            "unique-stage": root / f".restore-{state.operation_id}-{uuid4()}.part",
        }[artifact]
        if witness != installed:
            installed.rename(witness)
        replacement = str(uuid4())
        with closing(sqlite3.connect(store.db_path)) as writer, writer:
            writer.execute("UPDATE data_operations SET attempt_id=? WHERE id=?", (replacement, state.operation_id))
        state = replace(state, attempt_id=replacement)
        before = store.db_path.read_bytes()
        calls: list[bool] = []

        def generic(writer: ops.OwnerWriter) -> ops.OperationBundle:
            calls.append(True)
            writer.execute("UPDATE owner_probe SET value='generic', calls=calls+1")
            return ops.OperationBundle(external_work={}, accepted_work={}, retention={})

        if restart:
            owner.release()
            store = ops.DataOperations(root, clock=lambda: now[0])

        with fresh_owner(root) if restart else nullcontext(owner) as elected:
            if restart:
                with pytest.raises(ops.ControlDamaged, match="acceptance artifacts"):
                    store.initialize(elected, boot_id=str(uuid4()))
            with rig.busy_lease(root):
                with pytest.raises(ops.ControlDamaged, match="acceptance artifacts"):
                    store.transition(state, phase="APPLYING")
                with pytest.raises(ops.ControlDamaged, match="acceptance artifacts"):
                    store.transaction(state, generic)
                with pytest.raises(ops.ControlDamaged, match="acceptance artifacts"):
                    rig.resume(store, state, elected)
        assert calls == []
        assert store.db_path.read_bytes() == before
        assert witness.read_bytes() == archive[1]
        assert rig.owner_effect(store) == ("old", 0)
        with closing(sqlite3.connect(store.db_path)) as reader:
            assert reader.execute(
                "SELECT committed_epoch,outcome FROM data_operation_ids WHERE id=?", (state.operation_id,)
            ).fetchone() == (None, None)


def test_committed_restore_can_resolve_with_retained_archive_and_ordinary_attempt(root: Path, archive: tuple[DataSovereignty, bytes]) -> None:
    class InterruptSettlement(Exception):
        pass

    def stop_settlement() -> NoReturn:
        raise InterruptSettlement

    with rig.enrolled(root, archive, settle_hook=stop_settlement) as (store, owner, now):
        state = rig.resume(store, rig.accept(store, rig.begin(store), owner, archive[1]), owner)
        with pytest.raises(InterruptSettlement):
            rig.resume(store, state, owner)
        committed = store.read()
        assert committed.phase == "RELOADING"
        retrying = store.transition(committed, phase="RETRYING")
        resolving = store.transition(retrying, phase="RESOLVING")
        assert UUID(resolving.attempt_id).version == 4
        assert rig.source_path(root, state.operation_id).read_bytes() == archive[1]
        assert store.lookup(cast(str, state.operation_id)).committed_epoch == 1

        restarted = rig.configure(root, now, archive[0])
        assert rig.resume(restarted, resolving, owner).phase == "OPEN"
        assert rig.owner_effect(restarted)[1] == 1


# Finding 2


@pytest.mark.parametrize("payload", ["null", "{}", "[]", '"text"', "7", "missing-field"])
def test_review_recovery_requires_exact_stored_private_intent_object(root: Path, archive: tuple[DataSovereignty, bytes], payload: str) -> None:
    with rig.enrolled(root, archive) as (store, owner, _):
        state = rig.accepted_erase(store)
        with closing(sqlite3.connect(store.db_path)) as writer, writer:
            if payload == "missing-field":
                intent = json.loads(writer.execute("SELECT intent_json FROM data_issued_intents").fetchone()[0])
                del intent["table"]
                payload = json.dumps(intent)
            writer.execute("UPDATE data_issued_intents SET intent_json=?", (payload,))
        receipt = store.lookup(cast(str, state.operation_id))
        with pytest.raises(ops.ControlDamaged):
            rig.resume(store, state, owner)
        assert rig.owner_effect(store) == ("old", 0)
        assert store.lookup(cast(str, state.operation_id)) == receipt
        assert store.read() == state


# Finding 3


def test_review_failed_parent_sync_cannot_be_promoted_by_legacy_checking(
    root: Path, archive: tuple[DataSovereignty, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    with rig.enrolled(root, archive) as (store, owner, _):
        state = rig.begin(store)
        original = os.fsync

        def sync(fd: int) -> None:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError("fixture directory sync failed")
            original(fd)

        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", sync)
            with pytest.raises(OSError, match="fixture directory sync failed"):
                rig.accept(store, state, owner, archive[1])
        assert store.read() == state
        with pytest.raises(ops.StateConflict):
            store.begin_checking(state)
        assert store.read() == state
        assert store.lookup(cast(str, state.operation_id)).committed_epoch is None
        assert rig.owner_effect(store) == ("old", 0)
        assert rig.abort(store, state, owner).phase == "OPEN"
        assert not rig.source_path(root, state.operation_id).exists()


# Finding 4


def test_review_elected_initialize_busy_uses_typed_storage_outcome(root: Path, archive: tuple[DataSovereignty, bytes]) -> None:
    with rig.enrolled(root, archive) as (store, owner, _):
        receiving = rig.begin(store)
        with closing(sqlite3.connect(store.db_path, isolation_level=None)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            with pytest.raises(ops.StorageUnavailable, match="busy"):
                store.initialize(owner, boot_id=str(uuid4()))
        assert store.read() == receiving


@pytest.mark.parametrize("entry", ["accept", "abort", "recover", "initialize", "timeout"])
@pytest.mark.parametrize("point", ["connect", "commit"])
def test_elected_storage_boundary_covers_setup_and_commit(root: Path, archive: tuple[DataSovereignty, bytes], entry: str, point: str) -> None:
    with rig.enrolled(root, archive) as (store, owner, now):
        receiving = rig.begin(store, "delete" if entry == "timeout" else "restore")
        state = rig.accept(store, receiving, owner, archive[1]) if entry == "recover" else receiving
        now[0] = 130.0
        before = store.db_path.read_bytes()
        calls: dict[str, Callable[[], object]] = {
            "accept": lambda: rig.accept(store, state, owner, archive[1]),
            "abort": lambda: rig.abort(store, state, owner),
            "recover": lambda: rig.resume(store, state, owner),
            "initialize": lambda: store.initialize(owner, boot_id=str(uuid4())),
            "timeout": lambda: store.record_proved_unapplied(state, ownership=owner),
        }
        if point == "connect":
            connect = store._connect  # pyright: ignore[reportPrivateUsage]

            def setup(*, readonly: bool = False) -> sqlite3.Connection:
                if not readonly:
                    with closing(sqlite3.connect(store.db_path, timeout=0.1, isolation_level=None)) as blocked:
                        blocked.execute("BEGIN IMMEDIATE")
                return connect(readonly=readonly)

            store._connect = setup  # pyright: ignore[reportPrivateUsage]

        with closing(sqlite3.connect(store.db_path, isolation_level=None)) as holder:
            if point == "connect":
                holder.execute("BEGIN IMMEDIATE")
            else:
                holder.execute("BEGIN")
                holder.execute("SELECT * FROM data_control").fetchall()
            with pytest.raises(ops.StorageUnavailable, match="busy"):
                calls[entry]()
        assert store.db_path.read_bytes() == before
        assert store.read() == state


@pytest.mark.parametrize("entry", ["begin_checking", "transition", "transaction", "record_recovery", "finish"])
@pytest.mark.parametrize("point", ["begin", "connect", "commit"])
def test_changed_storage_boundary_uses_stock_timeout(
    root: Path, archive: tuple[DataSovereignty, bytes], entry: str, point: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with rig.enrolled(root, archive) as (store, owner, _):
        state = rig.begin(store)

        def action(writer: ops.OwnerWriter) -> ops.OperationBundle:
            writer.execute("UPDATE owner_probe SET calls=calls+1")
            return ops.OperationBundle(external_work={}, accepted_work={}, retention={})

        if entry != "begin_checking":
            state = store.begin_checking(state)
        if entry in {"transaction", "record_recovery", "finish"}:
            state = store.transition(state, phase="DRAINING")
            state = store.transition(state, phase="APPLYING")
        if entry in {"record_recovery", "finish"}:
            state = store.transaction(state, action)
        if entry == "finish":
            state = store.record_recovery(state, ownership=owner, worker_proofs=rig.proofs(state), external_work={})
        calls: dict[str, Callable[[], object]] = {
            "begin_checking": lambda: store.begin_checking(state),
            "transition": lambda: store.transition(state, phase="DRAINING"),
            "transaction": lambda: store.transaction(state, action),
            "record_recovery": lambda: store.record_recovery(
                state, ownership=owner, worker_proofs=rig.proofs(state), external_work={},
            ),
            "finish": lambda: store.finish(state, outcome="complete"),
        }
        connect = store._connect  # pyright: ignore[reportPrivateUsage]
        with closing(connect()) as holder:
            assert holder.execute("PRAGMA busy_timeout").fetchone()[0] == 100
            if point == "connect":
                def setup(*, readonly: bool = False) -> sqlite3.Connection:
                    if not readonly:
                        with closing(connect()) as blocked:
                            blocked.execute("BEGIN IMMEDIATE")
                    return connect(readonly=readonly)

                monkeypatch.setattr(store, "_connect", setup)
            before = disk_bytes.read_bytes(store.db_path)
            if point == "commit":
                holder.execute("BEGIN")
                holder.execute("SELECT * FROM data_control").fetchone()
            else:
                holder.execute("BEGIN IMMEDIATE")
            with pytest.raises(ops.StorageUnavailable, match="busy") as refusal:
                calls[entry]()
            assert cast(sqlite3.Error, refusal.value.__cause__).sqlite_errorcode == sqlite3.SQLITE_BUSY
        assert store.db_path.read_bytes() == before
        assert store.read() == state


# Finding 5


def test_review_first_free_observer_after_drain_expiry_publishes_resolving(root: Path, archive: tuple[DataSovereignty, bytes]) -> None:
    with rig.enrolled(root, archive) as (store, owner, now):
        draining = rig.resume(store, rig.accept(store, rig.begin(store), owner, archive[1]), owner)
        with rig.busy_lease(root):
            now[0] = 399
            with pytest.raises(BlockingIOError):
                rig.resume(store, draining, owner)
            now[0] = 401
        resolving = rig.resume(store, draining, owner)
        assert resolving.phase == "RESOLVING"
        assert rig.detail(store, resolving)["deadline"] is None
        assert rig.owner_effect(store) == ("old", 0)
        assert store.lookup(cast(str, resolving.operation_id)).committed_epoch is None
        assert rig.resume(store, resolving, owner).phase == "OPEN"
        assert rig.owner_effect(store)[1] == 1


# Finding 6


class SuspendedInput(BytesIO):
    def __init__(self, data: bytes, reply: Connection[Any, Any], gate: Event) -> None:
        super().__init__(data)
        self.reply = reply
        self.gate = gate

    def read(self, size: int | None = -1) -> bytes:
        if self.tell() == 0:
            self.reply.send("upload-stalled")
            assert self.gate.wait(rig.WAIT)
        return super().read(size)


def upload_while_aborted(
    store: ops.DataOperations,
    state: ops.Control,
    owner: DataDirOwnership,
    archive: bytes,
    gate: Event,
    reply: Connection[Any, Any],
) -> None:
    try:
        store.accept_restore(state, SuspendedInput(archive, reply, gate), ownership=owner)
    except ops.StateConflict:
        reply.send("stale")


def test_review_stalled_private_staging_does_not_hold_writer_or_survive_abort(root: Path, archive: tuple[DataSovereignty, bytes]) -> None:
    with rig.enrolled(root, archive) as (store, owner, _):
        state = rig.begin(store)
        gate = rig.PROCESS.Event()
        with rig.process(upload_while_aborted, store, state, owner, archive[1], gate) as (child, pipe):
            assert rig.message(pipe) == "upload-stalled"
            try:
                other = store.issue_id()
                assert rig.abort(store, state, owner).phase == "OPEN"
            finally:
                gate.set()
            assert rig.message(pipe) == "stale"
            rig.finish_process(child)
        assert store.lookup(other).kind is None
        assert not list(root.glob(f".restore-{state.operation_id}*"))
        rig.assert_released(store, state)
