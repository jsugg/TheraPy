from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from tests.suites.unit.test_data_operations import ownership as ownership
from tests.suites.unit.test_data_operations import (
    synthetic_proofs,
    verify_model_store,
    verify_model_workers,
)
from tests.utils.historical_source import historical_text
from therapy import data_operations as operations
from therapy.voice.workers.boot_record import DataDirOwnership


@pytest.fixture
def control(tmp_path: Path, ownership: DataDirOwnership) -> operations.DataOperations:
    def verify_backup(receipt: dict[str, object]) -> None:
        assert receipt["receipt"] == "durable-ack"
    store = operations.DataOperations(tmp_path, backup_server="backup", verify_backup=verify_backup, required_workers=("1", "2"), verify_workers=verify_model_workers, verify_recovery=verify_model_store, clock=lambda: 100.0)
    store.transition(store.initialize(ownership, boot_id=operations.uuid4().hex), phase="OPEN")
    return store


def selection(control: operations.DataOperations) -> dict[str, object]:
    with sqlite3.connect(control.db_path) as writer:
        writer.execute("CREATE TABLE selected_rows(id INTEGER PRIMARY KEY, incarnation TEXT, words TEXT)")
        writer.execute("INSERT INTO selected_rows VALUES(7,'original','selected')")
    state = control.read()
    return dict(installation=state.installation_id, epoch=state.active_epoch, table="selected_rows", key=7,
                key_column="id", incarnation="original", incarnation_column="incarnation", mode="single", policy="delete-v1")


def accepted(control: operations.DataOperations, intent: dict[str, object]) -> operations.Control:
    key = control.issue_id(kind="delete", intent=intent)
    state = control.begin(key, kind="delete", expected=control.read(), intent=intent)
    for phase in ["CHECKING", "DRAINING", "APPLYING"]:
        if phase == "DRAINING":
            state = control.record_backup_receipt(state, dict(server="backup", operation_id=key, installation=intent["installation"], binding_digest=control.read_operation(key)["binding_digest"], receipt="durable-ack"))
        if state.phase != phase:
            state = control.begin_checking(state) if phase == "CHECKING" else control.transition(state, phase=phase)
    return state


def commit_delete(control: operations.DataOperations, state: operations.Control) -> operations.Control:
    def owner_action_7(writer: operations.OwnerWriter) -> operations.OperationBundle:
        writer.execute("DELETE FROM selected_rows WHERE id=7")
        return operations.OperationBundle(external_work={'wav': {'store': 'audio', 'identity': 'generation-a', 'path': 'owned.wav', 'state': 'pending', 'class': 'executable', 'blocks_reads': True}}, accepted_work={'input-a': {'source_incarnation': 'original', 'state': 'cancelled'}}, retention={'backups': {'class': 'authorized_retention', 'state': 'retained'}})
    state = control.transaction(state, owner_action_7)
    return control.read()


def test_bound_delete_rejects_reused_id_before_owner_sql(control: operations.DataOperations) -> None:
    intent = selection(control)
    state = accepted(control, intent)
    with sqlite3.connect(control.db_path) as writer:
        writer.execute("UPDATE selected_rows SET incarnation='replacement',words='restored' WHERE id=7")
    def delete() -> None:
        def owner_action_6(writer: operations.OwnerWriter) -> operations.OperationBundle:
            writer.execute("DELETE FROM selected_rows WHERE id=7")
            return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
        control.transaction(state, owner_action_6)
    with pytest.raises(operations.StateConflict):
        delete()
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute("SELECT words FROM selected_rows WHERE id=7").fetchone() == ("restored",)


def test_known_key_with_conflicting_arguments_never_executes(control: operations.DataOperations) -> None:
    intent = selection(control)
    state = accepted(control, intent)
    other = {**intent, "incarnation":"another"}
    with pytest.raises(operations.IntentConflict):
        control.begin(cast(str, state.operation_id), kind="delete", expected=control.read(), intent=other)
    with pytest.raises(operations.AlreadyConsumed):
        control.begin(cast(str, state.operation_id), kind="delete", expected=control.read(), intent=intent)
    assert control.read() == state
    assert control.lookup(cast(str, state.operation_id)).outcome is None


def test_delete_commit_witness_survives_lost_ack_and_cannot_become_unapplied(control: operations.DataOperations, monkeypatch: pytest.MonkeyPatch) -> None:
    intent = selection(control)
    state = accepted(control, intent)
    from tests.suites.unit.test_data_operations import InjectedCrash, commit_fault
    with commit_fault(control, monkeypatch, "after"), pytest.raises(InjectedCrash):
        commit_delete(control, state)
    committed = control.read()
    fresh = operations.DataOperations(control.root)
    assert fresh.lookup(cast(str, state.operation_id)).committed_epoch == 0
    detail = fresh.read_operation(cast(str, state.operation_id))
    assert json.loads(cast(str, detail["external_work_json"]))["wav"]["identity"] == "generation-a"
    assert json.loads(cast(str, detail["accepted_work_json"])) == {"input-a":{"source_incarnation":"original", "state":"cancelled"}}
    assert committed.phase == "RELOADING"
    with pytest.raises(operations.StateConflict):
        fresh.finish(fresh.read(), outcome="not_applied")
    def owner_action_5(writer: operations.OwnerWriter) -> operations.OperationBundle:
        pass
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
    with pytest.raises(operations.StateConflict):
        fresh.transaction(state, owner_action_5)
    assert fresh.read() == committed
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM selected_rows").fetchone() == (0,)


def test_release_waits_for_exact_cleanup_and_physical_and_voice_proof(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    state = commit_delete(control, accepted(control, selection(control)))
    with pytest.raises(operations.StateConflict):
        control.finish(state, outcome="complete")
    with pytest.raises(operations.StateConflict):
        control.record_recovery(state, ownership=ownership, worker_proofs=synthetic_proofs(state), external_work={"wav":{"store":"audio", "identity":"another", "path":"owned.wav", "state":"done", "class":"executable", "blocks_reads":True}})
    state = control.read()
    work = json.loads(cast(str, control.read_operation(cast(str, state.operation_id))["external_work_json"]))
    work["wav"]["state"] = "done"
    state = control.record_recovery(state, ownership=ownership, worker_proofs=synthetic_proofs(state), external_work=work, last_failure="worker_restart", next_retry=123.0)
    assert control.capabilities() == {"text":True,"voice":True}
    state = control.record_recovery(state, ownership=ownership, worker_proofs=synthetic_proofs(state), external_work=work)
    final = control.finish(state, outcome="complete")
    assert final.phase == "OPEN"
    assert control.lookup(cast(str, state.operation_id)).outcome == "complete"
    assert control.capabilities() == {"text":True,"voice":True}


def test_backup_receipt_is_bound_and_required_before_destructive_apply(control: operations.DataOperations) -> None:
    intent = selection(control)
    key = control.issue_id(kind="delete", intent=intent)
    state = control.begin(key, kind="delete", expected=control.read(), intent=intent)
    assert state.phase == "CHECKING"
    state = control.begin_checking(state) if state.phase == "RECEIVING" else state  # pyright: ignore[reportUnnecessaryComparison]
    with pytest.raises(operations.StateConflict):
        control.transition(state, phase="DRAINING")
    with pytest.raises(operations.StateConflict):
        control.record_backup_receipt(state, dict(server="backup", operation_id=key, installation=intent["installation"], binding_digest="wrong", receipt="ack"))
    assert control.read() == state


def test_restore_can_resolve_unknown_commit_without_inventing_new_epoch(control: operations.DataOperations) -> None:
    from tests.suites.unit.test_data_operations import applying
    state = applying(control)
    resolving = control.transition(state, phase="RESOLVING")
    assert resolving.active_epoch == 0
    assert control.lookup(cast(str, state.operation_id)).committed_epoch is None
    assert resolving.attempt_id != state.attempt_id
    with pytest.raises(operations.StateConflict):
        control.finish(resolving, outcome="complete")


def test_each_operation_kind_has_a_fixed_policy() -> None:
    for kind in ["restore", "export", "delete", "erase", "maintenance", "conversation_delete", "memory_delete", "link_delete", "erase_all", "targeted_purge"]:
        policy = operations.kind_policy(kind)
        assert policy["requires_backup"] == (kind not in {"restore", "export"})
        assert policy["increments_epoch"] == (kind == "restore")


def test_checking_timeout_is_atomic_and_late_ack_cannot_revive_it(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    intent = selection(control)
    key = control.issue_id(kind="delete", intent=intent)
    state = control.begin(key, kind="delete", expected=control.read(), intent=intent)
    state = control.begin_checking(state) if state.phase == "RECEIVING" else state
    assert control.read_operation(key)["deadline"] == 130.0
    control.clock = lambda: 129.9
    with pytest.raises(operations.StateConflict):
        control.record_proved_unapplied(state, ownership=ownership)
    control.clock = lambda: 130.0
    result = control.record_proved_unapplied(state, ownership=ownership)
    assert result.phase == "OPEN"
    assert control.lookup(key).outcome == "not_applied"
    with pytest.raises(operations.StateConflict):
        control.record_backup_receipt(state, dict(server="backup", installation=intent["installation"], operation_id=key, binding_digest="old", receipt="durable-ack"))
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute("SELECT words FROM selected_rows WHERE id=7").fetchone() == ("selected",)


def test_checking_timeout_does_not_drain_an_ordinary_call(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    import fcntl
    import os
    intent = selection(control)
    state = control.begin(control.issue_id(kind="delete", intent=intent), kind="delete", expected=control.read(), intent=intent)
    state = control.begin_checking(state) if state.phase == "RECEIVING" else state
    descriptor = os.open(control.root / ".data-operation.lock", os.O_RDWR)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        control.clock = lambda: 130.0
        result = control.record_proved_unapplied(state, ownership=ownership)
        assert result.phase == "OPEN"
        assert control.lookup(cast(str, state.operation_id)).outcome == "not_applied"
        with sqlite3.connect(control.db_path) as reader:
            assert reader.execute("SELECT words FROM selected_rows WHERE id=7").fetchone() == ("selected",)
    finally:
        os.close(descriptor)




def test_unverified_backup_receipt_cannot_authorize_apply(control: operations.DataOperations) -> None:
    intent = selection(control)
    key = control.issue_id(kind="delete", intent=intent)
    state = control.begin(key, kind="delete", expected=control.read(), intent=intent)
    state = control.begin_checking(state) if state.phase == "RECEIVING" else state
    digest = control.read_operation(key)["binding_digest"]
    unverified = operations.DataOperations(control.root, backup_server="backup")
    with pytest.raises(operations.StateConflict):
        unverified.record_backup_receipt(state, dict(server="backup", installation=intent["installation"], operation_id=key, binding_digest=digest, receipt="durable-ack"))
    assert control.read() == state


def test_capabilities_need_all_configured_current_worker_proofs(tmp_path: Path, ownership: DataDirOwnership) -> None:
    required = ("slot-1", "slot-2")
    def verify_workers(state: operations.Control, proofs: tuple[dict[str, object], ...]) -> set[str]:
        for proof in proofs:
            assert proof["epoch"] == state.active_epoch
            assert proof["boot"] == state.main_boot_id
            assert cast(str, proof["incarnation"]).startswith("fresh-")
        return {cast(str, proof["slot"]) for proof in proofs}
    control = operations.DataOperations(tmp_path, required_workers=required, verify_workers=verify_workers, verify_recovery=verify_model_store, clock=lambda: 100.0)
    state = control.initialize(ownership, boot_id=operations.uuid4().hex)
    state = control.transition(state, phase="OPEN")
    from tests.suites.unit.test_data_operations import applying
    state = applying(control)
    def owner_action_4(writer: operations.OwnerWriter) -> operations.OperationBundle:
        pass
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
    state = control.transaction(state, owner_action_4)
    state = control.read()
    proof: dict[str, object] = dict(slot="slot-1", installation=state.installation_id, epoch=1, boot=state.main_boot_id, incarnation="fresh-1", protocol=1, key_digest="synthetic-key")
    with pytest.raises(operations.StateConflict):
        control.record_recovery(state, ownership=ownership, worker_proofs=(proof,), external_work={})
    assert control.capabilities() == {"text":False,"voice":False}
    state = control.read()
    control.verify_workers = None
    state = control.record_recovery(state, ownership=ownership, worker_proofs=(), external_work={})
    assert control.capabilities() == {"text":True,"voice":False}
    with pytest.raises(operations.StateConflict):
        control.finish(state, outcome="complete")
    control.verify_workers = verify_workers
    second: dict[str, object] = {**proof, "slot":"slot-2", "incarnation":"fresh-2"}
    state = control.record_recovery(state, ownership=ownership, worker_proofs=(proof,second), external_work={})
    assert control.capabilities() == {"text":True,"voice":True}
    assert control.finish(state, outcome="complete").phase == "OPEN"


def test_frozen_intent_contradiction_is_closed_before_owner_sql(control: operations.DataOperations) -> None:
    intent = selection(control)
    state = accepted(control, intent)
    with sqlite3.connect(control.db_path) as writer:
        changed = {**intent, "incarnation":"replacement"}
        writer.execute("UPDATE data_operations SET binding_json=? WHERE id=?", (json.dumps(changed),state.operation_id))
    with pytest.raises(operations.ControlDamaged):
        control.read()
    with pytest.raises(operations.ControlDamaged):
        control.lookup(cast(str, state.operation_id))




def test_old_isolated_format_requires_explicit_reconciliation(tmp_path: Path, ownership: DataDirOwnership) -> None:
    import sys
    from types import ModuleType
    source = historical_text("c9c6350e:src/therapy/data_operations.py")
    old = ModuleType("old_isolated_control")
    sys.modules[old.__name__] = old
    try:
        exec(compile(source,"c9c6350e:control","exec"),old.__dict__)
        state = old.DataOperations(tmp_path).initialize(ownership,boot_id=operations.uuid4().hex)
    finally:
        del sys.modules[old.__name__]
    with pytest.raises(operations.ControlDamaged):
        operations.DataOperations(tmp_path).initialize(ownership,boot_id=state.main_boot_id)
    with sqlite3.connect(tmp_path/"therapy-v2.db") as reader:
        assert reader.execute("SELECT installation_id FROM data_control").fetchone() == (state.installation_id,)


def test_imported_queue_has_a_scoped_reconciliation_witness(tmp_path: Path, ownership: DataDirOwnership) -> None:
    from tests.suites.unit.test_data_operations import LEGACY
    from therapy.data import DataSovereignty
    service = DataSovereignty(tmp_path)
    service.store.invalidate_connections()
    (tmp_path/".erase-pending.json").write_text(json.dumps(LEGACY))
    control = operations.DataOperations(tmp_path, required_workers=("1", "2"), verify_workers=verify_model_workers, verify_recovery=verify_model_store, clock=lambda: 100.0)
    state = control.initialize(ownership,boot_id=operations.uuid4().hex)
    def owner_action_3(writer: operations.OwnerWriter) -> operations.OperationBundle:
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={})
    state = control.transaction(state, owner_action_3)
    assert state.phase == "RELOADING"
    assert control.lookup(cast(str, state.operation_id)).committed_epoch == 0
    assert json.loads(cast(str, control.read_operation(cast(str, state.operation_id))["plan_json"])) == LEGACY
    state = control.record_recovery(state,ownership=ownership,worker_proofs=synthetic_proofs(state),external_work={})
    assert control.finish(state,outcome="complete").phase == "OPEN"


def test_recovery_cannot_claim_physical_completion_while_a_writer_holds_the_inode(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    import fcntl
    import os
    state = commit_delete(control, accepted(control, selection(control)))
    descriptor = os.open(control.root / ".data-operation.lock", os.O_RDWR)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            control.record_recovery(state, ownership=ownership, worker_proofs=synthetic_proofs(state), external_work=json.loads(cast(str, control.read_operation(cast(str, state.operation_id))["external_work_json"])))
        assert control.read() == replace(state, revision=state.revision + 1)
        assert control.capabilities() == {"text":False,"voice":False}
        assert control.lookup(cast(str, state.operation_id)).outcome is None
    finally:
        os.close(descriptor)


def test_backup_server_identity_is_frozen_with_the_intent(control: operations.DataOperations) -> None:
    intent = selection(control)
    key = control.issue_id(kind="delete",intent=intent)
    state = control.begin(key,kind="delete",expected=control.read(),intent=intent)
    state = control.begin_checking(state) if state.phase == "RECEIVING" else state
    changed = operations.DataOperations(control.root,backup_server="another-backup",verify_backup=lambda receipt: None)
    receipt = dict(server="another-backup",installation=intent["installation"],operation_id=key,binding_digest=control.read_operation(key)["binding_digest"],receipt="durable-ack")
    with pytest.raises(operations.StateConflict):
        changed.record_backup_receipt(state,receipt)
    assert control.read() == state


def test_new_boot_cannot_reuse_previous_recovery_capabilities(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    state = commit_delete(control,accepted(control,selection(control)))
    work = json.loads(cast(str, control.read_operation(cast(str, state.operation_id))["external_work_json"]))
    work["wav"]["state"] = "done"
    state = control.record_recovery(state,ownership=ownership,worker_proofs=synthetic_proofs(state),external_work=work)
    assert control.capabilities() == {"text":True,"voice":True}
    restarted = control.initialize(ownership,boot_id=operations.uuid4().hex)
    assert restarted.main_boot_id != state.main_boot_id
    assert restarted.attempt_id != state.attempt_id
    assert control.lookup(cast(str, state.operation_id)).committed_epoch == 0
    assert control.capabilities() == {"text":False,"voice":False}
    with pytest.raises(operations.StateConflict):
        control.finish(state,outcome="complete")




def test_unapplied_timeout_does_not_invent_unrelated_worker_readiness(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    before = control.capabilities()
    state = control.begin(control.issue_id(),kind="export",expected=control.read())
    state = control.begin_checking(state) if state.phase == "RECEIVING" else state
    control.clock = lambda: 130.0
    control.record_proved_unapplied(state,ownership=ownership)
    assert control.capabilities() == before


@pytest.mark.parametrize("retained_class", ["authorized_retention","non_actionable_partial"])
def test_retention_outcome_survives_detail_expiry(control: operations.DataOperations, ownership: DataDirOwnership, retained_class: str) -> None:
    state = accepted(control,selection(control))
    def owner_action_2(writer: operations.OwnerWriter) -> operations.OperationBundle:
        writer.execute("DELETE FROM selected_rows WHERE id=7")
        return operations.OperationBundle(external_work={}, accepted_work={}, retention={'saved_backend': {'class': retained_class, 'state': 'retained'}})
    state = control.transaction(state, owner_action_2)
    state = control.record_recovery(state,ownership=ownership,worker_proofs=synthetic_proofs(state),external_work={})
    control.finish(state,outcome="complete")
    outcome = "partial" if retained_class == "non_actionable_partial" else "complete"
    assert control.lookup(cast(str, state.operation_id)).outcome == outcome
    control.forget_details(cast(str, state.operation_id))
    assert control.lookup(cast(str, state.operation_id)).outcome == outcome
    assert control.lookup(cast(str, state.operation_id)).detail_expired


def test_safe_text_recovery_does_not_discard_executable_cleanup_debt(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    state = accepted(control,selection(control))
    work: dict[str, object] = {"owned_file":{"class":"executable","identity":"inode-a","store":"audio","path":"owned.wav","state":"pending","blocks_reads":False}}
    def owner_action_1(writer: operations.OwnerWriter) -> operations.OperationBundle:
        writer.execute("DELETE FROM selected_rows WHERE id=7")
        return operations.OperationBundle(external_work=work, accepted_work={}, retention={})
    state = control.transaction(state, owner_action_1)
    state = control.record_recovery(state,ownership=ownership,worker_proofs=synthetic_proofs(state),external_work=work)
    assert control.capabilities()["text"] is True
    with pytest.raises(operations.StateConflict):
        control.finish(state,outcome="complete")
    assert control.read().operation_id == state.operation_id
    assert json.loads(cast(str, control.read_operation(cast(str, state.operation_id))["external_work_json"])) == work


def test_new_boot_requires_every_newly_configured_slot(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    state = commit_delete(control,accepted(control,selection(control)))
    work = json.loads(cast(str, control.read_operation(cast(str, state.operation_id))["external_work_json"]))
    work["wav"]["state"] = "done"
    state = control.record_recovery(state,ownership=ownership,worker_proofs=synthetic_proofs(state),external_work=work)
    assert control.capabilities()["voice"] is True
    changed = operations.DataOperations(control.root,required_workers=("new-slot",), verify_recovery=verify_model_store, clock=lambda: 100.0)
    state = changed.initialize(ownership,boot_id=operations.uuid4().hex)
    state = changed.record_recovery(state,ownership=ownership,worker_proofs=(),external_work=work)
    assert changed.capabilities() == {"text":True,"voice":False}
    assert changed.lookup(cast(str, state.operation_id)).committed_epoch == 0
    assert changed.verify_backup is None


def test_text_readiness_needs_a_store_verifier_not_only_sqlite_integrity(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    state = commit_delete(control,accepted(control,selection(control)))
    work = json.loads(cast(str, control.read_operation(cast(str, state.operation_id))["external_work_json"]))
    work["wav"]["state"] = "done"
    unverified = operations.DataOperations(control.root)
    state = unverified.record_recovery(state,ownership=ownership,worker_proofs=(),external_work=work)
    assert unverified.capabilities() == {"text":False,"voice":False}
    with pytest.raises(operations.StateConflict):
        unverified.finish(state,outcome="complete")


def test_store_verifier_cannot_return_a_readiness_boolean(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    state = commit_delete(control,accepted(control,selection(control)))
    work = json.loads(cast(str, control.read_operation(cast(str, state.operation_id))["external_work_json"]))
    work["wav"]["state"] = "done"
    def boolean_verifier(reader: sqlite3.Connection, expected: operations.Control, remaining: dict[str, object]) -> bool:
        return True
    control.verify_recovery = boolean_verifier  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(operations.StateConflict):
        control.record_recovery(state,ownership=ownership,worker_proofs=synthetic_proofs(state),external_work=work)
    assert control.read() == replace(state, revision=state.revision + 1)
    assert control.capabilities() == {"text":False,"voice":False}


def test_store_evidence_is_checked_on_a_readonly_current_snapshot(control: operations.DataOperations, ownership: DataDirOwnership) -> None:
    state = commit_delete(control,accepted(control,selection(control)))
    work = json.loads(cast(str, control.read_operation(cast(str, state.operation_id))["external_work_json"]))
    work["wav"]["state"] = "done"
    observed: list[int] = []
    def checked(reader: sqlite3.Connection, expected: operations.Control, remaining: dict[str, object]) -> None:
        assert expected == replace(state, revision=state.revision + 1)
        assert remaining == work
        assert reader.execute("SELECT COUNT(*) FROM selected_rows").fetchone()[0] == 0
        with pytest.raises(sqlite3.OperationalError,match="readonly"):
            reader.execute("INSERT INTO selected_rows VALUES(8,'invented','not allowed')")
        observed.append(expected.active_epoch)
    control.verify_recovery = checked
    control.record_recovery(state,ownership=ownership,worker_proofs=synthetic_proofs(state),external_work=work)
    assert observed == [0]
    assert control.capabilities() == {"text":True,"voice":True}








@pytest.mark.parametrize("missing_identity", ["numeric_id_only","blank_incarnation"])
def test_selected_intent_cannot_substitute_a_number_or_blank_for_incarnation(control: operations.DataOperations, missing_identity: str) -> None:
    intent = selection(control)
    if missing_identity == "numeric_id_only":
        intent = {**intent,"incarnation_column":"id","incarnation":7}
    else:
        intent = {**intent,"incarnation":""}
    with pytest.raises(operations.IntentConflict):
        control.issue_id(kind="delete",intent=intent)
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM data_operation_ids").fetchone() == (0,)
        assert reader.execute("SELECT words FROM selected_rows WHERE id=7").fetchone() == ("selected",)
