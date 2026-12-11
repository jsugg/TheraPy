from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

import pytest

from tests.suites.unit.test_data_operations import BOOT, commit_fault
from tests.suites.unit.test_data_operations import (
    legacy_owner_layout as legacy_owner_layout,
)
from tests.suites.unit.test_data_operations import ownership as ownership
from tests.suites.unit.test_restore_recovery_contract import Archive
from tests.suites.unit.test_restore_recovery_contract import archive as archive
from tests.suites.unit.test_restore_recovery_contract import (
    isolated_operations as isolated_operations,
)
from tests.suites.unit.test_restore_recovery_contract import served as served
from tests.utils.historical_source import historical_text
from therapy import data_operations as m
from therapy.voice.workers.boot_record import DataDirOwnership

if TYPE_CHECKING:
    from therapy.data import DataSovereignty


@pytest.fixture
def store(tmp_path: Path, ownership: DataDirOwnership) -> m.DataOperations:
    s = m.DataOperations(tmp_path, backup_server="backup", verify_backup=lambda r: None,
                         required_workers=("1", "2"), verify_workers=lambda c, p: cast(set[str], {x["slot"] for x in p}),
                         verify_recovery=lambda r, c, w: None)
    s.transition(s.initialize(ownership, boot_id=BOOT), phase="OPEN")
    with sqlite3.connect(s.db_path) as w:
        w.execute("CREATE TABLE owner_probe(id INTEGER PRIMARY KEY, incarnation TEXT, value TEXT)")
        w.execute("INSERT INTO owner_probe VALUES(7,'original','kept')")
    return s


def enter(s: m.DataOperations, kind: str = "delete") -> m.Control:
    st = s.read()
    intent: dict[str, object] = dict(installation=st.installation_id, epoch=st.active_epoch, table="owner_probe", key=7,
                  key_column="id", incarnation="original", incarnation_column="incarnation", mode="single", policy="default-v1")
    return s.begin(s.issue_id(kind=kind, intent=intent), kind=kind, expected=st, intent=intent)


def checking(s: m.DataOperations, kind: str = "delete") -> m.Control:
    st = enter(s, kind)
    if st.phase == "CHECKING":
        return st
    if hasattr(s, "begin_checking"):
        return s.begin_checking(st)
    return s.transition(st, phase="CHECKING")


def ack(s: m.DataOperations, st: m.Control) -> dict[str, object]:
    return dict(server="backup", installation=st.installation_id, operation_id=st.operation_id,
                binding_digest=s.lookup(cast(str, st.operation_id)).binding_digest, receipt="durable")


def applying(s: m.DataOperations, kind: str = "delete") -> m.Control:
    st = checking(s, kind)
    if m.kind_policy(kind)["requires_backup"]:
        st = s.record_backup_receipt(st, ack(s, st))
    if st.phase == "CHECKING":
        st = s.transition(st, phase="DRAINING")
    return s.transition(st, phase="APPLYING")


def bundle(external_work: Mapping[str, object], accepted_work: Mapping[str, object], retention: Mapping[str, object]) -> object:
    if hasattr(m, "OperationBundle"):
        return m.OperationBundle(external_work, accepted_work, retention)
    from types import SimpleNamespace
    return SimpleNamespace(external_work=external_work, accepted_work=accepted_work, retention=retention)


def invoke(s: m.DataOperations, st: m.Control, action: Callable[[m.OwnerWriter], Any]) -> m.Control:
    if not hasattr(s, "record_operation_commit"):
        return s.transaction(st, action)
    with cast(Any, s).transaction() as writer:
        cast(Any, s).validate_intent(writer, st)
        result = action(writer)
        fields = {name: getattr(result, name, {}) for name in ("external_work", "accepted_work", "retention")}
        if hasattr(result, "close"):
            result.close()
        if st.kind == "restore":
            cast(Any, s).record_restore_commit(writer, st)
        else:
            cast(Any, s).record_operation_commit(writer, st, **fields)
    return s.read()


def operation(s: m.DataOperations, st: m.Control, action: Callable[[m.OwnerWriter], object], **options: Any) -> m.Control:
    options = {"external_work": {}, "accepted_work": {}, "retention": {}, **options}
    def owned(writer: m.OwnerWriter) -> object:
        action(writer)
        return bundle(**options)
    return invoke(s, st, owned)


def commit(s: m.DataOperations, st: m.Control, **options: Any) -> m.Control:
    def owner_action_7(w: m.OwnerWriter) -> None:
        w.execute("UPDATE owner_probe SET value='after'")
    operation(s, st, owner_action_7, **options)
    return s.read()


def proofs(st: m.Control) -> tuple[dict[str, object], ...]:
    return tuple(dict(slot=slot, installation=st.installation_id, epoch=st.active_epoch,
                      boot=st.main_boot_id, incarnation=f"fresh-{slot}", protocol=1, key_digest="restored") for slot in ("1", "2"))


def recover(s: m.DataOperations, st: m.Control, ownership: DataDirOwnership) -> m.Control:
    return s.record_recovery(st, ownership=ownership, worker_proofs=proofs(st), external_work={})


def rows(s: m.DataOperations) -> list[Any]:
    with sqlite3.connect(s.db_path) as r:
        return r.execute("SELECT value FROM owner_probe").fetchall()


def damage(s: m.DataOperations, sql: str, parameters: tuple[object, ...] = ()) -> None:
    with sqlite3.connect(s.db_path) as w:
        w.execute(sql, parameters)


@pytest.mark.parametrize("ending", ["exception", "lost_ack"])
def test_c_nested_helper_cannot_split_owner_sql_and_witness(store: m.DataOperations, monkeypatch: pytest.MonkeyPatch, ending: str) -> None:
    st = applying(store)
    result = None
    try:
        if ending == "lost_ack":
            with commit_fault(store, monkeypatch, "after"):
                def owner_action_6(w: m.OwnerWriter) -> None:
                    with w:
                        w.execute("DELETE FROM owner_probe")
                operation(store, st, owner_action_6)
        else:
            def owner_action_5(w: m.OwnerWriter) -> NoReturn:
                with w:
                    w.execute("DELETE FROM owner_probe")
                raise RuntimeError("after helper")
            operation(store, st, owner_action_5)
    except BaseException as exc:
        result = exc
    fresh = m.DataOperations(store.root)
    receipt = fresh.lookup(cast(str, st.operation_id))
    if ending == "exception":
        assert rows(store) == [("kept",)], "nested helper committed the owner deletion before outer rollback"
        assert receipt.committed_epoch is None
    else:
        assert rows(store) == []
        assert receipt.committed_epoch == 0, "lost ACK left deleted owner data without a commit witness"
    assert result is not None


@pytest.mark.parametrize("route", ["execute", "cursor", "executescript", "cursor_connection", "commit", "rollback", "close", "raw_connection", "own_connection"])
def test_c_caller_cannot_end_or_escape_the_owner_transaction(store: m.DataOperations, route: str) -> None:
    st = applying(store)
    rejected = False
    escaped: list[str] = []
    try:
        def owner_action_4(w: Any) -> None:
            w.execute("DELETE FROM owner_probe")
            if route == "execute":
                w.execute("COMMIT")
            elif route == "cursor":
                w.cursor().execute("COMMIT")
            elif route == "executescript":
                w.executescript("COMMIT;")
            elif route == "cursor_connection":
                w.cursor().connection.commit()
            elif route == "raw_connection":
                assert not isinstance(w, sqlite3.Connection), "raw sqlite connection escaped"
                w.connection.commit()
            elif route == "own_connection":
                with sqlite3.connect(store.db_path, timeout=0) as other:
                    other.execute("DELETE FROM owner_probe")
            else:
                getattr(w, route)()
            escaped.append(route)
        operation(store, st, owner_action_4)
    except (AttributeError, sqlite3.Error, m.StateConflict):
        rejected = True
    assert not escaped, f"caller route {route} returned before the boundary refused"
    assert rejected, f"caller route {route} was not refused"
    assert rows(store) == [("kept",)], f"caller route {route} committed owner data"
    assert store.lookup(cast(str, st.operation_id)).committed_epoch is None


def test_a6_executable_retention_cannot_hide_a_pending_file(store: m.DataOperations) -> None:
    st = applying(store)
    target = store.root / "pending.wav"
    target.write_bytes(b"synthetic")
    debt = {"wav": dict(store="audio", identity="original", path="pending.wav", state="pending", blocks_reads=True, **{"class": "executable"})}
    with pytest.raises((ValueError, m.StateConflict)):
        commit(store, st, retention=debt)
    assert rows(store) == [("kept",)]
    assert target.read_bytes() == b"synthetic"


@pytest.mark.parametrize("witness", ["both_missing", "wrong_epoch"])
@pytest.mark.parametrize("entry", ["read", "write"])
def test_a3_restore_epoch_requires_both_owner_commit_witnesses(store: m.DataOperations, witness: str, entry: str) -> None:
    commit(store, applying(store, "restore"))
    value = None if witness == "both_missing" else 9
    damage(store, "UPDATE data_operations SET commit_epoch=?", (value,))
    damage(store, "UPDATE data_operation_ids SET committed_epoch=? WHERE consumed=1", (value,))
    with pytest.raises(m.ControlDamaged):
        store.read() if entry == "read" else store.issue_id()
    assert rows(store) == [("after",)]


@pytest.mark.parametrize("entry", ["read", "write"])
@pytest.mark.parametrize("violation", ["phase", "phase_open", "phase_other", "receipt", "retention", "deadline", "unused_intent", "backup_missing", "backup_server", "backup_digest", "epoch"])
def test_a_validator_refuses_damaged_record_on_reads_and_writes(store: m.DataOperations, entry: str, violation: str) -> None:
    st = applying(store)
    if violation == "phase":
        damage(store, "UPDATE data_operations SET phase='RELOADING'")
        damage(store, "UPDATE data_control SET phase='RELOADING'")
    elif violation in {"phase_open", "phase_other"}:
        phase = "OPEN" if violation == "phase_open" else "OTHER"
        damage(store, "UPDATE data_operations SET phase=?", (phase,))
        damage(store, "UPDATE data_control SET phase=?", (phase,))
    elif violation == "receipt":
        damage(store, "UPDATE data_operation_ids SET issued_epoch=9 WHERE consumed=1")
    elif violation == "retention":
        debt = {"x": {"class":"executable", "store":"audio", "identity":"x", "blocks_reads":True, "state":"pending"}}
        damage(store, "UPDATE data_operations SET retention_json=?", (json.dumps(debt),))
    elif violation.startswith("backup_"):
        with sqlite3.connect(store.db_path) as r:
            receipt=json.loads(r.execute("SELECT backup_receipt_json FROM data_operations").fetchone()[0])
        if violation == "backup_missing":
            value=None
        else:
            receipt["server" if violation == "backup_server" else "binding_digest"]="different"
            value=json.dumps(receipt)
        damage(store,"UPDATE data_operations SET backup_receipt_json=?",(value,))
    elif violation == "deadline":
        damage(store, "UPDATE data_operations SET deadline=130")
    elif violation == "unused_intent":
        # The selected receipt's detail is checked by lookup; the active read must remain bounded.
        damage(store, "UPDATE data_operations SET policy_json='{}'")
    else:
        damage(store, "UPDATE data_control SET active_epoch=9")
    with pytest.raises(m.ControlDamaged):
        store.read() if entry == "read" else store.issue_id()
    assert store.db_path.exists()
    assert st.operation_id


def test_a4_unused_ticket_cannot_be_evicted(store: m.DataOperations) -> None:
    key = store.issue_id()
    with pytest.raises(m.StateConflict):
        store.forget_details(key)
    assert not store.lookup(key).consumed
    assert not store.lookup(key).detail_expired
    assert store.begin(key, kind="restore", expected=store.read()).operation_id == key


@pytest.mark.parametrize("phase", ["DRAINING", "APPLYING", "RELOADING"])
def test_b_restore_does_not_reuse_previous_epoch_readiness(store: m.DataOperations, ownership: DataDirOwnership, phase: str) -> None:
    st = recover(store, commit(store, applying(store)), ownership)
    store.finish(st, outcome="complete")
    st = checking(store, "restore")
    st = store.transition(st, phase="DRAINING")
    if phase != "DRAINING":
        st = store.transition(st, phase="APPLYING")
    if phase == "RELOADING":
        commit(store, st)
    assert m.DataOperations(store.root).capabilities() == {"text": False, "voice": False}


@pytest.mark.parametrize("failure", ["worker", "store", "physical"])
def test_b_failed_recheck_revokes_prior_evidence_and_finish_snapshot(store: m.DataOperations, ownership: DataDirOwnership, failure: str) -> None:
    import fcntl
    import os
    st = recover(store, commit(store, applying(store)), ownership)
    def refused(*args: object) -> NoReturn:
        raise RuntimeError("evidence refused")
    descriptor = None
    if failure == "worker":
        store.verify_workers = refused
    elif failure == "store":
        store.verify_recovery = refused
    else:
        descriptor = os.open(store.root / ".data-operation.lock", os.O_RDWR)
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
    try:
        with pytest.raises((RuntimeError, BlockingIOError)):
            recover(store, st, ownership)
    finally:
        if descriptor is not None:
            os.close(descriptor)
    assert m.DataOperations(store.root).capabilities() == {"text": False, "voice": False}
    with pytest.raises(m.StateConflict):
        store.finish(st, outcome="complete")


@pytest.mark.parametrize("result", ["12", True, ["1","2"], {"1"}, {"1","2","3"}, {"", "1", "2"}])
def test_b_worker_result_is_exact_typed_slot_set(store: m.DataOperations, ownership: DataDirOwnership, result: object) -> None:
    st = commit(store, applying(store))
    def verify(c: m.Control, p: tuple[dict[str, object], ...]) -> set[str]:
        return cast(set[str], result)
    store.verify_workers = verify
    with pytest.raises(m.StateConflict):
        recover(store, st, ownership)
    assert not store.capabilities()["voice"]


def test_b_empty_worker_configuration_never_certifies_voice(tmp_path: Path, ownership: DataDirOwnership) -> None:
    def initialize() -> None:
        s = m.DataOperations(tmp_path, required_workers=())
        s.initialize(ownership, boot_id=BOOT)
    with pytest.raises((ValueError, m.StateConflict, m.ControlDamaged)):
        initialize()


@pytest.mark.parametrize("field", ["installation", "epoch", "boot", "physical", "slots", "store", "generation", "attempt", "operation", "configuration_empty", "configuration_mismatch"])
@pytest.mark.parametrize("entry", ["read", "write"])
def test_b_damaged_evidence_is_refused_on_read_and_write(store: m.DataOperations, ownership: DataDirOwnership, field: str, entry: str) -> None:
    recover(store, commit(store, applying(store)), ownership)
    with sqlite3.connect(store.db_path) as w:
        tables = {r[0] for r in w.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if "data_recovery_evidence" not in tables:
            # Existing positive flags cannot prove this binding at all.
            w.execute("UPDATE data_control SET refreshed_epoch=999")
        elif field.startswith("configuration"):
            w.execute("UPDATE data_control SET required_workers_json=?", ("[]" if field.endswith("empty") else '["1","3"]',))
        else:
            column = {"installation":"installation_id", "epoch":"epoch", "boot":"main_boot_id", "physical":"physical_json", "slots":"workers_json", "store":"store_json", "generation":"generation", "attempt":"attempt_id", "operation":"operation_id"}[field]
            value = 999 if field == "epoch" else "foreign" if field in {"installation","boot"} else str(m.uuid4()) if field in {"generation","attempt","operation"} else "{}"
            w.execute(f"UPDATE data_recovery_evidence SET {column}=?", (value,))
    with pytest.raises(m.ControlDamaged):
        store.capabilities() if entry == "read" else store.issue_id()


@pytest.mark.parametrize("order", ["ack_first", "timeout_first"])
def test_d_backup_ack_and_timeout_have_one_winner(store: m.DataOperations, ownership: DataDirOwnership, monkeypatch: pytest.MonkeyPatch, order: str) -> None:
    now = [100.0]
    monkeypatch.setattr(store, "clock", lambda: now[0], raising=False)
    st = checking(store)
    if hasattr(store, "set_checking_wait"):
        st = cast(Any, store).set_checking_wait(st, now=100, deadline=130)
    receipt = ack(store, st)
    if order == "ack_first":
        now[0] = 102
        st = store.record_backup_receipt(st, receipt)
        now[0] = 130
        with pytest.raises(m.StateConflict):
            expire(store, st, ownership, now[0])
        assert store.lookup(cast(str, st.operation_id)).outcome is None
    else:
        now[0] = 131
        with pytest.raises(m.StateConflict):
            store.record_backup_receipt(st, receipt)
        expire(store, store.read(), ownership, now[0])
        with pytest.raises(m.StateConflict):
            store.record_backup_receipt(store.read(), receipt)
        assert store.lookup(cast(str, st.operation_id)).outcome == "not_applied"


def expire(s: m.DataOperations, st: m.Control, ownership: DataDirOwnership, now: float) -> m.Control:
    if hasattr(s, "set_checking_wait"):
        return cast(Any, s).record_proved_unapplied(st, ownership=ownership, now=now)
    return s.record_proved_unapplied(st, ownership=ownership)


def test_a5_backup_deadline_is_replaced_then_cleared(store: m.DataOperations, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr(store, "clock", lambda: now[0], raising=False)
    st = checking(store)
    if hasattr(store, "set_checking_wait"):
        st = cast(Any, store).set_checking_wait(st, now=100, deadline=130)
    now[0] = 102
    st = store.record_backup_receipt(st, ack(store, st))
    if st.phase == "CHECKING":
        st = store.transition(st, phase="DRAINING")
    assert store.read_operation(cast(str, st.operation_id))["deadline"] == 402
    st = store.transition(st, phase="APPLYING")
    assert store.read_operation(cast(str, st.operation_id))["deadline"] is None
    commit(store, st)
    assert store.read_operation(cast(str, st.operation_id))["deadline"] is None


def test_finding9_manifest_protocol_is_absent(store: m.DataOperations) -> None:
    for name in ("register_manifest", "read_manifest", "list_manifests", "resolve_manifest"):
        assert not hasattr(store, name), "unconsumed producer protocol must stay parked"


@pytest.mark.parametrize("active", [False, True])
def test_12_admission_read_does_not_scan_terminal_history(store: m.DataOperations, ownership: DataDirOwnership, monkeypatch: pytest.MonkeyPatch, active: bool) -> None:
    for _ in range(12):
        st = recover(store, commit(store, applying(store, "export")), ownership)
        store.finish(st, outcome="complete")
    if active:
        enter(store)
    statements: list[str] = []
    connect = store._connect  # pyright: ignore[reportPrivateUsage]
    def traced(**kwargs: Any) -> sqlite3.Connection:
        connection = connect(**kwargs)
        connection.set_trace_callback(statements.append)
        return connection
    monkeypatch.setattr(store, "_connect", traced)
    store.capabilities()
    receipt_queries = [q for q in statements if "FROM data_operation_ids" in q]
    assert len(receipt_queries) <= 1, statements
    assert not any(q.strip() == "SELECT * FROM data_operations" for q in statements)


@pytest.mark.parametrize("mutation", ["boot", "expire", "restore", "status", "deadline"])
def test_reviewers_surviving_mutation_is_observable(store: m.DataOperations, ownership: DataDirOwnership, mutation: str) -> None:
    if mutation == "status":
        key = store.issue_id()
        assert not store.lookup(key).detail_expired
    elif mutation == "deadline":
        st = checking(store)
        if hasattr(store, "set_checking_wait"):
            with pytest.raises(ValueError, match="thirty"):
                cast(Any, store).set_checking_wait(st, now=0, deadline=31)
        else:
            assert cast(float, store.read_operation(cast(str, st.operation_id))["deadline"]) - store.clock() <= 30
    else:
        st = recover(store, commit(store, applying(store, "restore")), ownership)
        if mutation == "boot":
            store.initialize(ownership, boot_id=m.uuid4().hex)
            assert not store.read_operation(cast(str, st.operation_id))["physical_settled"]
        elif mutation == "restore":
            store.finish(st, outcome="complete")
            st = commit(store, applying(store, "restore"))
            assert store.capabilities() == {"text":False,"voice":False}
        else:
            store.finish(st, outcome="complete")
            store.forget_details(cast(str, st.operation_id))
            with sqlite3.connect(store.db_path) as r:
                assert r.execute("SELECT 1 FROM data_issued_intents WHERE id=?", (st.operation_id,)).fetchone() is None


def test_7_enrollment_refuses_missing_identity_constraints(tmp_path: Path, ownership: DataDirOwnership, legacy_owner_layout: tuple[DataSovereignty, str]) -> None:
    service, _ = legacy_owner_layout
    with sqlite3.connect(service.store.db_path) as w:
        w.execute("DROP TABLE answer_display_outbox")
        w.execute("CREATE TABLE answer_display_outbox(answer_id INTEGER,session_id TEXT,deadline REAL,token TEXT,publisher_owner TEXT,publisher_expires REAL,state TEXT)")
    with pytest.raises(m.ControlDamaged):
        m.DataOperations(tmp_path).initialize(ownership, boot_id=BOOT)
    assert not (tmp_path / ".data-control-format.json").exists()


@pytest.mark.parametrize("first", ["recheck", "finish"])
def test_d_recheck_and_finish_arbitrate_the_same_revision(store: m.DataOperations, ownership: DataDirOwnership, first: str) -> None:
    st = recover(store, commit(store, applying(store)), ownership)
    if first == "finish":
        store.finish(st, outcome="complete")
        with pytest.raises(m.StateConflict):
            recover(store, st, ownership)
    else:
        def verify(c: m.Control, p: tuple[dict[str, object], ...]) -> set[str]:
            return (_ for _ in ()).throw(RuntimeError("refused"))
        store.verify_workers = verify
        with pytest.raises(RuntimeError):
            recover(store, st, ownership)
        with pytest.raises(m.StateConflict):
            store.finish(st, outcome="complete")
        assert store.lookup(cast(str, st.operation_id)).outcome is None


@pytest.mark.parametrize("first", ["evict", "lookup"])
def test_d_terminal_eviction_and_lookup_keep_permanent_receipt(store: m.DataOperations, ownership: DataDirOwnership, first: str) -> None:
    st = recover(store, commit(store, applying(store)), ownership)
    store.finish(st, outcome="complete")
    if first == "lookup":
        assert not store.lookup(cast(str, st.operation_id)).detail_expired
    store.forget_details(cast(str, st.operation_id))
    receipt = store.lookup(cast(str, st.operation_id))
    assert receipt.detail_expired
    assert receipt.outcome == "complete"
    assert receipt.committed_epoch == 0


@pytest.mark.parametrize("first", ["stage_exit", "timer"])
def test_d_old_stage_timer_cannot_cancel_the_next_stage(store: m.DataOperations, ownership: DataDirOwnership, monkeypatch: pytest.MonkeyPatch, first: str) -> None:
    now = [100.0]
    monkeypatch.setattr(store,"clock",lambda: now[0],raising=False)
    st = checking(store)
    if hasattr(store,"set_checking_wait"):
        st = cast(Any, store).set_checking_wait(st,now=100,deadline=130)
    if first == "stage_exit":
        later = store.record_backup_receipt(st,ack(store,st))
        now[0] = 130
        with pytest.raises(m.StateConflict):
            expire(store,later,ownership,130)
        assert store.read().phase == "DRAINING"
    else:
        now[0] = 130
        expire(store,st,ownership,130)
        with pytest.raises(m.StateConflict):
            store.record_backup_receipt(st,ack(store,st))
        assert store.lookup(cast(str, st.operation_id)).outcome == "not_applied"


@pytest.mark.parametrize("first", ["takeover", "publication"])
def test_d_new_boot_and_old_recovery_proof_have_one_winner(store: m.DataOperations, ownership: DataDirOwnership, first: str) -> None:
    st = commit(store,applying(store))
    if first == "publication":
        st = recover(store,st,ownership)
    store.initialize(ownership,boot_id=m.uuid4().hex)
    assert store.capabilities() == {"text":False,"voice":False}
    with pytest.raises(m.StateConflict):
        recover(store,st,ownership)


@pytest.mark.parametrize("first", ["replacement", "owner_sql"])
def test_d_owner_sql_and_target_replacement_do_not_cross_incarnations(store: m.DataOperations, first: str) -> None:
    st = applying(store)
    if first == "replacement":
        damage(store,"UPDATE owner_probe SET incarnation='replacement',value='replacement'")
        def owner_action_3(w: m.OwnerWriter) -> None:
            w.execute("DELETE FROM owner_probe")
        with pytest.raises(m.IntentConflict):
            operation(store, st, owner_action_3)
        assert rows(store) == [("replacement",)]
    else:
        def owner_action_2(w: m.OwnerWriter) -> None:
            w.execute("DELETE FROM owner_probe")
        operation(store, st, owner_action_2)
        damage(store,"INSERT INTO owner_probe VALUES(7,'replacement','replacement')")
        def owner_action_1(w: m.OwnerWriter) -> None:
            w.execute("DELETE FROM owner_probe")
        with pytest.raises(m.StateConflict):
            operation(store, st, owner_action_1)
        assert rows(store) == [("replacement",)]


@pytest.mark.parametrize("first", ["begin", "abandon"])
def test_d_submit_and_abandon_cannot_both_consume_a_key(store: m.DataOperations, first: str) -> None:
    key=store.issue_id()
    before=store.read()
    if first == "begin":
        st=store.begin(key,kind="restore",expected=before)
        with pytest.raises(m.StateConflict):
            store.abandon_id(key)
        assert store.lookup(key).outcome is None
        assert st.operation_id == key
    else:
        store.abandon_id(key)
        with pytest.raises(m.AlreadyConsumed):
            store.begin(key,kind="restore",expected=before)
        assert store.lookup(key).outcome == "not_applied"


@pytest.mark.parametrize("bad", ["wrong_type", "retention", "async"])
def test_c_invalid_action_result_rolls_back_owner_sql(store: m.DataOperations, bad: str) -> None:
    st=applying(store)
    def action(writer: m.OwnerWriter) -> object:
        writer.execute("DELETE FROM owner_probe")
        if bad == "wrong_type":
            return {}
        if bad == "async":
            async def result() -> object:
                return bundle({}, {}, {})
            return result()
        return bundle({}, {}, {"x":{"class":"executable","state":"pending","store":"audio","identity":"x","blocks_reads":True}})
    with pytest.raises((TypeError, ValueError, m.StateConflict)):
        invoke(store, st, action)
    assert rows(store) == [("kept",)]
    assert store.lookup(cast(str, st.operation_id)).committed_epoch is None


def test_c_captured_writer_and_cursor_refuse_after_return(store: m.DataOperations) -> None:
    st=applying(store)
    captured: list[Any]=[]
    def action(writer: m.OwnerWriter) -> object:
        captured.extend([writer,writer.cursor()])
        return bundle({}, {}, {})
    invoke(store,st,action)
    for value in captured:
        with pytest.raises(m.StateConflict):
            value.execute("DELETE FROM owner_probe")
    assert rows(store) == [("kept",)]


def test_a_complete_requires_an_actual_commit_witness(store: m.DataOperations) -> None:
    st=enter(store)
    with pytest.raises(m.StateConflict):
        store.finish(st,outcome="complete")
    assert rows(store) == [("kept",)]
    assert store.lookup(cast(str, st.operation_id)).outcome is None


def test_d_late_k1_failure_cannot_return_or_change_k2(store: m.DataOperations, ownership: DataDirOwnership, monkeypatch: pytest.MonkeyPatch) -> None:
    now=[100.0]
    monkeypatch.setattr(store,"clock",lambda:now[0],raising=False)
    first=checking(store)
    if hasattr(store,"set_checking_wait"):
        first=cast(Any, store).set_checking_wait(first,now=100,deadline=130)
    now[0]=130
    expire(store,first,ownership,130)
    second=enter(store)
    with pytest.raises(m.StateConflict):
        store.record_backup_receipt(first,ack(store,first))
    assert store.lookup(cast(str, first.operation_id)).outcome == "not_applied"
    assert store.read().operation_id == second.operation_id
    assert store.read_operation(cast(str, first.operation_id))["id"] == first.operation_id
    assert store.lookup(cast(str, second.operation_id)).outcome is None


@pytest.mark.parametrize("trial", range(10))
def test_11_delayed_second_slot_repair_is_healthy(archive: Archive, monkeypatch: pytest.MonkeyPatch, trial: int) -> None:
    import asyncio

    from tests.suites.unit import test_restore_recovery_contract as h
    original = h.pool_with
    def repairing(slots: tuple[h.Slot, ...]) -> Any:
        pool = original(slots)
        recycle = pool.recycle
        scheduled = False
        def attempt() -> None:
            nonlocal scheduled
            if scheduled:
                return
            scheduled = True
            recycle()
            loop = asyncio.get_running_loop()
            loop.call_later(0.08, lambda: asyncio.create_task(slots[1].replace_retired()))
        pool.recycle = attempt
        return pool
    monkeypatch.setattr(h, "pool_with", repairing)
    h.test_second_slot_async_failure_retries(archive, monkeypatch)


def test_a2_single_active_operation_is_enforced_in_storage(store: m.DataOperations) -> None:
    st=enter(store)
    with sqlite3.connect(store.db_path) as w:
        columns=[r[1] for r in w.execute("PRAGMA table_info(data_operations)")]
        values=list(w.execute("SELECT * FROM data_operations WHERE id=?",(st.operation_id,)).fetchone())
        values[columns.index("id")]=str(m.uuid4())
        sql="INSERT INTO data_operations("+",".join(columns)+") VALUES("+",".join("?" for _ in columns)+")"
        with pytest.raises(sqlite3.IntegrityError):
            w.execute(sql,values)
    assert store.read().operation_id == st.operation_id


@pytest.mark.parametrize("kind", ["delete", "erase", "maintenance"])
def test_a_maintenance_begin_has_no_receiving_gap_or_second_wait(store: m.DataOperations, kind: str) -> None:
    st=enter(store,kind)
    assert st.phase == "CHECKING", "maintenance was reserved without its bounded wait"
    assert store.read_operation(cast(str, st.operation_id))["deadline"] is not None
    with pytest.raises(m.StateConflict):
        store.begin_checking(st)
    with pytest.raises(m.StateConflict):
        store.transition(st,phase="RECEIVING")


@pytest.mark.parametrize("entry", ["read", "write"])
def test_a4_unused_ticket_missing_intent_is_damage(store: m.DataOperations, entry: str) -> None:
    key=store.issue_id()
    state=store.read()
    damage(store,"DELETE FROM data_issued_intents WHERE id=?",(key,))
    with pytest.raises(m.ControlDamaged):
        store.lookup(key) if entry == "read" else store.begin(key,kind="restore",expected=state)


@pytest.mark.parametrize("entry", ["read", "write"])
def test_a5_checking_record_cannot_extend_to_31_seconds(store: m.DataOperations, entry: str) -> None:
    st=checking(store)
    with sqlite3.connect(store.db_path) as w:
        columns={r[1] for r in w.execute("PRAGMA table_info(data_operations)")}
        w.execute("UPDATE data_operations SET deadline=stage_started+31" if "stage_started" in columns else "UPDATE data_operations SET deadline=31")
    with pytest.raises(m.ControlDamaged):
        store.read() if entry == "read" else store.issue_id()
    assert st.operation_id


@pytest.mark.parametrize("pin", ["c9c6350e", "d283ae69"])
def test_b_unshipped_formats_are_refused_without_reenrollment(tmp_path: Path, ownership: DataDirOwnership, monkeypatch: pytest.MonkeyPatch, pin: str) -> None:
    import sys
    from types import ModuleType
    namespace=ModuleType("isolated_unshipped_prototype")
    monkeypatch.setitem(sys.modules,namespace.__name__,namespace)
    source=historical_text(f"{pin}:src/therapy/data_operations.py")
    exec(compile(source,f"{pin}:data_operations.py","exec"),namespace.__dict__)
    old=namespace.DataOperations(tmp_path)
    state=old.initialize(ownership,boot_id=BOOT)
    before={path.name:path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    with pytest.raises(m.ControlDamaged):
        m.DataOperations(tmp_path).initialize(ownership,boot_id=BOOT)
    assert {path.name:path.read_bytes() for path in tmp_path.iterdir() if path.is_file()} == before
    assert old.read().installation_id == state.installation_id


@pytest.mark.parametrize("corruption", ["receipt", "witness", "retention"])
def test_12_historical_damage_is_scoped_to_lookup_and_integrity(store: m.DataOperations, ownership: DataDirOwnership, corruption: str) -> None:
    st = recover(store, commit(store, applying(store, "export")), ownership)
    opened = store.finish(st, outcome="complete")
    if corruption == "receipt":
        damage(store, "UPDATE data_operation_ids SET outcome='not_applied' WHERE id=?", (st.operation_id,))
    elif corruption == "witness":
        damage(store, "UPDATE data_operations SET commit_epoch=NULL WHERE id=?", (st.operation_id,))
    else:
        damage(store, "UPDATE data_operations SET retention_json=? WHERE id=?", ('{"debt":{"class":"executable"}}', st.operation_id))
    assert store.read() == opened
    store.issue_id()
    with pytest.raises(m.ControlDamaged):
        store.lookup(cast(str, st.operation_id))
    with pytest.raises(m.ControlDamaged):
        store.read_operation(cast(str, st.operation_id))
    with pytest.raises(m.ControlDamaged):
        store.check_integrity()


@pytest.mark.parametrize("consumed", [False, True])
def test_12_integrity_checks_tickets_without_details(store: m.DataOperations, ownership: DataDirOwnership, consumed: bool) -> None:
    if consumed:
        st = recover(store, commit(store, applying(store, "export")), ownership)
        store.finish(st, outcome="complete")
        key = cast(str, st.operation_id)
        store.forget_details(key)
        damage(store, "UPDATE data_operation_ids SET outcome=NULL WHERE id=?", (key,))
    else:
        key = store.issue_id()
        damage(store, "DELETE FROM data_issued_intents WHERE id=?", (key,))
    before = rows(store)
    store.read()
    with pytest.raises(m.ControlDamaged):
        getattr(store, "check_integrity", store.read)()
    assert rows(store) == before


def test_12_integrity_accepts_healthy_unused_retained_and_expired_tickets(store: m.DataOperations, ownership: DataDirOwnership) -> None:
    for expire_detail in (False, True):
        st = recover(store, commit(store, applying(store, "export")), ownership)
        store.finish(st, outcome="complete")
        if expire_detail:
            store.forget_details(cast(str, st.operation_id))
    store.issue_id()
    before = store.read()
    if hasattr(store, "check_integrity"):
        store.check_integrity()
    else:
        store.read()
    assert store.read() == before
