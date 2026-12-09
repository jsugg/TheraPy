from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, replace
from typing import Any, cast
from uuid import uuid4

import pytest

from tests.suites.unit.test_erase_backup_wait import (
    KEY,
    SERVER,
    EraseSetup,
    owner_image,
)
from tests.suites.unit.test_erase_backup_wait import setup as setup
from tests.suites.unit.test_erase_r66 import applying_erase
from therapy.backup_receipts import BackupBinding, BackupReceipt
from therapy.data_operations import (
    Control,
    ControlDamaged,
    OperationBundle,
    OwnerWriter,
    StateConflict,
)


@pytest.mark.parametrize('entry', ['adapter', 'controller'])
def test_real_erase_commit_updates_fts_and_shared_witness(setup: EraseSetup, entry: str) -> None:
    control, _owner, remote = setup
    state, request = applying_erase(control, remote)
    def change(writer: OwnerWriter) -> OperationBundle:
        writer.execute("DELETE FROM turns WHERE text='target'")
        return OperationBundle({}, {}, {})

    if entry == 'adapter':
        with control.backup_change_transaction(state) as writer:
            change(writer)
    else:
        control.transaction(state, change)
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute('SELECT text FROM turns ORDER BY id').fetchall() == [('healthy',), ('kept',)]
        assert reader.execute("SELECT COUNT(*) FROM turn_search WHERE turn_search MATCH 'target'").fetchone() == (0,)
        assert reader.execute('SELECT committed_epoch FROM data_operation_ids WHERE id=?', (request.operation_id,)).fetchone() == (0,)
    assert control.read().phase == 'RELOADING'


@pytest.mark.parametrize('entry', ['adapter', 'controller'])
def test_shared_and_adapter_receipts_must_name_the_same_signed_request(setup: EraseSetup, entry: str) -> None:
    control, _owner, remote = setup
    state, request = applying_erase(control, remote)
    before = owner_image(control)
    altered = replace(request, scope=str(uuid4()))
    signed = remote.receipt(altered, str(uuid4()))
    assert signed.signature != remote.receipt(request, signed.receipt_id).signature
    with control.raw_transaction() as writer:
        payload = json.loads(writer.execute('SELECT backup_receipt_json FROM data_operations WHERE id=?', (request.operation_id,)).fetchone()[0])
        payload['binding'], payload['receipt'] = asdict(altered), asdict(signed)
        writer.execute('UPDATE data_operations SET backup_receipt_json=? WHERE id=?', (json.dumps(payload), request.operation_id))
    entered: list[bool] = []
    def change(writer: OwnerWriter) -> OperationBundle:
        entered.append(True)
        return OperationBundle({}, {}, {})
    def invoke() -> None:
        if entry == 'adapter':
            with control.backup_change_transaction(state) as writer:
                change(writer)
        else:
            control.transaction(state, change)
    with pytest.raises((ControlDamaged, StateConflict)):
        invoke()
    assert entered == []
    assert owner_image(control) == before
    control.configure_backup_verifier(server_id=SERVER, auth_key=KEY)


@pytest.mark.parametrize('clock_fault', ['backwards', 'extended_row'])
def test_adapter_cannot_override_the_shared_checking_budget(setup: EraseSetup, clock_fault: str) -> None:
    from tests.suites.unit.test_erase_backup_wait import waiting
    control, _owner, remote = setup
    state, request = waiting(control)
    receipt = remote.record(request, request.authenticate(SERVER, KEY))
    if clock_fault == 'extended_row':
        with control.raw_transaction() as writer:
            writer.execute('UPDATE data_backup_requests SET deadline=999 WHERE operation_id=?', (request.operation_id,))
        control.clock = lambda: 131.0
    before = owner_image(control)
    with pytest.raises((ControlDamaged, StateConflict)):
        control.persist_backup_receipt(state, receipt, auth_key=KEY, now=99.0 if clock_fault == 'backwards' else 131.0)
    assert control.read() == state
    assert control.read_operation(request.operation_id)['backup_receipt_json'] is None
    assert owner_image(control) == before


def test_wait_registration_keeps_the_original_reservation_deadline(setup: EraseSetup) -> None:
    control, _owner, _remote = setup
    control.clock = lambda: 100.0
    state = control.begin(control.issue_id(), kind='delete', expected=control.read())
    assert state.operation_id is not None
    request = BackupBinding(state.installation_id, state.operation_id, 'delete_conversation', str(uuid4()), str(uuid4()), state.active_epoch, 'remove_knowledge', 1)
    assert control.start_backup_wait(state, binding=request, server_id=SERVER, now=102.0) == state
    assert control.read_operation(request.operation_id)['deadline'] == 130.0
    with control.view() as reader:
        assert reader.execute('SELECT deadline FROM data_backup_requests WHERE operation_id=?', (request.operation_id,)).fetchone()[0] == 130.0


@pytest.mark.parametrize('projection', ['status', 'control'])
def test_dormant_erase_helpers_refuse_diagnostic_status_authority(setup: EraseSetup, projection: str) -> None:
    import asyncio

    from tests.suites.unit.test_erase_backup_wait import waiting
    control, owner, remote = setup
    state, request = waiting(control)
    receipt = remote.record(request, request.authenticate(SERVER, KEY))
    status = control.inspect_status(owner, request.operation_id)
    value = cast(Control, status if projection == 'status' else status.control)
    before, detail = owner_image(control), control.read_operation(request.operation_id)
    called: list[bool] = []
    async def rpc(*args: Any) -> BackupReceipt:
        called.append(True)
        return receipt
    calls = [
        lambda: control.prepare_owned_runtime(owner, expected=value),
        lambda: control.start_backup_wait(value, binding=request, server_id=SERVER, now=100.0),
        lambda: control.persist_backup_receipt(value, receipt, auth_key=KEY, now=101.0),
        lambda: asyncio.run(control.request_backup_receipt(value, rpc=rpc, ownership=owner, auth_key=KEY, now=lambda: 101.0)),
        lambda: control.expire_backup_wait(value, ownership=owner, now=131.0),
        lambda: control.configure_backup_verifier(server_id=cast(str, value), auth_key=KEY),
    ]
    for call in calls:
        with pytest.raises((StateConflict, TypeError, AttributeError)):
            call()
    with pytest.raises(StateConflict), control.backup_change_transaction(value):
        called.append(True)
    assert called == []
    assert control.read() == state
    assert control.read_operation(request.operation_id) == detail
    assert owner_image(control) == before


@pytest.mark.parametrize('finished', [99.0, float('nan'), float('inf')])
def test_failed_rpc_refuses_a_backwards_or_unavailable_clock(setup: EraseSetup, finished: float) -> None:
    import asyncio

    from tests.suites.unit.test_erase_backup_wait import waiting
    control, owner, _remote = setup
    state, request = waiting(control)
    clock = [100.0]
    async def rpc(*args: Any) -> BackupReceipt:
        clock[0] = finished
        raise ConnectionError('transport failed after the clock changed')
    before = owner_image(control)
    with pytest.raises(ControlDamaged):
        asyncio.run(control.request_backup_receipt(state, rpc=rpc, ownership=owner, auth_key=KEY, now=lambda: clock[0]))
    assert control.read() == state
    assert owner_image(control) == before
    assert control.lookup(request.operation_id).outcome is None
