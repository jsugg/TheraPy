from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Generator
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from tests.suites.unit.erase_harness import (
    EraseHarness,
    RecorderHarness,
    model_proofs,
    model_store,
    model_workers,
)
from therapy.backup_receipts import (
    BackupBinding,
    BackupReceipt,
    BackupRecorder,
    BackupRefused,
)
from therapy.data import DataSovereignty
from therapy.data_operations import (
    Control,
    ControlDamaged,
    StateConflict,
)
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

EraseSetup = tuple[EraseHarness, DataDirOwnership, RecorderHarness]


KEY = b'synthetic-backup-key'
SERVER = str(uuid4())


@pytest.fixture
def setup(tmp_path: Path) -> Generator[EraseSetup]:
    root = tmp_path / 'product'
    service = DataSovereignty(root)
    session = service.store.create_session()
    for text in ['healthy', 'target', 'kept']:
        service.store.add_turn(session, 'user', 'voice', 'en', text, audio=b'\x12\x34' * 20)
    service.store.invalidate_connections()
    owner = DataDirOwnership.take(ownership_lock(root / 'voice-workers.json'))
    assert owner is not None
    control = reopen(root)
    control.transition(control.initialize(owner, boot_id=str(uuid4())), phase='OPEN')
    remote = RecorderHarness(tmp_path / 'remote.sqlite3', server_id=SERVER, auth_key=KEY)
    try:
        yield control, owner, remote
    finally:
        owner.release()


def owner_image(control: EraseHarness) -> tuple[dict[str, list[Any]], dict[str, bytes]]:
    with sqlite3.connect(control.db_path) as reader:
        names = [row[0] for row in reader.execute("SELECT name FROM sqlite_schema WHERE type='table'") if not row[0].startswith('data_')]
        tables = {name: reader.execute('SELECT * FROM "' + name.replace('"', '""') + '"').fetchall() for name in names}
    files = {str(path.relative_to(control.root)): path.read_bytes() for path in control.root.rglob('*') if path.is_file() and path.parent.name == 'audio'}
    files.update({str(path.relative_to(control.root)): path.read_bytes() for path in (control.root / 'audio').rglob('*') if path.is_file()})
    assert files, 'positive witness: synthetic PCM was archived'
    return tables, files


def reopen(root: Path) -> EraseHarness:
    return EraseHarness(root, backup_server=SERVER, verify_workers=model_workers,
                          verify_recovery=model_store, clock=lambda: 1000.0)


def finish(control: EraseHarness, owner: DataDirOwnership, state: Control) -> Control:
    state = control.record_recovery(state, ownership=owner, worker_proofs=model_proofs(state), external_work={})
    return control.finish(state, outcome='complete')


def waiting(control: EraseHarness, now: float=100.0) -> tuple[Control, BackupBinding]:
    control.clock = lambda: now
    state = control.begin(control.issue_id(), kind='delete', expected=control.read())
    assert state.operation_id is not None
    request = BackupBinding(state.installation_id, state.operation_id, 'delete_conversation', str(uuid4()), str(uuid4()), state.active_epoch, 'remove_knowledge', 1)
    state = control.start_backup_wait(state, binding=request, server_id=SERVER, now=now)
    return state, request


async def rpc_for(remote: BackupRecorder, request: BackupBinding, auth: str) -> BackupReceipt:
    return remote.record(request, auth)


def recorded(control: EraseHarness, remote: BackupRecorder, state: Control, now: float=101.0, *, ownership: DataDirOwnership | None=None) -> Control:
    control.clock = lambda: now
    async def rpc(request: BackupBinding, auth: str) -> BackupReceipt:
        return await rpc_for(remote, request, auth)
    return asyncio.run(control.request_backup_receipt(state, rpc=rpc, ownership=ownership, auth_key=KEY, now=lambda: now))


def apply(control: EraseHarness, state: Control, text: str='target') -> Control:
    for phase in ['APPLYING']:
        state = control.transition(state, phase=phase)
    with control.backup_change_transaction(state) as writer:
        writer.execute('DELETE FROM turns WHERE text=?', (text,))
    return control.read()


@pytest.mark.parametrize('fault', ['disconnect', 'wrong_server', 'no_room', 'lost_ack', 'not_durable'])
def test_backup_wait_zero_local_change(setup: EraseSetup, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    control, owner, remote = setup
    healthy, _ = waiting(control, now=0)
    healthy = recorded(control, remote, healthy, now=1)
    healthy = apply(control, healthy, 'healthy')
    finish(control, owner, healthy)
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM turns WHERE text='healthy'").fetchone()[0] == 0
    state, request = waiting(control)
    before = owner_image(control)
    clock = [100.0]
    calls: list[str] = []
    wrong = RecorderHarness(remote.path.with_name('wrong.sqlite3'), server_id=str(uuid4()), auth_key=KEY)

    async def rpc(bound: BackupBinding, auth: str) -> BackupReceipt:
        calls.append(bound.operation_id)
        clock[0] += 10
        if fault == 'disconnect':
            raise ConnectionError('synthetic disconnect')
        if fault == 'wrong_server':
            return wrong.record(bound, bound.authenticate(wrong.server_id, KEY))
        if fault == 'not_durable':
            raise BackupRefused('durability_unavailable')
        if fault == 'no_room':
            with monkeypatch.context() as patch:
                def full(fd: int) -> None:
                    raise OSError(28, 'synthetic no room')
                patch.setattr('therapy.backup_receipts.os.fsync', full)
                return remote.record(bound, auth)
        receipt = remote.record(bound, auth)
        assert receipt.operation_id == request.operation_id
        raise TimeoutError('synthetic lost ACK after durable row')

    for _ in range(3):
        state = asyncio.run(control.request_backup_receipt(state, rpc=rpc, ownership=owner, auth_key=KEY, now=lambda: clock[0]))
        with pytest.raises(StateConflict), control.backup_change_transaction(state) as writer:
            writer.execute("DELETE FROM turns WHERE text='target'")
        assert owner_image(control) == before, 'owner rows/files changed without a persisted exact ACK'
    assert calls == [request.operation_id] * 3
    assert control.lookup(request.operation_id).outcome == 'not_applied'
    assert control.read().phase == 'OPEN'
    late = remote.record(request, request.authenticate(SERVER, KEY))
    with pytest.raises(StateConflict):
        control.persist_backup_receipt(state, late, auth_key=KEY, now=131)
    assert owner_image(control) == before


def test_lost_ack_reuses_receipt_then_commit_recovers_offline(setup: EraseSetup) -> None:
    control, owner, remote = setup
    state, request = waiting(control)
    before = owner_image(control)
    receipts: list[BackupReceipt] = []

    async def lost(bound: BackupBinding, auth: str) -> BackupReceipt:
        receipts.append(remote.record(bound, auth))
        raise TimeoutError('synthetic lost ACK')

    state = asyncio.run(control.request_backup_receipt(state, rpc=lost, ownership=owner, auth_key=KEY, now=lambda: 101))
    assert owner_image(control) == before
    stale = state
    control = reopen(control.root)
    state = control.initialize(owner, boot_id=str(uuid4()))
    with pytest.raises(StateConflict):
        control.persist_backup_receipt(stale, receipts[0], auth_key=KEY, now=102)
    state = recorded(control, remote, state, now=102)
    assert remote.lookup(request, request.authenticate(SERVER, KEY)) == receipts[0]
    assert control.backup_wait_status(request.operation_id) == 'recorded'
    assert owner_image(control) == before

    async def already_recorded(*args: Any) -> BackupReceipt:
        raise AssertionError('locally recorded ACK contacted backup server')

    assert asyncio.run(control.request_backup_receipt(state, rpc=already_recorded, ownership=owner, auth_key=KEY, now=lambda: 999)) == state
    state = apply(control, state)
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute("SELECT text FROM turns ORDER BY id").fetchall() == [('healthy',), ('kept',)]
        assert reader.execute('SELECT committed_epoch FROM data_operation_ids WHERE id=?', (request.operation_id,)).fetchone() == (state.active_epoch,)
    control = reopen(control.root)
    state = control.initialize(owner, boot_id=str(uuid4()))

    async def offline(*args: Any) -> BackupReceipt:
        raise AssertionError('committed recovery contacted backup server')

    assert asyncio.run(control.request_backup_receipt(state, rpc=offline, ownership=owner, auth_key=KEY, now=lambda: 999)) == state
    assert control.backup_wait_status(request.operation_id) == 'committed'
    with pytest.raises(StateConflict), control.backup_change_transaction(state) as writer:
        writer.execute("DELETE FROM turns WHERE text='kept'")
    assert owner_image(control)[1] == before[1]
    assert finish(control, owner, state).phase == 'OPEN'


@pytest.mark.parametrize('fault', ['signature', 'binding', 'late'])
def test_invalid_receipt_never_grants_apply(setup: EraseSetup, fault: str) -> None:
    control, _owner, remote = setup
    state, request = waiting(control)
    receipt = remote.record(request, request.authenticate(SERVER, KEY))
    if fault == 'signature':
        receipt = replace(receipt, signature='0' * 64)
    elif fault == 'binding':
        changed = replace(request, incarnation=str(uuid4()))
        receipt = remote.receipt(changed, receipt.receipt_id)
    before = owner_image(control)
    with pytest.raises((BackupRefused, StateConflict)):
        control.persist_backup_receipt(state, receipt, auth_key=KEY, now=131 if fault == 'late' else 101)
    assert owner_image(control) == before
    with pytest.raises(StateConflict):
        control.transition(state, phase='DRAINING')
    with pytest.raises(StateConflict), control.backup_change_transaction(state) as writer:
        writer.execute("DELETE FROM turns WHERE text='target'")
    assert owner_image(control) == before


def test_unreadable_wait_witness_cannot_refuse_as_unapplied(setup: EraseSetup) -> None:
    control, owner, _remote = setup
    state, request = waiting(control)
    before = owner_image(control)
    with control.raw_transaction() as writer:
        writer.execute('DELETE FROM data_backup_requests WHERE operation_id=?', (request.operation_id,))
    with pytest.raises(ControlDamaged):
        control.expire_backup_wait(state, ownership=owner, now=131)
    assert control.read().phase == 'CHECKING'
    assert control.lookup(request.operation_id).outcome is None
    assert owner_image(control) == before


def test_backup_rpc_is_bounded_and_stays_waiting(setup: EraseSetup, monkeypatch: pytest.MonkeyPatch) -> None:
    control, owner, _remote = setup
    state, request = waiting(control)
    original = asyncio.wait_for
    budgets: list[float] = []
    execution: list[str] = []

    async def bounded(awaitable: Awaitable[BackupReceipt], timeout: float) -> BackupReceipt:
        budgets.append(timeout)
        return await original(awaitable, timeout=0.001)

    async def stuck(*args: Any) -> BackupReceipt:
        execution.append("started")
        try:
            await asyncio.Event().wait()
        finally:
            execution.append("settled")
        raise AssertionError("waiting RPC completed without cancellation")

    before = owner_image(control)
    monkeypatch.setattr(asyncio, "wait_for", bounded)
    assert asyncio.run(control.request_backup_receipt(state, rpc=stuck, ownership=owner, auth_key=KEY, now=lambda: 101)) == state
    assert budgets == [10.0]
    assert execution == ["started", "settled"]
    assert control.backup_wait_status(request.operation_id) == 'Waiting for the backup machine. Nothing has been deleted.'
    assert owner_image(control) == before


@pytest.mark.parametrize('cut', ['before', 'after'])
def test_backup_ack_is_persisted_before_apply(setup: EraseSetup, monkeypatch: pytest.MonkeyPatch, cut: str) -> None:
    control, _owner, remote = setup
    state, request = waiting(control)
    before = owner_image(control)
    connect = control.connect
    faults: list[str] = []

    class Connection:
        def __init__(self, connection: sqlite3.Connection) -> None:
            self.connection = connection

        def __getattr__(self, name: str) -> Any:
            return getattr(self.connection, name)

        def commit(self) -> None:
            if not faults:
                faults.append(cut)
                if cut == 'before':
                    raise OSError('synthetic local ACK commit failure')
                self.connection.commit()
                raise OSError('synthetic local ACK reply loss')
            return self.connection.commit()

    with monkeypatch.context() as patch:
        patch.setattr(control, '_connect', lambda *, readonly=False: connect(readonly=True) if readonly else Connection(connect()))
        try:
            state = recorded(control, remote, state)
        except StateConflict:
            assert cut == 'after'
            state = control.read()
    assert faults == [cut]
    assert control.backup_wait_status(request.operation_id) == ('recorded' if cut == 'after' else 'Waiting for the backup machine. Nothing has been deleted.')
    assert owner_image(control) == before
    if cut == 'before':
        with pytest.raises(StateConflict):
            control.transition(state, phase='DRAINING')
        entered: list[bool] = []
        with pytest.raises(StateConflict), control.backup_change_transaction(state):
            entered.append(True)
        assert entered == []
    else:
        assert apply(control, state).phase == 'RELOADING'


@pytest.mark.parametrize('cut', ['before', 'after'])
def test_owner_rows_and_backup_commit_witness_are_atomic(setup: EraseSetup, monkeypatch: pytest.MonkeyPatch, cut: str) -> None:
    control, _owner, remote = setup
    state, request = waiting(control)
    state = recorded(control, remote, state)
    for phase in ['APPLYING']:
        state = control.transition(state, phase=phase)
    before = owner_image(control)
    connect = control.connect
    faults: list[str] = []

    class Connection:
        def __init__(self, connection: sqlite3.Connection) -> None:
            self.connection = connection

        def __getattr__(self, name: str) -> Any:
            return getattr(self.connection, name)

        def commit(self) -> None:
            faults.append(cut)
            if cut == 'before':
                raise OSError('synthetic before owner commit')
            self.connection.commit()
            raise OSError('synthetic after owner commit')

    with monkeypatch.context() as patch:
        patch.setattr(control, '_connect', lambda *, readonly=False: connect(readonly=True) if readonly else Connection(connect()))
        with pytest.raises(OSError, match='synthetic'):
            with control.backup_change_transaction(state) as writer:
                writer.execute("DELETE FROM turns WHERE text='target'")
    assert faults == [cut]
    observed = control.read()
    if cut == 'before':
        assert owner_image(control) == before
        assert observed.phase == 'APPLYING'
        assert control.lookup(request.operation_id).committed_epoch is None
        assert control.backup_wait_status(request.operation_id) == 'recorded'
    else:
        assert observed.phase == 'RELOADING'
        assert control.lookup(request.operation_id).committed_epoch == observed.active_epoch
        assert control.backup_wait_status(request.operation_id) == 'committed'
        with sqlite3.connect(control.db_path) as reader:
            assert reader.execute("SELECT text FROM turns ORDER BY id").fetchall() == [('healthy',), ('kept',)]
        assert owner_image(control)[1] == before[1]
