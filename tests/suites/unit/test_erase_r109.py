from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import cast, overload
from uuid import uuid4

import pytest

from tests.suites.unit.erase_harness import (
    EraseHarness,
    RecorderHarness,
    SupervisorHarness,
)
from tests.suites.unit.test_erase_backup_wait import KEY, SERVER, recorded, waiting
from tests.suites.unit.test_erase_backup_wait import setup as setup
from tests.suites.unit.test_erase_r66 import applying_erase
from therapy.data_operations import (
    OperationBundle,
    OwnerWriter,
    StateConflict,
)
from therapy.owned_sockets import OwnedSocket, OwnedSocketPath
from therapy.voice.workers.boot_record import DataDirOwnership

EraseSetup = tuple[EraseHarness, DataDirOwnership, RecorderHarness]


@pytest.mark.parametrize('operation', ['execute', 'executemany', 'savepoint', 'fetch'])
def test_owner_writer_refuses_every_use_after_sqlite_full(tmp_path: Path, operation: str) -> None:
    control = EraseHarness(tmp_path)
    with sqlite3.connect(':memory:', isolation_level=None) as connection:
        connection.execute('CREATE TABLE payloads(value BLOB)')
        pages = connection.execute('PRAGMA page_count').fetchone()[0]
        assert connection.execute(f'PRAGMA max_page_count={pages}').fetchone()[0] == pages
        connection.execute('BEGIN IMMEDIATE')
        def exercise() -> None:
            with control.owner_writer(connection) as writer:
                cached = writer.execute('SELECT 1')
                with pytest.raises(sqlite3.OperationalError, match='full') as caught:
                    writer.execute('INSERT INTO payloads VALUES (zeroblob(2000000))')
                assert caught.value.sqlite_errorcode == sqlite3.SQLITE_FULL
                assert not connection.in_transaction
                def use_writer() -> None:
                    if operation == 'execute':
                        writer.execute('SELECT 1')
                    elif operation == 'executemany':
                        writer.executemany('INSERT INTO payloads VALUES (?)', [(b'later',)])
                    elif operation == 'fetch':
                        cached.fetchone()
                    else:
                        with writer:
                            pass
                with pytest.raises(StateConflict):
                    use_writer()
        with pytest.raises(StateConflict):
            exercise()
        assert connection.execute('SELECT COUNT(*) FROM payloads').fetchone() == (0,)


@pytest.mark.parametrize('entry', ['adapter', 'controller'])
def test_handled_sqlite_full_cannot_autocommit_later_owner_sql(setup: EraseSetup, monkeypatch: pytest.MonkeyPatch, entry: str) -> None:
    control, _owner, remote = setup
    state, request = applying_erase(control, remote)
    with control.raw_transaction() as connection:
        connection.execute('CREATE TABLE full_probe(value BLOB)')
    connect = control.connect
    def limited(*, readonly: bool = False) -> sqlite3.Connection:
        connection = connect(readonly=readonly)
        if not readonly:
            pages = connection.execute('PRAGMA page_count').fetchone()[0]
            connection.execute(f'PRAGMA max_page_count={pages}')
        return connection
    def action(writer: OwnerWriter) -> OperationBundle:
        with pytest.raises(sqlite3.OperationalError, match='full'):
            writer.execute('INSERT INTO full_probe VALUES (zeroblob(2000000))')
        writer.execute('INSERT INTO full_probe VALUES (?)', (b'later',))
        return OperationBundle({}, {}, {})
    def invoke() -> None:
        if entry == 'adapter':
            with control.backup_change_transaction(state) as writer:
                action(writer)
        else:
            control.transaction(state, action)
    with monkeypatch.context() as patch:
        patch.setattr(control, '_connect', limited)
        with pytest.raises(StateConflict):
            invoke()
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute('SELECT COUNT(*) FROM full_probe').fetchone() == (0,)
        assert reader.execute('SELECT status FROM data_backup_requests WHERE operation_id=?', (request.operation_id,)).fetchone() == ('recorded',)
    assert control.lookup(request.operation_id).committed_epoch is None
    assert control.read() == state


@pytest.mark.parametrize('action', ['ack', 'timeout', 'commit'])
def test_public_controller_keeps_registered_erase_status_consistent(setup: EraseSetup, action: str) -> None:
    control, owner, remote = setup
    state, request = waiting(control)
    receipt = remote.record(request, request.authenticate(SERVER, KEY))
    if action == 'ack':
        control.configure_backup_verifier(server_id=SERVER, auth_key=KEY)
        control.clock = lambda: 101.0
        payload: dict[str, object] = dict(server=SERVER, installation=state.installation_id, operation_id=state.operation_id,
                                          binding_digest=control.read_operation(request.operation_id)['binding_digest'],
                                          binding=asdict(request), receipt=asdict(receipt))
        result = control.record_backup_receipt(state, payload)
        assert result.phase == 'DRAINING'
        expected = 'recorded'
    elif action == 'timeout':
        control.clock = lambda: 131.0
        result = control.record_proved_unapplied(state, ownership=owner)
        assert result.phase == 'OPEN'
        assert control.lookup(request.operation_id).outcome == 'not_applied'
        expected = 'not_applied'
    else:
        state = recorded(control, remote, state)
        state = control.transition(state, phase='APPLYING')
        def delete(writer: OwnerWriter) -> OperationBundle:
            writer.execute("DELETE FROM turns WHERE text='target'")
            return OperationBundle({}, {}, {})
        result = control.transaction(state, delete)
        assert result.phase == 'RELOADING'
        assert control.lookup(request.operation_id).committed_epoch == 0
        expected = 'committed'
    with sqlite3.connect(control.db_path) as reader:
        row = reader.execute('SELECT status,receipt_json FROM data_backup_requests WHERE operation_id=?', (request.operation_id,)).fetchone()
        assert row[0] == expected
        assert (None if row[1] is None else json.loads(row[1])) == (None if action == 'timeout' else asdict(receipt))
        assert reader.execute("SELECT COUNT(*) FROM turns WHERE text='target'").fetchone() == (0 if action == 'commit' else 1,)
    assert control.backup_wait_status(request.operation_id) == expected


def test_rejected_verifier_configuration_preserves_offline_receipt(setup: EraseSetup) -> None:
    control, _owner, remote = setup
    state, request = applying_erase(control, remote)
    with control.view() as reader:
        before = control.verified_backup(reader, state)['receipt_json']
    verifier = control.verify_backup
    with pytest.raises(StateConflict):
        control.configure_backup_verifier(server_id=str(uuid4()), auth_key=b'wrong-key')
    with control.view() as reader:
        assert control.verified_backup(reader, state)['receipt_json'] == before
    assert control.verify_backup is verifier
    assert control.read() == state
    assert control.lookup(request.operation_id).committed_epoch is None


@pytest.mark.parametrize('replace_entry', [False, True])
def test_second_spawn_retires_only_the_captured_socket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replace_entry: bool) -> None:
    owned = tmp_path / 'owned'
    owned.mkdir()
    identity = owned.stat()
    binding = OwnedSocket.open(owned, 'inference.sock', device=identity.st_dev, inode=identity.st_ino)
    path = OwnedSocketPath(owned / 'inference.sock', binding=binding)
    child = SupervisorHarness(path, state_changed=lambda _: None)
    async def spawn(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        return cast(asyncio.subprocess.Process, SimpleNamespace(pid=1234, returncode=0))
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    async def exercise() -> None:
        await child.spawn()
        binding.bind_path.write_bytes(b'first socket')
        child.accept_ready_hello({'warm': True})
        if replace_entry:
            binding.bind_path.rename(owned / 'displaced')
            binding.bind_path.write_bytes(b'kept replacement')
        kept = binding.bind_path.stat()
        try:
            await child.spawn()
        except OSError:
            assert replace_entry
        if replace_entry:
            assert binding.bind_path.read_bytes() == b'kept replacement'
            assert binding.bind_path.stat().st_ino == kept.st_ino
        else:
            assert not binding.bind_path.exists(), 'previous captured socket was forgotten during replacement'
            assert isinstance(child.socket_path, OwnedSocketPath)
            second = child.socket_path.owned_binding
            second.bind_path.write_bytes(b'second socket')
            child.accept_ready_hello({'warm': True})
            await child.cleanup()
            assert not second.bind_path.exists()
    try:
        asyncio.run(exercise())
    finally:
        if isinstance(child.socket_path, OwnedSocketPath):
            child.socket_path.owned_binding.close()
        binding.close()


@pytest.mark.parametrize('entry', ['batch', 'single'])
@pytest.mark.parametrize('fault_point', ['iteration', 'binding'])
@pytest.mark.parametrize('change_rows', [False, True])
def test_in_progress_batch_never_steps_after_parameter_iteration_rolls_back(tmp_path: Path, fault_point: str, change_rows: bool, entry: str) -> None:
    control = EraseHarness(tmp_path)
    steps: list[bool] = []
    faults: list[bool] = []
    with sqlite3.connect(':memory:', isolation_level=None) as connection:
        connection.execute('CREATE TABLE batch_target(id INTEGER PRIMARY KEY, value INTEGER)')
        connection.execute('INSERT INTO batch_target VALUES (1,0)')
        connection.execute('CREATE TABLE payloads(value BLOB)')
        pages = connection.execute('PRAGMA page_count').fetchone()[0]
        assert connection.execute(f'PRAGMA max_page_count={pages}').fetchone()[0] == pages
        def trace(sql: str) -> None:
            if sql.startswith('UPDATE batch_target'):
                steps.append(connection.in_transaction)
        connection.set_trace_callback(trace)
        connection.execute('BEGIN IMMEDIATE')
        def roll_back() -> None:
            if faults:
                return
            assert steps == [True]
            with pytest.raises(sqlite3.OperationalError, match='full') as caught:
                connection.execute('INSERT INTO payloads VALUES (zeroblob(2000000))')
            assert caught.value.sqlite_errorcode == sqlite3.SQLITE_FULL
            assert not connection.in_transaction
            faults.append(True)
        class Parameters(Sequence[object]):
            def __len__(self) -> int:
                return 1

            @overload
            def __getitem__(self, index: int) -> object: ...

            @overload
            def __getitem__(self, index: slice) -> Sequence[object]: ...

            def __getitem__(self, index: int | slice) -> object:
                roll_back()
                values = (100 if change_rows else 0,)
                return values[index]
        def rows() -> Iterator[Sequence[object]]:
            yield (1 if change_rows else 0,)
            if fault_point == 'iteration':
                roll_back()
                yield (100 if change_rows else 0,)
            else:
                yield Parameters()
        def execute_batch() -> None:
            with control.owner_writer(connection) as writer:
                if entry == 'batch':
                    writer.executemany('UPDATE batch_target SET value=value+? WHERE id=1', rows())
                else:
                    for parameters in rows():
                        writer.execute('UPDATE batch_target SET value=value+? WHERE id=1', parameters)
        with pytest.raises(StateConflict):
            execute_batch()
        assert faults == [True]
        assert connection.execute('SELECT value FROM batch_target WHERE id=1').fetchone() == (0,)
        assert steps == [True], 'a batch statement started after SQLite rolled back'


@pytest.mark.parametrize('mapping', [False, True])
def test_guarded_batch_keeps_native_row_count_and_parameter_shapes(tmp_path: Path, mapping: bool) -> None:
    control = EraseHarness(tmp_path)
    with sqlite3.connect(':memory:', isolation_level=None) as connection:
        connection.execute('CREATE TABLE batch_target(value INTEGER)')
        connection.execute('INSERT INTO batch_target VALUES (0)')
        connection.execute('BEGIN IMMEDIATE')
        with control.owner_writer(connection) as writer:
            if mapping:
                result = writer.executemany('UPDATE batch_target SET value=value+:delta', [{'delta': 1}, {'delta': 2}])
            else:
                result = writer.executemany('UPDATE batch_target SET value=value+?', [(1,), [2]])
            assert result.rowcount == 2
            assert result.lastrowid is None
            assert connection.execute('SELECT value FROM batch_target').fetchone() == (3,)
        assert connection.in_transaction
        connection.rollback()
        assert connection.execute('SELECT value FROM batch_target').fetchone() == (0,)
