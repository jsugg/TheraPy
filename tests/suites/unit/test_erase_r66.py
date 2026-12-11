from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import stat
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import IO, Any, Self, cast
from uuid import uuid4

import pytest

from tests.suites.unit.erase_harness import (
    EraseHarness,
    InferenceHarness,
    RecorderHarness,
    SupervisorHarness,
)
from tests.suites.unit.test_erase_backup_wait import (
    KEY,
    SERVER,
    EraseSetup,
    apply,
    finish,
    owner_image,
    recorded,
    reopen,
    waiting,
)
from tests.suites.unit.test_erase_backup_wait import (
    setup as setup,
)
from tests.suites.unit.test_erase_owned_runtime import OwnedInstallation
from tests.suites.unit.test_erase_owned_runtime import (
    installation as installation,
)
from therapy.backup_receipts import (
    BackupBinding,
    BackupReceipt,
    BackupRecorder,
    BackupRefused,
    verify_receipt,
)
from therapy.data_operations import (
    Control,
    ControlDamaged,
    StateConflict,
)
from therapy.inference import supervisor


def _configure(control: EraseHarness) -> None:
    configure = getattr(control, '_configure_backup_verifier', None)
    if configure is not None:
        configure(server_id=SERVER, auth_key=KEY)


def applying_erase(control: EraseHarness, remote: BackupRecorder) -> tuple[Control, BackupBinding]:
    state, request = waiting(control)
    state = recorded(control, remote, state)
    for phase in ('APPLYING',):
        state = control.transition(state, phase=phase)
    return state, request


class Interrupted(RuntimeError):
    pass


def test_r66_nested_connection_cannot_commit_without_witness(setup: EraseSetup) -> None:
    control, _owner, remote = setup
    state, request = applying_erase(control, remote)
    before = owner_image(control)
    def interrupted() -> None:
        with control.backup_change_transaction(state) as writer:
            with writer:
                writer.execute("DELETE FROM turns WHERE text='target'")
            raise Interrupted('before deletion witness')

    with pytest.raises((Interrupted, StateConflict)):
        interrupted()
    assert owner_image(control) == before, 'nested connection scope committed owner SQL without its witness'
    assert control.lookup(request.operation_id).committed_epoch is None


def test_r66_committed_delete_cannot_be_reported_unapplied_after_restart(setup: EraseSetup) -> None:
    control, owner, remote = setup
    state, request = waiting(control)
    state = apply(control, recorded(control, remote, state))
    control = reopen(control.root)
    state = control.initialize(owner, boot_id=str(uuid4()))
    with pytest.raises(StateConflict):
        control.finish(state, outcome='not_applied')
    assert control.lookup(request.operation_id).committed_epoch == state.active_epoch
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute("SELECT COUNT(*) FROM turns WHERE text='target'").fetchone()[0] == 0


def test_r66_interrupted_reservation_cannot_report_complete(setup: EraseSetup) -> None:
    control, owner, _remote = setup
    state = control.begin(control.issue_id(), kind='delete', expected=control.read())
    operation = state.operation_id
    assert operation is not None
    control = reopen(control.root)
    state = control.initialize(owner, boot_id=str(uuid4()))
    before = owner_image(control)
    with pytest.raises(StateConflict):
        control.finish(state, outcome='complete')
    assert owner_image(control) == before
    assert control.lookup(operation).outcome is None


@pytest.mark.parametrize('phase', ['DRAINING', 'APPLYING', 'RELOADING'])
def test_r66_backup_deadline_does_not_leak_into_later_phase(setup: EraseSetup, phase: str) -> None:
    control, _owner, remote = setup
    state, request = waiting(control)
    assert control.read_operation(request.operation_id)['deadline'] == 130
    state = recorded(control, remote, state, now=102)
    for step in ['DRAINING', 'APPLYING']:
        if step != 'DRAINING':
            state = control.transition(state, phase=step)
        if step == phase:
            break
    if phase == 'RELOADING':
        with control.backup_change_transaction(state) as writer:
            writer.execute("DELETE FROM turns WHERE text='target'")
    detail = control.read_operation(request.operation_id)
    assert (detail['deadline'], detail['deadline_stage'], detail['stage_started']) == (
        (402.0, 'DRAINING', 102.0) if phase == 'DRAINING' else (None, None, None)
    ), 'backup deadline leaked into a later stage'


def test_r66_failed_rpc_cannot_return_the_next_operation(setup: EraseSetup) -> None:
    control, owner, _remote = setup
    state, request = waiting(control)
    second: list[Control] = []

    async def rpc(*args: Any) -> BackupReceipt:
        control.expire_backup_wait(state, ownership=owner, now=131)
        second.append(control.begin(control.issue_id(), kind='delete', expected=control.read()))
        raise ConnectionError('late failure of first operation')

    try:
        result = asyncio.run(control.request_backup_receipt(state, rpc=rpc, ownership=owner, auth_key=KEY, now=lambda: 101))
    except StateConflict:
        result = None
    assert second
    assert result is None or result.operation_id == request.operation_id, 'K1 failure returned K2 authority'
    assert control.read() == second[0]


async def _runtime_cycle(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    async def spawn(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        events.append('spawn')
        return cast(asyncio.subprocess.Process, SimpleNamespace(pid=1234))

    async def idle(*args: Any) -> None:
        await asyncio.Event().wait()

    class Bound:
        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: Any) -> None:
            events.append('shutdown')

        async def serve_forever(self) -> None:
            events.append('bound')
            await asyncio.Event().wait()

    async def bind(handler: Callable[..., object], *, path: Path) -> Bound:
        with Path(path).open('xb') as output:
            output.write(b'synthetic bound socket')
        return Bound()

    monkeypatch.setattr(supervisor.asyncio, 'create_subprocess_exec', spawn)
    monkeypatch.setattr(asyncio, 'start_unix_server', bind)
    child = SupervisorHarness(path, state_changed=lambda _: None)
    await child.spawn()
    service = InferenceHarness(child.socket_path)
    service.model_states = dict.fromkeys(('stt', 'tts', 'recall'), 'ready')
    for method in ('_load', '_dispatch', '_heartbeat_states'):
        monkeypatch.setattr(service, method, idle)
    task = asyncio.create_task(service.run())
    try:
        for _ in range(20):
            await asyncio.sleep(0)
            if 'bound' in events:
                break
        assert 'bound' in events
        messages: list[dict[str, object]] = []

        async def send(message: dict[str, object]) -> None:
            messages.append(message)

        await service.hello(cast(Any, SimpleNamespace(send=send)), 'r66-hello')
        assert messages[0]['id'] == 'r66-hello'
        assert messages[0]['warm'] is True
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        supervisor.remove_socket(child.socket_path)
    assert events == ['spawn', 'bound', 'shutdown']


@pytest.mark.parametrize('long_alias', [False, True])
@pytest.mark.parametrize('cut', ['spawn', 'bind', 'shutdown'])
def test_r66_socket_consumers_keep_the_checked_directory(installation: OwnedInstallation, monkeypatch: pytest.MonkeyPatch, long_alias: bool, cut: str) -> None:
    _root, owner, control = installation
    runtime = control.prepare_owned_runtime(owner, expected=control.read(), force_alias=long_alias)
    path = runtime.checked_socket()
    parent = path.parent.resolve()
    displaced = parent.with_name(parent.name + '-displaced')
    original_unlink, relative_unlink, original_open = Path.unlink, os.unlink, Path.open
    replaced: list[bool] = []
    saved: list[tuple[Path, int]] = []

    def replace_parent() -> None:
        if replaced:
            return
        replaced.append(True)
        parent.rename(displaced)
        parent.mkdir()
        kept = parent / path.name
        kept.write_bytes(b'kept replacement socket-name entry')
        saved.append((kept, kept.stat().st_ino))

    def opening(target: Path, mode: str='r', *args: Any, **kwargs: Any) -> IO[Any]:
        if cut == 'bind' and target.name == path.name and mode == 'xb':
            replace_parent()
        return original_open(target, mode, *args, **kwargs)

    def unlink(target: Path, *args: Any, **kwargs: Any) -> None:
        if cut == 'shutdown' and target.name == path.name and target.exists():
            replace_parent()
        return original_unlink(target, *args, **kwargs)

    def unlink_relative(target: str | bytes | os.PathLike[str] | os.PathLike[bytes], *args: Any, **kwargs: Any) -> None:
        if cut == 'shutdown' and kwargs.get('dir_fd') is not None:
            replace_parent()
        return relative_unlink(target, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', opening)
    monkeypatch.setattr(Path, 'unlink', unlink)
    monkeypatch.setattr(os, 'unlink', unlink_relative)
    if cut == 'spawn':
        replace_parent()
    asyncio.run(_runtime_cycle(path, monkeypatch))
    assert replaced, 'parent replacement schedule did not execute'
    kept, inode = saved[-1]
    assert kept.exists(), 'cleanup followed the replacement pathname'
    assert kept.read_bytes() == b'kept replacement socket-name entry'
    assert kept.stat().st_ino == inode


@pytest.mark.parametrize('damage', ['signature', 'receipt_id', 'installation', 'epoch'])
def test_r66_restart_revalidates_persisted_receipt_before_owner_sql(setup: EraseSetup, damage: str) -> None:
    control, owner, remote = setup
    state, request = applying_erase(control, remote)
    before = owner_image(control)
    with control.raw_transaction() as writer:
        row = writer.execute('SELECT receipt_json,binding_json FROM data_backup_requests WHERE operation_id=?', (request.operation_id,)).fetchone()
        receipt, binding = json.loads(row[0]), json.loads(row[1])
        if damage == 'signature':
            receipt['signature'] = '0' * 64
        elif damage == 'receipt_id':
            changed = remote.receipt(request, 'not-a-uuid')
            receipt = dict(changed.__dict__)
        else:
            binding[damage if damage == 'epoch' else 'installation_id'] = 99 if damage == 'epoch' else str(uuid4())
            changed = replace(request, **binding)
            signed = remote.receipt(changed, receipt['receipt_id'])
            receipt = dict(signed.__dict__)
        writer.execute('UPDATE data_backup_requests SET receipt_json=?,binding_json=?,binding_digest=? WHERE operation_id=?', (json.dumps(receipt), json.dumps(binding), replace(request, **binding).digest, request.operation_id))
    control = reopen(control.root)
    state = control.initialize(owner, boot_id=str(uuid4()))
    _configure(control)
    entered: list[bool] = []
    def change() -> None:
        with control.backup_change_transaction(state) as writer:
            entered.append(True)
            writer.execute("DELETE FROM turns WHERE text='target'")

    with pytest.raises((ControlDamaged, BackupRefused, StateConflict)):
        change()
    assert entered == [], 'invalid local ACK reached the owner transaction body'
    assert owner_image(control) == before


@pytest.mark.parametrize('method', ['record', 'lookup'])
def test_r66_receiver_requires_its_persisted_identity(setup: EraseSetup, method: str) -> None:
    control, _owner, remote = setup
    _state, request = waiting(control)
    first = remote.record(request, request.authenticate(SERVER, KEY))
    assert verify_receipt(first, request, server_id=SERVER, auth_key=KEY)
    with sqlite3.connect(remote.path) as writer:
        writer.execute('DELETE FROM backup_server')
    for server in (SERVER, str(uuid4())):
        reopened = RecorderHarness(remote.path, server_id=server, auth_key=KEY)
        with pytest.raises(BackupRefused):
            getattr(reopened, method)(request, request.authenticate(server, KEY))
    with sqlite3.connect(remote.path) as reader:
        assert reader.execute('SELECT COUNT(*) FROM backup_requests').fetchone()[0] == 1
        assert reader.execute('SELECT COUNT(*) FROM backup_server').fetchone()[0] == 0


def test_r66_rpc_returning_after_own_budget_never_records_ack(setup: EraseSetup, monkeypatch: pytest.MonkeyPatch) -> None:
    control, owner, remote = setup
    state, request = waiting(control)
    original_wait = asyncio.wait_for
    clock = [100.0]
    cancellation: list[bool] = []

    async def wait(awaitable: Awaitable[BackupReceipt], timeout: float) -> BackupReceipt:
        return await original_wait(awaitable, timeout=0.001)

    async def rpc(bound: BackupBinding, auth: str) -> BackupReceipt:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation.append(True)
            clock[0] = 111.0
            return remote.record(bound, auth)
        raise AssertionError('waiting RPC completed without cancellation')

    before = owner_image(control)
    monkeypatch.setattr(asyncio, 'wait_for', wait)
    state = asyncio.run(control.request_backup_receipt(state, rpc=rpc, ownership=owner, auth_key=KEY, now=lambda: clock[0]))
    assert cancellation == [True]
    assert control.backup_wait_status(request.operation_id) == 'Waiting for the backup machine. Nothing has been deleted.'
    assert owner_image(control) == before
    assert recorded(control, remote, state, now=112).operation_id == request.operation_id


@pytest.mark.parametrize('outcome', ['not_applied', 'complete'])
def test_r66_eviction_removes_local_binding_preserves_remote_tombstone(setup: EraseSetup, outcome: str) -> None:
    control, owner, remote = setup
    state, request = waiting(control)
    receipt = remote.record(request, request.authenticate(SERVER, KEY))
    if outcome == 'not_applied':
        control.expire_backup_wait(state, ownership=owner, now=131)
    else:
        state = apply(control, recorded(control, remote, state))
        finish(control, owner, state)
    control.forget_details(request.operation_id)
    lookup = control.lookup(request.operation_id)
    assert lookup.consumed
    assert lookup.detail_expired
    assert lookup.outcome == outcome
    with sqlite3.connect(control.db_path) as reader:
        assert reader.execute('SELECT * FROM data_backup_requests WHERE operation_id=?', (request.operation_id,)).fetchall() == [], 'expired local selection detail remains'
    assert remote.lookup(request, request.authenticate(SERVER, KEY)) == receipt


def test_r66_overlong_alias_refuses_before_registration(installation: OwnedInstallation, monkeypatch: pytest.MonkeyPatch) -> None:
    root, owner, control = installation
    temp = root / ('t' * 140)
    temp.mkdir()
    monkeypatch.setattr('therapy.data_operations.tempfile.gettempdir', lambda: str(temp))
    before = set(root.rglob('*'))
    with pytest.raises(StateConflict, match='socket|path|runtime'):
        control.prepare_owned_runtime(owner, expected=control.read(), force_alias=True)
    assert set(root.rglob('*')) == before
    with control.view() as reader:
        assert not reader.execute("SELECT 1 FROM sqlite_schema WHERE name='data_owned_runtime'").fetchall()


def test_r66_runtime_mode_and_durable_manifest_match(installation: OwnedInstallation) -> None:
    root, owner, control = installation
    previous = os.umask(0)
    try:
        runtime = control.prepare_owned_runtime(owner, expected=control.read(), force_alias=True)
    finally:
        os.umask(previous)
    path = runtime.checked_socket()
    with control.view() as reader:
        manifest = json.loads(reader.execute('SELECT manifest_json FROM data_owned_runtime').fetchone()[0])
    assert manifest['socket'] == str(path)
    for name, dev, inode in manifest['identities']:
        current = Path(name).lstat()
        assert (current.st_dev, current.st_ino) == (dev, inode)
        if stat.S_ISDIR(current.st_mode) and Path(name) != root:
            assert stat.S_IMODE(current.st_mode) == 0o700


def test_r66_receiver_uses_full_synchronous_transaction(setup: EraseSetup, monkeypatch: pytest.MonkeyPatch) -> None:
    control, _owner, remote = setup
    _state, request = waiting(control)
    connect = remote.connect
    seen: list[int] = []

    class Connection:
        def __init__(self, connection: sqlite3.Connection) -> None:
            self.connection = connection

        def __getattr__(self, name: str) -> Any:
            return getattr(self.connection, name)

        def commit(self) -> None:
            seen.append(self.connection.execute('PRAGMA synchronous').fetchone()[0])
            return self.connection.commit()

    monkeypatch.setattr(remote, '_connect', lambda: Connection(connect()))
    receipt = remote.record(request, request.authenticate(SERVER, KEY))
    assert seen == [2]
    assert verify_receipt(receipt, request, server_id=SERVER, auth_key=KEY)


@pytest.mark.parametrize('component', ['database', 'parent'])
def test_r66_lookup_repeats_durability_before_ack(setup: EraseSetup, monkeypatch: pytest.MonkeyPatch, component: str) -> None:
    control, _owner, remote = setup
    _state, request = waiting(control)
    original = remote.record(request, request.authenticate(SERVER, KEY))
    fsync = os.fsync
    seen: list[Path] = []

    def fail(fd: int) -> None:
        path = Path(f'/proc/self/fd/{fd}').resolve()
        seen.append(path)
        if path == (remote.path if component == 'database' else remote.path.parent):
            raise OSError('uncertain durability')
        return fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'fsync', fail)
        with pytest.raises(BackupRefused):
            remote.lookup(request, request.authenticate(SERVER, KEY))
    assert seen
    assert remote.lookup(request, request.authenticate(SERVER, KEY)) == original
