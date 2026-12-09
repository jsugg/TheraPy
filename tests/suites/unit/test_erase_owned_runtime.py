from __future__ import annotations

import asyncio
from collections.abc import Callable, Generator
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, Self, cast
from uuid import uuid4

import pytest

from tests.suites.unit.erase_harness import (
    EraseHarness,
    InferenceHarness,
    SupervisorHarness,
)
from therapy.data_operations import StateConflict
from therapy.inference import supervisor
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

OwnedInstallation = tuple[Path, DataDirOwnership, EraseHarness]


@pytest.fixture
def installation(monkeypatch: pytest.MonkeyPatch) -> Generator[OwnedInstallation]:
    temporary = TemporaryDirectory(prefix='erab-', dir='/tmp')
    root = Path(temporary.name)
    monkeypatch.setattr("therapy.data_operations.tempfile.gettempdir", lambda: str(root))
    owner = DataDirOwnership.take(ownership_lock(root / 'voice-workers.json'))
    assert owner is not None
    control = EraseHarness(root)
    control.initialize(owner, boot_id=str(uuid4()))
    try:
        yield root, owner, control
    finally:
        owner.release()
        temporary.cleanup()


async def exercise_socket(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    service = InferenceHarness(path)
    service.model_states = dict.fromkeys(('stt', 'tts', 'recall'), 'ready')

    async def spawn(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        assert kwargs['env']['THERAPY_INFERENCE_SOCKET'] == str(path)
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
    monkeypatch.setattr(service, '_load', idle)
    monkeypatch.setattr(service, '_dispatch', idle)
    monkeypatch.setattr(service, '_heartbeat_states', idle)
    child = SupervisorHarness(path, state_changed=lambda _: None)
    await child.spawn()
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

        await service.hello(cast(Any, SimpleNamespace(send=send)), 'synthetic-hello')
        assert messages[0]['warm'] is True
        assert messages[0]['id'] == 'synthetic-hello'
        events.append('hello')
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        supervisor.remove_socket(path)
    assert events == ['spawn', 'bound', 'hello', 'shutdown']
    assert not path.exists()


@pytest.mark.parametrize('long_alias', [False, True])
def test_owned_runtime_bind_preserves_legacy_socket(installation: OwnedInstallation, monkeypatch: pytest.MonkeyPatch, long_alias: bool) -> None:
    root, owner, control = installation
    legacy = root / 'inference.sock'
    legacy.write_bytes(b'kept legacy socket-name file')
    asyncio.run(exercise_socket(supervisor.socket_path_for(root), monkeypatch))
    assert not legacy.exists(), 'positive witness: the legacy path really unlinked it'
    legacy.write_bytes(b'kept legacy socket-name file')
    before = legacy.stat(), legacy.read_bytes()
    runtime = control.prepare_owned_runtime(owner, expected=control.read(), force_alias=long_alias)
    assert runtime.checked_socket().parent.is_symlink() is long_alias
    asyncio.run(exercise_socket(runtime.checked_socket(), monkeypatch))
    assert legacy.exists(), 'owned spawn/bind/shutdown unlinked the kept legacy entry'
    assert (legacy.stat().st_ino, legacy.read_bytes()) == (before[0].st_ino, before[1])


@pytest.mark.parametrize('damage', ['missing', 'replaced'])
def test_owned_runtime_refuses_changed_parent(installation: OwnedInstallation, damage: str) -> None:
    _root, owner, control = installation
    runtime = control.prepare_owned_runtime(owner, expected=control.read())
    original = runtime.checked_socket().parent
    displaced = original.with_name(original.name + '-displaced')
    original.rename(displaced)
    if damage == 'replaced':
        original.mkdir()
        (original / 'inference.sock').write_bytes(b'kept replacement')
    with pytest.raises(StateConflict):
        runtime.checked_socket()
    if damage == 'replaced':
        assert (original / 'inference.sock').read_bytes() == b'kept replacement'


@pytest.mark.parametrize("fault", ["ownership", "revision", "format"])
def test_runtime_setup_refuses_before_creating_children(installation: OwnedInstallation, fault: str) -> None:
    from therapy.control_format import ControlFormatError
    from therapy.data_operations import OwnershipRequired

    root, owner, control = installation
    expected = control.read()
    error = StateConflict
    if fault == "ownership":
        owner.release()
        error = OwnershipRequired
    elif fault == "revision":
        control.transition(expected, phase="OPEN")
    else:
        (root / ".data-control-format.json").write_text('{"format_version":999}')
        error = ControlFormatError
    before = set(root.iterdir())
    with pytest.raises(error):
        control.prepare_owned_runtime(owner, expected=expected)
    assert set(root.iterdir()) == before
    with control.view() as reader:
        assert not reader.execute("SELECT 1 FROM sqlite_schema WHERE name='data_owned_runtime'").fetchall()
