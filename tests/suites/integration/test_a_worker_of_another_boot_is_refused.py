"""A worker of another boot is refused (C2 §3, Restart).

Main mints one `boot_id` as it starts and passes it to every worker it spawns. The
worker refuses a command of any other boot (`error{foreign_boot}`, unit-tested in
`test_a_commands_prefix_runs_before_any_earlier_body.py`), and its `hello` echoes the
boot it serves, so main can refuse a worker of another boot in turn: never warm,
never attached, never handed a conversation.

Real worker processes through the real supervisor, with the lane's stand-in warm-up
and test mode, so no model and no inference service is in the way. A worker of
another boot is the real entry point spawned under another `--boot-id`.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import time
import uuid
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Final

import pytest

from therapy.supervision import LivenessSettings
from therapy.voice.workers import supervisor as supervisor_module
from therapy.voice.workers.client import WorkerClient
from therapy.voice.workers.settings import VOICE_WORKERS_ENV
from therapy.voice.workers.supervisor import START_EVENT, WorkerSupervisor

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

_OURS: Final = uuid.uuid4().hex
_FOREIGN: Final = uuid.uuid4().hex
_FAST: Final = LivenessSettings(interval_s=0.05, deadline_s=0.5, misses=3)
#: Far beyond a stand-in warm-up, so only a refusal can end a start before it.
_WARM_DEADLINE_S: Final = 60.0
_WITHIN_S: Final = 20.0

type _Events = list[tuple[str, dict[str, object]]]


@pytest.fixture(autouse=True)
def test_mode_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    """No inference service to say hello to: the stand-in warm-up is all there is."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv(VOICE_WORKERS_ENV, "1")
    monkeypatch.delenv("THERAPY_INFERENCE_SOCKET", raising=False)


def _recorded(monkeypatch: pytest.MonkeyPatch) -> _Events:
    events: _Events = []

    def record(name: str, **fields: object) -> None:
        events.append((name, fields))

    monkeypatch.setattr(supervisor_module, "emit_event", record)
    return events


async def _until(predicate: Callable[[], bool], message: str) -> None:
    deadline = time.monotonic() + _WITHIN_S
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(message)
        await asyncio.sleep(0.01)


@asynccontextmanager
async def _supervised(
    monkeypatch: pytest.MonkeyPatch, *, spawned_under: str
) -> AsyncGenerator[WorkerSupervisor]:
    """One slot under our boot, whose child is spawned under `spawned_under`."""
    directory = Path(tempfile.mkdtemp(prefix="therapy-boot-", dir="/tmp"))
    slot = WorkerSupervisor(
        directory / "worker.sock",
        index=1,
        worker_count=1,
        boot_id=_OURS,
        state_changed=lambda _warm: None,
        liveness=_FAST,
        warm_timeout_s=_WARM_DEADLINE_S,
    )
    spawn = slot._spawn  # pyright: ignore[reportPrivateUsage]

    async def spawned() -> asyncio.subprocess.Process:
        slot.boot_id = spawned_under
        try:
            return await spawn()
        finally:
            slot.boot_id = _OURS

    monkeypatch.setattr(slot, "_spawn", spawned)
    running = asyncio.create_task(slot.run())
    try:
        yield slot
    finally:
        await slot.stop()
        running.cancel()
        with suppress(asyncio.CancelledError):
            await running
        shutil.rmtree(directory, ignore_errors=True)


async def _hello(socket_path: Path) -> dict[str, object]:
    client = WorkerClient(socket_path, worker_count=1)
    try:
        return await client.hello(deadline_s=5.0)
    finally:
        await client.close()


def test_a_worker_says_which_boot_it_serves(monkeypatch: pytest.MonkeyPatch) -> None:
    """RED at HEAD: the hello names no boot, so main has nothing to refuse it by."""

    async def exercise() -> dict[str, object]:
        async with _supervised(monkeypatch, spawned_under=_OURS) as slot:
            await asyncio.wait_for(slot.wait_warm(), _WITHIN_S)
            return await _hello(slot.socket_path)

    hello = asyncio.run(exercise())

    print(f"[boot] ours={_OURS} hello={hello}")
    assert hello.get("boot_id") == _OURS, "a warm worker's hello names no boot"


def test_a_worker_answering_for_another_boot_is_refused_and_never_warm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RED at HEAD: main reads only pid, index and incarnation, so a worker of another
    boot is warm and attached. Mutation: drop the boot check -> RED."""
    events = _recorded(monkeypatch)

    def refusals() -> list[dict[str, object]]:
        return [
            fields
            for name, fields in events
            if name == START_EVENT and fields.get("error_type") == "ForeignBoot"
        ]

    async def exercise() -> tuple[bool, list[dict[str, object]]]:
        async with _supervised(monkeypatch, spawned_under=_FOREIGN) as slot:
            await _until(
                lambda: slot.ever_warm or bool(refusals()),
                "the worker of another boot was neither refused nor warm",
            )
            return slot.ever_warm, refusals()

    ever_warm, refused = asyncio.run(exercise())

    print(f"[boot] ours={_OURS} foreign={_FOREIGN} warm={ever_warm} refused={refused}")
    assert not ever_warm, "main counted a worker of another boot warm"
    assert refused, "main ended a worker of another boot without saying why"
    assert refused[0].get("outcome") == "error"
