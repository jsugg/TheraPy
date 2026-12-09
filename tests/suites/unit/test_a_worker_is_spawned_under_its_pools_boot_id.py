"""A worker is spawned under its pool's boot id (C2 §3, Restart).

Main mints one `boot_id` as it starts and passes it to every worker it spawns, a
replacement included, so a worker can refuse a command from any other boot.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from typing import cast

import pytest

from therapy.supervision import LivenessSettings
from therapy.voice.workers.__main__ import build_parser
from therapy.voice.workers.supervisor import WorkerPoolSupervisor, WorkerSupervisor


def _pool(worker_count: int) -> WorkerPoolSupervisor:
    return WorkerPoolSupervisor(
        worker_count=worker_count,
        state_changed=lambda _state: None,
        liveness=LivenessSettings.from_env({}, prefix="THERAPY_WORKER"),
        warm_timeout_s=1.0,
    )


async def _spawned_argv(slot: WorkerSupervisor) -> list[str]:
    captured: list[str] = []

    async def at_the_process_boundary(*argv: str, **_: object) -> object:
        captured.extend(argv)
        return object()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(asyncio, "create_subprocess_exec", at_the_process_boundary)
        await slot._spawn()  # pyright: ignore[reportPrivateUsage]
    return captured


def test_a_pool_mints_one_boot_id_and_every_spawn_carries_it() -> None:
    async def scenario() -> tuple[str, list[list[str]]]:
        pool = _pool(2)
        try:
            slots: Sequence[WorkerSupervisor] = cast(
                Sequence[WorkerSupervisor],
                pool._slots,  # pyright: ignore[reportPrivateUsage]
            )
            spawned = [await _spawned_argv(slot) for slot in slots]
            # A replacement is a new incarnation of the same boot.
            spawned.append(await _spawned_argv(slots[0]))
            return pool.boot_id, spawned
        finally:
            await pool.stop()

    boot_id, spawned = asyncio.run(scenario())

    assert uuid.UUID(hex=boot_id).hex == boot_id
    parsed = [build_parser().parse_args(argv[3:]) for argv in spawned]
    assert [args.boot_id for args in parsed] == [boot_id] * 3
    assert [args.index for args in parsed] == [1, 2, 1]


def test_each_boot_has_its_own_id() -> None:
    async def scenario() -> tuple[str, str]:
        first, second = _pool(1), _pool(1)
        try:
            return first.boot_id, second.boot_id
        finally:
            await first.stop()
            await second.stop()

    first, second = asyncio.run(scenario())

    assert first != second


def test_a_worker_cannot_start_without_a_boot_id() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--index", "1", "--socket", "/tmp/worker.sock"])
