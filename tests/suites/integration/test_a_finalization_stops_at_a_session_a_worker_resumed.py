"""Main's finalization leaves a session a worker has resumed (R23, LD20).

A retry asked `live.owns`, which is per process: main's claim survives a commit it
never hears of, so a second pass read the worker's lease and closed a conversation
that was live. Through the real finalizer on a real store: the worker's commit is
the store transaction it runs, and what main can know of it is its slot metadata.

Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast

import pytest

from tests.utils.hosted_session import hosted_session
from therapy.knowledge import distill as knowledge_distill
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore, finalizer
from therapy.memory.lease import LeaseClock
from therapy.server import app as app_mod

pytestmark = [pytest.mark.integration]

_WITHIN_S = 5.0

type _Distill = Callable[..., Awaitable[knowledge_distill.DistillResult]]


def _an_open_session(store: MemoryStore) -> str:
    session_id = store.create_session()
    store.add_turn(session_id, "user", "voice", "en", "i had a long day")
    store.add_turn(session_id, "assistant", "voice", "en", "tell me about it")
    return session_id


def _closing_of(store: MemoryStore, session_id: str) -> tuple[object, object]:
    """Its `ended_at` and `summary`: what closing a session writes."""
    row = next(item for item in store.sessions() if item["id"] == session_id)
    return row["ended_at"], row["summary"]


def _hold_the_first_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[asyncio.Event, asyncio.Event]:
    """Pass 1 is the long part: held at its first model call, under the old lease."""
    reached, released = asyncio.Event(), asyncio.Event()
    real = cast(_Distill, knowledge_distill.distill_session)

    async def held(*args: object, **kwargs: object) -> knowledge_distill.DistillResult:
        if not reached.is_set():
            reached.set()
            await released.wait()
        return await real(*args, **kwargs)

    monkeypatch.setattr(knowledge_distill, "distill_session", held)
    return reached, released


async def _resumed_in_a_worker_during_the_first_pass(
    store: MemoryStore,
    session_id: str,
    reached: asyncio.Event,
    released: asyncio.Event,
    finishing: Callable[[], Awaitable[object]],
) -> None:
    await asyncio.wait_for(reached.wait(), _WITHIN_S)
    leases = LeaseClock(store.next_boot_epoch())
    with hosted_session(session_id):
        assert store.commit_session_lease(session_id, leases.mint())
        released.set()
        await asyncio.wait_for(finishing(), _WITHIN_S)


def test_catch_up_leaves_a_session_a_worker_resumed_during_its_first_pass(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: drop the check -> pass 2 reads the worker's lease and sets `ended_at`
    on a hosted session -> RED."""
    store = MemoryStore(data_dir)
    session_id = _an_open_session(store)
    reached, released = _hold_the_first_pass(monkeypatch)

    async def run() -> None:
        catching_up = asyncio.create_task(
            finalizer.finish_what_the_last_run_left(
                store,
                user_model=UserModel(data_dir),
                test_mode=True,
                is_hosted=app_mod._session_is_hosted,  # pyright: ignore[reportPrivateUsage]
            )
        )

        async def finished() -> None:
            await catching_up

        await _resumed_in_a_worker_during_the_first_pass(
            store, session_id, reached, released, finished
        )

    asyncio.run(run())

    assert _closing_of(store, session_id) == (None, None)


def test_manual_finalize_leaves_a_session_a_worker_resumed_during_its_first_pass(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Admitted while nobody held it, so its entry check has already passed. Mutation:
    `schedule_idle_session_finalization` drops the check -> `ended_at` set -> RED."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    store = MemoryStore(data_dir)
    session_id = _an_open_session(store)
    reached, released = _hold_the_first_pass(monkeypatch)

    async def run() -> None:
        status = finalizer.schedule_idle_session_finalization(
            session_id,
            is_hosted=app_mod._session_is_hosted,  # pyright: ignore[reportPrivateUsage]
        )
        assert status == "finalizing"

        async def finished() -> None:
            await finalizer.drain_session_finalizers(_WITHIN_S)

        await _resumed_in_a_worker_during_the_first_pass(
            store, session_id, reached, released, finished
        )

    asyncio.run(run())

    assert _closing_of(store, session_id) == (None, None)


def test_a_resume_landing_as_the_lease_is_read_is_seen_by_the_check_after_it(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R23's order: a slot exists from T1, so a lease a commit moved implies a hosted
    session, but only if the lease is read first. Mutation: check, then read -> the
    check misses it, and the lease it read writes -> `ended_at` set -> RED."""
    store = MemoryStore(data_dir)
    session_id = _an_open_session(store)
    leases = LeaseClock(store.next_boot_epoch())
    resumed: list[str] = []
    session_lease = store.session_lease

    def resume_lands_first(session: str) -> int:
        resumed.append(session)
        assert store.commit_session_lease(session, leases.mint())
        return session_lease(session)

    monkeypatch.setattr(store, "session_lease", resume_lands_first)

    async def run() -> list[str]:
        return await finalizer.finish_what_the_last_run_left(
            store,
            user_model=UserModel(data_dir),
            test_mode=True,
            is_hosted=lambda session: session in resumed,
        )

    asyncio.run(run())

    assert resumed == [session_id]
    assert _closing_of(store, session_id) == (None, None)


def test_a_session_nobody_resumed_is_still_finalized_by_its_first_pass(
    data_dir: Path,
) -> None:
    """The check stops a pass and no more. Mutation: always stop -> no closing -> RED."""
    store = MemoryStore(data_dir)
    session_id = _an_open_session(store)

    finished = asyncio.run(
        finalizer.finish_what_the_last_run_left(
            store,
            user_model=UserModel(data_dir),
            test_mode=True,
            is_hosted=app_mod._session_is_hosted,  # pyright: ignore[reportPrivateUsage]
        )
    )

    assert finished == [session_id]
    assert _closing_of(store, session_id)[0] is not None
