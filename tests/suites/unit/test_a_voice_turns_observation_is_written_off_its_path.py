"""A stored voice turn's observation is written behind the turn, and never lost to it.

The turn row is durable as `observation_state='pending'` before its observation is
handed over, so the write may be slow, may fail, and may never start: the turn is not
held for it, the pipeline's teardown waits for it, and what it did not write stays
pending for the drain.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from therapy.integrations.pipecat import pipeline
from therapy.knowledge.user_model import UserModel
from therapy.memory.store import MemoryStore

_Outcomes = list[tuple[str, str]]


def _writes(
    write: Callable[..., object], outcomes: _Outcomes, loop: asyncio.AbstractEventLoop | None = None
) -> pipeline._TurnObservationWrites:  # pyright: ignore[reportPrivateUsage]
    return pipeline._TurnObservationWrites(  # pyright: ignore[reportPrivateUsage]
        asyncio.get_running_loop() if loop is None else loop,
        write,
        lambda artifact, outcome: outcomes.append((artifact, outcome)),
    )


def _voice_turn(store: MemoryStore, session_id: str, text: str) -> int:
    return store.add_turn(session_id, "user", "voice", "en", text, pending_observation=True)


def _observation_state(store: MemoryStore, turn_id: int) -> str | None:
    with closing(sqlite3.connect(store.db_path)) as connection:
        [(state,)] = connection.execute(
            "SELECT observation_state FROM turns WHERE id = ?", (turn_id,)
        ).fetchall()
    return state


def _inbox(model: UserModel) -> list[str]:
    return [str(row["text"]) for row in model.pending_observations(include_processed=True)]


def _held(model: UserModel, only: str) -> tuple[Callable[..., object], threading.Event, threading.Event]:
    """`add_observation`, stalled for the words `only` until released."""
    entered, release = threading.Event(), threading.Event()

    def write(text: str, **turn: Any) -> int | None:
        if text == only:
            entered.set()
            assert release.wait(30.0), "the held observation was never released"
            # Past the release, so a drain that did not wait reads the turn before this lands.
            time.sleep(0.2)
        return model.add_observation(text, **turn)

    return write, entered, release


def _other_tasks() -> list[asyncio.Task[Any]]:
    return [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]


def test_a_stalled_observation_does_not_hold_the_turn_and_teardown_waits_for_it(
    tmp_path: Path,
) -> None:
    store, model = MemoryStore(tmp_path), UserModel(tmp_path)
    session_id = store.create_session()
    words = "I keep bees on the roof."
    turn_id = _voice_turn(store, session_id, words)
    write, entered, release = _held(model, words)
    outcomes: _Outcomes = []

    async def scenario() -> None:
        writes = _writes(write, outcomes)
        try:
            # From a worker thread, as the turn's persistence hands it over.
            await asyncio.wait_for(
                asyncio.to_thread(
                    writes.start,
                    words,
                    session_id=session_id,
                    language="en",
                    client_turn_id=None,
                    source_turn_id=turn_id,
                ),
                2.0,
            )
            assert await asyncio.to_thread(entered.wait, 5.0), "the observation write never started"
            assert _observation_state(store, turn_id) == "pending"
            assert _inbox(model) == []
            assert outcomes == []
            drain = asyncio.create_task(writes.drain())
            await asyncio.sleep(0.1)
            assert not drain.done(), "teardown went on past an observation still being written"
        finally:
            release.set()
        await asyncio.wait_for(drain, 10.0)
        assert _observation_state(store, turn_id) == "recorded"
        assert _inbox(model) == [words]
        assert outcomes == [("observation", "success")]
        assert _other_tasks() == [], "an observation task outlived the drain"

    asyncio.run(scenario())


def test_a_failed_observation_leaves_the_turn_pending_and_the_drain_recovers_it(
    tmp_path: Path,
) -> None:
    store, model = MemoryStore(tmp_path), UserModel(tmp_path)
    session_id = store.create_session()
    words = "My sister moved to Porto."
    turn_id = _voice_turn(store, session_id, words)
    outcomes: _Outcomes = []

    def failing(text: str, **turn: Any) -> int | None:
        del text, turn
        raise sqlite3.OperationalError("database is locked")

    async def scenario() -> None:
        writes = _writes(failing, outcomes)
        writes.start(
            words, session_id=session_id, language="en", client_turn_id=None, source_turn_id=turn_id,
        )
        await asyncio.wait_for(writes.drain(), 10.0)
        assert _other_tasks() == []

    asyncio.run(scenario())
    assert outcomes == [("observation", "error")]
    assert _observation_state(store, turn_id) == "pending"
    assert _inbox(model) == []
    # What a restart, or the next turn's write, does with a turn left pending.
    assert model.drain_pending_turn_observations() == 1
    assert _observation_state(store, turn_id) == "recorded"
    assert _inbox(model) == [words]


def test_an_observation_handed_to_a_loop_that_is_gone_stays_pending(tmp_path: Path) -> None:
    store, model = MemoryStore(tmp_path), UserModel(tmp_path)
    session_id = store.create_session()
    words = "The loop was gone before I was written."
    turn_id = _voice_turn(store, session_id, words)
    outcomes: _Outcomes = []
    gone = asyncio.new_event_loop()
    gone.close()

    writes = _writes(model.add_observation, outcomes, gone)
    writes.start(
        words, session_id=session_id, language="en", client_turn_id=None, source_turn_id=turn_id,
    )

    assert outcomes == [("observation", "error")]
    assert _observation_state(store, turn_id) == "pending"
    assert model.drain_pending_turn_observations() == 1
    assert _inbox(model) == [words]


def test_a_later_turns_observation_landing_first_keeps_turn_order_and_one_row_each(
    tmp_path: Path,
) -> None:
    store, model = MemoryStore(tmp_path), UserModel(tmp_path)
    session_id = store.create_session()
    first, second = "First I said this.", "Then I said that."
    first_id = _voice_turn(store, session_id, first)
    second_id = _voice_turn(store, session_id, second)
    write, entered, release = _held(model, first)
    outcomes: _Outcomes = []

    async def scenario() -> None:
        writes = _writes(write, outcomes)
        try:
            writes.start(
                first, session_id=session_id, language="en",
                client_turn_id="turn-first", source_turn_id=first_id,
            )
            assert await asyncio.to_thread(entered.wait, 5.0)
            writes.start(
                second, session_id=session_id, language="en",
                client_turn_id="turn-second", source_turn_id=second_id,
            )
            deadline = time.monotonic() + 10.0
            while _observation_state(store, second_id) != "recorded":
                assert time.monotonic() < deadline, "the later turn's observation never landed"
                await asyncio.sleep(0.01)
            # The later write recorded the earlier turn first, in its own transaction.
            assert _observation_state(store, first_id) == "recorded"
            assert _inbox(model) == [first, second]
        finally:
            release.set()
        await asyncio.wait_for(writes.drain(), 10.0)

    asyncio.run(scenario())
    assert _inbox(model) == [first, second]
    assert outcomes == [("observation", "success"), ("observation", "success")]


def test_a_cancelled_teardown_does_not_abandon_the_observation_it_waited_for(
    tmp_path: Path,
) -> None:
    store, model = MemoryStore(tmp_path), UserModel(tmp_path)
    session_id = store.create_session()
    words = "Teardown was cut short around me."
    turn_id = _voice_turn(store, session_id, words)
    write, entered, release = _held(model, words)
    outcomes: _Outcomes = []

    async def scenario() -> None:
        writes = _writes(write, outcomes)
        try:
            writes.start(
                words, session_id=session_id, language="en",
                client_turn_id=None, source_turn_id=turn_id,
            )
            assert await asyncio.to_thread(entered.wait, 5.0)
            drain = asyncio.create_task(writes.drain())
            await asyncio.sleep(0.05)
            drain.cancel()
            with pytest.raises(asyncio.CancelledError):
                await drain
        finally:
            release.set()
        await asyncio.wait_for(writes.drain(), 10.0)
        assert _observation_state(store, turn_id) == "recorded"
        assert outcomes == [("observation", "success")]
        assert _other_tasks() == []

    asyncio.run(scenario())
    assert _inbox(model) == [words]


def test_a_later_observation_does_not_bypass_accent_folded_never_store(
    tmp_path: Path,
) -> None:
    """When a later turn drains an earlier pending turn, accent-folded never_store still holds."""
    store, model = MemoryStore(tmp_path), UserModel(tmp_path)
    session_id = store.create_session()
    prohibited = "Falei com meu irmão."
    allowed = "Depois tomei café."

    # Case 1: turn already durable as pending before the rule is evaluated by the later writer's drain.
    first_id = _voice_turn(store, session_id, prohibited)
    model.add_boundary("never_store", "irmao")
    second_id = _voice_turn(store, session_id, allowed)

    # Case 2: a fresh turn stored while the rule is already active is also caught immediately.
    third_id = _voice_turn(store, session_id, "Visitei o irmão ontem.")
    assert _observation_state(store, third_id) == "recorded"

    write, entered, release = _held(model, prohibited)
    outcomes: _Outcomes = []

    async def scenario() -> None:
        writes = _writes(write, outcomes)
        try:
            writes.start(
                prohibited, session_id=session_id, language="pt",
                client_turn_id="turn-prohibited", source_turn_id=first_id,
            )
            assert await asyncio.to_thread(entered.wait, 5.0)
            writes.start(
                allowed, session_id=session_id, language="pt",
                client_turn_id="turn-allowed", source_turn_id=second_id,
            )
            deadline = time.monotonic() + 10.0
            while _observation_state(store, second_id) != "recorded":
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            assert _observation_state(store, first_id) == "recorded"
            assert _inbox(model) == [allowed]
        finally:
            release.set()
        await asyncio.wait_for(writes.drain(), 10.0)

    asyncio.run(scenario())
    assert _inbox(model) == [allowed]
    # Snapshot synthesizer must also respect accent-folded never_store.
    synth = UserModel.synthesize_pending_turn_observations(
        [{"id": 999, "session_id": session_id, "role": "user", "modality": "voice",
          "text": prohibited, "language": "pt", "observation_state": "pending"}],
        [],
        [{"kind": "never_store", "value": "irmao"}],
    )
    assert synth == []
