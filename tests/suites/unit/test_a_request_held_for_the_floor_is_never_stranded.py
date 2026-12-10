"""At the dispatch barrier, a request is held for the owner's floor only while the floor
is still held once the barrier has its turn, and a request held there is always watched;
a request the floor let go of is never held again."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from therapy.integrations.pipecat import pipeline

_GENERATION = 17


def _barrier(
    monkeypatch: pytest.MonkeyPatch, floor_holds: list[bool], held: list[int]
) -> tuple[pipeline._ForegroundReplyFinalizer, pipeline._ForegroundReplyDeadline, pipeline.FloorHoldPark, AsyncMock]:  # pyright: ignore[reportPrivateUsage]
    park = pipeline.FloorHoldPark()
    finalizer = pipeline._ForegroundReplyFinalizer(  # pyright: ignore[reportPrivateUsage]
        FrameProcessor(), lambda: "en", floor=park, may_hold=lambda _generation: True,
    )
    barrier = pipeline._ForegroundReplyDeadline(  # pyright: ignore[reportPrivateUsage]
        finalizer,
        reconcile=AsyncMock(),
        floor=park,
        floor_holds=lambda _generation: floor_holds[0],
        floor_held=held.append,
    )
    delivered = AsyncMock()
    monkeypatch.setattr(barrier, "push_frame", delivered)
    return finalizer, barrier, park, delivered


def _request(*, let_go: bool = False) -> LLMContextFrame:
    frame = pipeline._reply_request(  # pyright: ignore[reportPrivateUsage]
        LLMContextFrame(context=LLMContext([{"role": "user", "content": "And then."}])),
        _GENERATION,
    )
    if let_go:
        frame.metadata[pipeline._FLOOR_LET_GO] = True  # pyright: ignore[reportPrivateUsage]
    return frame


def test_a_floor_that_lapses_while_the_barrier_waits_holds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reddening values: the request parked after the floor lapsed behind the
    finalizer's lock, with nothing left to watch it (never asked, never released)."""

    async def exercise() -> None:
        floor_holds = [True]
        held: list[int] = []
        finalizer, barrier, park, delivered = _barrier(monkeypatch, floor_holds, held)
        async with finalizer._turn_lock:  # pyright: ignore[reportPrivateUsage]
            task = asyncio.create_task(barrier.process_frame(_request(), FrameDirection.DOWNSTREAM))
            await asyncio.sleep(0.05)
            floor_holds[0] = False
        await asyncio.wait_for(task, timeout=2)
        try:
            assert park.held is None, "parked after the floor lapsed"
            assert finalizer.reply_in_flight, "the request was never begun"
            assert delivered.await_count == 1
        finally:
            await finalizer.close()

    asyncio.run(exercise())


def test_a_request_held_for_the_floor_is_watched(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reddening values: a request parked for the floor without the floor's watch
    being told of it."""

    async def exercise() -> None:
        held: list[int] = []
        finalizer, barrier, park, delivered = _barrier(monkeypatch, [True], held)
        await barrier.process_frame(_request(), FrameDirection.DOWNSTREAM)
        try:
            assert park.held is not None
            assert park.held.generation == _GENERATION
            assert held == [_GENERATION]
            assert delivered.await_count == 0
        finally:
            await finalizer.close()

    asyncio.run(exercise())


def test_a_request_the_floor_let_go_of_is_not_held_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reddening values: a request released by the chain's cap held again because the
    owner is speaking once more."""

    async def exercise() -> None:
        held: list[int] = []
        finalizer, barrier, park, delivered = _barrier(monkeypatch, [True], held)
        await barrier.process_frame(_request(let_go=True), FrameDirection.DOWNSTREAM)
        try:
            assert park.held is None, "a let-go request held again"
            assert held == []
            assert finalizer.reply_in_flight
            assert delivered.await_count == 1
        finally:
            await finalizer.close()

    asyncio.run(exercise())


def test_a_typed_turn_taken_over_twice_stays_replaced() -> None:
    """A held typed turn's request is taken over by the next piece, and that one by the
    next. Reddening values: the typed turn's row missing from the last request's
    replaced rows (its reply lost across a three-part chain)."""
    ledger = pipeline._ReplyLedger()  # pyright: ignore[reportPrivateUsage]
    typed = ledger.register(pipeline.ReplyTarget(answers_turn_id=42))
    second = ledger.register(pipeline.ReplyTarget(claims=(("b", "worker:b"),)))
    assert ledger.take_over(second, typed) is None
    third = ledger.register(pipeline.ReplyTarget(claims=(("c", "worker:c"),)))
    assert ledger.take_over(third, second) is None

    obligation = ledger.obligation(third)
    assert obligation is not None
    assert obligation.replaced_user_rows == (42,), obligation
