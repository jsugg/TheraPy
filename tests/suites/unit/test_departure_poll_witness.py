"""Exercise the container fixture's witness on a real owner-left delivery task."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest
from pipecat.frames.frames import TTSStartedFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from tests.utils.departure_poll_clock import DeparturePollClock
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.headless import HeadlessEndpoint, HeadlessTransport
from therapy.memory.store import MemoryStore

_Voice = pipeline._DeterministicTestTTS  # pyright: ignore[reportPrivateUsage]
# Charge setup/claim commit, start and settlement separately in the host seam's guard.
_GUARD_S = (
    pipeline._VOICE_REPLY_PRESTART_DEADLINE_S  # pyright: ignore[reportPrivateUsage]
    + 2 * pipeline._COMMIT_OUTCOME_WAIT_S  # pyright: ignore[reportPrivateUsage]
)
# The container age case crosses the former 240-second cutoff by one second.
_PAST_OLD_AGE_S = 240.0 + 1.0


@pytest.mark.parametrize(
    ("elapsed_s", "cancel_waiter"),
    [(0.0, False), (_PAST_OLD_AGE_S, False), (0.0, True)],
    ids=["release-gap", "past-old-age", "release-shield"],
)
def test_the_deferred_release_clock_observes_the_real_delivery_owner(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, elapsed_s: float, cancel_waiter: bool,
) -> None:
    """The test driver cannot satisfy the witness; the actual delivery owner must."""
    store = MemoryStore(data_dir)
    session = uuid4().hex
    turn = "departure-witness"
    store.accept_voice_intake(session, turn, b"\x10\x00", 16_000)
    [owned] = store.claim_pending_voice_intakes(session, claimant="seed")
    token = owned.claim_token
    assert token is not None
    store.add_turn_once(session, "user", "voice", "en", turn, client_turn_id=turn, voice_intake_claim=token)
    store.commit_voice_reply(session, [turn], {turn: token}, "voice", "en", "A stored reply.")
    assert store.release_voice_intake_claims("seed") == 1
    endpoint = HeadlessEndpoint("departure-witness")
    started, detached, inspected, finish = (
        asyncio.Event(), asyncio.Event(), asyncio.Event(), asyncio.Event(),
    )
    release_entered, allow_release = threading.Event(), threading.Event()
    owner_polled = asyncio.Event()
    owner: asyncio.Task[object] | None = None
    emitter = pipeline.emit_event

    class ObservedClock(DeparturePollClock):
        def monotonic(self) -> float:
            now = super().monotonic()
            if release_entered.is_set() and owner is not None:
                try:
                    task = asyncio.current_task()
                except RuntimeError:
                    return now
                if task is owner:
                    asyncio.get_running_loop().call_soon(owner_polled.set)
            return now

    clock = ObservedClock(elapsed_s, release_entered, allow_release, inspected)

    def emit(name: str, **fields: object) -> None:
        nonlocal owner
        if name == "voice.answer_detached" and fields.get("outcome") == "started":
            owner = asyncio.current_task()
            detached.set()
        cast("Callable[..., None]", emitter)(name, **fields)

    class Transport(HeadlessTransport):
        def __init__(self, *, webrtc_connection: object, params: object) -> None:
            super().__init__()

    class Voice(_Voice):
        async def _synthesize(self, context_id: str, direction: FrameDirection) -> None:
            await self.push_frame(TTSStartedFrame(context_id=context_id), direction)
            started.set()
            await finish.wait()

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", Transport)
    monkeypatch.setattr(pipeline, "_DeterministicTestTTS", Voice)
    monkeypatch.setattr(pipeline, "emit_event", emit)
    monkeypatch.setattr(pipeline, "time", clock)

    async def drive() -> None:
        bot = asyncio.create_task(pipeline.run_bot(
            cast(SmallWebRTCConnection, endpoint), resume_session_id=session, resume_session_resolved=True,
        ))
        waiter: asyncio.Future[None] | None = None
        try:
            async with asyncio.timeout(_GUARD_S):
                await started.wait()
                deliver = pipeline.owner_left_deliver(endpoint)
                assert deliver is not None
                waiter = asyncio.ensure_future(deliver())
                await detached.wait()
                if cancel_waiter:
                    waiter.cancel()
                    await asyncio.gather(waiter, return_exceptions=True)
                release_entered.set()
                earliest = time.monotonic()
                assert earliest <= clock.monotonic() <= time.monotonic(), "the driver used the owner's clock"
                await owner_polled.wait()
                assert inspected.is_set(), "the parked release was never inspected by the delivery owner"
        finally:
            allow_release.set()
            finish.set()
            if waiter is not None:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)
            if owner is not None:
                owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
            bot.cancel()
            await asyncio.gather(bot, return_exceptions=True)

    asyncio.run(drive())
