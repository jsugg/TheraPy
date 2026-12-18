"""Host seam for the real scheduler, SQLite and the ordered TTS handoff."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

import pytest
from pipecat.frames.frames import (
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameCallback, FrameDirection
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.headless import HeadlessEndpoint, HeadlessTransport
from therapy.memory.store import MemoryStore
from therapy.voice.recovery_policy import RecoveryProgress

_Voice = pipeline._DeterministicTestTTS  # pyright: ignore[reportPrivateUsage]
_Supervisor = pipeline._SynthesisExecutionSupervisor  # pyright: ignore[reportPrivateUsage]
_Execution = pipeline._SynthesisExecutionFrame  # pyright: ignore[reportPrivateUsage]
_PRESTART = pipeline._VOICE_REPLY_PRESTART_DEADLINE_S  # pyright: ignore[reportPrivateUsage]
_ARTIFACT = pipeline._VOICE_REPLY_ARTIFACT_DEADLINE_S  # pyright: ignore[reportPrivateUsage]
_VOICE_HOLD = pipeline._VOICE_HOLD_S  # pyright: ignore[reportPrivateUsage]
_COMMIT = pipeline._COMMIT_OUTCOME_WAIT_S  # pyright: ignore[reportPrivateUsage]
# Startup and notification settlement enclose two serial starts and artifact holds.
_GUARD = _COMMIT + 2 * (_PRESTART + _VOICE_HOLD) + _COMMIT


def _seed_reply(store: MemoryStore, session: str, turn: str) -> int:
    store.accept_voice_intake(session, turn, b"\x10\x00", 16_000)
    claimant = f"seed-{turn}"
    [owned] = store.claim_pending_voice_intakes(session, claimant=claimant)
    token = owned.claim_token
    assert token is not None
    store.add_turn_once(
        session, "user", "voice", "en", turn, client_turn_id=turn, voice_intake_claim=token,
    )
    reply = store.commit_voice_reply(session, [turn], {turn: token}, "voice", "en", f"Reply to {turn}.")
    assert store.release_voice_intake_claims(claimant) == 1
    return reply.turn_id


@pytest.mark.parametrize("case", ["frozen", "named-later", "no-progress"])
def test_departure_uses_only_its_frozen_actual_predecessor(
    case: Literal["frozen", "named-later", "no-progress"],
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """Cross B's ordinary deadline before releasing A, observing exact store claims."""
    asyncio.run(_exercise_departure(case, monkeypatch, data_dir))


def test_expired_follower_cannot_start_when_predecessor_expires_in_same_pass(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """When both an active predecessor A and its queued unstarted follower B expire in the
    same scheduler pass, B must expire before A is cancelled so cancelling A cannot unblock
    and publish the already-expired B."""
    real_expire = MemoryStore.expire_voice_reply_recovery

    def slow_unstarted_expire(
        self: MemoryStore,
        assistant_turn_id: int,
        *,
        claim_token: str,
        permanent: bool,
        retry_delay: float,
        count_unstarted: int | None = None,
    ) -> bool:
        if count_unstarted is not None:
            time.sleep(0.05)
        return real_expire(
            self,
            assistant_turn_id,
            claim_token=claim_token,
            permanent=permanent,
            retry_delay=retry_delay,
            count_unstarted=count_unstarted,
        )

    monkeypatch.setattr(MemoryStore, "expire_voice_reply_recovery", slow_unstarted_expire)
    asyncio.run(_exercise_departure("no-progress", monkeypatch, data_dir))


async def _exercise_departure(
    case: Literal["frozen", "named-later", "no-progress"],
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    store = MemoryStore(data_dir)
    session = uuid4().hex
    first_reply = _seed_reply(store, session, "first")
    if case != "named-later":
        _seed_reply(store, session, "second")
    endpoint = HeadlessEndpoint("departing-test-peer")
    started, queued, heard = asyncio.Event(), asyncio.Event(), asyncio.Event()
    detached, retired, elapsed_pass = asyncio.Event(), asyncio.Event(), asyncio.Event()
    initial_receipt = asyncio.Event()
    progress, finish = asyncio.Event(), asyncio.Event()
    synthesis_calls: list[str] = []
    publications: list[tuple[str, int]] = []
    detach_outcomes: list[object] = []
    accepted_audio_progress: list[RecoveryProgress] = []
    origin = time.monotonic()
    offset = 0.0
    elapsed_passes = 0
    waiting_claim: str | None = None

    class Clock:
        def __getattr__(self, name: str) -> object:
            return getattr(time, name)

        def monotonic(self) -> float:
            return origin + offset

    class Transport(HeadlessTransport):
        def __init__(self, *, webrtc_connection: object, params: object) -> None:
            assert webrtc_connection is endpoint
            super().__init__()

    class Voice(_Voice):
        async def queue_frame(
            self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM,
            callback: FrameCallback | None = None,
        ) -> None:
            await super().queue_frame(frame, direction, callback)
            if isinstance(frame, _Execution) and frame.turn_id != first_reply:
                queued.set()

        async def _synthesize(self, context_id: str, direction: FrameDirection) -> None:
            synthesis_calls.append(context_id)
            if len(synthesis_calls) != 1:
                await super()._synthesize(context_id, direction)
                return
            await self.push_frame(TTSStartedFrame(context_id=context_id), direction)
            await progress.wait()
            await self.push_frame(
                TTSAudioRawFrame(
                    audio=b"\x10\x00", sample_rate=24_000, num_channels=1,
                    context_id=context_id,
                ), direction,
            )
            await finish.wait()
            await self.push_frame(TTSStoppedFrame(context_id=context_id), direction)

    class Supervisor(_Supervisor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSStartedFrame):
                started.set()
            if isinstance(frame, TTSAudioRawFrame):
                heard.set()

    real_emit = pipeline.emit_event

    def emit(event: str, **fields: object) -> None:
        if event == "voice.answer_detached":
            detach_outcomes.append(fields.get("outcome"))
            if fields.get("outcome") == "started":
                detached.set()
        if event == "voice.pipeline_retired" and fields.get("session_id") == session:
            retired.set()
            elapsed_pass.set()
        cast(Callable[..., None], real_emit)(event, **fields)

    real_write = MemoryStore.set_turn_audio

    def write(
        self: MemoryStore, session_id: str, turn_id: int, *args: object, **kwargs: object,
    ) -> bool:
        published = cast(Callable[..., bool], real_write)(self, session_id, turn_id, *args, **kwargs)
        if published:
            publications.append((session_id, turn_id))
        return published

    loop = asyncio.get_running_loop()
    real_claim = MemoryStore.claim_pending_voice_replies
    real_receipt = MemoryStore.record_voice_recovery_progress
    initial_claims: set[str] = set()

    def noted_pass() -> None:
        nonlocal elapsed_passes
        elapsed_passes += 1
        # Discard a pass whose progress snapshot might precede the observed audio.
        if elapsed_passes == 2:
            elapsed_pass.set()

    def claim(self: MemoryStore, *args: object, **kwargs: object) -> object:
        result = cast(Callable[..., object], real_claim)(self, *args, **kwargs)
        if offset > _PRESTART:
            # The pass reached selection after evaluating the current deadlines.
            loop.call_soon_threadsafe(noted_pass)
        return result

    def observed_receipts(accepted: Sequence[RecoveryProgress], after_audio: bool) -> None:
        for entry in accepted:
            if entry.turn_id != "second" or entry.phase != "voice":
                continue
            if after_audio:
                accepted_audio_progress.append(entry)
            else:
                initial_claims.add(entry.claim)
                if entry.claim == waiting_claim:
                    initial_receipt.set()

    def receipt(
        self: MemoryStore, receipts: Sequence[RecoveryProgress],
    ) -> tuple[RecoveryProgress, ...]:
        after_audio = offset > 0
        accepted = real_receipt(self, receipts)
        loop.call_soon_threadsafe(observed_receipts, accepted, after_audio)
        return accepted

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", Transport)
    monkeypatch.setattr(pipeline, "_DeterministicTestTTS", Voice)
    monkeypatch.setattr(pipeline, "_SynthesisExecutionSupervisor", Supervisor)
    monkeypatch.setattr(pipeline, "emit_event", emit)
    monkeypatch.setattr(pipeline, "time", Clock())
    monkeypatch.setattr(MemoryStore, "set_turn_audio", write)
    monkeypatch.setattr(MemoryStore, "claim_pending_voice_replies", claim)
    monkeypatch.setattr(MemoryStore, "record_voice_recovery_progress", receipt)
    # Give A its own artifact budget independent of B, as for a progressing synthesis.
    monkeypatch.setattr(pipeline, "_VOICE_REPLY_ARTIFACT_DEADLINE_S", _ARTIFACT + _PRESTART)
    bot = asyncio.create_task(pipeline.run_bot(
        cast(SmallWebRTCConnection, endpoint), resume_session_id=session, resume_session_resolved=True,
    ))
    delivery: asyncio.Future[None] | None = None
    try:
        async with asyncio.timeout(_GUARD):
            await started.wait()
            if case != "named-later":
                await queued.wait()
            deliver = pipeline.owner_left_deliver(endpoint)
            assert deliver is not None
            delivery = asyncio.ensure_future(deliver())
            await detached.wait()
            if case == "named-later":
                _seed_reply(store, session, "second")
                pipeline.freeze_departure_work(endpoint, ("second",))
                assert pipeline.wake_voice_intake_owner(session)
                await queued.wait()
            second = store.voice_intake("second")
            assert second is not None
            assert second.claim_token
            assert second.synthesis_attempts == 0
            # Commit B's original hold before the next receipt can contain A's progress.
            waiting_claim = second.claim_token
            if waiting_claim not in initial_claims:
                assert pipeline.wake_voice_intake_owner(session)
                await initial_receipt.wait()
            if case != "no-progress":
                # Deliver A's audio at half B's quiet budget, then inspect beyond it.
                offset = _PRESTART / 2
                progress.set()
                await heard.wait()
                # Cross a full pre-start budget after that sample, inside A's artifact budget.
                offset = _PRESTART + 3 * _PRESTART / 4
            else:
                # No valid work ahead once A itself reaches the artifact deadline.
                offset = _ARTIFACT + _PRESTART + _PRESTART / 4
            assert pipeline.wake_voice_intake_owner(session)
            if case != "frozen":
                await elapsed_pass.wait()
                assert retired.is_set(), (
                    "newly named work borrowed frozen pre-start credit"
                    if case == "named-later" else "the nonprogressing predecessor kept B alive"
                )
                await bot
                assert (session, second.assistant_turn_id) not in publications, "unstarted B published"
                assert not accepted_audio_progress, "unrelated audio renewed the newly named claim"
                return
            await elapsed_pass.wait()
            assert not retired.is_set(), "the frozen predecessor spent B's pre-start budget"
            waiting = store.voice_intake("second")
            assert waiting is not None
            assert (waiting.claim_token, waiting.synthesis_attempts) == (second.claim_token, 0)
            assert any(entry.claim == second.claim_token for entry in accepted_audio_progress), (
                "A's actual audio failed to settle progress on the exact waiting claim"
            )
            finish.set()
            await delivery
            assert detach_outcomes == ["started", "success"]
            assert publications == [(session, first_reply), (session, second.assistant_turn_id)]
            assert [row["role"] for row in store.session_turns(session)].count("assistant") == 2
            for turn in ("first", "second"):
                row = store.voice_intake(turn)
                assert row is not None
                assert (row.state, row.synthesis_attempts) == ("completed", 1)
    finally:
        finish.set()
        if delivery is not None and not delivery.done():
            delivery.cancel()
        bot.cancel()
        await asyncio.gather(*(task for task in (bot, delivery) if task is not None), return_exceptions=True)


def test_frozen_queue_forgets_terminal_generation_even_if_the_turn_is_named_again() -> None:
    endpoint = HeadlessEndpoint("frozen-generation")
    scope = pipeline.departure_work(endpoint)
    scope.voice_handed_on("first:original")
    scope.voice_handed_on("second:original")
    pipeline.freeze_departure_work(endpoint)
    assert scope.frozen_voice_order() == ("first:original", "second:original")

    scope.voice_ended("first:original")
    scope.voice_handed_on("first:original")  # A late handoff from the terminal execution.
    scope.voice_handed_on("first:successor")
    pipeline.freeze_departure_work(endpoint, ("first",))
    assert scope.frozen_voice_order() == ("second:original",), "the frozen queue revived a terminal claim"


@pytest.mark.parametrize("case", ["healthy", "not-started", "unrelated", "terminal", "named"])
def test_frozen_pending_generation_uses_only_its_first_actual_handoff(
    case: Literal["healthy", "not-started", "unrelated", "terminal", "named"],
) -> None:
    scope = pipeline.departure_work(HeadlessEndpoint("frozen-pending-generation"))
    first, second = "first:original", "second:original"
    scope.voice_handed_on(first)
    scope.voice_owned(second, ("second",))
    scope.freeze(("first",) if case == "named" else ("first", "second"), ())
    assert scope.frozen_voice_order() == (first,), "pending ownership fabricated relay order"
    if case == "named":
        scope.freeze((), ("second",))
    if case == "terminal":
        scope.voice_ended(second)
        scope.voice_owned(second, ("second",))
    predecessor = ("unrelated:live",) if case == "unrelated" else () if case == "not-started" else (first,)
    scope.voice_handed_on(second, healthy_predecessors=predecessor)
    scope.voice_handed_on(second, healthy_predecessors={first})
    assert scope.frozen_voice_order() == ((first, second) if case == "healthy" else (first,)), (
        "pending generation borrowed credit without a healthy frozen predecessor at its first handoff"
    )
