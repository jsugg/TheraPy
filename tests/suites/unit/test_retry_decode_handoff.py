"""A retry protected by a VAD stop keeps both its clock and its claim."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    StartFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from therapy.inference import client
from therapy.inference.types import DecodedUtterance
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import VoiceReplyRecovery
from therapy.voice.fence import fenced_session


@pytest.mark.parametrize(
    "order", [
        "queued-before-handler", "first-handoff", "native", "retry-boundary",
        "already-passed", "fenced-before-entry",
    ],
)
def test_retry_credit_follows_the_real_stt_ingress_order(
    monkeypatch: pytest.MonkeyPatch, order: str,
) -> None:
    """Exercise Pipecat's actual priority queue; only speech ahead may hold a retry."""
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    now = 10.0

    class LocalClock:
        def monotonic(self) -> float:
            return now

        def __getattr__(self, name: str) -> object:
            return getattr(time, name)

    monkeypatch.setattr(pipeline, "time", LocalClock())
    claim_live = True

    def current(turn: str, token: str) -> bool:
        return (turn, token) != ("U2", "owner:speech") or claim_live

    service = pipeline.MultilingualWhisperSTTService(claim_is_current=current)
    monkeypatch.setattr(service, "_audio_buffer", bytearray(b"\xe8\x03" * 1600))
    recovery = VoiceReplyRecovery(17, "session", ("U1",), "owner:retry", 1, "en", "stored reply")
    reply = pipeline._canonical_reply_response_frames(recovery)[-1]  # pyright: ignore[reportPrivateUsage]
    clock_type = pipeline._ReplyClock  # pyright: ignore[reportPrivateUsage]
    limit = pipeline._VOICE_REPLY_PRESTART_DEADLINE_S  # pyright: ignore[reportPrivateUsage]
    guard = pipeline.pending_turn_admission_budget_s()
    stop = (
        pipeline._SchedulerReplayVADUserStoppedSpeakingFrame(  # pyright: ignore[reportPrivateUsage]
            stop_secs=0.2, client_turn_id="U2", claim_token="owner:speech",
        )
        if order == "fenced-before-entry" else VADUserStoppedSpeakingFrame(stop_secs=0.2)
    )
    observed: list[tuple[VoiceReplyRecovery, object]] = []

    async def exercise() -> None:
        nonlocal now, claim_live
        ready, parked, release, crossed = (asyncio.Event() for _ in range(4))
        original_push = service.push_frame

        async def before(_stt: FrameProcessor, frame: Frame) -> None:
            if frame is stop and order in {"queued-before-handler", "retry-boundary", "fenced-before-entry"}:
                parked.set()
                await release.wait()

        async def after(_stt: FrameProcessor, frame: Frame) -> None:
            if isinstance(frame, StartFrame):
                ready.set()
            if frame is reply:
                crossed.set()

        service.add_event_handler("on_before_process_frame", before)  # pyright: ignore[reportUnknownMemberType]
        service.add_event_handler("on_after_process_frame", after)  # pyright: ignore[reportUnknownMemberType]

        async def push(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
            if order == "first-handoff" and isinstance(
                frame, pipeline._DecodeStartedFrame,  # pyright: ignore[reportPrivateUsage]
            ):
                parked.set()
                await release.wait()
            await original_push(frame, direction)

        class Recogniser:
            async def transcribe(self, _pcm: bytes, **_options: object) -> DecodedUtterance:
                if order in {"native", "already-passed"}:
                    parked.set()
                    await release.wait()
                return DecodedUtterance("heard", "en", 0.95, 1, 0, False)

        def at_reply_ingress(
            value: VoiceReplyRecovery, blocker: pipeline._DecodeBlockers,  # pyright: ignore[reportPrivateUsage]
        ) -> None:
            observed.append((value, blocker))
            if value == recovery:
                retry.bind_decode(blocker, now, quiet_limit_s=limit)

        monkeypatch.setattr(service, "_on_reply_ingress", at_reply_ingress, raising=False)
        monkeypatch.setattr(service, "push_frame", push)
        monkeypatch.setattr(client, "inference_client", Recogniser)
        worker = PipelineWorker(Pipeline([service]))
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        with fenced_session(lambda: True):
            running = asyncio.create_task(runner.run())
        try:
            async with asyncio.timeout(guard):
                await ready.wait()
                original = service.decode_blocking_ingress(now)
                retry = clock_type.pending(now, behind_decode=original)
                if order == "already-passed":
                    await service.queue_frame(reply)
                    await crossed.wait()
                elif order == "retry-boundary":
                    now += limit / 2
                await service.queue_frame(stop)
                await parked.wait()
                if order not in {"retry-boundary", "already-passed"}:
                    retry = clock_type.pending(now, behind_decode=service.decode_blocking_ingress(now))
                if order != "already-passed":
                    await service.queue_frame(reply)
                if order == "fenced-before-entry":
                    now += limit / 2
                    assert not retry.expired(now, quiet_limit_s=limit)
                    claim_live = False
                    service.expire_fenced_decodes(now)
                    assert retry.expired(now + limit, quiet_limit_s=limit), "fenced speech still held the retry"
                else:
                    now += limit + 1
                if order == "retry-boundary":
                    assert [item[0] for item in observed] == [recovery], "STT did not bind this retry at ingress"
                    assert not retry.expired(now, quiet_limit_s=limit)
                elif order == "already-passed":
                    assert not observed, "the passed retry was attached to a later decode"
                    assert retry.expired(now, quiet_limit_s=limit)
                elif order != "fenced-before-entry":
                    assert not retry.expired(now, quiet_limit_s=limit), "the earlier queued stop spent the retry"
                release.set()
                await crossed.wait()
                if order == "retry-boundary":
                    assert not retry.expired(now + limit / 4, quiet_limit_s=limit)
                    assert retry.expired(now + limit / 2, quiet_limit_s=limit), "pre-queue quiet was incorrectly refunded"
        finally:
            release.set()
            async with asyncio.timeout(guard):
                await worker.queue_frame(EndFrame())
                await running

    asyncio.run(exercise())


def test_vad_stop_publishes_its_blocker_before_awaiting_the_first_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    service = pipeline.MultilingualWhisperSTTService()
    prestart = pipeline._VOICE_REPLY_PRESTART_DEADLINE_S  # pyright: ignore[reportPrivateUsage]
    native_called = False

    class Recogniser:
        async def transcribe(self, _pcm: bytes, **_options: object) -> DecodedUtterance:
            nonlocal native_called
            native_called = True
            return DecodedUtterance("heard", "en", 0.95, 1, 0, False)

    async def vendor_vad_stop(
        stt: pipeline.MultilingualWhisperSTTService, _frame: Frame, _direction: FrameDirection,
    ) -> None:
        pcm = b"\xff\x7f" * 1_600
        _ = [frame async for frame in stt.run_stt(pcm)]

    monkeypatch.setattr(client, "inference_client", Recogniser)
    monkeypatch.setattr(pipeline.WhisperSTTService, "process_frame", vendor_vad_stop)

    async def exercise() -> None:
        witnessed: list[bool] = []

        async def push(frame: Frame, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
            if isinstance(frame, pipeline._DecodeStartedFrame):  # pyright: ignore[reportPrivateUsage]
                assert not native_called, "the observation must precede native work"
                now = time.monotonic()
                dependency = service.decode_blocking_ingress(now)
                retry = pipeline._ReplyClock.pending(now, behind_decode=dependency)  # pyright: ignore[reportPrivateUsage]
                witnessed.append(retry.expired(now + prestart + 1, quiet_limit_s=prestart))

        monkeypatch.setattr(service, "push_frame", push)
        with fenced_session(lambda: True):
            await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        assert native_called
        assert witnessed == [False], "the retry spent its clock in the first VAD handoff"
        assert service.decode_blocking_ingress(time.monotonic()) is None

    asyncio.run(exercise())


def test_other_audio_cannot_shorten_the_blocked_replys_claim_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    voice_hold = pipeline._VOICE_HOLD_S  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(monotonic=lambda: now))
    holds = pipeline._ClaimHolds()  # pyright: ignore[reportPrivateUsage]
    subject = ("voice", 2)
    # One voice hold of STT is still ahead, followed by the reply's own hold.
    holds.hold(subject, (("waiting", "claim"),), "voice", for_s=voice_hold + voice_hold)
    now = voice_hold / 2
    holds.hold_again("voice", subjects=(subject,), for_s=voice_hold)
    assert holds.due(now + voice_hold)[0] == ("claim",), "another reply shortened the dependency hold"
    assert holds.due(voice_hold + voice_hold)[0] == ()
