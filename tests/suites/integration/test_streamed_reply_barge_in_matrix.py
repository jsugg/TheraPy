"""The owner talking over a reply at each point of its life, through `run_bot`.

Each cell runs the whole test-mode pipeline with Pipecat's own output writing audio
as fast as it plays, and reads what the owner gets: when the voice stops, what was
voiced, what is stored, and what the model is told next. The oracle is the same
moment, by heard time, with streaming off.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import sqlite3
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration import test_streaming_reply_pipeline as streaming
from tests.suites.integration import test_voice_turn_pipeline as scenario
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore
from therapy.voice import push

pytestmark = pytest.mark.integration

S1: Final = streaming.S1
S2: Final = streaming.S2
S3: Final = " What feels most pressing right now, and what would help you feel a little steadier tonight?"
WHOLE: Final = (S1 + S2 + S3).strip()
_S2_REST: Final = streaming._S2_REST  # pyright: ignore[reportPrivateUsage]
_S3_HEAD: Final = " What"
_TYPED: Final = "Actually, can I ask something else?"


@dataclass
class _Outcome:
    played_at_barge_ms: int = 0
    played_settled_ms: int = 0
    voiced_at_barge: list[str] = field(default_factory=list[str])
    voiced_settled: list[str] = field(default_factory=list[str])
    told_assistant: list[str] = field(default_factory=list[str])
    told_notes: list[str] = field(default_factory=list[str])
    stored: list[tuple[str, str | None, bool]] = field(default_factory=list[tuple[str, str | None, bool]])
    intake: str | None = None
    shown: list[str] = field(default_factory=list[str])
    handled_at_once: bool = False
    told_users: int = 0


def _spoken(text: str) -> int:
    return streaming._spoken_ms(text)  # pyright: ignore[reportPrivateUsage]


def _played() -> int:
    return streaming._played_ms()  # pyright: ignore[reportPrivateUsage]


async def _until(condition: Any, what: str, within_s: float = 15.0) -> None:
    await scenario._until(condition, what, within_s)  # pyright: ignore[reportPrivateUsage]


def _spoken_samples(text: str) -> np.ndarray[Any, np.dtype[np.float32]]:
    """What the inference service answers Kokoro with: never silent, keyed by the words,
    as long as they take to say."""
    digest = hashlib.sha256(text.strip().encode()).digest()
    values = np.array([0.05 + (byte % 64) / 256 for byte in digest], dtype=np.float32)
    return np.resize(values, len(streaming._spoken_pcm(text.strip())) // 2)  # pyright: ignore[reportPrivateUsage]


def _queues_barge_in(frames: object) -> bool:
    return isinstance(frames, list) and any(
        isinstance(frame, pipeline._BargeInInterruptionFrame)  # pyright: ignore[reportPrivateUsage]
        for frame in cast(list[Frame], frames)
    )


def _run_cell(
    monkeypatch: pytest.MonkeyPatch, mode: str, capture: str, source: str, window: str,
    *, provider: str | None = None, data_dir: Path | None = None,
    interference: str | None = None, withdraw_failures: int = 0,
) -> _Outcome:
    streamed = mode != "off"
    production = None
    if provider is not None:
        assert data_dir is not None
        monkeypatch.setattr(streaming, "_samples_for", _spoken_samples)
        production = streaming._real_voice(monkeypatch, data_dir, provider)  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setenv("THERAPY_DATA_DIR", str(data_dir))
    turn = f"first-{uuid.uuid4().hex}"
    later = f"later-{turn}"
    manual_words = ("I had a long day.", "I want to talk about work.")
    first_pcm: list[tuple[float, str]] = []
    played = bytearray()
    stopped: list[tuple[str, ...]] = []
    if source == "manual":
        process = pipeline.TTFAMonitor.process_frame

        async def observe_stop(self: Any, frame: Frame, direction: FrameDirection) -> None:
            if direction == FrameDirection.DOWNSTREAM and isinstance(
                frame, pipeline._SchedulerReplayTurnStoppedFrame  # pyright: ignore[reportPrivateUsage]
            ):
                stopped.append(frame.client_turn_ids)
            await process(self, frame, direction)

        monkeypatch.setattr(pipeline.TTFAMonitor, "process_frame", observe_stop)
        emit = pipeline.emit_event

        def record_timing(name: str, **fields: Any) -> None:
            if fields.get("stage") == "first_pcm_sent":
                first_pcm.append((time.monotonic(), fields.get("turn_id") or fields["turn_ids"][-1]))
            emit(name, **fields)

        monkeypatch.setattr(pipeline, "emit_event", record_timing)
    second = asyncio.Event()
    next_reply = asyncio.Event()
    relay: list[pipeline.BotTextRelay] = []
    late_frames: asyncio.Queue[Frame] | None = asyncio.Queue() if interference == "late_tokens" else None
    if interference in ("error", "late_tokens"):
        relay_init = pipeline.BotTextRelay.__init__

        def remember_relay(self: pipeline.BotTextRelay, *args: Any, **kwargs: Any) -> None:
            relay_init(self, *args, **kwargs)
            relay.append(self)

        monkeypatch.setattr(pipeline.BotTextRelay, "__init__", remember_relay)
    outcome = _Outcome()
    holds: dict[str, Any] = {}
    withdrawals = 0
    if withdraw_failures:
        real_withdraw = pipeline.MemoryStoreReplyStreams.withdraw

        def withdraw(self: pipeline.MemoryStoreReplyStreams, stream: Any) -> bool:
            nonlocal withdrawals
            withdrawals += 1
            if withdrawals <= withdraw_failures:
                raise sqlite3.OperationalError("database is locked")
            return real_withdraw(self, stream)

        monkeypatch.setattr(pipeline.MemoryStoreReplyStreams, "withdraw", withdraw)
    stopped_at_ms = 0
    interrupted = asyncio.Event()
    resume_audio = asyncio.Event()
    bound = asyncio.Event()
    output_type = streaming._PacedOutput  # pyright: ignore[reportPrivateUsage]
    write_audio = output_type.write_audio_frame
    presence_process = pipeline.PresenceRelay.process_frame
    process_output = output_type.process_frame
    whole_ms = _spoken(WHOLE)
    s1, s2 = _spoken(S1), _spoken(S2)
    heard_point = {
        "s1_playing": 1500,
        "runway": 1500,
        "gap_short": s1,
        "gap_long": s1,
        "s2_playing": s1 + 1500,
        "final_commit": s1 + 1500,
        "committed_tail": s1 + s2,
        "bound_last_playing": s1 + s2 + 1500,
        "playout_finished": whole_ms,
    }.get(window)

    async def write_audio_frame(self: Any, frame: Frame) -> bool:
        if heard_point is not None and isinstance(frame, TTSAudioRawFrame) and self.played_ms() >= heard_point:
            await resume_audio.wait()
        written = await write_audio(self, frame)
        if source == "manual" and isinstance(frame, TTSAudioRawFrame) and written:
            played.extend(frame.audio)
        return written

    async def observe_presence(
        self: pipeline.PresenceRelay, frame: Frame, direction: FrameDirection,
    ) -> None:
        nonlocal stopped_at_ms
        await presence_process(self, frame, direction)
        if isinstance(frame, BotStoppedSpeakingFrame) and not self.bot_speaking:
            stopped_at_ms = _played()

    async def process_output_frame(self: Any, frame: Frame, direction: FrameDirection) -> None:
        await process_output(self, frame, direction)
        if isinstance(frame, InterruptionFrame):
            interrupted.set()

    monkeypatch.setattr(output_type, "write_audio_frame", write_audio_frame)
    monkeypatch.setattr(pipeline.PresenceRelay, "process_frame", observe_presence)
    monkeypatch.setattr(output_type, "process_frame", process_output_frame)

    departed = asyncio.Event()
    if source == "page_hide":
        departing = push.PushLedger.departing

        def mark_departure(self: push.PushLedger, slot: str, *, quiet: bool) -> None:
            departing(self, slot, quiet=quiet)
            if not quiet:
                departed.set()

        monkeypatch.setattr(push.PushLedger, "departing", mark_departure)

    if streamed and window in ("bound_last_playing", "playout_finished"):
        bind = pipeline.AssistantVoiceArchiver._bind  # pyright: ignore[reportPrivateUsage]

        async def bind_turn(self: Any, frame: Any) -> None:
            await bind(self, frame)
            bound.set()

        monkeypatch.setattr(pipeline.AssistantVoiceArchiver, "_bind", bind_turn)

    if window in _RESERVING and streamed:
        called_off = asyncio.Event()
        cancel_reservation = pipeline.BotTextRelay.cancel_pending_reservation

        def cancel_pending_reservation(self: pipeline.BotTextRelay) -> bool:
            cancelled = cancel_reservation(self)
            if cancelled:
                called_off.set()
            return cancelled

        monkeypatch.setattr(pipeline.BotTextRelay, "cancel_pending_reservation", cancel_pending_reservation)
        holds["called_off"] = called_off

    if window in ("reserving", "reserving_late") and streamed:
        entered, release = threading.Event(), threading.Event()
        real_reserve = pipeline.MemoryStoreReplyStreams.reserve

        def reserve(self: pipeline.MemoryStoreReplyStreams, *args: Any) -> object:
            if entered.is_set():
                return real_reserve(self, *args)
            # reserving_late: the store has checked `cancelled` and reserved when the
            # owner's input lands.
            reserved = real_reserve(self, *args) if window == "reserving_late" else None
            entered.set()
            assert release.wait(15.0)
            return reserved if window == "reserving_late" else real_reserve(self, *args)

        monkeypatch.setattr(pipeline.MemoryStoreReplyStreams, "reserve", reserve)
        holds["reserve"] = (entered, release)

    if window == "reserved_unseen" and streamed:
        entered, release = threading.Event(), threading.Event()
        real_reserve_stream = pipeline.BotTextRelay._reserve_stream  # pyright: ignore[reportPrivateUsage]

        def reserve_stream(self: pipeline.BotTextRelay, *args: Any) -> object:
            # Reserved, and checked for a call-off on its store thread, before the
            # owner's input lands; the relay has not yet seen what it returned.
            reserved = real_reserve_stream(self, *args)
            if not entered.is_set():
                entered.set()
                assert release.wait(15.0)
            return reserved

        monkeypatch.setattr(pipeline.BotTextRelay, "_reserve_stream", reserve_stream)
        holds["reserve"] = (entered, release)

    if streamed and window in ("final_commit", "synthesizing_written"):
        entered_f, release_f = threading.Event(), threading.Event()
        real_finalize = pipeline.MemoryStoreReplyStreams.finalize

        def finalize(self: pipeline.MemoryStoreReplyStreams, stream: Any, **kwargs: Any) -> object:
            if kwargs.get("interrupted_reason") is not None or entered_f.is_set():
                return real_finalize(self, stream, **kwargs)
            if window == "synthesizing_written":
                persisted = real_finalize(self, stream, **kwargs)
                entered_f.set()
                assert release_f.wait(15.0)
                return persisted
            entered_f.set()
            assert release_f.wait(15.0)
            return real_finalize(self, stream, **kwargs)

        monkeypatch.setattr(pipeline.MemoryStoreReplyStreams, "finalize", finalize)
        holds["finalize"] = (entered_f, release_f)

    if (
        streamed and window == "synthesizing_written" and source in ("audio_turn", "user_speaking")
        and interference not in ("lagged_transcript", "cut_during_settle")
    ):
        at_relay = asyncio.Event()
        handed_on = asyncio.Event()
        relay_process = pipeline.BotTextRelay.process_frame
        hand_on_stream = pipeline.BotTextRelay._hand_on_stream  # pyright: ignore[reportPrivateUsage]

        async def receive_at_relay(self: Any, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, pipeline._BargeInInterruptionFrame):  # pyright: ignore[reportPrivateUsage]
                at_relay.set()
                await handed_on.wait()
            await relay_process(self, frame, direction)

        async def hand_on(self: Any, *args: Any) -> None:
            await hand_on_stream(self, *args)
            handed_on.set()

        monkeypatch.setattr(pipeline.BotTextRelay, "process_frame", receive_at_relay)
        monkeypatch.setattr(pipeline.BotTextRelay, "_hand_on_stream", hand_on)
        holds["barge_at_relay"] = at_relay

    if interference == "cut_during_settle":
        at_relay = asyncio.Event()
        allow_relay_cut = asyncio.Event()
        entered_s, release_s = threading.Event(), threading.Event()
        relay_process = pipeline.BotTextRelay.process_frame
        real_settle = pipeline.BotTextRelay._settle_as_words  # pyright: ignore[reportPrivateUsage]

        def settle_as_words(self: Any, *args: Any) -> Any:
            if not entered_s.is_set():
                entered_s.set()
                assert release_s.wait(15.0)
            return real_settle(self, *args)

        async def receive_cut_during_settle(
            self: Any, frame: Frame, direction: FrameDirection
        ) -> None:
            if isinstance(frame, pipeline._BargeInInterruptionFrame):  # pyright: ignore[reportPrivateUsage]
                at_relay.set()
                await allow_relay_cut.wait()
            await relay_process(self, frame, direction)

        monkeypatch.setattr(pipeline.BotTextRelay, "_settle_as_words", settle_as_words)
        monkeypatch.setattr(pipeline.BotTextRelay, "process_frame", receive_cut_during_settle)
        holds["barge_at_relay"] = at_relay
        holds["settle_cut"] = (entered_s, release_s, allow_relay_cut)

    if interference == "lagged_transcript":
        at_archiver, release_transcript = asyncio.Event(), asyncio.Event()
        archiver_process = pipeline.AssistantVoiceArchiver.process_frame

        async def receive_transcript(self: Any, frame: Frame, direction: FrameDirection) -> None:
            if (
                isinstance(frame, OutputTransportMessageUrgentFrame)
                and frame.message.get("type") == "transcript" and frame.message.get("text") == WHOLE
            ):
                at_archiver.set()
                await release_transcript.wait()
            await archiver_process(self, frame, direction)

        monkeypatch.setattr(pipeline.AssistantVoiceArchiver, "process_frame", receive_transcript)
        holds["transcript"] = (at_archiver, release_transcript)

    held_text = {
        "synthesizing": S1.strip() if streamed else WHOLE,
        "synthesizing_written": S1.strip() if streamed else WHOLE,
        "committed_tail": S3.strip(),
    }.get(window)
    if interference == "notification":
        notified, release_notification = threading.Event(), threading.Event()
        notify = pipeline.wake_assistant_commit

        def delay_notification(commit: pipeline.AssistantTurnCommit) -> None:
            if not notified.is_set():
                notified.set()
                assert release_notification.wait(15)
            notify(commit)

        monkeypatch.setattr(pipeline, "wake_assistant_commit", delay_notification)
        holds["voice"] = (notified, release_notification)
    elif interference == "handoff":
        committed, release_handoff = asyncio.Event(), asyncio.Event()
        record = pipeline.BotTextRelay._record  # pyright: ignore[reportPrivateUsage]

        async def delay_handoff(self: Any, text: str, frame: LLMFullResponseEndFrame) -> Any:
            result = await record(self, text, frame)
            if not committed.is_set():
                assert isinstance(result, pipeline.PersistedVoiceTurn)
                committed.set()
                await release_handoff.wait()
            return result

        monkeypatch.setattr(pipeline.BotTextRelay, "_record", delay_handoff)
        holds["voice"] = (committed, release_handoff)
    elif held_text is not None and (streamed or window in _AT_THE_VOICE):
        at_voice, let_go = asyncio.Event(), asyncio.Event()
        real = streaming._StreamingTestTTS.process_frame  # pyright: ignore[reportPrivateUsage]

        async def process_frame(self: Any, frame: Frame, direction: FrameDirection) -> None:
            if (
                isinstance(frame, LLMTextFrame) and frame.text.strip() == held_text
                and not at_voice.is_set()
            ):
                at_voice.set()
                await let_go.wait()
            await real(self, frame, direction)

        monkeypatch.setattr(streaming._StreamingTestTTS, "process_frame", process_frame)  # pyright: ignore[reportPrivateUsage]
        holds["voice"] = (at_voice, let_go)

    if source == "manual" and not streamed and window == "synthesizing_written" and not interference:
        queue = pipeline.PipelineWorker.queue_frames

        async def delayed_cut(self: Any, frames: Any, *args: Any, **kwargs: Any) -> None:
            if _queues_barge_in(frames):
                # The provider finishes before the worker can deliver the interruption.
                holds["voice"][1].set()
                await asyncio.sleep(0.1)
            await queue(self, frames, *args, **kwargs)

        monkeypatch.setattr(pipeline.PipelineWorker, "queue_frames", delayed_cut)

    async def talk_over(scene: Any) -> None:
        if source == "typed":
            await scene.handler(scene.transport, {"type": "user_text", "text": _TYPED}, "test-client")
        elif source == "manual":
            await scene.handler(scene.transport, {
                "type": "user_speaking", "turn_id": later, "capture_mode": "manual",
                "active": True, "reason": "onset", "seq": 1, "client_heard_ms": 0,
            }, "test-client")
            await _start_recording(scene, later, "manual", live=True, close=False)
        elif source == "replay":
            await scene.handler(scene.transport, {
                "type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16_000,
                "turn_id": later, "capture_mode": capture, "live": False,
            }, "test-client")
        else:
            await streaming._talk_over(scene, later, source)  # pyright: ignore[reportPrivateUsage]

    def voiced(scene: Any) -> list[str]:
        if production is not None:
            return production.requests()
        return list(streaming._voice(scene).voiced) if scene.voice else []  # pyright: ignore[reportPrivateUsage]

    async def reach_window(scene: Any) -> None:
        if window in _UNVOICED:
            if streamed and window in _RESERVING:
                await _until(holds["reserve"][0].is_set, "the reservation under way")
            else:
                await _until(lambda: bool(scene.requests), "the request")
            return
        if window in _AT_THE_VOICE:
            if not streamed or window == "synthesizing_written":
                scene.gate.set()
                second.set()
            await _until(holds["voice"][0].is_set, "the first words at the voice")
            if streamed and window == "synthesizing_written":
                await _until(holds["finalize"][0].is_set, "the whole reply committed")
                if "barge_at_relay" not in holds:
                    holds["finalize"][1].set()
                if "transcript" in holds:
                    await _until(holds["transcript"][0].is_set, "the committed transcript at the archiver")
            elif not streamed:
                await _until(lambda: bool(streaming._stored_assistant(turn)), "committed")  # pyright: ignore[reportPrivateUsage]
            return
        assert heard_point is not None
        if not streamed:
            scene.gate.set()
            second.set()
        elif window == "runway":
            scene.gate.set()
        elif window not in ("s1_playing", "gap_short", "gap_long"):
            await _until(lambda: _played() >= s1, "S1 played")
            await _until(lambda: stopped_at_ms >= s1, "presence stopped between segments")
            scene.gate.set()
            if window != "s2_playing":
                second.set()
            if window == "final_commit":
                await _until(holds["finalize"][0].is_set, "the commit under way")
            if window == "committed_tail":
                await _until(holds["voice"][0].is_set, "S3 at the voice")
            if window in ("bound_last_playing", "playout_finished"):
                await _until(bound.is_set, "the committed reply bound to its voice")
        await _until(lambda point=heard_point: _played() >= point, f"{heard_point} ms played")
        if window in ("gap_long", "playout_finished") and (streamed or window == "playout_finished"):
            await _until(lambda point=heard_point: stopped_at_ms >= point, "the output stopped speaking")
        elif streamed and window == "gap_short":
            await asyncio.sleep(0.6)
        elif streamed and window == "committed_tail":
            await asyncio.sleep((_LAG_MS + 80) / 1000)

    def release_all(scene: Any) -> None:
        if scene.opening is not None:
            scene.opening.set()
        for name in ("reserve", "finalize"):
            if name in holds:
                holds[name][1].set()
        if "settle_cut" in holds:
            holds["settle_cut"][2].set()
            holds["settle_cut"][1].set()
        if "voice" in holds:
            holds["voice"][1].set()
        scene.gate.set()
        second.set()

    async def script(scene: Any) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode=capture,
        )
        await reach_window(scene)
        if source == "reconnect":
            try:
                [worker] = scene.workers
                await worker.cancel()
            finally:
                release_all(scene)
                resume_audio.set()
            return
        if source == "page_hide":
            deliver = pipeline.owner_left_deliver(scene.transport.webrtc_connection)
            assert deliver is not None
            hiding = asyncio.ensure_future(deliver())
            try:
                await _until(departed.is_set, "the departure is waiting for an answer")
                assert not hiding.done()
            finally:
                release_all(scene)
                resume_audio.set()
            await asyncio.wait_for(hiding, timeout=25)
            intake = MemoryStore().voice_intake(turn, include_pcm=False)
            assert intake is not None
            assert intake.state == "completed"
            return
        speaking = asyncio.create_task(talk_over(scene))
        outcome.played_at_barge_ms = _played()
        outcome.voiced_at_barge = voiced(scene)
        try:
            if source != "typed":
                await asyncio.wait_for(asyncio.shield(speaking), timeout=15)
                outcome.handled_at_once = True
                resume_audio.set()
            if source != "replay" and "called_off" in holds:
                await _until(holds["called_off"].is_set, "the opening called off")
                holds["reserve"][1].set()
            if source == "typed" and (window in _UNVOICED or (streamed and window in _RELEASED)):
                await _until(lambda: len(scene.requests) >= 2, "the typed turn taking the reply over")
            elif source in ("audio_turn", "user_speaking", "manual"):
                if "transcript" in holds:
                    holds["transcript"][1].set()
                if "barge_at_relay" in holds:
                    await _until(holds["barge_at_relay"].is_set, "the barge-in reached the relay")
                    holds["finalize"][1].set()
                if "settle_cut" in holds:
                    entered_s, release_s, allow_relay_cut = holds["settle_cut"]
                    await _until(entered_s.is_set, "settlement running in the store")
                    allow_relay_cut.set()
                    await _until(interrupted.is_set, "the interruption reached the output")
                    release_s.set()
                if window not in _UNVOICED and window != "playout_finished" and (
                    streamed or window not in _AT_THE_VOICE or source == "user_speaking"
                ):
                    await _until(interrupted.is_set, "the interruption reached the output")
                if interference == "error":
                    await relay[0].queue_frame(ErrorFrame(error="provider disconnected"))
                if streamed and window in _RELEASED and (source, window) != ("manual", "synthesizing"):
                    await _until(lambda: bool(streaming._stored_assistant(turn)), "the cut committed")  # pyright: ignore[reportPrivateUsage]
        finally:
            release_all(scene)
            resume_audio.set()
        await speaking
        if late_frames is not None:
            # Deliver the provider's late frames at the relay's queue too, as if
            # they had already passed the finalizer when the cut arrived.
            late_text = await asyncio.wait_for(late_frames.get(), timeout=15)
            late_end = await asyncio.wait_for(late_frames.get(), timeout=15)
            assert isinstance(late_text, LLMTextFrame)
            assert isinstance(late_end, LLMFullResponseEndFrame)
            await relay[0].queue_frame(LLMTextFrame(text=late_text.text))
            await relay[0].queue_frame(LLMFullResponseEndFrame())
        if source == "user_speaking":
            await asyncio.sleep(pipeline.USER_FLOOR_CONFIRMED_S)
        if source == "typed" or (not streamed and source == "audio_turn" and window in _AT_THE_VOICE):
            if window not in _UNVOICED and window != "playout_finished" and (
                not streamed or window not in ("gap_short", "gap_long")
            ):
                await _until(lambda: _played() >= outcome.played_at_barge_ms + 500, "the owed audio played")
        if interference in ("notification", "handoff"):
            await asyncio.sleep(0.7)
        outcome.played_settled_ms = _played()
        outcome.voiced_settled = voiced(scene)
        released = time.monotonic()
        if source == "typed":
            await _until(lambda: len(scene.requests) >= 2, "the next request", 20.0)
            request = scene.requests[1]
        else:
            request = await streaming._finish_recording(scene, later, "audio_turn" if source in ("replay", "manual") else source)  # pyright: ignore[reportPrivateUsage]
        outcome.told_assistant = streaming._told(request, "assistant")  # pyright: ignore[reportPrivateUsage]
        outcome.told_users = len(streaming._told(request, "user"))  # pyright: ignore[reportPrivateUsage]
        outcome.told_notes = [
            note for note in streaming._told(request, "system")  # pyright: ignore[reportPrivateUsage]
            if note in streaming._CUT_OFF_NOTES  # pyright: ignore[reportPrivateUsage]
        ]
        if source == "replay":
            await _until(lambda: bool(streaming._stored_assistant(turn)), "the first reply stored")  # pyright: ignore[reportPrivateUsage]
            [first, *_] = streaming._stored_assistant(turn)  # pyright: ignore[reportPrivateUsage]
            assert (first["text"], first["interrupted_reason"]) == (WHOLE, None)
            await _until(lambda: _played() >= whole_ms, "the first reply played in full", 20.0)
            assert " ".join(" ".join(voiced(scene)).split()) == WHOLE
            assert _played() == whole_ms

        first_replies = _reply_texts(turn)
        assert len(first_replies) == len(set(first_replies)), first_replies
        if source == "manual" and window in _AT_THE_VOICE:
            if interference in ("notification", "handoff"):
                assert (outcome.played_settled_ms, outcome.told_assistant, outcome.told_notes) == (
                    0, [], [pipeline._UNHEARD_CUT_OFF_NOTE],  # pyright: ignore[reportPrivateUsage]
                )
            assert not played
            assert first_pcm == []
        if source == "manual":
            assert streaming._told(request, "user") == list(manual_words)  # pyright: ignore[reportPrivateUsage]
        next_reply.set()
        if source == "manual":
            await _until(lambda: any(key == later for _, key in first_pcm), "Turn 2 first PCM", 4.0)
            assert next(at for at, key in first_pcm if key == later) - released < 4.0
            assert stopped == [(turn,), (later,)]
            if window in _AT_THE_VOICE:
                expected = streaming._spoken_pcm(streaming._LATER_REPLY)  # pyright: ignore[reportPrivateUsage]
                await _until(lambda: len(played) >= len(expected), "the new reply audible")
                assert played == expected
        await _until(
            lambda: any(
                row["text"] == streaming._LATER_REPLY  # pyright: ignore[reportPrivateUsage]
                for row in streaming._stored_assistant(turn)  # pyright: ignore[reportPrivateUsage]
            ),
            "the next answer stored",
        )
        await _until(
            lambda: any(
                cast(Mapping[str, object], row).get("text") == streaming._LATER_REPLY  # pyright: ignore[reportPrivateUsage]
                for row in scenario._recorded_assistant_transcripts()  # pyright: ignore[reportPrivateUsage]
            ),
            "the next answer shown",
        )
        if withdraw_failures:
            store = MemoryStore()
            answered = (turn, later) if source == "audio_turn" else (turn,)
            await _until(
                lambda: all(
                    (intake := store.voice_intake(cid, include_pcm=False)) is not None
                    and intake.state == "completed"
                    for cid in answered
                ),
                "the follow-up settled every recording it answered",
            )
            assert withdrawals == withdraw_failures + 1
            assert len(scene.requests) == 2

    streaming._streaming_scene(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, mode, script,
        words=[S1 + streaming._S2_HEAD, _S2_REST + _S3_HEAD, second, S3.removeprefix(_S3_HEAD)],  # pyright: ignore[reportPrivateUsage]
        later_words=[streaming._LATER_REPLY], later_gate=next_reply, paced=True,  # pyright: ignore[reportPrivateUsage]
        user_words=manual_words if source == "manual" else "Tell me about my week.",
        after_cancel=late_frames,
        hold_opening=window == "before_release",
        voice=None if production is None else production.service,
    )
    store = MemoryStore()
    if source == "reconnect":
        original = store.voice_intake(turn, include_pcm=False)
        assert original is not None
        if streamed and window != "playout_finished":
            assert streaming._stored_assistant(turn) == []  # pyright: ignore[reportPrivateUsage]
        assert streaming._open_streams(store) == 0  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(pipeline, "_REPLY_OBLIGATION_GRACE_S", 0.05)

        async def resume(scene: Any) -> None:
            scene.gate.set()
            await _until(
                lambda: (intake := store.voice_intake(turn, include_pcm=False)) is not None
                and intake.state == "completed",
                "the reply completed after reconnect",
            )

        streaming._streaming_scene(  # pyright: ignore[reportPrivateUsage]
            monkeypatch, mode, resume, words=[WHOLE], resume_session_id=original.session_id,
        )
    for row in streaming._stored_assistant(turn):  # pyright: ignore[reportPrivateUsage]
        [audio] = streaming._rows(store, "SELECT audio_path FROM turns WHERE id = ?", (row["id"],))  # pyright: ignore[reportPrivateUsage]
        outcome.stored.append((row["text"], row["interrupted_reason"], audio["audio_path"] is not None))
    intake = store.voice_intake(turn, include_pcm=False)
    outcome.intake = None if intake is None else intake.state
    outcome.shown = [
        str(cast(Mapping[str, object], m).get("text"))
        for m in scenario._recorded_assistant_transcripts()  # pyright: ignore[reportPrivateUsage]
    ]
    return outcome


_WINDOWS: Final = (
    "before_release", "reserving", "reserving_late", "reserved_unseen", "synthesizing",
    "synthesizing_written", "s1_playing", "gap_short", "gap_long",
    "s2_playing", "final_commit", "committed_tail", "bound_last_playing", "playout_finished",
)
_SOURCES: Final = ("audio_turn", "user_speaking", "typed", "replay")
#: `ptt` streams only push to talk, `on` hands-free too; each beside its oracle.
_MODES: Final = (("off", "manual"), ("ptt", "manual"), ("off", "hands_free"), ("on", "hands_free"))
#: Nothing of the reply reached the voice yet, in any mode.
#: The owner's input lands while the opening is reserved: before the store checks for a
#: call-off, inside its reservation, or after it but before the relay sees the result.
_RESERVING: Final = frozenset({"reserving", "reserving_late", "reserved_unseen"})
_UNVOICED: Final = frozenset({"before_release", *_RESERVING})
#: The opening is held at the voice, its model still writing or, `synthesizing_written`,
#: done and the reply committed.
_AT_THE_VOICE: Final = frozenset({"synthesizing", "synthesizing_written"})
#: The words a streamed reply had released, while its model still wrote.
_RELEASED: Final = {
    "runway": (S1 + S2).strip(),
    "synthesizing": S1.strip(), "s1_playing": S1.strip(), "gap_short": S1.strip(),
    "gap_long": S1.strip(), "s2_playing": (S1 + S2).strip(),
}
#: The words of the segments a streamed reply's output had finished playing at the
#: barge-in: credited whole, as heard.
_PLAYED_WHOLE: Final = {
    "gap_short": len(S1.split()), "gap_long": len(S1.split()), "s2_playing": len(S1.split()),
    "final_commit": len(S1.split()), "committed_tail": len((S1 + S2).split()),
    "bound_last_playing": len((S1 + S2).split()),
}
#: One chunk of Pipecat's output, already being written when the barge-in lands.
_IN_FLIGHT_MS: Final = 40
_LAG_MS: Final = pipeline._BARGE_IN_PLAYOUT_LAG_MS  # pyright: ignore[reportPrivateUsage]

#: Where a streamed cell legitimately differs from its flag-off oracle, and why.
EXCEPTIONS: Final = {
    "heard words": (
        "Flag off reads the words heard off the bot's time speaking, at 400 ms a word "
        "less 300 ms of playout; a streamed reply counts each segment its output finished, "
        "so it credits at least those segments whole and never more than was played."
    ),
    "stored words": (
        "Cut before its model finished, a streamed reply is stored as the words it "
        "released, marked barge_in, or interrupted when a typed message took the turn; "
        "flag off holds the whole reply by then."
    ),
    "kept audio": (
        "Flag off synthesizes the whole reply before it plays, so its archived voice "
        "survives a later barge-in; a streamed reply cut before its last segment was "
        "synthesized has no whole voice to keep."
    ),
    "new recording over a reply not yet audible": (
        "Flag off lets a new recording start over a reply whose whole voice is still "
        "being synthesized and plays it on. A replayed recording never cuts either mode. A streamed "
        "reply whose opening is at the voice is still being written, and is cut."
    ),
    "typed over a released opening": (
        "A typed message never stops a voice already given its words: a streamed reply "
        "hands its first sentences to the voice while the model writes, so they play on "
        "where flag off has nothing voiced yet. The rest of the streamed reply is dropped."
    ),
}


def _check_voice_barge_in(mode: str, source: str, window: str, outcome: _Outcome) -> None:
    streamed = mode != "off"
    assert outcome.handled_at_once
    first = [row for row in outcome.stored if row[0] != streaming._LATER_REPLY]  # pyright: ignore[reportPrivateUsage]
    if not streamed and source == "audio_turn" and window in _AT_THE_VOICE:
        # EXCEPTIONS["new recording over a reply not yet audible"]: it plays on, whole,
        # and the next request knows it, or its reply says the same again.
        assert outcome.played_settled_ms - outcome.played_at_barge_ms >= 500
        assert (outcome.told_assistant, outcome.told_notes) == ([WHOLE], [])
        assert first == [(WHOLE, None, True)]
        return
    # The voice stops at once, and nothing more of the reply, nor any answer, is
    # voiced over the owner.
    assert outcome.played_settled_ms - outcome.played_at_barge_ms <= _IN_FLIGHT_MS
    assert outcome.voiced_settled == outcome.voiced_at_barge
    said, notes = outcome.told_assistant, outcome.told_notes
    if window in _UNVOICED:
        # Held for the floor and answered with what the owner says next.
        assert (said, notes, outcome.told_users, first) == ([], [], 2, [])
        return
    if window == "playout_finished":
        assert (said, notes) == ([WHOLE], [])
    else:
        lag = 0 if streamed and window in ("gap_short", "gap_long", "committed_tail") else _LAG_MS
        heard_ms = outcome.played_at_barge_ms - lag
        if heard_ms < pipeline._BARGE_IN_UNHEARD_MS:  # pyright: ignore[reportPrivateUsage]
            assert (said, notes) == ([], [pipeline._UNHEARD_CUT_OFF_NOTE])  # pyright: ignore[reportPrivateUsage]
        else:
            barely = heard_ms < pipeline._BARGE_IN_BARELY_HEARD_MS  # pyright: ignore[reportPrivateUsage]
            marker = " [cut off as user kept talking]" if barely else " [interrupted by user]"
            [told] = said
            assert told.endswith(marker), told
            words = told.removesuffix(marker).split()
            assert words == WHOLE.split()[: len(words)]
            # EXCEPTIONS["heard words"]: within what flag off credits for this heard
            # time and what was played; streamed, every segment heard whole.
            by_time = max(1, heard_ms // pipeline._BARGE_IN_MS_PER_WORD)  # pyright: ignore[reportPrivateUsage]
            played_words = outcome.played_at_barge_ms // streaming._SPOKEN_MS_PER_WORD  # pyright: ignore[reportPrivateUsage]
            if streamed:
                heard_words = max(1, heard_ms // streaming._SPOKEN_MS_PER_WORD)  # pyright: ignore[reportPrivateUsage]
                assert max(by_time - 1, _PLAYED_WHOLE.get(window, 1)) <= len(words) <= heard_words, told
            else:
                assert by_time - 1 <= len(words) <= played_words + 1, told
            assert notes == ([pipeline._BARELY_HEARD_CUT_OFF_NOTE] if barely else [])  # pyright: ignore[reportPrivateUsage]
    # EXCEPTIONS["stored words"], EXCEPTIONS["kept audio"].
    cut_early = streamed and window in _RELEASED
    text = _RELEASED[window] if cut_early else WHOLE
    kept = (
        window in ("bound_last_playing", "playout_finished") if streamed
        else window not in _AT_THE_VOICE
    )
    assert first == [(text, "barge_in" if cut_early else None, kept)]
    assert outcome.intake == "completed"
    assert outcome.shown.count(text) == 1


def _check_typed(mode: str, window: str, outcome: _Outcome) -> None:
    streamed = mode != "off"
    first = [row for row in outcome.stored if row[0] != streaming._LATER_REPLY]  # pyright: ignore[reportPrivateUsage]
    # The typed turn is answered at once, its request carrying both of the owner's
    # turns; the reply still being voiced is not in it yet, as with flag off.
    assert outcome.told_users == 2
    assert outcome.told_notes == []
    assert outcome.told_assistant == ([WHOLE] if window == "playout_finished" else [])
    if window in _UNVOICED:
        # Taken over by the typed turn: none of it voiced, nothing of it stored.
        assert outcome.voiced_settled in ([], [streaming._LATER_REPLY])  # pyright: ignore[reportPrivateUsage]
        assert first == []
        return
    # Typing never stops a voice: one still playing, or owed, plays on.
    owed = window != "playout_finished" and not (streamed and window in ("gap_short", "gap_long"))
    if owed:
        assert outcome.played_settled_ms - outcome.played_at_barge_ms >= 500
    cut_early = streamed and window in _RELEASED
    text = _RELEASED[window] if cut_early else WHOLE
    # EXCEPTIONS["typed over a released opening"], EXCEPTIONS["stored words"].
    assert first == [(text, "interrupted" if cut_early else None, not cut_early)]
    assert outcome.intake == "completed"
    assert outcome.shown.count(text) == 1


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("window", _WINDOWS)
@pytest.mark.parametrize("source", _SOURCES)
@pytest.mark.parametrize(("mode", "capture"), _MODES)
def test_the_owner_talking_over_a_reply_at_any_point_gets_what_flag_off_gives(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str, source: str,
    window: str,
) -> None:
    """Flag-off windows are reached by the same heard time: a reply held whole has no
    reservation, gap or separate commit, so those cells barge in where the streamed one
    has heard as much. Reddening values: a bound streamed reply talked over in its last
    segment told whole, its voice playing on (`_on_air` never set for it); the voice
    playing on while a commit is in the store; a reply called off while reserving
    answered over the owner; a typed turn followed by the opening it took over."""
    del data_dir
    outcome = _run_cell(monkeypatch, mode, capture, source, window)
    assert sum(row[0] == streaming._LATER_REPLY for row in outcome.stored) == 1  # pyright: ignore[reportPrivateUsage]
    assert outcome.shown.count(streaming._LATER_REPLY) == 1  # pyright: ignore[reportPrivateUsage]
    if source == "replay":
        assert outcome.stored[0] == (WHOLE, None, True)
        assert outcome.told_notes == []
        assert outcome.shown.count(WHOLE) == 1
    elif source == "typed":
        _check_typed(mode, window, outcome)
    else:
        _check_voice_barge_in(mode, source, window, outcome)


#: The windows whose course turns on the voice: when each segment is asked for, which
#: ElevenLabs paces by the audio still to play, and when the last one stops.
_VOICE_WINDOWS: Final = ("s1_playing", "gap_long", "s2_playing", "bound_last_playing", "playout_finished")


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("window", _VOICE_WINDOWS)
@pytest.mark.parametrize("source", ["audio_turn", "user_speaking"])
@pytest.mark.parametrize("mode", ["off", "ptt"])
@pytest.mark.parametrize("provider", ["kokoro", "elevenlabs"])
def test_the_owner_talking_over_a_reply_through_each_production_voice_gets_what_flag_off_gives(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, provider: str, mode: str, source: str,
    window: str,
) -> None:
    """The same cells through `_SharedVoiceKokoroTTSService`, delegated Kokoro and paced
    ElevenLabs, where the voice announces each sentence ahead of its audio. Windows
    held at the test voice (synthesizing, committed_tail) and in the store (reserving,
    final_commit) do not depend on the provider and run above. Reddening value: the
    sentence a voice announces counted as played, so a segment is credited whole as it
    starts."""
    outcome = _run_cell(monkeypatch, mode, "manual", source, window, provider=provider, data_dir=data_dir)
    _check_voice_barge_in(mode, source, window, outcome)


@pytest.mark.parametrize(("mode", "capture"), [("ptt", "manual"), ("on", "hands_free")])
@pytest.mark.parametrize("interference", ["error", "late_tokens"])
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_the_cut_and_the_next_answer_survive_provider_frames(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str, interference: str,
) -> None:
    window = "final_commit" if interference == "error" else "s1_playing"
    outcome = _run_cell(monkeypatch, mode, capture, "audio_turn", window, interference=interference)
    _check_voice_barge_in(mode, "audio_turn", window, outcome)
    assert [row[0] for row in outcome.stored] == [
        WHOLE if interference == "error" else S1.strip(),
        streaming._LATER_REPLY,  # pyright: ignore[reportPrivateUsage]
    ]


@pytest.mark.parametrize(("mode", "capture"), [("ptt", "manual"), ("on", "hands_free")])
@pytest.mark.parametrize(("source", "window"), [
    ("reconnect", "before_release"), ("reconnect", "gap_long"), ("reconnect", "playout_finished"),
    ("page_hide", "before_release"), ("page_hide", "s1_playing"), ("page_hide", "committed_tail"),
])
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_leaving_during_a_reply_recovers_the_whole_answer_once(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str, source: str, window: str,
) -> None:
    outcome = _run_cell(monkeypatch, mode, capture, source, window)
    assert outcome.stored == [(WHOLE, None, True)]
    assert outcome.intake == "completed"
    if source == "page_hide":
        assert outcome.shown == [WHOLE]
    else:
        assert outcome.shown.count(WHOLE) <= 1


async def _start_recording(scene: Any, turn: str, capture: str, *, live: bool, close: bool) -> None:
    await scene.handler(scene.transport, {
        "type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16_000,
        "capture_mode": capture, "turn_id": turn, "live": live,
    }, "test-client")
    if close:
        await _close_recording(scene, turn)


async def _close_recording(scene: Any, turn: str) -> None:
    pcm = base64.b64encode(b"\x10\x27\xf0\xd8" * 800).decode("ascii")
    await scene.handler(scene.transport, {
        "type": "audio_turn", "phase": "chunk", "seq": 1, "rate": 16_000, "turn_id": turn, "pcm": pcm,
    }, "test-client")
    await scene.handler(scene.transport, {
        "type": "audio_turn", "phase": "end", "seq": 2, "rate": 16_000, "turn_id": turn,
    }, "test-client")


def _reply_texts(turn: str) -> list[str]:
    return [str(row["text"]) for row in streaming._stored_assistant(turn)]  # pyright: ignore[reportPrivateUsage]


def _shown_texts() -> list[str]:
    return [
        str(cast(Mapping[str, object], row).get("text"))
        for row in scenario._recorded_assistant_transcripts()  # pyright: ignore[reportPrivateUsage]
    ]


@pytest.mark.parametrize(("mode", "capture"), [("ptt", "manual"), ("on", "hands_free")])
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_two_successive_barge_ins_each_leave_a_new_answer(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str,
) -> None:
    first, second, third = (uuid.uuid4().hex for _ in range(3))
    second_opening = "There is more to the story than the part we heard."
    last = "Let us stay with what you just told me."
    expected = [S1.strip(), second_opening, last]
    no_end = asyncio.Event()
    pause_at_ms: list[int | None] = [1200]
    paused = asyncio.Event()
    resume_audio = asyncio.Event()
    output_type = streaming._PacedOutput  # pyright: ignore[reportPrivateUsage]
    real_write_audio = output_type.write_audio_frame

    async def write_audio_frame(self: Any, frame: Frame) -> bool:
        result = await real_write_audio(self, frame)
        target_ms = pause_at_ms[0]
        if target_ms is not None and _played() >= target_ms:
            pause_at_ms[0] = None
            paused.set()
            await resume_audio.wait()
        return result

    monkeypatch.setattr(output_type, "write_audio_frame", write_audio_frame)

    async def script(scene: Any) -> None:
        try:
            await _start_recording(scene, first, capture, live=True, close=True)
            scene.gate.set()
            await _until(paused.is_set, "1200 ms of the first reply played")
            played_1 = _played()
            await _start_recording(scene, second, capture, live=True, close=False)
            resume_audio.set()
            await _until(lambda: _reply_texts(first) == expected[:1], "the first reply cut")
            before_second = _played()
            paused.clear()
            resume_audio.clear()
            pause_at_ms[0] = before_second + 1200
            await _close_recording(scene, second)
            await _until(paused.is_set, "1200 ms of the second reply played")
            played_2 = _played() - before_second
            await _start_recording(scene, third, capture, live=True, close=False)
            resume_audio.set()
            await _until(lambda: _reply_texts(first) == expected[:2], "the second reply cut")
            await _close_recording(scene, third)
            await _until(lambda: _shown_texts() == expected, "the third answer shown")
            # Each barge-in request carries the reply it cut off as heard; earlier turns
            # stay whole in the conversation history, matching flag-off behaviour.
            told_1 = streaming._told(scene.requests[1], "assistant")  # pyright: ignore[reportPrivateUsage]
            assert len(told_1) == 1
            assert told_1[0].endswith(" [cut off as user kept talking]")
            heard_1 = told_1[0].removesuffix(" [cut off as user kept talking]")
            expected_words_1 = max(1, (played_1 - _LAG_MS) // pipeline._BARGE_IN_MS_PER_WORD)  # pyright: ignore[reportPrivateUsage]
            assert heard_1 == " ".join(expected[0].split()[:expected_words_1])
            told_2 = streaming._told(scene.requests[2], "assistant")  # pyright: ignore[reportPrivateUsage]
            assert len(told_2) == 2
            assert told_2[0] == expected[0]
            assert told_2[1].endswith(" [cut off as user kept talking]")
            heard_2 = told_2[1].removesuffix(" [cut off as user kept talking]")
            expected_words_2 = max(1, (played_2 - _LAG_MS) // pipeline._BARGE_IN_MS_PER_WORD)  # pyright: ignore[reportPrivateUsage]
            assert heard_2 == " ".join(expected[1].split()[:expected_words_2])
        finally:
            pause_at_ms[0] = None
            resume_audio.set()

    streaming._streaming_scene(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, mode, script, words=[S1 + " Let", no_end],
        following=[[second_opening + " Then", no_end], [last]], paced=True,
        user_words=("First question.", "Here is more.", "This is what I meant."),
    )
    assert _reply_texts(first) == expected
    assert _shown_texts() == expected


@pytest.mark.parametrize(("mode", "capture"), [("ptt", "manual"), ("on", "hands_free")])
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_talking_over_the_fifth_segment_credits_the_earlier_four(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str,
) -> None:
    first, later = uuid.uuid4().hex, uuid.uuid4().hex
    sentences = (
        S1.strip(), S2.strip(), "Each part calls for care.", "We can make time.",
        "Some parts of today stay with you.", "Tell me more about those.",
    )
    whole = " ".join(sentences)
    four = " ".join(sentences[:4])
    gates = [asyncio.Event() for _ in range(4)]
    words: list[str | asyncio.Event] = []
    for i, (sentence, following) in enumerate(zip(sentences[:-1], sentences[1:], strict=True)):
        leading = sentence if i == 0 else " " + sentence.split(" ", 1)[1]
        words.append(leading + " " + following.split()[0])
        if i < len(gates):
            words.append(gates[i])
    words.append(" " + sentences[-1].split(" ", 1)[1])

    async def script(scene: Any) -> None:
        await _start_recording(scene, first, capture, live=True, close=True)
        scene.gate.set()
        for i, gate in enumerate(gates, start=1):
            await _until(lambda i=i: len(streaming._voice(scene).voiced) == i, f"sentence {i} at the voice")  # pyright: ignore[reportPrivateUsage]
            gate.set()
        await _until(lambda: _played() >= _spoken(four) + 1200, "part of the fifth segment played")
        await _start_recording(scene, later, capture, live=True, close=True)
        played_at_cut = _played()
        await _until(lambda: len(scene.requests) == 2, "the follow-up request")
        [text] = streaming._told(scene.requests[1], "assistant")  # pyright: ignore[reportPrivateUsage]
        assert text.endswith(" [interrupted by user]")
        heard = text.removesuffix(" [interrupted by user]")
        assert heard.startswith(four + " " + sentences[4].split()[0])
        assert whole.startswith(heard)
        heard_in_fifth = max(0, played_at_cut - _spoken(four) - _LAG_MS)
        assert len(heard.split()) <= len(four.split()) + max(
            1, heard_in_fifth // streaming._SPOKEN_MS_PER_WORD  # pyright: ignore[reportPrivateUsage]
        )
        assert len(heard.split()) < len(four.split()) + len(sentences[4].split())
        await _until(lambda: len(_shown_texts()) == 2, "the next answer shown")

    streaming._streaming_scene(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, mode, script, words=words, later_words=[streaming._LATER_REPLY], paced=True,  # pyright: ignore[reportPrivateUsage]
    )
    assert _reply_texts(first) == [whole, streaming._LATER_REPLY]  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(("mode", "capture"), [("ptt", "manual"), ("on", "hands_free")])
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_two_recordings_queued_while_a_reply_plays_are_both_answered(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str,
) -> None:
    first, second, third = (uuid.uuid4().hex for _ in range(3))
    later = "I heard both parts of what you said."
    questions = ("Tell me about my week.", "I was worried yesterday.", "Today I feel better.")
    store = MemoryStore()

    def completed() -> bool:
        return all(
            (intake := store.voice_intake(turn, include_pcm=False)) is not None
            and intake.state == "completed"
            for turn in (first, second, third)
        )

    async def script(scene: Any) -> None:
        await _start_recording(scene, first, capture, live=True, close=True)
        await _until(lambda: _played() >= 1500, "the first reply playing")
        await _start_recording(scene, second, capture, live=False, close=True)
        await _start_recording(scene, third, capture, live=False, close=True)
        scene.gate.set()
        await _until(lambda: len(scene.requests) >= 2, "the recordings answered")
        await _until(completed, "both queued recordings completed")
        answered = [
            line for request in scene.requests[1:] for line in streaming._told(request, "user")  # pyright: ignore[reportPrivateUsage]
        ]
        assert all(question in answered for question in questions[1:])

    streaming._streaming_scene(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, mode, script, words=[S1 + streaming._S2_HEAD, _S2_REST],  # pyright: ignore[reportPrivateUsage]
        later_words=[later], user_words=questions, paced=True,
    )
    assert _reply_texts(first)[0] == (S1 + S2).strip()
    assert later in _shown_texts()


@pytest.mark.parametrize(("mode", "capture"), [("ptt", "manual"), ("on", "hands_free")])
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_elevenlabs_failure_after_the_opening_keeps_the_voice_and_heard_credit(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str,
) -> None:
    monkeypatch.setattr(streaming, "_samples_for", _spoken_samples)
    voice = streaming._real_voice(monkeypatch, data_dir, "elevenlabs", fail_text=S2.strip())  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data_dir))
    first, later = uuid.uuid4().hex, uuid.uuid4().hex
    no_end = asyncio.Event()

    async def script(scene: Any) -> None:
        await _start_recording(scene, first, capture, live=True, close=True)
        scene.gate.set()
        await _until(lambda: S2.strip() in voice.requests(), "ElevenLabs tried the second segment")
        await _until(lambda: _played() >= 1500, "some of the opening reached the owner")
        await _start_recording(scene, later, capture, live=True, close=False)
        await _until(lambda: bool(_reply_texts(first)), "the interrupted answer stored")
        assert not voice.synthesis.requests
        await _close_recording(scene, later)
        await _until(lambda: len(scene.requests) >= 2, "the next request")
        [text] = streaming._told(scene.requests[1], "assistant")  # pyright: ignore[reportPrivateUsage]
        heard = text.split(" [", 1)[0]
        assert S1.strip().startswith(heard)
        assert 1 <= len(heard.split()) <= len(S1.split())
        await _until(lambda: len(_shown_texts()) == 2, "the next answer shown")

    streaming._streaming_scene(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, mode, script, words=[S1 + streaming._S2_HEAD, _S2_REST + _S3_HEAD, no_end],  # pyright: ignore[reportPrivateUsage]
        later_words=[streaming._LATER_REPLY], paced=True, voice=voice.service,  # pyright: ignore[reportPrivateUsage]
    )
    assert _reply_texts(first) == [(S1 + S2).strip(), streaming._LATER_REPLY]  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("mode", "capture", "source"),
    [
        ("ptt", "manual", "audio_turn"),
        ("on", "hands_free", "audio_turn"),
        ("on", "hands_free", "user_speaking"),
    ],
)
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_a_voice_cut_before_the_committed_transcript_reaches_the_archiver(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str, source: str,
) -> None:
    outcome = _run_cell(
        monkeypatch, mode, capture, source, "synthesizing_written",
        interference="lagged_transcript",
    )
    _check_voice_barge_in(mode, source, "synthesizing_written", outcome)


@pytest.mark.parametrize(
    ("mode", "capture", "source"),
    [("ptt", "manual", "audio_turn"), ("on", "hands_free", "user_speaking")],
)
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_barge_in_arriving_during_final_settlement_delivers_both_replies(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str, source: str,
) -> None:
    """When the barge-in frame reaches the relay while `_settle_as_words` is running on
    a store thread, the relay must resume that settlement rather than dropping reply 1's
    transcript and leaving a closed stream handle that swallows reply 2."""
    outcome = _run_cell(
        monkeypatch, mode, capture, source, "synthesizing_written",
        interference="cut_during_settle",
    )
    _check_voice_barge_in(mode, source, "synthesizing_written", outcome)


@pytest.mark.parametrize("moment", ["pre_bind", "post_bind"])
@pytest.mark.parametrize(
    ("mode", "capture", "source"),
    [
        ("ptt", "manual", "audio_turn"),
        ("on", "hands_free", "audio_turn"),
        ("on", "hands_free", "user_speaking"),
    ],
)
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_barge_in_during_bind_displays_both_answers_without_leaving_audio_pending(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    mode: str,
    capture: str,
    source: str,
    moment: str,
) -> None:
    turn = f"first-{uuid.uuid4().hex}"
    later = f"later-{turn}"
    binding, release_bind, interrupted = asyncio.Event(), asyncio.Event(), asyncio.Event()
    bound_at_archiver = asyncio.Event()
    speaking, release_voice = asyncio.Event(), asyncio.Event()
    relayed_transcripts: list[dict[str, Any]] = []
    archivers: list[pipeline.AssistantVoiceArchiver] = []
    real_push = pipeline.BotTextRelay.push_frame
    real_archive = pipeline.AssistantVoiceArchiver.process_frame
    voice_type = streaming._StreamingTestTTS  # pyright: ignore[reportPrivateUsage]
    real_voice = voice_type.process_frame

    async def push_frame(
        self: pipeline.BotTextRelay, frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        if (
            moment == "pre_bind"
            and isinstance(frame, pipeline._BindSynthesisTurnFrame)  # pyright: ignore[reportPrivateUsage]
            and not binding.is_set()
        ):
            binding.set()
            await release_bind.wait()
        if (
            isinstance(frame, OutputTransportMessageUrgentFrame)
            and frame.message.get("type") == "transcript"
            and frame.message.get("text") == (S1 + S2).strip()
        ):
            relayed_transcripts.append(dict(frame.message))
        await real_push(self, frame, direction)
        if (
            moment == "post_bind"
            and isinstance(frame, pipeline._BindSynthesisTurnFrame)  # pyright: ignore[reportPrivateUsage]
            and not binding.is_set()
        ):
            await bound_at_archiver.wait()
            binding.set()
            await release_bind.wait()

    async def process_archive(
        self: pipeline.AssistantVoiceArchiver, frame: Frame, direction: FrameDirection,
    ) -> None:
        await real_archive(self, frame, direction)
        if isinstance(frame, pipeline._BindSynthesisTurnFrame):  # pyright: ignore[reportPrivateUsage]
            bound_at_archiver.set()
        if isinstance(frame, InterruptionFrame):
            archivers.append(self)
            interrupted.set()

    async def process_voice(self: Any, frame: Frame, direction: FrameDirection) -> None:
        if moment == "pre_bind" and isinstance(frame, LLMTextFrame) and frame.text == S1:
            speaking.set()
            await release_voice.wait()
        await real_voice(self, frame, direction)

    monkeypatch.setattr(pipeline.BotTextRelay, "push_frame", push_frame)
    monkeypatch.setattr(pipeline.AssistantVoiceArchiver, "process_frame", process_archive)
    monkeypatch.setattr(voice_type, "process_frame", process_voice)

    async def script(scene: Any) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode=capture,
        )
        scene.gate.set()
        try:
            if moment == "pre_bind":
                await _until(speaking.is_set, "the first words at the voice")
            await _until(binding.is_set, "the committed reply at the bind")
            await streaming._talk_over(scene, later, source)  # pyright: ignore[reportPrivateUsage]
            await _until(interrupted.is_set, "the interruption at the archiver")
        finally:
            bound_at_archiver.set()
            release_bind.set()
            release_voice.set()
        await _until(lambda: bool(relayed_transcripts), "the first transcript at the relay")
        [transcript] = relayed_transcripts
        assert transcript["audio_pending"] is False
        assert transcript["_audio_claim"] is None
        await _until(lambda: (S1 + S2).strip() in _shown_texts(), "the first transcript shown")
        archiver = archivers[-1]
        await _until(lambda: not archiver.answer_pending, "the archive cleared the first reply")
        if source == "user_speaking":
            await asyncio.sleep(pipeline.USER_FLOOR_CONFIRMED_S)
        await streaming._finish_recording(scene, later, source)  # pyright: ignore[reportPrivateUsage]
        await _until(lambda: streaming._LATER_REPLY in _shown_texts(), "the follow-up shown")  # pyright: ignore[reportPrivateUsage]
        await _until(lambda: not archiver.answer_pending, "the archive cleared the follow-up")
        assert not archiver._contexts  # pyright: ignore[reportPrivateUsage]
        assert not archiver._awaiting_bind  # pyright: ignore[reportPrivateUsage]
        assert not archiver._pending_transcripts  # pyright: ignore[reportPrivateUsage]

    streaming._streaming_scene(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, mode, script, words=[S1 + streaming._S2_HEAD, _S2_REST],  # pyright: ignore[reportPrivateUsage]
        later_words=[streaming._LATER_REPLY],  # pyright: ignore[reportPrivateUsage]
    )
    first, follow_up = streaming._stored_assistant(turn)  # pyright: ignore[reportPrivateUsage]
    assert (first["text"], follow_up["text"]) == ((S1 + S2).strip(), streaming._LATER_REPLY)  # pyright: ignore[reportPrivateUsage]
    store = MemoryStore()
    intake = store.voice_intake(turn, include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"
    [audio] = streaming._rows(store, "SELECT audio_path FROM turns WHERE id = ?", (first["id"],))  # pyright: ignore[reportPrivateUsage]
    assert audio["audio_path"] is None


@pytest.mark.parametrize("source", ["audio_turn", "typed"])
@pytest.mark.parametrize("withdraw_failures", [2, 3])
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_follow_up_dispatches_once_when_withdrawing_the_reservation_needs_retries(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, source: str, withdraw_failures: int,
) -> None:
    outcome = _run_cell(
        monkeypatch, "ptt", "manual", source, "reserving_late", withdraw_failures=withdraw_failures,
    )
    if source == "typed":
        _check_typed("ptt", "reserving_late", outcome)
    else:
        _check_voice_barge_in("ptt", source, "reserving_late", outcome)


@pytest.mark.parametrize("lag_stage", ["settle", "handoff", "downstream_aggregator"])
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_follow_up_keeps_interrupted_reply_when_settlement_or_handoff_lags(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, lag_stage: str,
) -> None:
    """When a barge-in lands during final_commit and settlement, handoff, or
    downstream assistant delivery lags past the follow-up turn's arrival, the
    follow-up request still carries the interrupted reply with its heard-prefix
    marker.

    Reddening values:
    - settle: barge_ins.take ran before settle_as_words credited it, dropping
      the assistant turn or sending the uninterrupted full reply.
    - handoff: BotTextRelay._hand_on_stream lagged past the 50 ms grace while
      the reply was still marked on_its_way, dropping the assistant turn ([]).
    - downstream_aggregator: BotTextRelay finished closing, but the streamed
      reply's end frame lagged downstream past the 50 ms grace while still
      marked on_its_way, dropping the assistant turn ([]).
    """
    del data_dir
    if lag_stage == "settle":
        real_settle = pipeline.MemoryStoreReplyStreams.settle_as_words

        def slow_settle(self: pipeline.MemoryStoreReplyStreams, *args: Any, **kwargs: Any) -> Any:
            time.sleep(0.12)
            return real_settle(self, *args, **kwargs)

        monkeypatch.setattr(pipeline.MemoryStoreReplyStreams, "settle_as_words", slow_settle)
    elif lag_stage == "handoff":
        real_hand_on = pipeline.BotTextRelay._hand_on_stream  # pyright: ignore[reportPrivateUsage]

        async def slow_hand_on(self: pipeline.BotTextRelay, *args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(0.12)
            await real_hand_on(self, *args, **kwargs)

        monkeypatch.setattr(pipeline.BotTextRelay, "_hand_on_stream", slow_hand_on)
    else:
        real_take_in = pipeline._CanonicalReplyAwareAssistantAggregator._take_in_streamed_reply  # pyright: ignore[reportPrivateUsage]

        async def slow_take_in(self: Any, *args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(0.35)
            await real_take_in(self, *args, **kwargs)

        monkeypatch.setattr(
            pipeline._CanonicalReplyAwareAssistantAggregator,  # pyright: ignore[reportPrivateUsage]
            "_take_in_streamed_reply",
            slow_take_in,
        )

    outcome = _run_cell(
        monkeypatch, "on", "hands_free", "audio_turn", "final_commit", interference="error",
    )
    _check_voice_barge_in("on", "audio_turn", "final_commit", outcome)
    assert [row[0] for row in outcome.stored] == [
        WHOLE,
        streaming._LATER_REPLY,  # pyright: ignore[reportPrivateUsage]
    ]


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_manual_continuation_during_synthesis_withdraws_the_unheard_opening(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    outcome = _run_cell(monkeypatch, "ptt", "manual", "manual", "synthesizing")
    assert outcome.played_settled_ms == 0
    assert outcome.told_users == 2
    assert outcome.told_assistant == outcome.told_notes == []
    assert [row[0] for row in outcome.stored] == [streaming._LATER_REPLY]  # pyright: ignore[reportPrivateUsage]


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_manual_continuation_cuts_paced_speech_once_and_credits_played_words(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    voice = pipeline._SharedVoiceKokoroTTSService  # pyright: ignore[reportPrivateUsage]
    wait = voice._wait_for_elevenlabs_runway  # pyright: ignore[reportPrivateUsage]
    waits: list[asyncio.Event] = []
    queue = pipeline.PipelineWorker.queue_frames

    async def enqueue(self: Any, frames: Any, *args: Any, **kwargs: Any) -> None:
        if _queues_barge_in(frames):
            assert waits
            assert waits[0].is_set(), "runway still waiting behind the worker queue"
        await queue(self, frames, *args, **kwargs)

    monkeypatch.setattr(pipeline.PipelineWorker, "queue_frames", enqueue)

    async def paced(self: Any, context_id: str, runway: Any, abort: asyncio.Event) -> bool:
        if not waits:
            runway.played_until = time.monotonic() + 12.3
            waits.append(abort)
        return await wait(self, context_id, runway, abort)

    monkeypatch.setattr(voice, "_wait_for_elevenlabs_runway", paced)
    cancellations: list[dict[str, Any]] = []
    emit = pipeline.emit_event

    def record(name: str, **fields: Any) -> None:
        if name == "voice.tts_cancel":
            cancellations.append(fields)
        emit(name, **fields)

    monkeypatch.setattr(pipeline, "emit_event", record)
    outcome = _run_cell(
        monkeypatch, "ptt", "manual", "manual", "runway", provider="elevenlabs", data_dir=data_dir,
    )
    assert waits
    _check_voice_barge_in("ptt", "manual", "runway", outcome)
    assert len(cancellations) == 1
    assert cancellations[0]["execution_id"]
    assert cancellations[0]["turn_id"]


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize(("mode", "delay"), [("ptt", None), ("off", None), ("off", "handoff"), ("off", "notification")])
def test_manual_continuation_after_commit_answers_both_without_playing_the_old_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, delay: str | None,
) -> None:
    outcome = _run_cell(monkeypatch, mode, "manual", "manual", "synthesizing_written", interference=delay)
    assert outcome.played_settled_ms == 0
    assert outcome.told_users == 2
    assert outcome.told_assistant == []
    assert outcome.told_notes == [pipeline._UNHEARD_CUT_OFF_NOTE]  # pyright: ignore[reportPrivateUsage]
    assert outcome.stored[-1][0] == streaming._LATER_REPLY  # pyright: ignore[reportPrivateUsage]
