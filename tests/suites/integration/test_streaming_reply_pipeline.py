"""Audio-first streamed replies through `active_reply_streams` (OSS PR 4a).

The relay voices a reply's first finished sentence (S1) before the model has
finished, reserving its stream at that moment, and commits one canonical turn at
the end. Each test reads what the owner gets: the PCM the archiver hands on and
keeps, the transcript messages, the stored turn, and what the model is told next.
"""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tests.suites.integration import test_voice_turn_pipeline as scenario
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore, VoiceReplyRecovery

pytestmark = pytest.mark.integration

DOWN = FrameDirection.DOWNSTREAM
_RATE = 24_000
S1 = "I hear how heavy this week has been for you."
S2 = " Let us take one small piece of it together."
S3 = " What feels most pressing right now?"
_PCM = b"\x10\x27\xf0\xd8"


def _pcm_for(text: str) -> bytes:
    """Deterministic, never-silent PCM for one segment: 40 ms per segment, keyed by its
    words, so a dropped, repeated or swapped segment changes the stitched bytes."""
    digest = hashlib.sha256(text.encode()).digest()
    samples = bytearray()
    while len(samples) < 2 * _RATE // 25:
        samples.extend(byte | 0x01 for byte in digest)
    return bytes(samples[: 2 * _RATE // 25])


def _seed_voice_turn(store: MemoryStore, session_id: str, client_turn_id: str) -> tuple[int, str]:
    store.accept_voice_intake(session_id, client_turn_id, _PCM * 80, 16_000)
    claimed = store.claim_voice_intake(client_turn_id, claimant="worker-1")
    assert claimed is not None
    assert claimed.claim_token is not None
    write = store.add_turn_once(
        session_id, "user", "voice", "en", "Tell me about my week.",
        client_turn_id=client_turn_id, voice_intake_claim=claimed.claim_token,
    )
    assert write.inserted
    return write.turn_id, claimed.claim_token


def _rows(store: MemoryStore, sql: str, params: tuple[object, ...] = ()) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(store.db_path)) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(sql, params)]


def _assistant_turns(store: MemoryStore, session_id: str) -> list[dict[str, Any]]:
    return _rows(
        store,
        "SELECT id, text, modality, interrupted_reason FROM turns "
        "WHERE session_id = ? AND role = 'assistant' ORDER BY id",
        (session_id,),
    )


def _open_streams(store: MemoryStore) -> int:
    return len(_rows(store, "SELECT stream_id FROM active_reply_streams"))


class _StreamingVoice(FrameProcessor):
    """Voices each text frame as it arrives, one context per response, as Kokoro's
    sentence aggregation does: started at the first words, stopped at the end."""

    def __init__(self) -> None:
        pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]
        self._context: str | None = None
        self._contexts = 0
        self._skip = False
        self.voiced: list[str] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == DOWN:
            if isinstance(frame, InterruptionFrame):
                self._context = None
            elif isinstance(frame, LLMFullResponseStartFrame):
                self._skip = frame.skip_tts is True
            elif isinstance(frame, LLMTextFrame) and not self._skip and frame.skip_tts is not True:
                if self._context is None:
                    self._contexts += 1
                    self._context = f"stream-voice-{self._contexts}"
                    await self.push_frame(TTSStartedFrame(context_id=self._context), direction)
                self.voiced.append(frame.text)
                await self.push_frame(
                    TTSAudioRawFrame(
                        audio=_pcm_for(frame.text), sample_rate=_RATE, num_channels=1,
                        context_id=self._context,
                    ),
                    direction,
                )
                await self.push_frame(frame, direction)
                return
            elif isinstance(frame, LLMFullResponseEndFrame):
                if self._context is not None:
                    await self.push_frame(TTSStoppedFrame(context_id=self._context), direction)
                self._context = None
                self._skip = False
        await self.push_frame(frame, direction)


@dataclass
class _Heard:
    """What reaches the output: each frame with the monotonic time it arrived."""

    frames: list[tuple[float, Frame]] = field(default_factory=list[tuple[float, Frame]])
    first_audio: asyncio.Event = field(default_factory=asyncio.Event)

    def audio(self) -> bytes:
        return b"".join(f.audio for _, f in self.frames if isinstance(f, TTSAudioRawFrame))

    def messages(self, kind: str) -> list[Mapping[str, object]]:
        return [
            f.message for _, f in self.frames
            if isinstance(f, OutputTransportMessageUrgentFrame) and f.message.get("type") == kind
        ]


class _Output(FrameProcessor):
    def __init__(self, heard: _Heard) -> None:
        pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]
        self._heard = heard

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == DOWN:
            self._heard.frames.append((time.monotonic(), frame))
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                self._heard.first_audio.set()
        await self.push_frame(frame, direction)


@dataclass
class _Rig:
    store: MemoryStore
    session_id: str
    user_turn: int
    claim: str
    relay: pipeline.BotTextRelay
    heard: _Heard
    archived: list[tuple[int, str | None, bytes]]
    context: LLMContext
    voice: _StreamingVoice
    reserve_gate: threading.Event | None = None
    cancelled: list[threading.Event] = field(default_factory=list[threading.Event])


def _rig(
    tmp_path: Path,
    *,
    may_stream: bool = True,
    capture_streams: Callable[[str | None], bool] = lambda _mode: True,
    reserve_gate: threading.Event | None = None,
    reserved_gate: threading.Event | None = None,
) -> _Rig:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    user_turn, claim = _seed_voice_turn(store, session_id, "c-stream-1")
    cancelled: list[threading.Event] = []

    def target(_start: LLMFullResponseStartFrame | None) -> pipeline.ReplyStreamTarget:
        return pipeline.ReplyStreamTarget(
            client_turn_ids=("c-stream-1",), claim_token=claim, answers_turn_id=user_turn,
        )

    streams = pipeline.MemoryStoreReplyStreams(store, session_id, target=target)
    real_reserve = streams.reserve

    def reserve(
        opening: str, language: str, start: LLMFullResponseStartFrame | None,
        cancel: threading.Event,
    ) -> object:
        cancelled.append(cancel)
        if reserve_gate is not None:
            assert reserve_gate.wait(5.0)
        reserved = real_reserve(opening, language, start, cancel)
        if reserved_gate is not None:
            assert reserved_gate.wait(5.0)
        return reserved

    streams.reserve = reserve  # type: ignore[method-assign]

    def record(
        text: str, recovery: VoiceReplyRecovery | None, _generation: int | None,
        _covered: tuple[int, ...], _safety: bool,
    ) -> pipeline.RecordedReply:
        """A reply held whole is stored through the store's own commit, as run_bot does;
        a re-voice is the reply already stored."""
        if recovery is not None:
            return pipeline.PersistedVoiceTurn(
                id=recovery.assistant_turn_id, session_id=session_id, text=recovery.text,
                language=recovery.language, audio_claim=recovery.claim_token,
                synthesis_id=f"revoice-{recovery.assistant_turn_id}",
            )
        write = store.commit_voice_reply(
            session_id, ["c-stream-1"], {"c-stream-1": claim}, "voice", "en", text,
        )
        return pipeline.PersistedVoiceTurn(
            id=write.turn_id, session_id=session_id, text=text, language="en",
            audio_claim=claim, synthesis_id=f"whole-{write.turn_id}",
            client_turn_id="c-stream-1", reply_to_voice_turn_ids=("c-stream-1",),
        )

    relay = pipeline.BotTextRelay(
        get_language=lambda: "en",
        recorder=record,
        may_stream=lambda: may_stream,
        may_stream_capture=capture_streams,
        reply_streams=streams,
        pc_id="pc-stream",
    )
    return _Rig(
        store, session_id, user_turn, claim, relay, _Heard(), [], LLMContext(),
        _StreamingVoice(), reserve_gate, cancelled,
    )


def _processors(rig: _Rig, holds: set[int] | None = None) -> list[FrameProcessor]:
    replies = pipeline._RepliesInContext()  # pyright: ignore[reportPrivateUsage]
    aggregator = pipeline._CanonicalReplyAwareAssistantAggregator(  # pyright: ignore[reportPrivateUsage]
        rig.context, LLMUserAggregator(rig.context),
        holds_canonical_reply=set() if holds is None else holds,
        replies_from=rig.relay, replies=replies,
    )
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda turn_id, claim, pcm, rate: (
            rig.archived.append((turn_id, claim, pcm)) is None
        ),
    )
    return [rig.relay, rig.voice, archiver, _Output(rig.heard), aggregator]


async def _run(
    processors: list[FrameProcessor],
    drive: Callable[[PipelineWorker], Coroutine[object, object, None]],
    *,
    timeout_s: float = 20.0,
) -> None:
    worker = PipelineWorker(
        Pipeline(processors), params=PipelineParams(audio_out_sample_rate=_RATE),
        enable_rtvi=False, cancel_timeout_secs=1.0,
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(drive(worker), timeout=timeout_s)
        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(running, timeout=timeout_s)
    finally:
        if not running.done():
            running.cancel()
            with pytest.raises((asyncio.CancelledError, TimeoutError)):
                await asyncio.wait_for(running, timeout=1.0)


def _start(
    capture_mode: str | None = "manual", metadata: Mapping[str, object] | None = None,
) -> LLMFullResponseStartFrame:
    start = LLMFullResponseStartFrame()
    start.metadata[pipeline._REPLY_GENERATION] = 1  # pyright: ignore[reportPrivateUsage]
    if capture_mode is not None:
        start.metadata[pipeline._REPLY_CAPTURE_MODE] = capture_mode  # pyright: ignore[reportPrivateUsage]
    start.metadata.update(metadata or {})
    return start


def _end(metadata: Mapping[str, object] | None = None) -> LLMFullResponseEndFrame:
    end = LLMFullResponseEndFrame()
    end.metadata[pipeline._REPLY_GENERATION] = 1  # pyright: ignore[reportPrivateUsage]
    end.metadata.update(metadata or {})
    return end


async def _until(condition: Callable[[], bool], what: str, within_s: float = 5.0) -> None:
    deadline = time.monotonic() + within_s
    while not condition():
        assert time.monotonic() < deadline, f"never saw: {what}"
        await asyncio.sleep(0.01)


def _assistant_context(rig: _Rig) -> list[str]:
    return [
        str(message.get("content")) for message in rig.context.get_messages()
        if isinstance(message, dict) and message.get("role") == "assistant"
    ]


def _transcripts_before(heard: _Heard, moment: float) -> list[Mapping[str, object]]:
    return [
        f.message for at, f in heard.frames
        if at < moment and isinstance(f, OutputTransportMessageUrgentFrame)
        and f.message.get("type") in ("transcript", "transcript_delta")
    ]


# 1. S1 before EOF -------------------------------------------------------------------


def test_the_first_sentence_is_heard_before_the_model_finishes(tmp_path: Path) -> None:
    """S1 is voiced while the model holds its tail for 4 s; nothing is shown before the
    end; the end leaves one stored turn, one transcript and the whole voice, each
    segment once, in order, with no silence added. Reddening values: S1 audio only
    after the end; a transcript before it; a segment dropped, repeated or swapped."""
    rig = _rig(tmp_path)
    marks: dict[str, float] = {}

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1)])
        marks["s1_sent"] = time.monotonic()
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=4.0)
        marks["s1_heard"] = time.monotonic()
        held_until = marks["s1_sent"] + 4.0
        await asyncio.sleep(max(0.0, held_until - time.monotonic()))
        marks["eof"] = time.monotonic()
        await worker.queue_frames([LLMTextFrame(text=S2), LLMTextFrame(text=S3), _end()])
        await _until(
            lambda: bool(rig.archived) and bool(rig.heard.messages("transcript")),
            "the turn archived",
        )

    asyncio.run(_run(_processors(rig), drive))

    assert marks["s1_heard"] - marks["s1_sent"] < 2.0, marks
    assert _transcripts_before(rig.heard, marks["eof"]) == []
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [((S1 + S2 + S3).strip(), None)]
    transcripts = rig.heard.messages("transcript")
    assert len(transcripts) == 1
    assert transcripts[0]["id"] == turns[0]["id"]
    assert rig.heard.messages("transcript_delta") == []
    assert rig.voice.voiced == [S1, S2, S3]
    expected = _pcm_for(S1) + _pcm_for(S2) + _pcm_for(S3)
    assert rig.heard.audio() == expected
    [(turn_id, claim, pcm)] = rig.archived
    assert (turn_id, claim) == (turns[0]["id"], rig.claim)
    assert pcm == expected
    assert _open_streams(rig.store) == 0
    assert _assistant_context(rig) == [(S1 + S2 + S3).strip()]


# 2. Flag and capture gating -----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "off"), ("", "off"), ("off", "off"), ("ptt", "ptt"), ("on", "on"),
        (" PTT ", "ptt"), ("yes", "off"), ("1", "off"),
    ],
)
def test_the_streaming_flag_reads_off_ptt_or_on_and_fails_closed(
    value: str | None, expected: str,
) -> None:
    env = {} if value is None else {pipeline.REPLY_STREAMING_ENV: value}
    assert pipeline.reply_streaming_mode(env) == expected


@pytest.mark.parametrize(
    ("mode", "capture", "streams"),
    [
        ("off", "manual", False), ("off", "hands_free", False), ("off", "text", False),
        ("ptt", "manual", True), ("ptt", "hands_free", False), ("ptt", "text", False),
        ("on", "manual", True), ("on", "hands_free", True), ("on", "text", False),
        ("on", None, False),
    ],
)
def test_each_mode_streams_only_the_capture_it_names(
    mode: pipeline.ReplyStreamingMode, capture: str | None, streams: bool,
) -> None:
    assert pipeline.reply_streams_for(mode, capture) is streams


async def _first_audio_before_end(rig: _Rig, start: LLMFullResponseStartFrame) -> bool:
    early = False

    async def drive(worker: PipelineWorker) -> None:
        nonlocal early
        await worker.queue_frames([start, LLMTextFrame(text=S1)])
        try:
            await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=0.8)
            early = True
        except TimeoutError:
            early = False
        await worker.queue_frames([LLMTextFrame(text=S2), _end()])
        await _until(lambda: bool(rig.heard.messages("transcript")), "the reply shown")

    await _run(_processors(rig), drive)
    return early


@pytest.mark.parametrize(
    ("mode", "capture", "early"),
    [
        ("off", "manual", False), ("off", "hands_free", False),
        ("ptt", "manual", True), ("ptt", "hands_free", False),
        ("on", "manual", True), ("on", "hands_free", True),
    ],
)
def test_a_reply_streams_early_only_where_its_mode_allows(
    tmp_path: Path, mode: pipeline.ReplyStreamingMode, capture: str, early: bool,
) -> None:
    rig = _rig(
        tmp_path, may_stream=mode != "off",
        capture_streams=lambda c: pipeline.reply_streams_for(mode, c),
    )
    assert asyncio.run(_first_audio_before_end(rig, _start(capture))) is early
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [t["text"] for t in turns] == [(S1 + S2).strip()]
    assert rig.heard.audio() in (_pcm_for(S1) + _pcm_for(S2), _pcm_for((S1 + S2).strip()))
    assert _open_streams(rig.store) == 0


@pytest.mark.parametrize("kind", ["safety_action", "guarded", "skip_tts"])
def test_a_reply_that_must_be_whole_never_streams_even_when_on(tmp_path: Path, kind: str) -> None:
    rig = _rig(tmp_path)
    whole: dict[str, Mapping[str, object]] = {
        "safety_action": {pipeline._SAFETY_ACTION: True},  # pyright: ignore[reportPrivateUsage]
        "guarded": {pipeline._GUARDED_REPLY_KEY: "k"},  # pyright: ignore[reportPrivateUsage]
        "skip_tts": {},
    }
    extra = whole[kind]
    start = _start("manual", extra)
    if kind == "skip_tts":
        start.skip_tts = True
    reserved: list[str] = []
    real = rig.relay._reply_streams  # pyright: ignore[reportPrivateUsage]
    assert real is not None
    real_reserve = real.reserve

    def spy(*args: Any) -> object:
        reserved.append(kind)
        return real_reserve(*args)

    real.reserve = spy  # type: ignore[method-assign]
    assert asyncio.run(_first_audio_before_end(rig, start)) is False
    assert reserved == []


def test_a_revoice_is_never_streamed_and_enters_no_context_again(tmp_path: Path) -> None:
    """A stored reply voiced again is held whole, never reserves a stream, and its words
    already in the context are not added a second time."""
    rig = _rig(tmp_path)
    stored = rig.store.add_turn(rig.session_id, "assistant", "voice", "en", (S1 + S2).strip())
    recovery = VoiceReplyRecovery(
        assistant_turn_id=stored, session_id=rig.session_id, client_turn_ids=("c-stream-1",),
        claim_token=rig.claim, synthesis_attempts=0, language="en", text=(S1 + S2).strip(),
    )
    rig.context.add_message({"role": "assistant", "content": (S1 + S2).strip()})
    processors = _processors(rig, {stored})

    async def drive(worker: PipelineWorker) -> None:
        start, text, end = pipeline._canonical_reply_response_frames(recovery)  # pyright: ignore[reportPrivateUsage]
        await worker.queue_frames([start, text])
        await asyncio.sleep(0.5)
        assert not rig.heard.first_audio.is_set()
        await worker.queue_frames([end])
        await _until(lambda: rig.heard.first_audio.is_set(), "the re-voice heard")

    asyncio.run(_run(processors, drive))
    assert rig.cancelled == []
    assert _open_streams(rig.store) == 0
    assert _assistant_context(rig) == [(S1 + S2).strip()]


# 3. Barge-in after S1, floor hold before ---------------------------------------------


def test_talking_over_a_streamed_reply_stops_it_and_keeps_only_what_was_released(
    tmp_path: Path,
) -> None:
    """The owner talks over S1 while the model still writes: the voice stops, the stream
    is committed once as words with `barge_in`, no partial voice is kept, one transcript
    is shown, and the context holds the committed words once. Reddening values: the
    reply waiting for its end; a partial .wav; two transcripts or context entries."""
    rig = _rig(tmp_path)

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        assert rig.relay.streaming_released
        await worker.queue_frame(
            pipeline._BargeInInterruptionFrame(replies=frozenset())  # pyright: ignore[reportPrivateUsage]
        )
        await _until(lambda: bool(rig.heard.messages("transcript")), "the cut reply shown")
        # The model's tail arrives after the cut and is never voiced or kept.
        await worker.queue_frames([LLMTextFrame(text=S2), _end()])
        await asyncio.sleep(0.3)

    asyncio.run(_run(_processors(rig), drive))
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [(S1.strip(), "barge_in")]
    assert rig.archived == []
    [transcript] = rig.heard.messages("transcript")
    assert transcript["id"] == turns[0]["id"]
    assert transcript.get("audio_pending") is not True
    assert rig.heard.audio() == _pcm_for(S1)
    assert _open_streams(rig.store) == 0
    assert _assistant_context(rig) == [S1.strip()]
    intake = rig.store.voice_intake("c-stream-1", include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"


# 4/5. Deadline and error after S1 ----------------------------------------------------


@pytest.mark.parametrize(
    ("ending", "reason"),
    [("deadline", "deadline"), ("error", "error"), ("error_then_empty_end", "error")],
)
def test_a_streamed_reply_cut_short_upstream_is_closed_once_as_words(
    tmp_path: Path, ending: str, reason: str,
) -> None:
    """After S1, the reply deadline or a provider error closes the released stream once,
    as its committed words: no apology turn, no empty-reply note, no voice kept, and no
    wait on the 30 s synthesis gap. Reddening values: an apology or note stored; two
    turns; a .wav archived; the close taking seconds."""
    rig = _rig(tmp_path)
    closed_in: list[float] = []

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        began = time.monotonic()
        if ending == "deadline":
            end = _end({pipeline._STREAM_INTERRUPTED_REASON: "deadline"})  # pyright: ignore[reportPrivateUsage]
            end.skip_tts = True
            await worker.queue_frames([end])
        else:
            await worker.queue_frames([ErrorFrame(error="provider dropped")])
            if ending == "error_then_empty_end":
                await worker.queue_frames([_end()])
        await _until(lambda: bool(rig.heard.messages("transcript")), "the closed reply shown", 3.0)
        closed_in.append(time.monotonic() - began)
        await asyncio.sleep(0.3)

    asyncio.run(_run(_processors(rig), drive))
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [(S1.strip(), reason)]
    words = [str(m.get("text")) for m in rig.heard.messages("transcript")]
    assert words == [S1.strip()]
    assert not any(note in " ".join(words) for note in pipeline._EMPTY_REPLY_NOTES.values())  # pyright: ignore[reportPrivateUsage]
    assert rig.archived == []
    assert closed_in[0] < 2.0
    assert _open_streams(rig.store) == 0
    assert _assistant_context(rig) == [S1.strip()]


# 6. Inter-sentence gap ---------------------------------------------------------------


def test_a_pause_between_sentences_keeps_the_reply_speaking_and_whole(tmp_path: Path) -> None:
    """The output reports the bot stopped during a 500 ms wait for S2: the reply is not
    taken for finished; S1 and S2 play and are kept as one turn, no silence added.
    Reddening values: the presence saying listening mid-reply; a second turn; the
    voice split or padded."""
    rig = _rig(tmp_path)
    presence = pipeline.PresenceRelay(
        pipeline.ReplyModality(), reply_streaming=lambda: rig.relay.streaming_open,
    )
    states: list[str] = []
    real_emit = presence._emit  # pyright: ignore[reportPrivateUsage]

    async def emit(state: str) -> None:
        states.append(state)
        await real_emit(state)

    presence._emit = emit  # type: ignore[method-assign]
    processors = _processors(rig)
    processors.insert(3, presence)
    during_gap: list[str] = []

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        await worker.queue_frames([BotStartedSpeakingFrame()])
        await _until(lambda: "speaking" in states, "the bot speaking")
        await worker.queue_frames([BotStoppedSpeakingFrame()])
        await asyncio.sleep(0.5)
        during_gap.extend(states[states.index("speaking"):])
        await worker.queue_frames([LLMTextFrame(text=S2), _end()])
        await _until(lambda: bool(rig.archived), "the reply archived")
        await worker.queue_frames([BotStoppedSpeakingFrame()])
        await _until(lambda: states[-1] == "listening", "listening once it is over")

    asyncio.run(_run(processors, drive))
    assert "listening" not in during_gap, during_gap
    assert states[-1] == "listening"
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [t["text"] for t in turns] == [(S1 + S2).strip()]
    [(_turn, _claim, pcm)] = rig.archived
    assert pcm == _pcm_for(S1) + _pcm_for(S2)


# 7. A cancel racing the reservation ----------------------------------------------------


def test_an_interruption_while_the_stream_is_reserved_lets_nothing_out(tmp_path: Path) -> None:
    """The reservation is held in its thread when the owner interrupts: its cancel is set,
    no audio or words of the reply escape when it returns, and no stream is left open.
    Reddening values: S1 voiced after the cut; an active stream left behind."""
    gate = threading.Event()
    rig = _rig(tmp_path, reserve_gate=gate)

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1)])
        await _until(lambda: bool(rig.cancelled), "the reservation under way")
        await worker.queue_frame(InterruptionFrame())
        await _until(lambda: rig.cancelled[0].is_set(), "the reservation cancelled")
        gate.set()
        await asyncio.sleep(0.4)
        await worker.queue_frames([LLMTextFrame(text=S2), _end()])
        await asyncio.sleep(0.4)

    asyncio.run(_run(_processors(rig), drive))
    assert rig.cancelled[0].is_set()
    assert rig.heard.audio() == b""
    assert rig.voice.voiced == []
    assert _open_streams(rig.store) == 0
    assert rig.archived == []


def test_an_interruption_after_the_store_reserved_commits_only_what_was_released(
    tmp_path: Path,
) -> None:
    """The store holds the reservation when the owner interrupts, before its thread is
    back: nothing is voiced, the stream is committed once as words, and none is left
    open. Reddening values: S1 voiced; an active stream left for the reaper."""
    gate = threading.Event()
    rig = _rig(tmp_path, reserved_gate=gate)

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1)])
        await _until(lambda: _open_streams(rig.store) == 1, "the stream reserved")
        await worker.queue_frame(InterruptionFrame())
        await _until(lambda: rig.cancelled[0].is_set(), "the reservation cancelled")
        gate.set()
        await _until(lambda: _open_streams(rig.store) == 0, "the stream committed")
        await worker.queue_frames([LLMTextFrame(text=S2), _end()])
        await asyncio.sleep(0.3)

    asyncio.run(_run(_processors(rig), drive))
    assert rig.voice.voiced == []
    assert rig.heard.audio() == b""
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [(S1, "interrupted")]
    assert rig.archived == []


def test_a_pipeline_ending_mid_stream_commits_what_was_released(tmp_path: Path) -> None:
    """The pipeline ends while a released reply waits for the model: the stream is
    committed then, as the words it released, not left open for its lease to lapse.
    Reddening value: an active stream left after the end."""
    rig = _rig(tmp_path)

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)

    asyncio.run(_run(_processors(rig), drive))
    assert _open_streams(rig.store) == 0
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [(S1, "cancelled")]
    assert rig.archived == []


# 9. Metadata-only timing ------------------------------------------------------------------


_CANARY = "zx-canary-7731"


def test_reply_timing_carries_no_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every streamed-reply milestone is reported, and no field of any report carries a
    word the owner said or the model wrote. Reddening value: draft text in a field."""
    events: list[dict[str, object]] = []
    real_emit = pipeline.emit_event

    def record(name: str, **fields: Any) -> None:
        if name == "voice.reply_timing":
            events.append({"name": name, **fields})
        real_emit(name, **fields)

    monkeypatch.setattr(pipeline, "emit_event", record)
    rig = _rig(tmp_path)
    s1 = f"I hear the {_CANARY} in what you said today. "

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=s1)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        await worker.queue_frames([LLMTextFrame(text=f"And {_CANARY} again."), _end()])
        await _until(lambda: bool(rig.archived), "the reply archived")

    processors = _processors(rig)
    processors.insert(3, pipeline.TTFAMonitor())
    asyncio.run(_run(processors, drive))
    stages = {event["stage"] for event in events}
    assert {"llm_ttft", "s1_ready", "llm_eof", "first_pcm_sent"} <= stages, stages
    for event in events:
        assert set(event) <= pipeline.REPLY_TIMING_FIELDS | {"name"}, event
        assert _CANARY not in repr(event), event


# Whole pipeline (test mode): the flag, the barge-in, the deadline ------------------------


@dataclass
class _Scene:
    handler: scenario._AppMessageHandler  # pyright: ignore[reportPrivateUsage]
    transport: object
    gate: asyncio.Event
    voice: list[_StreamingTestTTS]


class _StreamingTestTTS(pipeline._DeterministicTestTTS):  # pyright: ignore[reportPrivateUsage]
    """The test-mode voice, voicing each text frame as it arrives within one context."""

    instances: list[_StreamingTestTTS] = []

    def __init__(self) -> None:
        super().__init__()
        type(self).instances.append(self)
        self._context: str | None = None
        self.voiced: list[str] = []
        self.first_audio_at: float | None = None
        self.executions: list[pipeline._SynthesisExecutionFrame] = []  # pyright: ignore[reportPrivateUsage]

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if direction == DOWN and isinstance(frame, pipeline._SynthesisExecutionFrame):  # pyright: ignore[reportPrivateUsage]
            self.executions.append(frame)
        if direction == DOWN and isinstance(frame, InterruptionFrame):
            self._context = None
        if (
            direction == DOWN and isinstance(frame, LLMTextFrame)
            and frame.skip_tts is not True and not self._skip_tts
        ):
            await FrameProcessor.process_frame(self, frame, direction)
            if self._context is None:
                self._utterance += 1
                self._context = f"stream-test-tts-{self._utterance}"
                if self._execution_queue:
                    self._execution_queue.popleft()
                await self.push_frame(TTSStartedFrame(context_id=self._context), direction)
            self.voiced.append(frame.text)
            if self.first_audio_at is None:
                self.first_audio_at = time.monotonic()
            await self.push_frame(
                TTSAudioRawFrame(
                    audio=_pcm_for(frame.text), sample_rate=_RATE, num_channels=1,
                    context_id=self._context,
                ),
                direction,
            )
            await self.push_frame(frame, direction)
            return
        if direction == DOWN and isinstance(frame, LLMFullResponseEndFrame) and self._context is not None:
            await FrameProcessor.process_frame(self, frame, direction)
            await self.push_frame(TTSStoppedFrame(context_id=self._context), direction)
            self._context = None
            self._text_streamed = False
            await self.push_frame(frame, direction)
            return
        await super().process_frame(frame, direction)


def _streaming_scene(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    script: Callable[[_Scene], Awaitable[None]],
    *,
    words: list[str],
    user_words: str = "Tell me about my week.",
) -> list[float]:
    """Run test mode with `THERAPY_REPLY_STREAMING=mode`; the model writes `words[0]`,
    waits on the scene's gate, then the rest. Returns when each LLM frame was sent."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_REPLY_STREAMING", mode)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", scenario._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
    scenario._simulate_stt_on_release(monkeypatch, user_words)  # pyright: ignore[reportPrivateUsage]
    _StreamingTestTTS.instances = []
    monkeypatch.setattr(pipeline, "_DeterministicTestTTS", _StreamingTestTTS)
    gate = asyncio.Event()
    sent: list[float] = []

    class Model(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
                await super().process_frame(frame, direction)
                return
            await FrameProcessor.process_frame(self, frame, direction)
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame(text=words[0]))
            sent.append(time.monotonic())
            await gate.wait()
            for text in words[1:]:
                await self.push_frame(LLMTextFrame(text=text))
            sent.append(time.monotonic())
            await self.push_frame(LLMFullResponseEndFrame())

    monkeypatch.setattr(pipeline, "make_llm_service", Model)

    async def deliver(handler: scenario._AppMessageHandler, transport: object) -> None:  # pyright: ignore[reportPrivateUsage]
        await script(_Scene(handler, transport, gate, _StreamingTestTTS.instances))

    with finalizing_runner(10.0) as runner:
        scenario._run_bot_with_delivery(monkeypatch, deliver, runner=runner)  # pyright: ignore[reportPrivateUsage]
    return sent


def _stored_assistant(session_turn: str) -> list[dict[str, Any]]:
    store = MemoryStore()
    intake = store.voice_intake(session_turn, include_pcm=False)
    assert intake is not None
    return _assistant_turns(store, intake.session_id)


def _voice(scene: _Scene) -> _StreamingTestTTS:
    assert scene.voice
    return scene.voice[0]


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize(
    ("mode", "capture", "early"),
    [("off", "manual", False), ("ptt", "manual", True), ("ptt", "hands_free", False), ("on", "hands_free", True)],
)
def test_the_running_pipeline_streams_as_its_flag_says(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str, early: bool,
) -> None:
    """A spoken turn under each flag: S1 is voiced while the model holds its tail only
    where the flag allows it for that capture; either way one turn is stored, one
    transcript shown, and the whole reply voiced once. Reddening value: S1 held to
    the end under `ptt` manual (the shipped `may_stream=lambda: False`)."""
    del data_dir
    heard_early: list[bool] = []
    turn = f"stream-{uuid.uuid4().hex}"

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode=capture,
        )
        await scenario._until(lambda: bool(scene.voice), "the voice built", 5.0)  # pyright: ignore[reportPrivateUsage]
        await asyncio.sleep(1.0)
        heard_early.append(_voice(scene).first_audio_at is not None)
        scene.gate.set()
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: len(scenario._recorded_assistant_transcripts()) == 1, "the reply shown", 10.0,  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.sleep(0.3)

    _streaming_scene(monkeypatch, mode, script, words=[S1, S2])
    assert heard_early == [early]
    turns = _stored_assistant(turn)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [((S1 + S2).strip(), None)]
    assert len(scenario._recorded_assistant_transcripts()) == 1  # pyright: ignore[reportPrivateUsage]
    voiced = "".join(_StreamingTestTTS.instances[0].voiced)
    assert voiced.strip() == (S1 + S2).strip()


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize(
    ("mode", "capture", "how"),
    [("ptt", "manual", "audio_turn"), ("on", "hands_free", "user_speaking")],
)
def test_the_owner_talking_over_a_streamed_reply_stops_it_at_once(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str, how: str,
) -> None:
    """The owner starts a new recording, or says they are speaking, while S1 plays and
    the model still writes: the reply is not held for the floor but cut at once,
    committed as words with `barge_in`, and its tail never voiced. Reddening value:
    the barge-in refused while the provider's reply is in flight
    (`not finalizer.reply_in_flight`), or the reply parked."""
    del data_dir
    seen: dict[str, object] = {}
    turn = f"stream-{uuid.uuid4().hex}"

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode=capture,
        )
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: bool(scene.voice) and _voice(scene).first_audio_at is not None,
            "S1 voiced", 10.0,
        )
        message: dict[str, object] = (
            {"type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16_000, "turn_id": f"second-{turn}"}
            if how == "audio_turn"
            else {
                "type": "user_speaking", "active": True, "turn_id": f"second-{turn}",
                "seq": 1, "reason": "onset", "client_heard_ms": 600,
            }
        )
        await scene.handler(scene.transport, message, "test-client")
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: len(scenario._recorded_assistant_transcripts()) >= 1, "the cut reply shown", 5.0,  # pyright: ignore[reportPrivateUsage]
        )
        seen["voiced_at_cut"] = list(_voice(scene).voiced)
        scene.gate.set()
        await asyncio.sleep(0.5)

    _streaming_scene(monkeypatch, mode, script, words=[S1, S2])
    turns = _stored_assistant(turn)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [(S1.strip(), "barge_in")]
    assert _StreamingTestTTS.instances[0].voiced == [S1]
    assert seen["voiced_at_cut"] == [S1]
    transport = scenario._RecordingTransport.current  # pyright: ignore[reportPrivateUsage]
    assert transport is not None
    assert len(scenario._recorded_assistant_transcripts()) == 1  # pyright: ignore[reportPrivateUsage]


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_a_stalled_streamed_reply_ends_at_its_deadline_without_an_apology(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """S1 is voiced and the model stalls past its no-progress deadline: the released
    stream is closed once as words with `deadline`; no apology turn is stored or
    shown. Reddening value: the deadline's apology emitted after S1."""
    del data_dir
    monkeypatch.setattr(pipeline, "FOREGROUND_REPLY_NO_PROGRESS_S", 1.0)
    turn = f"stream-{uuid.uuid4().hex}"

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="manual",
        )
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: len(scenario._recorded_assistant_transcripts()) >= 1, "the closed reply", 10.0,  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.sleep(0.5)
        scene.gate.set()
        await asyncio.sleep(0.3)

    _streaming_scene(monkeypatch, "ptt", script, words=[S1, S2])
    turns = _stored_assistant(turn)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [(S1.strip(), "deadline")]
    shown = [str(cast(Mapping[str, object], m).get("text")) for m in scenario._recorded_assistant_transcripts()]  # pyright: ignore[reportPrivateUsage]
    assert shown == [S1.strip()]
    assert pipeline.reply_deadline_note("en") not in " ".join(shown)


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_a_whole_streamed_conversation_reports_its_timing_without_words(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """A spoken turn answered whole as it streams, then a second talked over while it
    streams: every milestone on that path is reported, and nothing the owner said or
    the model wrote is in any field. Reddening value: draft or transcript text in a
    timing event."""
    del data_dir
    events: list[dict[str, object]] = []
    real_emit = pipeline.emit_event

    def record(name: str, **fields: Any) -> None:
        if name == "voice.reply_timing":
            events.append({"name": name, **fields})
        real_emit(name, **fields)

    monkeypatch.setattr(pipeline, "emit_event", record)
    turn = f"canary-{uuid.uuid4().hex}"
    s1 = f"I hear the {_CANARY} in what you said today."

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="manual",
        )
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: bool(scene.voice) and _voice(scene).first_audio_at is not None,
            "S1 voiced", 10.0,
        )
        await scene.handler(
            scene.transport,
            {"type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16_000, "turn_id": f"next-{turn}"},
            "test-client",
        )
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: len(scenario._recorded_assistant_transcripts()) >= 1, "the cut reply shown", 5.0,  # pyright: ignore[reportPrivateUsage]
        )
        scene.gate.set()
        await asyncio.sleep(0.3)

    _streaming_scene(
        monkeypatch, "ptt", script, words=[s1, f" And {_CANARY} again."],
        user_words=f"My {_CANARY} week was long.",
    )
    stages = {event["stage"] for event in events}
    assert {"stt_done", "llm_ttft", "s1_ready", "first_pcm_sent", "barge_in"} <= stages, stages
    for event in events:
        assert set(event) <= pipeline.REPLY_TIMING_FIELDS | {"name"}, event
        assert _CANARY not in repr(event), event


def test_the_remaining_milestones_are_reported_without_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A guarded reply's qualification, a reply parked for the floor, and a voice's
    first provider audio each report their milestone, metadata only; a reply past its
    release intent is never parked. Reddening values: a milestone missing; a released
    reply parked."""
    from types import SimpleNamespace

    from therapy.dialogue.dispatch import QualifiedReply

    events: list[dict[str, object]] = []
    real_emit = pipeline.emit_event

    def record(name: str, **fields: Any) -> None:
        if name == "voice.reply_timing":
            events.append({"name": name, **fields})
        real_emit(name, **fields)

    monkeypatch.setattr(pipeline, "emit_event", record)
    released: set[int] = set()

    async def run() -> tuple[int | None, int | None]:
        floor = pipeline.FloorHoldPark()
        finalizer = pipeline._ForegroundReplyFinalizer(  # pyright: ignore[reportPrivateUsage]
            FrameProcessor(), lambda: "en", floor=floor, may_hold=lambda _generation: True,
            released=lambda generation: generation in released,
        )
        heard = _Heard()
        worker = PipelineWorker(
            Pipeline([finalizer, _Output(heard)]), params=PipelineParams(),
            enable_rtvi=False, cancel_timeout_secs=1.0,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        await asyncio.sleep(0.05)
        assert await finalizer.begin(1)
        epoch = finalizer.dispatch_epoch
        assert epoch is not None

        async def generate(_deadline: float) -> tuple[QualifiedReply, str | None]:
            return QualifiedReply(text=f"A {_CANARY} reply."), "key"

        finalizer.dispatch_guarded(
            epoch, generate, fallback_reply=lambda: (QualifiedReply(text="fallback"), None),
        )
        await _until(lambda: any(isinstance(f, LLMFullResponseEndFrame) for _, f in heard.frames), "the guarded reply")
        assert await finalizer.begin(2)
        released.add(2)
        refused = await finalizer.park_for_floor_hold()
        released.clear()
        parked = await finalizer.park_for_floor_hold()
        await finalizer.close()
        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(running, 5.0)
        return refused, parked

    refused, parked = asyncio.run(run())
    assert (refused, parked) == (None, 2)
    voice = SimpleNamespace(_timed_contexts=set[str]())
    frame = TTSAudioRawFrame(audio=b"\x01\x00", sample_rate=_RATE, num_channels=1, context_id="ctx")
    asyncio.run(pipeline._SharedVoiceKokoroTTSService.process_ttfa_metrics(voice, frame))  # type: ignore[arg-type]
    asyncio.run(pipeline._SharedVoiceKokoroTTSService.process_ttfa_metrics(voice, frame))  # type: ignore[arg-type]
    stages = [event["stage"] for event in events]
    assert stages.count("qualifier_done") == 1, stages
    assert stages.count("floor_hold_parked") == 1, stages
    assert stages.count("tts_headers") == 1, stages
    for event in events:
        assert set(event) <= pipeline.REPLY_TIMING_FIELDS | {"name"}, event
        assert _CANARY not in repr(event), event
