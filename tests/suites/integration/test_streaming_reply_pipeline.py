"""Audio-first streamed replies through `active_reply_streams`.

The relay voices a reply's first finished sentence (S1) before the model has
finished, reserving its stream at that moment, and commits one canonical turn at
the end. Each test reads what the owner gets: the PCM the archiver hands on and
keeps, the transcript messages, the stored turn, and what the model is told next.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import sqlite3
import sys
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextlib import closing, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

import httpx
import numpy as np
import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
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
from pipecat.services.kokoro.tts import KokoroTTSSettings
from pipecat.transcriptions.language import Language
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams

from tests.suites.integration import test_voice_turn_pipeline as scenario
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.pipecat_frames_harness import (
    _SERVICE_DONE,
    _delegated_voice,
    _DelegatedSynthesis,
    _service_audio,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy import extensions
from therapy.extensions import TTSRoute, WorkerPolicy
from therapy.inference.client import SynthesisStream
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore, VoiceReplyRecovery
from therapy.speech.providers import PCM_SAMPLE_RATE, ElevenLabsProvider

pytestmark = pytest.mark.integration

DOWN = FrameDirection.DOWNSTREAM
_RATE = 24_000
S1 = "I hear how heavy this week has been for you."
S2 = " Let us take one small piece of it together."
S3 = " What feels most pressing right now?"
#: S2's first word, which confirms S1 has ended: a model streams it with S1.
_S2_HEAD = " Let"
_S2_REST = S2.removeprefix(_S2_HEAD)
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
    archiver: pipeline.AssistantVoiceArchiver | None = None
    seed: Callable[[str], tuple[int, str]] | None = None


def _rig(
    tmp_path: Path,
    *,
    may_stream: bool = True,
    capture_streams: Callable[[str | None], bool] = lambda _mode: True,
    reserve_gate: threading.Event | None = None,
    reserved_gate: threading.Event | None = None,
    relay_options: Mapping[str, Any] | None = None,
    reply_ended: Callable[[int, bool], None] | None = None,
) -> _Rig:
    """The owner's recording `c-stream-1` is seeded; reply generation `n` answers
    `c-stream-<n>`, seeded later (`_Rig.seed`)."""
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    seeded = {"c-stream-1": _seed_voice_turn(store, session_id, "c-stream-1")}
    user_turn, claim = seeded["c-stream-1"]
    cancelled: list[threading.Event] = []

    def seed(client_turn_id: str) -> tuple[int, str]:
        seeded[client_turn_id] = _seed_voice_turn(store, session_id, client_turn_id)
        return seeded[client_turn_id]

    def target(start: LLMFullResponseStartFrame | None) -> pipeline.ReplyStreamTarget:
        generation = 1 if start is None else pipeline._reply_generation(start) or 1  # pyright: ignore[reportPrivateUsage]
        answers, owed = seeded[f"c-stream-{generation}"]
        return pipeline.ReplyStreamTarget(
            client_turn_ids=(f"c-stream-{generation}",), claim_token=owed,
            answers_turn_id=answers,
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
        text: str, recovery: VoiceReplyRecovery | None, generation: int | None,
        _covered: tuple[int, ...], _safety: bool,
    ) -> pipeline.RecordedReply:
        """A reply held whole is stored through the store's own commit, as run_bot does,
        answering its own generation's recording; a re-voice is the reply already stored."""
        if recovery is not None:
            return pipeline.PersistedVoiceTurn(
                id=recovery.assistant_turn_id, session_id=session_id, text=recovery.text,
                language=recovery.language, audio_claim=recovery.claim_token,
                synthesis_id=f"revoice-{recovery.assistant_turn_id}",
            )
        client_turn_id = f"c-stream-{generation or 1}"
        owed = seeded[client_turn_id][1]
        write = store.commit_voice_reply(
            session_id, [client_turn_id], {client_turn_id: owed}, "voice", "en", text,
        )
        return pipeline.PersistedVoiceTurn(
            id=write.turn_id, session_id=session_id, text=text, language="en",
            audio_claim=owed, synthesis_id=f"whole-{write.turn_id}",
            client_turn_id=client_turn_id, reply_to_voice_turn_ids=(client_turn_id,),
        )

    relay = pipeline.BotTextRelay(
        get_language=lambda: "en",
        recorder=record,
        may_stream=lambda: may_stream,
        may_stream_capture=capture_streams,
        reply_streams=streams,
        pc_id="pc-stream",
        reply_ended=reply_ended,
        **(relay_options or {}),
    )
    return _Rig(
        store, session_id, user_turn, claim, relay, _Heard(), [], LLMContext(),
        _StreamingVoice(), reserve_gate, cancelled, seed=seed,
    )


def _processors(
    rig: _Rig, holds: set[int] | None = None, *, voice: FrameProcessor | None = None,
) -> list[FrameProcessor]:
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
    rig.archiver = archiver
    return [rig.relay, voice or rig.voice, archiver, _Output(rig.heard), aggregator]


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
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        marks["s1_sent"] = time.monotonic()
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=4.0)
        marks["s1_heard"] = time.monotonic()
        held_until = marks["s1_sent"] + 4.0
        await asyncio.sleep(max(0.0, held_until - time.monotonic()))
        marks["eof"] = time.monotonic()
        await worker.queue_frames([LLMTextFrame(text=_S2_REST), LLMTextFrame(text=S3), _end()])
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
        await worker.queue_frames([start, LLMTextFrame(text=S1 + _S2_HEAD)])
        try:
            await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=0.8)
            early = True
        except TimeoutError:
            early = False
        await worker.queue_frames([LLMTextFrame(text=_S2_REST), _end()])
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


@pytest.mark.parametrize(
    ("how", "early"),
    [("unreserved", True), ("streamed", True), ("off", False), ("on_unknown_capture", False)],
)
def test_a_reply_with_no_start_frame_is_released_as_one_with_a_start(
    tmp_path: Path, how: str, early: bool,
) -> None:
    """Some providers send a reply's words with no `LLMFullResponseStartFrame`. Such a
    reply opens early wherever one with a start would: unreserved (no store, no
    recorder) and streamed; it is held whole with streaming off, and under `on` where
    its capture is unknown. Either way it is voiced once, whole, in order. Reddening
    value: a start frame required to release the opening."""
    rig = _rig(
        tmp_path, may_stream=how != "off",
        capture_streams=(
            (lambda c: pipeline.reply_streams_for("on", c))
            if how == "on_unknown_capture" else (lambda _c: True)
        ),
    )
    if how == "unreserved":
        rig.relay = pipeline.BotTextRelay(get_language=lambda: "en", pc_id="pc-stream")
    heard_early: list[bool] = []

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([LLMTextFrame(text=S1 + _S2_HEAD)])
        # With nothing recorded, the archiver keeps no unreserved audio: what this
        # relay released is what reached the voice.
        voiced = rig.voice.voiced
        with suppress(AssertionError):
            await _until(lambda: bool(voiced), "the opening voiced", within_s=0.8)
        heard_early.append(bool(voiced))
        if how == "streamed":
            await _until(rig.heard.first_audio.is_set, "the opening heard before the end")
        await worker.queue_frames([LLMTextFrame(text=_S2_REST), LLMFullResponseEndFrame()])
        await _until(
            lambda: any(isinstance(f, LLMFullResponseEndFrame) for _, f in rig.heard.frames),
            "the reply's end",
        )

    asyncio.run(_run(_processors(rig), drive))
    assert heard_early == [early]
    assert rig.voice.voiced == ([S1, S2] if early else [(S1 + S2).strip()])
    if how != "unreserved":
        assert rig.heard.audio() == (
            _pcm_for(S1) + _pcm_for(S2) if early else _pcm_for((S1 + S2).strip())
        )
        turns = _assistant_turns(rig.store, rig.session_id)
        assert [(t["text"], t["interrupted_reason"]) for t in turns] == [
            ((S1 + S2).strip(), None)
        ]
        assert len(rig.cancelled) == (1 if how == "streamed" else 0)
        assert _open_streams(rig.store) == 0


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
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        assert rig.relay.streaming_released
        await worker.queue_frame(
            pipeline._BargeInInterruptionFrame(replies=frozenset())  # pyright: ignore[reportPrivateUsage]
        )
        await _until(lambda: bool(rig.heard.messages("transcript")), "the cut reply shown")
        # The model's tail arrives after the cut and is never voiced or kept.
        await worker.queue_frames([LLMTextFrame(text=_S2_REST), _end()])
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
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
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
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        await worker.queue_frames([BotStartedSpeakingFrame()])
        await _until(lambda: "speaking" in states, "the bot speaking")
        await worker.queue_frames([BotStoppedSpeakingFrame()])
        await asyncio.sleep(0.5)
        during_gap.extend(states[states.index("speaking"):])
        await worker.queue_frames([LLMTextFrame(text=_S2_REST), _end()])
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
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        await _until(lambda: bool(rig.cancelled), "the reservation under way")
        await worker.queue_frame(InterruptionFrame())
        await _until(lambda: rig.cancelled[0].is_set(), "the reservation cancelled")
        gate.set()
        await asyncio.sleep(0.4)
        await worker.queue_frames([LLMTextFrame(text=_S2_REST), _end()])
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
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        await _until(lambda: _open_streams(rig.store) == 1, "the stream reserved")
        await worker.queue_frame(InterruptionFrame())
        await _until(lambda: rig.cancelled[0].is_set(), "the reservation cancelled")
        gate.set()
        await _until(lambda: _open_streams(rig.store) == 0, "the stream committed")
        await worker.queue_frames([LLMTextFrame(text=_S2_REST), _end()])
        await asyncio.sleep(0.3)

    asyncio.run(_run(_processors(rig), drive))
    assert rig.voice.voiced == []
    assert rig.heard.audio() == b""
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [(S1, "interrupted")]
    assert rig.archived == []


def test_a_pipeline_ending_mid_stream_leaves_its_turn_owed(tmp_path: Path) -> None:
    """The pipeline ends while a released reply waits for the model: its stream is
    dropped then, not left open for its lease to lapse, and none of it is stored as the
    answer; the turn stays owed under its claim, and nothing is shown or archived.
    Reddening values: an active stream left after the end; S1 stored as the answer."""
    ended: list[tuple[int, bool]] = []

    def reply_ended(generation: int, handed_on: bool) -> None:
        ended.append((generation, handed_on))

    rig = _rig(tmp_path, reply_ended=reply_ended)

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)

    asyncio.run(_run(_processors(rig), drive))
    assert _open_streams(rig.store) == 0
    assert _rows(rig.store, "SELECT * FROM active_reply_stream_members") == []
    assert _assistant_turns(rig.store, rig.session_id) == []
    intake = rig.store.voice_intake("c-stream-1", include_pcm=False)
    assert intake is not None
    assert (intake.state, intake.claim_token) == ("transcribed", rig.claim)
    assert ended == [(1, False)]
    assert rig.heard.messages("transcript") == []
    assert rig.archived == []


def test_a_pipeline_cancelled_while_its_opening_is_reserved_leaves_its_turn_owed(
    tmp_path: Path,
) -> None:
    """The pipeline is cancelled (the connection lost) while the store holds S1's
    reservation and its thread is not yet back: once it is, the stream is dropped with
    none of it committed or voiced, and the turn stays owed under its claim, as for a
    pipeline ending later in the reply. Reddening value: the reservation committed as
    a cut-short answer."""
    gate = threading.Event()
    rig = _rig(tmp_path, reserved_gate=gate)

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        await _until(lambda: _open_streams(rig.store) == 1, "the stream reserved")
        threading.Timer(0.5, gate.set).start()
        await worker.queue_frame(CancelFrame())
        await _until(lambda: _open_streams(rig.store) == 0, "the stream dropped")

    asyncio.run(_run(_processors(rig), drive))
    assert rig.cancelled[0].is_set()
    assert _open_streams(rig.store) == 0
    assert _rows(rig.store, "SELECT * FROM active_reply_stream_members") == []
    assert _assistant_turns(rig.store, rig.session_id) == []
    intake = rig.store.voice_intake("c-stream-1", include_pcm=False)
    assert intake is not None
    assert (intake.state, intake.claim_token) == ("transcribed", rig.claim)
    assert rig.voice.voiced == []
    assert rig.heard.messages("transcript") == []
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
        await worker.queue_frames([_start(), LLMTextFrame(text=s1 + "And")])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        await worker.queue_frames([LLMTextFrame(text=f" {_CANARY} again."), _end()])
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
    #: Each request's context messages, as the model received them.
    requests: list[list[dict[str, Any]]] = field(default_factory=list[list[dict[str, Any]]])
    #: Set, the model holds its first words until it is.
    opening: asyncio.Event | None = None
    #: The pipeline's worker, for a script that ends the connection under a reply.
    workers: list[PipelineWorker] = field(default_factory=list[PipelineWorker])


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
    words: list[str | asyncio.Event],
    user_words: str | tuple[str, ...] = "Tell me about my week.",
    hold_opening: bool = False,
    later_words: list[str] | None = None,
    following: list[list[str | asyncio.Event]] | None = None,
    later_gate: asyncio.Event | None = None,
    after_cancel: asyncio.Queue[Frame] | None = None,
    start_frame: bool = True,
    resume_session_id: str | None = None,
    paced: bool = False,
    voice: FrameProcessor | None = None,
) -> list[float]:
    """Run test mode with `THERAPY_REPLY_STREAMING=mode`; the model writes `words[0]`,
    waits on the scene's gate, then the rest, waiting on each event among them.
    `paced`, the output plays each segment for as long as its words take to say;
    `voice`, the pipeline speaks through it rather than the test voice.
    Returns when each LLM frame was sent."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_REPLY_STREAMING", mode)
    if paced:
        monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _PacedTransport)
        monkeypatch.setattr(sys.modules[__name__], "_pcm_for", _spoken_pcm)
    else:
        monkeypatch.setattr(pipeline, "SmallWebRTCTransport", scenario._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
    scenario._simulate_stt_on_release(monkeypatch, user_words)  # pyright: ignore[reportPrivateUsage]
    _StreamingTestTTS.instances = []
    monkeypatch.setattr(
        pipeline, "_DeterministicTestTTS", _StreamingTestTTS if voice is None else lambda: voice,
    )
    gate = asyncio.Event()
    opening = asyncio.Event() if hold_opening else None
    requests: list[list[dict[str, Any]]] = []
    sent: list[float] = []

    class Model(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
                await super().process_frame(frame, direction)
                return
            await FrameProcessor.process_frame(self, frame, direction)
            requests.append([
                dict(message) for message in frame.context.get_messages()
                if isinstance(message, dict)
            ])
            index = len(requests) - 1
            if index and later_gate is not None:
                await later_gate.wait()
            written = words
            if index and following is not None:
                written = following[index - 1]
            elif index and later_words is not None:
                written = [*later_words]
            if start_frame:
                await self.push_frame(LLMFullResponseStartFrame())
            if opening is not None:
                await opening.wait()
            assert isinstance(written[0], str)
            await self.push_frame(LLMTextFrame(text=written[0]))
            sent.append(time.monotonic())
            try:
                await gate.wait()
                for text in written[1:]:
                    if isinstance(text, asyncio.Event):
                        await text.wait()
                        continue
                    await self.push_frame(LLMTextFrame(text=text))
                sent.append(time.monotonic())
                await self.push_frame(LLMFullResponseEndFrame())
            except asyncio.CancelledError:
                if index == 0 and after_cancel is not None and after_cancel.empty():
                    for frame in (
                        LLMTextFrame(text=" This should never be part of the answer."),
                        LLMFullResponseEndFrame(),
                    ):
                        await self.push_frame(frame, direction)
                        after_cancel.put_nowait(frame)
                raise

    monkeypatch.setattr(pipeline, "make_llm_service", Model)
    workers: list[PipelineWorker] = []

    class Runner(WorkerRunner):
        async def add_workers(self, *added: Any) -> None:
            workers.extend(added)
            await super().add_workers(*added)

    monkeypatch.setattr(scenario, "WorkerRunner", Runner)

    async def deliver(handler: scenario._AppMessageHandler, transport: object) -> None:  # pyright: ignore[reportPrivateUsage]
        await script(
            _Scene(handler, transport, gate, _StreamingTestTTS.instances, requests, opening, workers)
        )

    with finalizing_runner(10.0) as runner:
        scenario._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
            monkeypatch, deliver, runner=runner, new_session=resume_session_id is None,
            resume_session_id=resume_session_id,
        )
    return sent


#: How long the paced scene's voice takes over each word.
_SPOKEN_MS_PER_WORD: Final = 320


def _spoken_pcm(text: str) -> bytes:
    """Never-silent PCM keyed by `text`, as long as its words take to say."""
    size = 2 * _RATE * _SPOKEN_MS_PER_WORD // 1000 * max(1, len(text.split()))
    digest = hashlib.sha256(text.encode()).digest()
    return (bytes(byte | 0x01 for byte in digest) * (size // len(digest) + 1))[:size]


def _spoken_ms(text: str) -> int:
    return len(_spoken_pcm(text)) * 1000 // (2 * _RATE)


class _PacedOutput(BaseOutputTransport):
    """Pipecat's own output, writing each chunk as fast as it plays, as SmallWebRTC's
    track does: a frame it sends on behind audio was heard."""

    def __init__(self) -> None:
        super().__init__(  # pyright: ignore[reportUnknownMemberType]
            TransportParams(audio_out_enabled=True, audio_out_sample_rate=_RATE),
        )
        self.messages: list[object] = []
        self.tts_audio: list[TTSAudioRawFrame] = []

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def send_message(
        self, frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame,
    ) -> None:
        self.messages.append(frame.message)

    async def write_audio_frame(self, frame: Any) -> bool:
        await asyncio.sleep(len(frame.audio) / (2 * self.sample_rate))
        if isinstance(frame, TTSAudioRawFrame):
            self.tts_audio.append(frame)
        return True

    def played_ms(self) -> int:
        return sum(len(frame.audio) for frame in self.tts_audio) * 1000 // (2 * _RATE)


class _PacedTransport(scenario._RecordingTransport):  # pyright: ignore[reportPrivateUsage]
    def __init__(self, *, webrtc_connection: object, params: object) -> None:
        super().__init__(webrtc_connection=webrtc_connection, params=params)
        self.output_processor = _PacedOutput()
        scenario._RecordingTransport.current = self  # pyright: ignore[reportPrivateUsage]


def _played_ms() -> int:
    transport = scenario._RecordingTransport.current  # pyright: ignore[reportPrivateUsage]
    assert transport is not None
    output = transport.output_processor
    assert isinstance(output, _PacedOutput)
    return output.played_ms()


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

    _streaming_scene(monkeypatch, mode, script, words=[S1 + _S2_HEAD, _S2_REST])
    assert heard_early == [early]
    turns = _stored_assistant(turn)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [((S1 + S2).strip(), None)]
    assert len(scenario._recorded_assistant_transcripts()) == 1  # pyright: ignore[reportPrivateUsage]
    voiced = "".join(_StreamingTestTTS.instances[0].voiced)
    assert voiced.strip() == (S1 + S2).strip()


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize(("mode", "capture"), [("off", "manual"), ("on", "hands_free")])
def test_the_running_pipeline_holds_a_reply_with_no_start_frame_whole(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str,
) -> None:
    """A model that sends no start frame: its reply carries neither capture nor
    generation, so the running pipeline holds it whole under every flag, as it did
    before streaming. Reddening value: its opening voiced before the end."""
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

    _streaming_scene(monkeypatch, mode, script, words=[S1 + _S2_HEAD, _S2_REST], start_frame=False)
    assert heard_early == [False]
    turns = _stored_assistant(turn)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [((S1 + S2).strip(), None)]
    assert "".join(_StreamingTestTTS.instances[0].voiced).strip() == (S1 + S2).strip()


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

    _streaming_scene(monkeypatch, mode, script, words=[S1 + _S2_HEAD, _S2_REST])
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

    _streaming_scene(monkeypatch, "ptt", script, words=[S1 + _S2_HEAD, _S2_REST])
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
        monkeypatch, "ptt", script, words=[s1 + " And", f" {_CANARY} again."],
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


# The production voice: `_SharedVoiceKokoroTTSService` over Kokoro and ElevenLabs -------


def _samples_for(text: str) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Never-silent float samples for one synthesis request, 40 ms keyed by its words."""
    digest = hashlib.sha256(text.strip().encode()).digest()
    values = np.array([0.05 + (byte % 64) / 256 for byte in digest], dtype=np.float32)
    return np.resize(values, _RATE // 25)


class _AnsweredSynthesis(_DelegatedSynthesis):
    """The inference service Kokoro runs in: each request answered at once with audio
    keyed by its words."""

    def synthesize(self, text: str, **kwargs: Any) -> SynthesisStream:
        stream = super().synthesize(text, **kwargs)
        loop = asyncio.get_running_loop()
        loop.call_soon(stream.deliver, _service_audio(0, _samples_for(text)))
        loop.call_soon(stream.deliver, _SERVICE_DONE)
        return stream


class _SameRate:
    async def resample(self, audio: bytes, input_rate: int, output_rate: int) -> bytes:
        assert input_rate == output_rate == _RATE
        return audio


@dataclass
class _RealVoice:
    """The production voice and what its provider was asked for."""

    provider: str
    service: pipeline._SharedVoiceKokoroTTSService  # pyright: ignore[reportPrivateUsage]
    synthesis: _AnsweredSynthesis
    posted: list[tuple[float, dict[str, Any]]] = field(default_factory=list[tuple[float, dict[str, Any]]])

    def requests(self) -> list[str]:
        """Exactly what its provider was asked to say, each request."""
        if self.provider == "kokoro":
            return [request["text"] for request in self.synthesis.requests]
        return [body["text"] for _at, body in self.posted]

    def pcm(self, text: str) -> bytes:
        """The audio its provider answers `text` with."""
        if self.provider == "kokoro":
            return (_samples_for(text) * 32767).astype(np.int16).tobytes()
        return _pcm_for(text.strip())


def _real_voice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str,
    *, fail_text: str | None = None,
) -> _RealVoice:
    """The voice `run_bot` builds: Kokoro delegated to its inference service, or ElevenLabs
    over HTTP (mocked at the transport), each behind its own text aggregation."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "voice-data"))
    synthesis = _AnsweredSynthesis()
    _delegated_voice(monkeypatch, synthesis)
    settings = KokoroTTSSettings(voice="af_heart", language=Language.EN)
    if provider == "kokoro":
        service = pipeline._SharedVoiceKokoroTTSService(settings=settings)  # pyright: ignore[reportPrivateUsage]
        voice = _RealVoice(provider, service, synthesis)
    else:
        monkeypatch.setattr(extensions, "_extensions", ())
        def route_is_current(_account: str, _kind: str, _stamp: str) -> bool:
            return True

        monkeypatch.setattr(
            extensions, "_worker_policies", (WorkerPolicy(is_route_current=route_is_current),),
        )
        route = TTSRoute(
            "elevenlabs", api_key="sk-test-secret-0123456789", model="eleven_v4_turbo",
            credential_ref="tts-key", route_id="voice-route", route_stamp="voice:1:1:1",
            allow_local_fallback=fail_text is not None,
        )
        service = pipeline._bind_connection_voice(  # pyright: ignore[reportPrivateUsage]
            settings, persona="luna", account_id="acct-test", route=route,
        )
        voice = _RealVoice(provider, service, synthesis)
        speech = service._speech  # pyright: ignore[reportPrivateUsage]
        assert isinstance(speech, ElevenLabsProvider)
        assert speech.sample_rate == PCM_SAMPLE_RATE == _RATE

        def answer(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            voice.posted.append((time.monotonic(), body))
            if body["text"].strip() == fail_text:
                return httpx.Response(500)
            return httpx.Response(
                200, content=_pcm_for(body["text"]),
                headers={"character-cost": str(len(body["text"]))},
            )

        speech._transport = httpx.MockTransport(answer)  # pyright: ignore[reportPrivateUsage]
    vars(service)["_sample_rate"] = _RATE
    vars(service)["_resampler"] = _SameRate()
    return voice


def _audio_after(heard: _Heard, moment: float) -> bytes:
    return b"".join(
        f.audio for at, f in heard.frames if at >= moment and isinstance(f, TTSAudioRawFrame)
    )


def _first_audio_after(heard: _Heard, moment: float) -> float | None:
    return next(
        (at for at, f in heard.frames if at >= moment and isinstance(f, TTSAudioRawFrame) and f.audio),
        None,
    )


@pytest.mark.parametrize("provider", ["kokoro", "elevenlabs"])
def test_the_production_voice_speaks_the_first_sentence_while_the_model_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str,
) -> None:
    """Through the real voice, S1 is synthesized and heard before the model writes S2,
    each later sentence voiced in the same context with the one before as ElevenLabs's
    `previous_text`, and the turn archived as exactly those segments in order.
    Reddening values: S1 held in Kokoro's sentence lookahead or ElevenLabs's whole-reply
    buffer until S2 or the end; S2 sent without S1 as context; a segment dropped,
    repeated, swapped or padded."""
    voice = _real_voice(monkeypatch, tmp_path, provider)
    rig = _rig(tmp_path, relay_options={"speech_boundary": voice.service.speech_boundary})
    marks: dict[str, float] = {}
    before_s2: list[str] = []
    processors = _processors(rig, voice=voice.service)
    assert rig.archiver is not None
    rig.archiver.bind_live_playout(processors[3], lambda: "playout")

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        marks["s1_sent"] = time.monotonic()
        with suppress(TimeoutError):
            await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=2.0)
            marks["s1_heard"] = time.monotonic()
        before_s2.extend(voice.requests())
        await asyncio.sleep(max(0.0, marks["s1_sent"] + 1.5 - time.monotonic()))
        marks["s2_sent"] = time.monotonic()
        await worker.queue_frames([LLMTextFrame(text=_S2_REST), LLMTextFrame(text=S3), _end()])
        await _until(
            lambda: bool(rig.archived) and bool(rig.heard.messages("transcript")),
            "the turn archived",
        )

    asyncio.run(_run(processors, drive))

    assert "s1_heard" in marks, "S1 was not voiced before the model wrote S2"
    # Each segment's words follow its audio out once: counted as played, never twice.
    [playout] = rig.archiver._stream_playouts.values()  # pyright: ignore[reportPrivateUsage]
    assert playout.segment_words == [len(S1.split()), len(S2.split()), len(S3.split())]
    assert playout.played_segments == 3
    assert before_s2 == [S1.strip()]
    assert voice.requests() == [S1.strip(), S2.strip(), S3.strip()]
    expected = voice.pcm(S1) + voice.pcm(S2) + voice.pcm(S3)
    assert rig.heard.audio() == expected
    whole = (S1 + S2 + S3).strip()
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [(whole, None)]
    [(turn_id, claim, pcm)] = rig.archived
    assert (turn_id, claim) == (turns[0]["id"], rig.claim)
    assert pcm == expected
    [transcript] = rig.heard.messages("transcript")
    assert transcript["id"] == turns[0]["id"]
    assert _assistant_context(rig) == [whole]
    assert voice.service._text_aggregator._text == ""  # pyright: ignore[reportPrivateUsage]
    if provider == "elevenlabs":
        bodies = [body for _at, body in voice.posted]
        assert voice.posted[0][0] < marks["s2_sent"]
        assert "previous_text" not in bodies[0]
        assert "next_text" not in bodies[0]
        assert bodies[1]["previous_text"] == S1.strip()
        assert "next_text" not in bodies[1]
        assert bodies[2]["previous_text"] == S2.strip()
        assert "next_text" not in bodies[2]


#: Each reply as the model writes it, a pause after each piece, and the segments its voice
#: must be asked for: a period, ellipsis or newline the next word has not yet confirmed
#: as an ending is never a cut.
_SEGMENTED_REPLIES: Final = {
    "decimal": (
        ["You told me you sleep about 6.", "5 hours a night.", " That is not enough rest."],
        ["You told me you sleep about 6.5 hours a night.", "That is not enough rest."],
    ),
    "title": (
        ["I am glad you went to see Dr.", " Smith about the pain.", " How did it go?"],
        ["I am glad you went to see Dr. Smith about the pain.", "How did it go?"],
    ),
    "e.g.": (
        ["Small things can help, e.g.", " a short walk after dinner.", " Would that work?"],
        ["Small things can help, e.g. a short walk after dinner.", "Would that work?"],
    ),
    "p.m.": (
        ["We could talk again at 3 p.m.", " Tomorrow", " works for me too.", " Would that help?"],
        ["We could talk again at 3 p.m. Tomorrow works for me too.", "Would that help?"],
    ),
    "ellipsis": (
        ["I see… That sounds like a lot to carry", "… It really does.", " Tell me more."],
        ["I see… That sounds like a lot to carry… It really does.", "Tell me more."],
    ),
    "no trailing space": (
        [S1, S2, S3],
        [S1.strip(), S2.strip(), S3.strip()],
    ),
    "No. 5": (
        ["Go to room No.", " 5 and wait for the nurse there.", " Tell me more please."],
        ["Go to room No. 5 and wait for the nurse there.", "Tell me more please."],
    ),
    "Mt.": (
        ["Last summer you climbed Mt.", " Rainier with your brother.", " How did that feel?"],
        ["Last summer you climbed Mt. Rainier with your brother.", "How did that feel?"],
    ),
    "fig. 2": (
        ["The numbers are in the chart, see fig.", " 2 on the last page.", " Does that help?"],
        ["The numbers are in the chart, see fig. 2 on the last page.", "Does that help?"],
    ),
    "numbered list": (
        ["Here are some ideas for tonight.\n1.", " Take a walk.\n2.", " Drink water.\n3.", " Sleep early."],
        ["Here are some ideas for tonight.", "1. Take a walk.", "2. Drink water.", "3. Sleep early."],
    ),
    "Yes. first": (
        ["Yes.", " I think that is a good place to start.", " Tell me more."],
        ["Yes.", "I think that is a good place to start.", "Tell me more."],
    ),
    "short name": (
        ["You said you met Tom.", " He was kind to you that day.", " Tell me more."],
        ["You said you met Tom. He was kind to you that day.", "Tell me more."],
    ),
    "Lic.": (
        ["Hablaste con la Lic.", " Gómez sobre eso ayer.", " Cuéntame más."],
        ["Hablaste con la Lic. Gómez sobre eso ayer.", "Cuéntame más."],
    ),
    "Ing.": (
        ["Ayer te llamó el Ing.", " Ramírez por la cita.", " ¿Cómo te fue?"],
        ["Ayer te llamó el Ing. Ramírez por la cita.", "¿Cómo te fue?"],
    ),
    "pág. 12": (
        ["Eso lo leíste en el libro, en la pág.", " 12 del primer capítulo.", " ¿Te ayudó?"],
        ["Eso lo leíste en el libro, en la pág. 12 del primer capítulo.", "¿Te ayudó?"],
    ),
    "Av.": (
        ["Ella vive ahora en la Av.", " Reforma, cerca del parque.", " ¿La visitas seguido?"],
        ["Ella vive ahora en la Av. Reforma, cerca del parque.", "¿La visitas seguido?"],
    ),
    "Profa.": (
        ["Eso te lo explicó la Profa.", " Martínez en la clase.", " ¿Qué opinas?"],
        ["Eso te lo explicó la Profa. Martínez en la clase.", "¿Qué opinas?"],
    ),
    "Sta.": (
        ["El domingo fuiste a Sta.", " Teresa con tu familia.", " ¿Qué sentiste?"],
        ["El domingo fuiste a Sta. Teresa con tu familia.", "¿Qué sentiste?"],
    ),
    "dpto. de": (
        ["Hablaste con el dpto.", " de personal ayer por la tarde.", " ¿Qué te dijeron?"],
        ["Hablaste con el dpto. de personal ayer por la tarde.", "¿Qué te dijeron?"],
    ),
    "Psic.": (
        ["Eso te lo explicó la Psic.", " María López en la consulta.", " ¿Te sirvió?"],
        ["Eso te lo explicó la Psic. María López en la consulta.", "¿Te sirvió?"],
    ),
    "Mtro.": (
        ["Ayer te escribió el Mtro.", " Hernández sobre la tarea.", " ¿Qué te dijo?"],
        ["Ayer te escribió el Mtro. Hernández sobre la tarea.", "¿Qué te dijo?"],
    ),
    "Mtra.": (
        ["Eso te lo enseñó la Mtra.", " Gómez en la escuela.", " ¿La recuerdas?"],
        ["Eso te lo enseñó la Mtra. Gómez en la escuela.", "¿La recuerdas?"],
    ),
    "Lcdo.": (
        ["Te llamó por la tarde el Lcdo.", " Torres por el contrato.", " ¿Lo llamaste?"],
        ["Te llamó por la tarde el Lcdo. Torres por el contrato.", "¿Lo llamaste?"],
    ),
    "Lcda.": (
        ["Me contaste que la Lcda.", " Pérez te ayudó mucho.", " ¿Cómo fue?"],
        ["Me contaste que la Lcda. Pérez te ayudó mucho.", "¿Cómo fue?"],
    ),
    "Avda.": (
        ["Ella vive ahora en la Avda.", " Libertador, cerca del parque.", " ¿La visitas?"],
        ["Ella vive ahora en la Avda. Libertador, cerca del parque.", "¿La visitas?"],
    ),
    "Sres.": (
        ["Ayer vinieron a verte los Sres.", " García con sus hijos.", " ¿Cómo te sentiste?"],
        ["Ayer vinieron a verte los Sres. García con sus hijos.", "¿Cómo te sentiste?"],
    ),
    "Sras.": (
        ["Te saludaron en la calle las Sras.", " Pérez y Gómez.", " ¿Te alegró?"],
        ["Te saludaron en la calle las Sras. Pérez y Gómez.", "¿Te alegró?"],
    ),
    "Dres.": (
        ["Te atendieron en el hospital los Dres.", " Ruiz y Gómez.", " ¿Qué te dijeron?"],
        ["Te atendieron en el hospital los Dres. Ruiz y Gómez.", "¿Qué te dijeron?"],
    ),
    "Dras.": (
        ["Te revisaron en la clínica las Dras.", " Silva y Costa.", " ¿Cómo te fue?"],
        ["Te revisaron en la clínica las Dras. Silva y Costa.", "¿Cómo te fue?"],
    ),
    "Dpto.": (
        ["Ayer hablaste con el Dpto.", " Jurídico de la empresa.", " ¿Qué te dijeron?"],
        ["Ayer hablaste con el Dpto. Jurídico de la empresa.", "¿Qué te dijeron?"],
    ),
    "Depto.": (
        ["Ella trabaja ahora en el Depto.", " Comercial de su empresa.", " ¿Le gusta?"],
        ["Ella trabaja ahora en el Depto. Comercial de su empresa.", "¿Le gusta?"],
    ),
    "Univ.": (
        ["Tu hermano estudia en la Univ.", " Nacional desde marzo.", " ¿Lo visitas?"],
        ["Tu hermano estudia en la Univ. Nacional desde marzo.", "¿Lo visitas?"],
    ),
    "Sí. first": (
        ["Sí.", " Entiendo lo que dices y me parece importante.", " Cuéntame más."],
        ["Sí.", "Entiendo lo que dices y me parece importante.", "Cuéntame más."],
    ),
    "Profa. pt": (
        ["Você conversou com a Profa.", " Ana sobre isso ontem.", " Como foi?"],
        ["Você conversou com a Profa. Ana sobre isso ontem.", "Como foi?"],
    ),
    "Eng.": (
        ["Quem ligou foi o Eng.", " Carlos, sobre a obra.", " Como você se sentiu?"],
        ["Quem ligou foi o Eng. Carlos, sobre a obra.", "Como você se sentiu?"],
    ),
    "Sto.": (
        ["No sábado vocês foram a Sto.", " André ver a família.", " Como foi?"],
        ["No sábado vocês foram a Sto. André ver a família.", "Como foi?"],
    ),
    "tel.": (
        ["Ela deixou o número do tel.", " 5555 1234 para você ligar.", " Vai ligar?"],
        ["Ela deixou o número do tel. 5555 1234 para você ligar.", "Vai ligar?"],
    ),
    "Não. first": (
        ["Não.", " Acho que não foi isso que aconteceu com você.", " Conte mais."],
        ["Não.", "Acho que não foi isso que aconteceu com você.", "Conte mais."],
    ),
}


@pytest.mark.parametrize("provider", ["kokoro", "elevenlabs"])
@pytest.mark.parametrize("case", list(_SEGMENTED_REPLIES))
def test_the_production_voice_is_asked_only_for_whole_sentences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, case: str,
) -> None:
    """A reply written a piece at a time, each piece ending on a period that may or may
    not end its sentence: the voice is asked for whole sentences only, each once, the
    last one at the reply's end though nothing follows it, and the owner hears exactly
    those. Reddening values: "about 6." then "5 hours"; "Dr." apart from "Smith"; a cut
    after "e.g.", "3 p.m." or an ellipsis; the last sentence never voiced."""
    voice = _real_voice(monkeypatch, tmp_path, provider)
    rig = _rig(tmp_path)
    pieces, segments = _SEGMENTED_REPLIES[case]

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frame(_start())
        for piece in pieces:
            await worker.queue_frame(LLMTextFrame(text=piece))
            await asyncio.sleep(0.3)
        await worker.queue_frame(_end())
        await _until(
            lambda: bool(rig.archived) and bool(rig.heard.messages("transcript")),
            "the turn archived",
        )

    asyncio.run(_run(_processors(rig, voice=voice.service), drive))
    assert voice.requests() == segments
    expected = b"".join(voice.pcm(segment) for segment in segments)
    assert rig.heard.audio() == expected
    whole = "".join(pieces).strip()
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [(whole, None)]
    [(_turn, _claim, pcm)] = rig.archived
    assert pcm == expected


_ABBREVIATED_SENTENCE = (
    "Hablé con la Dra. López y con el Sr. Pérez el lunes a las 3 p.m. sobre el "
    "trabajo, la casa, etc. y al final salió bien."
)


@pytest.mark.parametrize("group_short", [False, True])
def test_a_long_reply_is_read_for_sentence_ends_about_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, group_short: bool,
) -> None:
    """A 2,200-character reply full of periods that end no sentence, the last half of
    it one lowercase run that is never cut, written four characters at a time: the
    sentence reader is handed about the reply's length in all, not the unsaid text
    again for each piece and each period, and every sentence is still voiced once,
    whole and in order. Reddening value: each piece reading the unsaid text again
    from its start, once per period it rejects."""
    read: list[int] = []
    sentence_end = pipeline.match_endofsentence

    def counted(text: str) -> int:
        read.append(len(text))
        return sentence_end(text)

    monkeypatch.setattr(pipeline, "match_endofsentence", counted)
    run_on = "Bueno, " + " ".join(["sí. te escucho. eso pesa mucho, de verdad."] * 27)
    sentences = [_ABBREVIATED_SENTENCE] * 9 + [run_on]
    reply = " ".join(sentences)
    assert len(reply) >= 2_200
    boundary = pipeline.ElevenLabsStreamBoundary if group_short else None
    rig = _rig(tmp_path, relay_options={"speech_boundary": boundary})

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frame(_start())
        for at in range(0, len(reply), 4):
            await worker.queue_frame(LLMTextFrame(text=reply[at : at + 4]))
        await worker.queue_frame(_end())
        await _until(
            lambda: bool(rig.archived) and bool(rig.heard.messages("transcript")),
            "the turn archived", within_s=15.0,
        )

    asyncio.run(_run(_processors(rig), drive))
    assert sum(read) <= 4 * len(reply), (sum(read), len(read))
    assert [segment.strip() for segment in rig.voice.voiced] == sentences
    assert "".join(rig.voice.voiced) == reply
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [(reply, None)]


_NEXT_REPLY_OPENING: Final = "Thank you for telling me that."
_NEXT_REPLY_REST: Final = (
    " It takes great courage to say something like that out loud, and I am really glad"
    " that you trusted me with it today."
)


def test_a_reply_is_read_for_sentence_ends_from_its_own_start(tmp_path: Path) -> None:
    """Reply 2 follows a streamed reply 1 and arrives first as more than reply 1 was
    long, mid-sentence: it is voiced as its own two sentences. Reddening value: the
    sentence reader keeping reply 1's place, so reply 2's opening is cut where reply
    1's sentences ended, mid-word ("...out lou")."""
    rig = _rig(tmp_path)
    first_piece = _NEXT_REPLY_OPENING + _NEXT_REPLY_REST.removesuffix(" that you trusted me with it today.")

    def generation(frame: Frame, number: int) -> Frame:
        frame.metadata[pipeline._REPLY_GENERATION] = number  # pyright: ignore[reportPrivateUsage]
        return frame

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        await worker.queue_frames([
            LLMTextFrame(text=_S2_REST + " What"), LLMTextFrame(text=S3.removeprefix(" What")), _end(),
        ])
        await _until(lambda: bool(rig.archived), "reply 1 archived")
        assert rig.seed is not None
        await asyncio.to_thread(rig.seed, "c-stream-2")
        await worker.queue_frames([generation(_start(), 2), LLMTextFrame(text=first_piece)])
        await _until(lambda: len(rig.voice.voiced) == 4, "reply 2's opening voiced")
        await worker.queue_frames([
            LLMTextFrame(text=_NEXT_REPLY_REST.removeprefix(first_piece.removeprefix(_NEXT_REPLY_OPENING))),
            generation(_end(), 2),
        ])
        await _until(lambda: len(rig.archived) == 2, "reply 2 archived")

    asyncio.run(_run(_processors(rig), drive))
    assert len(S1 + S2) < len(first_piece)
    assert rig.voice.voiced == [S1, S2, S3, _NEXT_REPLY_OPENING, _NEXT_REPLY_REST]


@pytest.mark.parametrize("ending", ["whole", "deadline"])
def test_each_streamed_elevenlabs_request_is_billed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    """Each segment of a streamed reply is its own ElevenLabs request: each is billed
    exactly once, under its own attempt, for the characters it sent and the cost its
    response reported, whether the reply ends whole or is cut after S1. Reddening
    values: a segment billed twice or not at all; two segments under one attempt."""
    from therapy.extensions import TTSUsageReport, WorkerPolicy

    voice = _real_voice(monkeypatch, tmp_path, "elevenlabs")
    reports: list[TTSUsageReport] = []

    def route_is_current(_account: str, _kind: str, _stamp: str) -> bool:
        return True

    monkeypatch.setattr(
        extensions, "_worker_policies",
        (WorkerPolicy(is_route_current=route_is_current, record_tts_usage=reports.append),),
    )
    rig = _rig(tmp_path)

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=2.0)
        if ending == "whole":
            await worker.queue_frames([LLMTextFrame(text=_S2_REST), LLMTextFrame(text=S3), _end()])
            await _until(lambda: bool(rig.archived), "the turn archived")
        else:
            end = _end({pipeline._STREAM_INTERRUPTED_REASON: "deadline"})  # pyright: ignore[reportPrivateUsage]
            end.skip_tts = True
            await worker.queue_frames([end])
            await _until(lambda: bool(rig.heard.messages("transcript")), "the cut reply closed")
        await asyncio.sleep(0.3)

    async def run() -> None:
        await _run(_processors(rig, voice=voice.service), drive)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())
    sent = voice.requests()
    assert sent == ([S1.strip(), S2.strip(), S3.strip()] if ending == "whole" else [S1.strip()])
    assert sorted(report.characters for report in reports) == sorted(len(text) for text in sent)
    assert sorted(report.provider_cost_units or 0 for report in reports) == sorted(
        float(len(text)) for text in sent
    )
    assert len({report.attempt_id for report in reports}) == len(sent)
    assert {report.provider for report in reports} == {"elevenlabs"}


_NEXT_REPLY = "Sure, we can start there."


@pytest.mark.parametrize("provider", ["kokoro", "elevenlabs"])
@pytest.mark.parametrize("ending", ["deadline", "error", "lost"])
def test_a_reply_cut_short_lends_nothing_to_the_next_through_the_production_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, ending: str,
) -> None:
    """Reply 1 is cut after S1 (its deadline, a provider error, or its stream lost to
    another publisher); reply 2 is then voiced at once, alone: its provider is asked for
    its words only, the owner hears its audio only, and only it is archived. Reply 1
    leaves its words, never a .wav, and nothing pending. Reddening values: S1 glued onto
    reply 2; reply 2 queued behind reply 1's open context; a .wav for reply 1."""
    voice = _real_voice(monkeypatch, tmp_path, provider)
    rig = _rig(tmp_path)
    taken_over: list[Any] = []
    if ending == "lost":
        streams = rig.relay._reply_streams  # pyright: ignore[reportPrivateUsage]
        assert streams is not None

        def lose(stream: Any, _text: str) -> None:
            taken_over.append(stream)

        streams.append = lose  # type: ignore[method-assign]
    marks: dict[str, float] = {}
    asked_before: list[int] = []

    def generation(frame: Frame, number: int) -> Frame:
        frame.metadata[pipeline._REPLY_GENERATION] = number  # pyright: ignore[reportPrivateUsage]
        return frame

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        with suppress(TimeoutError):
            await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=2.0)
        if ending == "deadline":
            end = _end({pipeline._STREAM_INTERRUPTED_REASON: "deadline"})  # pyright: ignore[reportPrivateUsage]
            end.skip_tts = True
            await worker.queue_frames([end])
        elif ending == "error":
            await worker.queue_frames([ErrorFrame(error="provider dropped")])
            await worker.queue_frames([_end()])
        else:
            await worker.queue_frames([LLMTextFrame(text=_S2_REST), _end()])
            await _until(lambda: bool(taken_over), "the stream lost")
            # The publisher that took the lease over commits what it held.
            [lost] = taken_over
            await asyncio.to_thread(
                rig.store.finalize_reply_stream, lost.stream_id,
                publisher_owner=lost.publisher_owner, lease_epoch=lost.lease_epoch,
                owner_generation=lost.owner_generation, final_text=lost.committed_text,
                interrupted_reason="publisher_lost", queue_display=False,
            )
        await asyncio.sleep(0.4)
        assert rig.seed is not None
        await asyncio.to_thread(rig.seed, "c-stream-2")
        asked_before.append(len(voice.requests()))
        marks["next_sent"] = time.monotonic()
        await worker.queue_frames([
            generation(_start(), 2), LLMTextFrame(text=_NEXT_REPLY), generation(_end(), 2),
        ])
        await _until(
            lambda: any(m.get("text") == _NEXT_REPLY for m in rig.heard.messages("transcript"))
            and bool(rig.archived),
            "the next reply voiced and archived", 8.0,
        )
        assert rig.archiver is not None
        await _until(lambda: not rig.archiver.answer_pending, "nothing left pending", 3.0)  # pyright: ignore[reportOptionalMemberAccess]

    asyncio.run(_run(_processors(rig, voice=voice.service), drive, timeout_s=30.0))

    assert voice.requests()[asked_before[0]:] == [_NEXT_REPLY]
    assert _audio_after(rig.heard, marks["next_sent"]) == voice.pcm(_NEXT_REPLY)
    heard_at = _first_audio_after(rig.heard, marks["next_sent"])
    assert heard_at is not None
    assert heard_at - marks["next_sent"] < 3.0
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [
        (S1.strip(), "publisher_lost" if ending == "lost" else ending), (_NEXT_REPLY, None),
    ]
    assert [(turn_id, pcm) for turn_id, _claim, pcm in rig.archived] == [
        (turns[-1]["id"], voice.pcm(_NEXT_REPLY))
    ]
    shown = [m.get("text") for m in rig.heard.messages("transcript")]
    assert shown == ([] if ending == "lost" else [S1.strip()]) + [_NEXT_REPLY]


@pytest.mark.parametrize("provider", ["kokoro", "elevenlabs"])
def test_a_reply_right_behind_a_cut_stream_is_voiced_in_a_context_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str,
) -> None:
    """Reply 1 streams S1 and meets its deadline; reply 2 follows as soon as reply 1 is
    committed: it is voiced and archived whole, in a context of its own. The voice
    forgets the cut turn as Pipecat forgets a finished one, or Pipecat's context reuse
    hands reply 2 the context reply 1 was cut in. Reddening value: reply 2 given reply
    1's context id."""
    voice = _real_voice(monkeypatch, tmp_path, provider)
    rig = _rig(tmp_path)
    contexts: list[str | None] = []
    real_created = voice.service.on_turn_context_created

    async def created(context_id: str) -> None:
        contexts.append(context_id)
        await real_created(context_id)

    voice.service.on_turn_context_created = created

    def generation(frame: Frame, number: int) -> Frame:
        frame.metadata[pipeline._REPLY_GENERATION] = number  # pyright: ignore[reportPrivateUsage]
        return frame

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=2.0)
        end = _end({pipeline._STREAM_INTERRUPTED_REASON: "deadline"})  # pyright: ignore[reportPrivateUsage]
        end.skip_tts = True
        await worker.queue_frames([end])
        await _until(lambda: bool(_assistant_turns(rig.store, rig.session_id)), "reply 1 committed")
        assert rig.seed is not None
        await asyncio.to_thread(rig.seed, "c-stream-2")
        await worker.queue_frames([
            generation(_start(), 2), LLMTextFrame(text=_NEXT_REPLY), generation(_end(), 2),
        ])
        await _until(lambda: bool(rig.archived), "reply 2 archived", 8.0)

    asyncio.run(_run(_processors(rig, voice=voice.service), drive, timeout_s=30.0))
    assert len(contexts) == 2
    assert contexts[0] != contexts[1]
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [
        (S1.strip(), "deadline"), (_NEXT_REPLY, None),
    ]
    assert [(turn_id, pcm) for turn_id, _claim, pcm in rig.archived] == [
        (turns[-1]["id"], voice.pcm(_NEXT_REPLY))
    ]


def _gate_finalize(rig: _Rig, *, reason: str | None = None) -> tuple[threading.Event, threading.Event]:
    """Hold the stream's whole commit in its store call until released."""
    streams = rig.relay._reply_streams  # pyright: ignore[reportPrivateUsage]
    assert isinstance(streams, pipeline.MemoryStoreReplyStreams)
    real_finalize = streams.finalize
    entered, release = threading.Event(), threading.Event()

    def finalize(stream: Any, **kwargs: Any) -> object:
        if kwargs.get("interrupted_reason") == reason:
            entered.set()
            assert release.wait(5.0)
        return real_finalize(stream, **kwargs)

    streams.finalize = finalize  # type: ignore[method-assign]
    return entered, release


def test_talking_over_a_reply_while_its_stream_commits_settles_it_as_words(
    tmp_path: Path,
) -> None:
    """The owner talks over the reply while its whole commit is in the store: once it
    lands, its one transcript is shown, its words join the context once, its claim
    settles as words, and none of its voice is kept to be voiced again. Reddening
    values: no transcript; the context without the reply; the intake left
    `transcribed` for recovery to re-voice; a partial .wav."""
    rig = _rig(tmp_path)
    entered, release = _gate_finalize(rig)

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        await worker.queue_frames([LLMTextFrame(text=_S2_REST), _end()])
        await _until(entered.is_set, "the commit under way")
        await worker.queue_frame(
            pipeline._BargeInInterruptionFrame(replies=frozenset())  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.sleep(0.3)
        release.set()
        await _until(lambda: bool(rig.heard.messages("transcript")), "the reply shown", 3.0)
        await asyncio.sleep(0.3)

    asyncio.run(_run(_processors(rig), drive))
    whole = (S1 + S2).strip()
    turns = _assistant_turns(rig.store, rig.session_id)
    assert [t["text"] for t in turns] == [whole]
    [transcript] = rig.heard.messages("transcript")
    assert transcript["id"] == turns[0]["id"]
    assert transcript.get("audio_pending") is not True
    assert _assistant_context(rig) == [whole]
    assert rig.archived == []
    intake = rig.store.voice_intake("c-stream-1", include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"
    [row] = _rows(rig.store, "SELECT audio_path FROM turns WHERE id = ?", (turns[0]["id"],))
    assert row["audio_path"] is None
    assert _open_streams(rig.store) == 0


def test_a_streamed_voice_cancelled_after_it_stopped_leaves_nothing_pending() -> None:
    """A streamed reply's voice stops before its turn is bound, then is cancelled (its
    stream lost): the archiver lets it go and owes nothing. Reddening value: the voice
    kept waiting for a bind that never comes, `answer_pending` true for good."""
    archived: list[int] = []
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda turn_id, _claim, _pcm, _rate: archived.append(turn_id) is None,
    )
    pending: list[bool] = []

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([
            pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                turn_id=None, claim_token="claim", execution_id="stream:x", stream_id="s-x",
            ),
            TTSStartedFrame(context_id="ctx-x"),
            TTSAudioRawFrame(audio=_pcm_for(S1), sample_rate=_RATE, num_channels=1, context_id="ctx-x"),
            TTSStoppedFrame(context_id="ctx-x"),
        ])
        await _until(lambda: bool(archiver._awaiting_bind), "waiting for its bind")  # pyright: ignore[reportPrivateUsage]
        await worker.queue_frame(
            pipeline._CancelSynthesisFrame(execution_id="stream:x")  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.sleep(0.3)
        pending.append(archiver.answer_pending)

    asyncio.run(_run([archiver, _Output(_Heard())], drive))
    assert pending == [False]
    assert archiver._awaiting_bind == {}  # pyright: ignore[reportPrivateUsage]
    assert archived == []


def test_a_streamed_voice_waiting_for_its_bind_can_still_be_talked_over() -> None:
    """A streamed reply's voice stopped before its turn was bound to it: until the bind
    arrives the owner speaking still talks over it, and once its voice is archived
    there is nothing left to talk over. Reddening value: a voice waiting for its bind
    taken for no reply at all, so the owner's new turn never stops it."""
    archived: list[int] = []
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda turn_id, _claim, _pcm, _rate: archived.append(turn_id) is None,
    )
    seen: list[bool] = []

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([
            pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                turn_id=None, claim_token="claim", execution_id="stream:y", stream_id="s-y",
            ),
            TTSStartedFrame(context_id="ctx-y"),
            TTSAudioRawFrame(audio=_pcm_for(S1), sample_rate=_RATE, num_channels=1, context_id="ctx-y"),
            TTSStoppedFrame(context_id="ctx-y"),
        ])
        await _until(lambda: bool(archiver._awaiting_bind), "waiting for its bind")  # pyright: ignore[reportPrivateUsage]
        seen.append(archiver.streaming_voice)
        await worker.queue_frame(
            pipeline._BindSynthesisTurnFrame(  # pyright: ignore[reportPrivateUsage]
                execution_id="stream:y", turn_id=7, claim_token="claim", stream_id="s-y",
            )
        )
        await _until(lambda: bool(archived), "its voice archived")
        seen.append(archiver.streaming_voice)

    asyncio.run(_run([archiver, _Output(_Heard())], drive))
    assert seen == [True, False]
    assert archived == [7]


def test_an_invalid_streaming_flag_is_warned_of_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown `THERAPY_REPLY_STREAMING` reads as `off` and is reported once, not at
    every milestone of every turn. Reddening value: one warning per milestone."""
    monkeypatch.setenv(pipeline.REPLY_STREAMING_ENV, "bogus")
    monkeypatch.setattr(pipeline, "_WARNED_STREAMING_MODES", set[str](), raising=False)
    warned: list[dict[str, object]] = []
    real_emit = pipeline.emit_event

    def record(name: str, **fields: Any) -> None:
        if name == "voice.reply_streaming_mode":
            warned.append(fields)
        real_emit(name, **fields)

    monkeypatch.setattr(pipeline, "emit_event", record)
    for stage in ("stt_done", "llm_ttft", "s1_ready", "tts_headers", "first_pcm_sent", "llm_eof"):
        pipeline._reply_timing(stage)  # pyright: ignore[reportPrivateUsage]
    assert pipeline.reply_streaming_mode() == "off"
    assert len(warned) == 1, warned


def test_a_streamed_reply_is_heard_as_far_as_its_output_played_it() -> None:
    """What the owner heard of a streamed reply, read off its output: the audio
    written in the last moments is still on its way to them, audio written earlier is
    heard; segments played whole count all their words, the one playing as many as
    its time allows and never more than it has. Reddening values: the playout lag
    taken off audio played long ago, so a whole short S1 reads as barely begun;
    words of an unplayed segment credited to a slow one."""
    rate = 24_000
    played = pipeline._StreamPlayout(  # pyright: ignore[reportPrivateUsage]
        segment_words=[6, 3], segment_lengths=[rate * 21 // 10], played_segments=1,
        played_samples=rate * 21 // 10, segment_samples=0, sample_rate=rate, played_at=100.0,
    )
    assert played.heard(101.0) == (2_100, 6)
    assert played.heard(100.0) == (1_800, 4)
    slow =pipeline._StreamPlayout(  # pyright: ignore[reportPrivateUsage]
        segment_words=[6, 3, 5], segment_lengths=[rate * 2], played_segments=1,
        played_samples=rate * 5, segment_samples=rate * 3, sample_rate=rate, played_at=100.0,
    )
    assert slow.heard(101.0) == (5_000, 9)
    assert pipeline._StreamPlayout().heard(101.0) == (0, 0)  # pyright: ignore[reportPrivateUsage]


def test_the_end_of_a_segment_still_in_the_playout_is_not_yet_heard() -> None:
    """A segment the output has just finished writing still has its last 300 ms on the
    way to the owner: its last words are not heard until they play, as with audio
    mid-segment. Reddening value: a segment credited whole the moment its words follow
    its audio out."""
    archiver = pipeline.AssistantVoiceArchiver(persist=lambda _turn, _claim, _pcm, _rate: True)
    execution = pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
        turn_id=None, claim_token="claim", execution_id="stream:one", stream_id="one",
    )
    archiver._voice_stream("voice-1", execution)  # pyright: ignore[reportPrivateUsage]
    playout = archiver._stream_playouts["stream:one"]  # pyright: ignore[reportPrivateUsage]
    playout.segment_words.extend([len(S1.split()), len(S2.split())])
    output = [
        TTSStartedFrame(context_id="voice-1"),
        TTSAudioRawFrame(audio=b"\x01\x02" * (_RATE * 32 // 10), sample_rate=_RATE, num_channels=1),
        LLMTextFrame(text=S1),
    ]
    for frame in output:
        archiver._observe_stream_playout(frame)  # pyright: ignore[reportPrivateUsage]
    playout.played_at = 100.0
    assert playout.heard(100.0) == (2_900, 7)
    assert playout.heard(100.25) == (3_150, 7)
    assert playout.heard(100.5) == (3_200, 10)


def test_a_barge_in_noted_for_one_stream_is_never_credited_to_another() -> None:
    """What the owner heard of a streamed reply they talked over is kept for that stream
    alone: dropped when it commits otherwise, never handed to a later stream cut by
    another barge-in. Reddening value: the note left behind and credited to the next."""
    notes = pipeline._StreamedBargeIns()  # pyright: ignore[reportPrivateUsage]
    notes.note("stream:a", "turn-1", 600)
    assert notes.take("stream:a", barged_in=False) is None
    assert notes.take("stream:b", barged_in=True) is None
    notes.note("stream:c", "turn-2", 300, 4)
    assert notes.take("stream:d", barged_in=True) is None
    assert notes.take("stream:c", barged_in=True) == ("turn-2", 300, 4)
    assert notes.take("stream:c", barged_in=True) is None
    for index in range(40):
        notes.note(f"stream:{index}", "turn-3", index)
    assert len(notes) <= 8


def test_a_barge_in_noted_on_the_loop_while_a_commit_takes_it_is_never_lost() -> None:
    """The loop notes what the owner heard of a streamed reply while its commit, on a
    store thread, takes the note for that reply: the note is neither lost nor broken
    by the other half. Reddening value: the commit's take landing inside the note,
    which then fails with a KeyError and the reply's barge-in is never credited."""
    notes = pipeline._StreamedBargeIns()  # pyright: ignore[reportPrivateUsage]
    inside, taken = threading.Event(), threading.Event()

    class Racing(OrderedDict[str, tuple[str, int, int | None]]):
        def __setitem__(self, key: str, value: tuple[str, int, int | None]) -> None:
            super().__setitem__(key, value)
            inside.set()
            taken.wait(0.3)

    notes._notes = Racing()  # pyright: ignore[reportPrivateUsage]
    took: list[tuple[str, int, int | None] | None] = []

    def commit() -> None:
        assert inside.wait(5.0)
        took.append(notes.take("stream:a", barged_in=True))
        taken.set()

    committing = threading.Thread(target=commit)
    committing.start()
    notes.note("stream:a", "turn-1", 600)
    committing.join(5.0)
    assert took == [("turn-1", 600, None)]
    assert len(notes) == 0


def test_a_slow_healthy_stream_keeps_the_voice_open_between_its_sentences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model pauses past the voice's idle timeout between S1 and S2 while its stream
    stays healthy: each renewal keeps the voice's context open, so S2 is voiced in it
    and the turn archived whole. Reddening value: the context closed mid-reply, S2 lost
    or archived apart from S1."""
    voice = _real_voice(monkeypatch, tmp_path, "kokoro")
    voice.service._stop_frame_timeout_s = 0.4  # pyright: ignore[reportPrivateUsage]
    progress: list[float] = []

    def note_progress() -> None:
        progress.append(time.monotonic())
        pipeline._keep_streaming_voice_open(voice.service)  # pyright: ignore[reportPrivateUsage]

    rig = _rig(
        tmp_path, relay_options={"lease_renew_s": 0.1, "on_stream_progress": note_progress},
    )

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=S1 + _S2_HEAD)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=2.0)
        await asyncio.sleep(1.2)
        await worker.queue_frames([LLMTextFrame(text=_S2_REST), _end()])
        await _until(lambda: bool(rig.archived), "the turn archived")

    asyncio.run(_run(_processors(rig, voice=voice.service), drive))
    assert len(progress) >= 5
    expected = voice.pcm(S1) + voice.pcm(S2)
    assert rig.heard.audio() == expected
    [(_turn, _claim, pcm)] = rig.archived
    assert pcm == expected


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_the_running_pipeline_reports_each_step_of_a_stream_to_its_voice(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """In the running pipeline each committed segment of a streamed reply reaches the
    pipeline as progress, which tells the reply's own voice to keep its context open,
    from S1 on, while the model still writes. Reddening value: the relay's progress
    never wired to the pipeline, so a slow healthy stream's context closes at its idle
    timeout and the voices waiting behind it are never renewed."""
    del data_dir
    kept_open: list[tuple[float, object]] = []
    real_keep = pipeline._keep_streaming_voice_open  # pyright: ignore[reportPrivateUsage]

    def keep(voice: FrameProcessor) -> None:
        kept_open.append((time.monotonic(), voice))
        real_keep(voice)

    monkeypatch.setattr(pipeline, "_keep_streaming_voice_open", keep)
    turn = f"stream-{uuid.uuid4().hex}"
    before_the_rest: list[int] = []

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="manual",
        )
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: bool(scene.voice) and _voice(scene).first_audio_at is not None,
            "S1 voiced", 10.0,
        )
        await asyncio.sleep(0.2)
        before_the_rest.append(len(kept_open))
        scene.gate.set()
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: len(scenario._recorded_assistant_transcripts()) == 1, "the reply shown", 10.0,  # pyright: ignore[reportPrivateUsage]
        )

    _streaming_scene(monkeypatch, "ptt", script, words=[S1 + _S2_HEAD, _S2_REST, S3])
    assert before_the_rest[0] >= 1
    assert len(kept_open) >= 2
    assert {id(voice) for _at, voice in kept_open} == {id(_StreamingTestTTS.instances[0])}


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("how", ["audio_turn", "user_speaking"])
def test_the_owner_talking_over_a_reply_as_its_stream_commits_is_heard(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, how: str,
) -> None:
    """In the running pipeline the owner talks over a streamed reply a second into S2,
    while its whole commit is held in the store: once it lands its transcript is shown
    once, its intake settles, no voice of it is kept, and the next request carries it
    as the owner had it: whole for a later turn; for the one that talked over it, S1
    and the words of S2 played by then, as interrupted. Reddening values: no
    transcript; the reply handed whole to the turn that cut it off, or left out as
    unheard though S1 played; the intake left `transcribed` for recovery to voice
    again."""
    del data_dir
    entered, release = threading.Event(), threading.Event()
    real_finalize = MemoryStore.finalize_reply_stream

    def finalize(self: MemoryStore, stream_id: str, **kwargs: Any) -> object:
        if kwargs.get("interrupted_reason") is None and not entered.is_set():
            entered.set()
            assert release.wait(10.0)
        return real_finalize(self, stream_id, **kwargs)

    monkeypatch.setattr(MemoryStore, "finalize_reply_stream", finalize)
    turn = f"stream-{uuid.uuid4().hex}"
    later = f"later-{turn}"
    later_reply = "Thank you for telling me more."

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="manual",
        )
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: bool(scene.voice) and _voice(scene).first_audio_at is not None,
            "S1 voiced", 10.0,
        )
        scene.gate.set()
        await scenario._until(entered.is_set, "the commit under way", 10.0)  # pyright: ignore[reportPrivateUsage]
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: _played_ms() >= _spoken_ms(S1) + 1000, "S2 partly played", 10.0,
        )
        if how == "audio_turn":
            await scene.handler(
                scene.transport,
                {"type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16_000, "turn_id": later},
                "test-client",
            )
        else:
            await scene.handler(
                scene.transport,
                {
                    "type": "user_speaking", "active": True, "turn_id": later, "seq": 1,
                    "reason": "onset", "client_heard_ms": 600,
                },
                "test-client",
            )
        await asyncio.sleep(0.5)
        release.set()
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: len(scenario._recorded_assistant_transcripts()) >= 1, "the reply shown", 10.0,  # pyright: ignore[reportPrivateUsage]
        )
        if how == "user_speaking":
            await scene.handler(
                scene.transport,
                {"type": "user_speaking", "active": False, "turn_id": later, "seq": 2, "reason": "cancelled"},
                "test-client",
            )
            await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
                scene.handler, scene.transport, f"third-{turn}", capture_mode="manual",
            )
        else:
            # The recording the owner began over the reply, finished once they stop.
            await asyncio.sleep(0.5)
            pcm = base64.b64encode(b"\x10\x27\xf0\xd8" * 800).decode("ascii")
            for message in (
                {"type": "audio_turn", "phase": "chunk", "seq": 1, "rate": 16_000, "turn_id": later, "pcm": pcm},
                {"type": "audio_turn", "phase": "end", "seq": 2, "rate": 16_000, "turn_id": later},
            ):
                await scene.handler(scene.transport, message, "test-client")
        await scenario._until(lambda: len(scene.requests) >= 2, "the next request", 10.0)  # pyright: ignore[reportPrivateUsage]
        context.extend(scene.requests[1])
        await asyncio.sleep(0.5)

    context: list[dict[str, Any]] = []
    _streaming_scene(
        monkeypatch, "ptt", script, words=[S1 + _S2_HEAD, _S2_REST], later_words=[later_reply],
        paced=True,
    )
    whole = (S1 + S2).strip()
    said = [str(m.get("content")) for m in context if m.get("role") == "assistant"]
    noted = [str(m.get("content")) for m in context if m.get("role") == "system"]
    if how == "audio_turn":
        # The turn that talked over it is told what it heard, never handed it whole.
        [told] = said
        assert told.endswith(" [interrupted by user]"), told
        heard = told.removesuffix(" [interrupted by user]")
        assert heard.startswith(f"{S1.strip()} "), told
        of_s2 = heard.removeprefix(f"{S1.strip()} ").split()
        assert 1 <= len(of_s2) < len(S2.split()), told
        assert of_s2 == S2.split()[: len(of_s2)]
        assert not set(_CUT_OFF_NOTES) & set(noted)
    else:
        assert said.count(whole) == 1, said
    turns = _stored_assistant(turn)
    assert turns[0]["text"] == whole
    shown = [
        cast(Mapping[str, object], m) for m in scenario._recorded_assistant_transcripts()  # pyright: ignore[reportPrivateUsage]
    ]
    assert [m.get("text") for m in shown].count(whole) == 1
    assert next(m for m in shown if m.get("text") == whole).get("audio_pending") is not True
    store = MemoryStore()
    intake = store.voice_intake(turn, include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"
    [row] = _rows(store, "SELECT audio_path FROM turns WHERE id = ?", (turns[0]["id"],))
    assert row["audio_path"] is None


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_the_owner_talking_over_a_committed_reply_before_its_voice_is_bound_stops_it(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """The reply is committed and handed on while its voice is still on S2, so the bind
    to its turn waits behind S2 at the voice; the owner starts a new recording once S1
    has played. S2 is never voiced, the reply is settled as words with no .wav, and the
    turn that talked over it is told S1, as heard and interrupted, rather than the
    whole reply. Reddening values: S2 voiced after the owner began; the whole reply
    archived; the next request given the whole reply, or told S1 went unheard."""
    del data_dir
    hold: dict[str, asyncio.Event] = {"entered": asyncio.Event(), "release": asyncio.Event()}
    real = _StreamingTestTTS.process_frame

    async def process_frame(self: _StreamingTestTTS, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, LLMTextFrame) and frame.text.strip() == S2.strip():
            hold["entered"].set()
            await hold["release"].wait()
        await real(self, frame, direction)

    monkeypatch.setattr(_StreamingTestTTS, "process_frame", process_frame)
    turn = f"stream-{uuid.uuid4().hex}"
    later = f"later-{turn}"
    later_reply = "Thank you for telling me more."
    context: list[dict[str, Any]] = []
    voiced: list[str] = []

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="manual",
        )
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: bool(scene.voice) and _voice(scene).first_audio_at is not None,
            "S1 voiced", 10.0,
        )
        scene.gate.set()
        await scenario._until(hold["entered"].is_set, "S2 held at the voice", 10.0)  # pyright: ignore[reportPrivateUsage]
        await scenario._until(lambda: bool(_stored_assistant(turn)), "the reply committed", 10.0)  # pyright: ignore[reportPrivateUsage]
        await scenario._until(lambda: _played_ms() >= _spoken_ms(S1), "S1 played", 10.0)  # pyright: ignore[reportPrivateUsage]
        await asyncio.sleep(0.5)
        await scene.handler(
            scene.transport,
            {"type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16_000, "turn_id": later},
            "test-client",
        )
        await asyncio.sleep(0.5)
        hold["release"].set()
        await asyncio.sleep(0.5)
        pcm = base64.b64encode(b"\x10\x27\xf0\xd8" * 800).decode("ascii")
        for message in (
            {"type": "audio_turn", "phase": "chunk", "seq": 1, "rate": 16_000, "turn_id": later, "pcm": pcm},
            {"type": "audio_turn", "phase": "end", "seq": 2, "rate": 16_000, "turn_id": later},
        ):
            await scene.handler(scene.transport, message, "test-client")
        await scenario._until(lambda: len(scene.requests) >= 2, "the next request", 10.0)  # pyright: ignore[reportPrivateUsage]
        context.extend(scene.requests[1])
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: later_reply in _voice(scene).voiced, "the next reply voiced", 10.0,
        )
        await asyncio.sleep(0.5)
        voiced.extend(_voice(scene).voiced)

    _streaming_scene(
        monkeypatch, "ptt", script, words=[S1 + _S2_HEAD, _S2_REST], later_words=[later_reply],
        paced=True,
    )
    assert voiced == [S1, later_reply]
    whole = (S1 + S2).strip()
    said = [str(m.get("content")) for m in context if m.get("role") == "assistant"]
    noted = [str(m.get("content")) for m in context if m.get("role") == "system"]
    assert said == [f"{S1.strip()} [interrupted by user]"]
    assert not set(_CUT_OFF_NOTES) & set(noted)
    turns = _stored_assistant(turn)
    assert turns[0]["text"] == whole
    shown = [
        cast(Mapping[str, object], m) for m in scenario._recorded_assistant_transcripts()  # pyright: ignore[reportPrivateUsage]
    ]
    assert [m.get("text") for m in shown].count(whole) == 1
    store = MemoryStore()
    intake = store.voice_intake(turn, include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"
    [row] = _rows(store, "SELECT audio_path FROM turns WHERE id = ?", (turns[0]["id"],))
    assert row["audio_path"] is None


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_the_owner_talking_over_a_bound_streamed_reply_whose_voice_is_still_owed_stops_it(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """The voice, as Pipecat's does, sends control frames on ahead of the audio it still
    owes: the reply is committed and bound to its turn while S2 waits at the voice and
    the output has gone quiet; the owner starts a new recording then. S2 is never
    voiced. Reddening value: a streamed voice no longer counted once its turn is bound,
    so the recording talks over nothing and S2 plays over the owner."""
    del data_dir
    held = asyncio.Event()
    owed: list[tuple[Frame, FrameDirection]] = []
    real = _StreamingTestTTS.process_frame

    async def pay(voice: _StreamingTestTTS) -> None:
        await held.wait()
        while owed:
            frame, direction = owed.pop(0)
            await real(voice, frame, direction)

    async def process_frame(self: _StreamingTestTTS, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, InterruptionFrame):
            owed.clear()
        elif direction == DOWN and isinstance(frame, (LLMTextFrame, LLMFullResponseEndFrame)) and (
            owed or (isinstance(frame, LLMTextFrame) and frame.text.strip() == S2.strip())
        ):
            if not owed:
                asyncio.get_running_loop().create_task(pay(self))
            owed.append((frame, direction))
            return
        await real(self, frame, direction)

    monkeypatch.setattr(_StreamingTestTTS, "process_frame", process_frame)
    turn = f"stream-{uuid.uuid4().hex}"
    later = f"later-{turn}"
    voiced: list[str] = []

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="manual",
        )
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: bool(scene.voice) and _voice(scene).first_audio_at is not None,
            "S1 voiced", 10.0,
        )
        scene.gate.set()
        await scenario._until(lambda: bool(owed), "S2 owed at the voice", 10.0)  # pyright: ignore[reportPrivateUsage]
        await scenario._until(lambda: bool(_stored_assistant(turn)), "the reply committed", 10.0)  # pyright: ignore[reportPrivateUsage]
        await asyncio.sleep(0.3)
        await scene.handler(
            scene.transport,
            {"type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16_000, "turn_id": later},
            "test-client",
        )
        await asyncio.sleep(0.3)
        held.set()
        await asyncio.sleep(0.5)
        voiced.extend(_voice(scene).voiced)

    _streaming_scene(monkeypatch, "ptt", script, words=[S1 + _S2_HEAD, _S2_REST])
    assert voiced == [S1]
    turns = _stored_assistant(turn)
    assert turns[0]["text"] == (S1 + S2).strip()


_LATER_REPLY: Final = "Thank you for telling me more."
_CUT_OFF_NOTES: Final = (
    pipeline._UNHEARD_CUT_OFF_NOTE,  # pyright: ignore[reportPrivateUsage]
    pipeline._BARELY_HEARD_CUT_OFF_NOTE,  # pyright: ignore[reportPrivateUsage]
)


async def _talk_over(scene: _Scene, later: str, how: str) -> None:
    """The owner starts recording `later` over the reply: a new recording, or speech
    the page reports with its own count of the reply, which restarts at each segment."""
    message: dict[str, object] = (
        {"type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16_000, "turn_id": later}
        if how == "audio_turn"
        else {
            "type": "user_speaking", "active": True, "turn_id": later, "seq": 1,
            "reason": "onset", "client_heard_ms": 0,
        }
    )
    await scene.handler(scene.transport, message, "test-client")


async def _finish_recording(scene: _Scene, later: str, how: str) -> list[dict[str, Any]]:
    """The recording begun over the reply, finished; the request that answers it."""
    if how == "audio_turn":
        pcm = base64.b64encode(b"\x10\x27\xf0\xd8" * 800).decode("ascii")
        for message in (
            {"type": "audio_turn", "phase": "chunk", "seq": 1, "rate": 16_000, "turn_id": later, "pcm": pcm},
            {"type": "audio_turn", "phase": "end", "seq": 2, "rate": 16_000, "turn_id": later},
        ):
            await scene.handler(scene.transport, message, "test-client")
    else:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, later, capture_mode="hands_free",
        )
    await scenario._until(lambda: len(scene.requests) >= 2, "the next request", 10.0)  # pyright: ignore[reportPrivateUsage]
    return scene.requests[1]


def _told(request: list[dict[str, Any]], role: str) -> list[str]:
    return [str(m.get("content")) for m in request if m.get("role") == role]


#: Longer than Pipecat's output waits, with no audio, before it says the bot stopped.
_LONG_PAUSE_S: Final = 3.5


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("pause_s", [0.6, _LONG_PAUSE_S])
@pytest.mark.parametrize("how", ["audio_turn", "user_speaking"])
def test_talking_over_a_streamed_reply_between_its_segments_keeps_what_was_heard(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, how: str, pause_s: float,
) -> None:
    """S1 has played to its end and the model has not yet written S2 when the owner
    starts recording: the turn that talked over it is told S1, every word of it, as
    heard and interrupted, as a whole reply heard that long is, with no cut-off note;
    S2 is never voiced; S1 is stored as words with no voice kept and its intake
    settled. Reddening values: after a long pause the bot's time speaking and the
    page's count restarted, so S1 counts as unheard, is left out and the model is told
    to answer both as one; after a short one, words credited by time spent rather
    than by the audio played."""
    del data_dir
    turn = f"stream-{uuid.uuid4().hex}"
    later = f"later-{turn}"
    request: list[dict[str, Any]] = []
    voiced: list[str] = []

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="manual",
        )
        await scenario._until(lambda: _played_ms() >= _spoken_ms(S1), "S1 played", 10.0)  # pyright: ignore[reportPrivateUsage]
        await asyncio.sleep(pause_s)
        await _talk_over(scene, later, how)
        await asyncio.sleep(0.3)
        scene.gate.set()
        request.extend(await _finish_recording(scene, later, how))
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: _LATER_REPLY in _voice(scene).voiced, "the next reply voiced", 10.0,
        )
        voiced.extend(_voice(scene).voiced)

    _streaming_scene(
        monkeypatch, "ptt", script, words=[S1 + _S2_HEAD, _S2_REST],
        later_words=[_LATER_REPLY], paced=True,
    )
    assert voiced == [S1, _LATER_REPLY]
    assert _told(request, "assistant") == [f"{S1.strip()} [interrupted by user]"]
    assert not set(_CUT_OFF_NOTES) & set(_told(request, "system"))
    turns = _stored_assistant(turn)
    assert [(t["text"], t["interrupted_reason"]) for t in turns[:1]] == [(S1.strip(), "barge_in")]
    store = MemoryStore()
    [row] = _rows(store, "SELECT audio_path FROM turns WHERE id = ?", (turns[0]["id"],))
    assert row["audio_path"] is None
    intake = store.voice_intake(turn, include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_talking_over_a_streamed_reply_midway_through_a_later_segment_credits_each_in_order(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """S1 plays whole, the bot goes quiet for longer than its output waits before
    saying it stopped while the model writes, S2 starts, and the owner starts
    recording 1.5 s into it while the model still holds the rest of S3: the turn
    that talked over it is told S1 and the words of S2 played by then, in order, as
    interrupted. Reddening values: only S2's own play time counted, so the words
    credited are S1's first few, cut off as barely begun; S2 credited whole."""
    del data_dir
    turn = f"stream-{uuid.uuid4().hex}"
    later = f"later-{turn}"
    hold = asyncio.Event()
    request: list[dict[str, Any]] = []

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="manual",
        )
        await scenario._until(lambda: _played_ms() >= _spoken_ms(S1), "S1 played", 10.0)  # pyright: ignore[reportPrivateUsage]
        await asyncio.sleep(_LONG_PAUSE_S)
        scene.gate.set()
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: _played_ms() >= _spoken_ms(S1) + 1500, "S2 partly played", 10.0,
        )
        await _talk_over(scene, later, "audio_turn")
        await asyncio.sleep(0.3)
        hold.set()
        request.extend(await _finish_recording(scene, later, "audio_turn"))

    _streaming_scene(
        monkeypatch, "ptt", script,
        words=[S1 + _S2_HEAD, _S2_REST + " What", hold, S3.removeprefix(" What")],
        later_words=[_LATER_REPLY], paced=True,
    )
    [said] = _told(request, "assistant")
    assert said.endswith(" [interrupted by user]"), said
    heard = said.removesuffix(" [interrupted by user]")
    assert heard.startswith(f"{S1.strip()} "), said
    of_s2 = heard.removeprefix(f"{S1.strip()} ").split()
    assert 1 <= len(of_s2) < len(S2.split()), said
    assert of_s2 == S2.split()[: len(of_s2)]
    assert not set(_CUT_OFF_NOTES) & set(_told(request, "system"))
    turns = _stored_assistant(turn)
    assert [(t["text"], t["interrupted_reason"]) for t in turns[:1]] == [
        ((S1 + S2).strip(), "barge_in")
    ]


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_talking_over_a_streamed_reply_before_any_of_it_played_leaves_it_unheard(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """The owner starts recording after S1 is released but before any of its audio
    plays: the turn that talked over it is told it went unheard and never given its
    words. Reddening value: S1 credited as heard."""
    del data_dir
    held = asyncio.Event()
    entered = asyncio.Event()
    real = _StreamingTestTTS.process_frame

    async def process_frame(self: _StreamingTestTTS, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, LLMTextFrame) and frame.text == S1:
            entered.set()
            await held.wait()
        await real(self, frame, direction)

    monkeypatch.setattr(_StreamingTestTTS, "process_frame", process_frame)
    turn = f"stream-{uuid.uuid4().hex}"
    later = f"later-{turn}"
    request: list[dict[str, Any]] = []
    played: list[int] = []

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="manual",
        )
        await scenario._until(entered.is_set, "S1 at the voice", 10.0)  # pyright: ignore[reportPrivateUsage]
        await _talk_over(scene, later, "audio_turn")
        played.append(_played_ms())
        held.set()
        scene.gate.set()
        request.extend(await _finish_recording(scene, later, "audio_turn"))

    _streaming_scene(
        monkeypatch, "ptt", script, words=[S1 + _S2_HEAD, _S2_REST],
        later_words=[_LATER_REPLY], paced=True,
    )
    assert played == [0]
    assert pipeline._UNHEARD_CUT_OFF_NOTE in _told(request, "system")  # pyright: ignore[reportPrivateUsage]
    assert not any(S1.strip() in words for words in _told(request, "assistant"))


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_a_reply_cut_by_a_lost_connection_is_answered_again_whole(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """S1 is voiced and the connection drops, cancelling the pipeline, while the model
    still writes: what it released is not stored as the answer, no stream is left open,
    and the turn is still owed. The next connection answers it once, whole. Reddening
    values: S1 stored as the answer, marked `cancelled`; the turn taken for answered and
    never answered again; two assistant turns."""
    del data_dir
    monkeypatch.setattr(pipeline, "_REPLY_OBLIGATION_GRACE_S", 0.05)
    turn = f"stream-{uuid.uuid4().hex}"
    whole = (S1 + S2).strip()
    after_drop: dict[str, object] = {}

    async def drop(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="manual",
        )
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: bool(scene.voice) and _voice(scene).first_audio_at is not None,
            "S1 voiced", 10.0,
        )
        [worker] = scene.workers
        await worker.cancel()

    _streaming_scene(monkeypatch, "ptt", drop, words=[S1 + _S2_HEAD, _S2_REST])
    store = MemoryStore()
    intake = store.voice_intake(turn, include_pcm=False)
    assert intake is not None
    after_drop["turns"] = _stored_assistant(turn)
    after_drop["streams"] = _open_streams(store)
    after_drop["intake"] = intake.state

    async def reconnect(scene: _Scene) -> None:
        scene.gate.set()
        await scenario._until(lambda: bool(_stored_assistant(turn)), "the turn answered", 10.0)  # pyright: ignore[reportPrivateUsage]
        await asyncio.sleep(0.5)

    _streaming_scene(
        monkeypatch, "ptt", reconnect, words=[S1 + _S2_HEAD, _S2_REST],
        resume_session_id=intake.session_id,
    )
    assert after_drop == {"turns": [], "streams": 0, "intake": "transcribed"}
    turns = _stored_assistant(turn)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [(whole, None)]
    assert _open_streams(MemoryStore()) == 0
    shown = [
        cast(Mapping[str, object], m).get("text")
        for m in scenario._recorded_assistant_transcripts()  # pyright: ignore[reportPrivateUsage]
    ]
    assert shown == [whole]


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_a_reply_waits_for_an_owner_who_took_the_floor_before_its_first_sentence(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """Under `on`, the owner says they are speaking before the reply's first sentence,
    and the model writes the whole reply within the 1.2 s it takes to confirm them:
    nothing of it is voiced while they hold the floor; it waits, whole, and answers
    once they let it go. Reddening value: S1 and S2 voiced over the owner."""
    del data_dir
    turn = f"stream-{uuid.uuid4().hex}"
    seen: dict[str, list[str]] = {}

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="hands_free",
        )
        await scenario._until(lambda: bool(scene.requests), "the request", 10.0)  # pyright: ignore[reportPrivateUsage]
        await scene.handler(
            scene.transport,
            {"type": "user_speaking", "active": True, "turn_id": f"next-{turn}", "seq": 1, "reason": "onset"},
            "test-client",
        )
        assert scene.opening is not None
        scene.opening.set()
        scene.gate.set()
        await asyncio.sleep(1.0)
        seen["unconfirmed"] = list(_voice(scene).voiced) if scene.voice else []
        await scene.handler(
            scene.transport,
            {"type": "user_speaking", "active": True, "turn_id": f"next-{turn}", "seq": 2, "reason": "onset"},
            "test-client",
        )
        await asyncio.sleep(0.8)
        seen["confirmed"] = list(_voice(scene).voiced) if scene.voice else []
        await scene.handler(
            scene.transport,
            {"type": "user_speaking", "active": False, "turn_id": f"next-{turn}", "seq": 3, "reason": "cancelled"},
            "test-client",
        )
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: len(scenario._recorded_assistant_transcripts()) >= 1, "the reply shown", 10.0,  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.sleep(0.5)

    _streaming_scene(monkeypatch, "on", script, words=[S1 + _S2_HEAD, _S2_REST], hold_opening=True)
    assert seen["unconfirmed"] == []
    assert seen["confirmed"] == []
    turns = _stored_assistant(turn)
    assert [(t["text"], t["interrupted_reason"]) for t in turns] == [((S1 + S2).strip(), None)]
    assert "".join(_StreamingTestTTS.instances[0].voiced).strip() == (S1 + S2).strip()


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_an_owner_who_speaks_while_the_stream_is_reserved_is_never_talked_over(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """The owner says they are speaking while S1's reservation is in the store: it is
    cancelled there, and nothing of the reply is voiced over them. Reddening values:
    the reservation left to land; S1 voiced."""
    del data_dir
    entered, release = threading.Event(), threading.Event()
    cancels: list[threading.Event] = []
    real_reserve = MemoryStore.reserve_reply_stream

    def reserve(self: MemoryStore, *args: Any, **kwargs: Any) -> object:
        cancels.append(kwargs["cancelled"])
        entered.set()
        assert release.wait(10.0)
        return real_reserve(self, *args, **kwargs)

    monkeypatch.setattr(MemoryStore, "reserve_reply_stream", reserve)
    turn = f"stream-{uuid.uuid4().hex}"
    seen: dict[str, object] = {}

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="hands_free",
        )
        await scenario._until(entered.is_set, "the reservation under way", 10.0)  # pyright: ignore[reportPrivateUsage]
        await scene.handler(
            scene.transport,
            {"type": "user_speaking", "active": True, "turn_id": f"next-{turn}", "seq": 1, "reason": "onset"},
            "test-client",
        )
        seen["cancelled"] = cancels[0].is_set()
        release.set()
        await asyncio.sleep(1.0)
        seen["voiced"] = list(_voice(scene).voiced) if scene.voice else []
        scene.gate.set()
        await asyncio.sleep(0.5)

    _streaming_scene(monkeypatch, "on", script, words=[S1 + _S2_HEAD, _S2_REST])
    assert seen["cancelled"] is True
    assert seen["voiced"] == []


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_a_recording_of_unknown_capture_is_never_streamed_under_ptt(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """A recording whose capture the pipeline never heard (an outbox upload, an ingested
    stream) is not taken for push-to-talk: under `ptt` its reply is held whole.
    Reddening value: an unknown capture read as `manual` and streamed."""
    del data_dir
    heard_early: list[bool] = []
    turn = f"stream-{uuid.uuid4().hex}"

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(scene.handler, scene.transport, turn)  # pyright: ignore[reportPrivateUsage]
        await scenario._until(lambda: bool(scene.voice), "the voice built", 5.0)  # pyright: ignore[reportPrivateUsage]
        await scenario._until(lambda: bool(scene.requests), "the request", 10.0)  # pyright: ignore[reportPrivateUsage]
        await asyncio.sleep(1.0)
        heard_early.append(_voice(scene).first_audio_at is not None)
        scene.gate.set()
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: len(scenario._recorded_assistant_transcripts()) == 1, "the reply shown", 10.0,  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.sleep(0.3)

    _streaming_scene(monkeypatch, "ptt", script, words=[S1 + _S2_HEAD, _S2_REST])
    assert heard_early == [False]
    turns = _stored_assistant(turn)
    assert [t["text"] for t in turns] == [(S1 + S2).strip()]


def test_withdraw_locked_retries_after_transient_store_failure(tmp_path: Path) -> None:
    """An exhausted settlement keeps its reservation available for a later retry."""
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    user_turn_id, claim = _seed_voice_turn(store, session_id, "cid-withdraw-retry")
    publisher = pipeline.MemoryStoreReplyStreams(
        store,
        session_id=session_id,
        publisher_owner="pc-withdraw",
        target=lambda _start: pipeline.ReplyStreamTarget(
            client_turn_ids=("cid-withdraw-retry",),
            claim_token=claim,
            answers_turn_id=user_turn_id,
            covered_turn_ids=(user_turn_id,),
        ),
    )
    reserved = publisher.reserve(S1, "en", LLMFullResponseStartFrame(), threading.Event())
    assert reserved is not None

    calls = 0
    real_withdraw = publisher.withdraw

    def flaky_withdraw(stream: Any) -> bool:
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise sqlite3.OperationalError("database is locked")
        return real_withdraw(stream)

    publisher.withdraw = flaky_withdraw
    relay = pipeline.BotTextRelay(
        get_language=lambda: "en",
        may_stream=lambda: True,
        reply_streams=publisher,
    )
    handle = pipeline._ReplyStreamHandle(  # pyright: ignore[reportPrivateUsage]
        generation=1,
        execution_id="stream:pc-withdraw:1",
        opening=S1,
        requested_voice="en",
        stream=reserved,
    )
    relay._called_off = handle  # pyright: ignore[reportPrivateUsage]

    settled_first = asyncio.run(relay.called_off_reservation_settled(max_attempts=2))
    assert settled_first is False
    assert calls == 2
    assert relay._called_off is handle  # pyright: ignore[reportPrivateUsage]
    assert store.active_reply_streams(session_id), "second failed withdraw left row in store"

    settled_second = asyncio.run(relay.called_off_reservation_settled())
    assert settled_second is True
    assert calls == 3
    assert relay._called_off is None  # pyright: ignore[reportPrivateUsage]
    assert store.active_reply_streams(session_id) == []


@pytest.mark.parametrize(
    "mode", ["normal_handoff", "cut_handoff", "reply2_during_handoff", "cancel_teardown"]
)
def test_interruption_or_cancel_during_hand_on_preserves_reply1_and_reply2(
    monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    """Holding `_BindSynthesisTurnFrame` inside `_hand_on_stream` while an interruption
    arrives must finish Reply 1's transcript and `_reply_ended` without letting Reply 1's
    cleanup wipe Reply 2; a `CancelFrame` mid-handoff must stop the handoff task before
    teardown completes so no frames are emitted afterwards."""
    pushed: list[Frame] = []
    ended: list[tuple[int, bool]] = []
    bind_entered = asyncio.Event()
    release_bind = asyncio.Event()
    teardown_done = False
    after_teardown: list[Frame] = []

    class _StubPublisher:
        def reserve(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def append(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def renew(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def finalize(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def withdraw(self, *args: Any, **kwargs: Any) -> bool:
            return True

        def settle_as_words(
            self, turn: pipeline.PersistedVoiceTurn, execution_id: str
        ) -> pipeline.PersistedVoiceTurn:
            del execution_id
            return turn

    relay = pipeline.BotTextRelay(
        get_language=lambda: "en",
        may_stream=lambda: True,
        reply_streams=cast(Any, _StubPublisher()),
        reply_ended=lambda generation, handed_on: ended.append((generation, handed_on)),
    )

    async def capture_push(
        frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        del direction
        if isinstance(frame, pipeline._BindSynthesisTurnFrame) and not bind_entered.is_set():  # pyright: ignore[reportPrivateUsage]
            bind_entered.set()
            await release_bind.wait()
        if teardown_done:
            after_teardown.append(frame)
        pushed.append(frame)

    monkeypatch.setattr(relay, "push_frame", capture_push)

    async def scenario_run() -> None:
        nonlocal teardown_done
        finalizing: asyncio.Future[pipeline.PersistedVoiceTurn | None] = (
            asyncio.get_running_loop().create_future()
        )
        persisted = pipeline.PersistedVoiceTurn(
            id=71,
            session_id="s-handoff",
            expects_audio=False,
            text=(S1 + S2).strip(),
            language="en",
            audio_claim=None,
            synthesis_id="stream:pc:handoff-1",
        )
        finalizing.set_result(persisted)
        end_frame = LLMFullResponseEndFrame()
        end_frame.metadata[pipeline._REPLY_GENERATION] = 11  # pyright: ignore[reportPrivateUsage]
        handle = pipeline._ReplyStreamHandle(  # pyright: ignore[reportPrivateUsage]
            generation=11,
            execution_id="stream:pc:handoff-1",
            opening=S1,
            requested_voice="en",
            closed=True,
            committed=persisted,
            finalizing=finalizing,
            final_end=end_frame,
        )
        relay._stream = handle  # pyright: ignore[reportPrivateUsage]
        relay._committing = handle  # pyright: ignore[reportPrivateUsage]

        closing = relay._start_stream_close(  # pyright: ignore[reportPrivateUsage]
            handle, final_text=None, reason=None if mode == "normal_handoff" else "barge_in",
            end=end_frame, direction=DOWN,
        )
        starter = asyncio.create_task(relay._join_stream_close(closing))  # pyright: ignore[reportPrivateUsage]

        await asyncio.wait_for(bind_entered.wait(), timeout=5.0)
        if mode == "cancel_teardown":
            starter.cancel()
            with suppress(asyncio.CancelledError):
                await starter
            await relay._withdraw_stream()  # pyright: ignore[reportPrivateUsage]
            teardown_done = True
            release_bind.set()
            await asyncio.sleep(0.05)
            return

        # Simulate Pipecat cancelling the non-system task when the interruption arrives.
        starter.cancel()
        with suppress(asyncio.CancelledError):
            await starter
        if mode == "reply2_during_handoff":
            # Reply 2 starts while Reply 1's hand-on task is still held on bind.
            start2 = LLMFullResponseStartFrame()
            start2.metadata[pipeline._REPLY_GENERATION] = 12  # pyright: ignore[reportPrivateUsage]
            r2_task = asyncio.create_task(relay.process_frame(start2, DOWN))
            await asyncio.sleep(0.02)
            assert not r2_task.done(), "Reply 2 must wait for Reply 1's hand-on before starting"
            release_bind.set()
            await asyncio.wait_for(r2_task, timeout=5.0)
            await relay.process_frame(LLMTextFrame(text="Reply two survives."), DOWN)
            assert "".join(relay._parts) == "Reply two survives."  # pyright: ignore[reportPrivateUsage]
            return
        cut_task = asyncio.create_task(relay._cut_stream("barge_in", DOWN))  # pyright: ignore[reportPrivateUsage]
        await asyncio.sleep(0.02)
        # Release Reply 1's bind frame; cut_task must wait for hand-on to finish.
        release_bind.set()
        await asyncio.wait_for(cut_task, timeout=5.0)

        # Now Reply 2 arrives: its words must survive untouched.
        start2 = LLMFullResponseStartFrame()
        start2.metadata[pipeline._REPLY_GENERATION] = 12  # pyright: ignore[reportPrivateUsage]
        await relay.process_frame(start2, DOWN)
        await relay.process_frame(LLMTextFrame(text="Reply two survives."), DOWN)
        assert "".join(relay._parts) == "Reply two survives."  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scenario_run())
    if mode == "cancel_teardown":
        assert after_teardown == [], f"emitted frames after teardown: {after_teardown}"
    else:
        transcripts = [
            frame.message
            for frame in pushed
            if isinstance(frame, OutputTransportMessageUrgentFrame)
            and frame.message.get("type") == "transcript"
        ]
        assert len(transcripts) == 1
        assert transcripts[0]["text"] == (S1 + S2).strip()
        assert ended == [(11, True)]


def test_error_frame_during_final_commit_honors_pending_barge_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When an ErrorFrame meets a whole commit already in flight and a barge-in has been
    noted for that stream, the relay must still settle the reply as words and hand it on
    as barged in instead of leaving it whole."""
    from dataclasses import replace as dc_replace

    settled_calls: list[str] = []
    pushed: list[Frame] = []
    ended: list[tuple[int, bool]] = []

    class _StubPublisher:
        def reserve(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def append(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def renew(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def finalize(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def withdraw(self, *args: Any, **kwargs: Any) -> bool:
            return True

        def settle_as_words(
            self, turn: pipeline.PersistedVoiceTurn, execution_id: str
        ) -> pipeline.PersistedVoiceTurn:
            settled_calls.append(execution_id)
            return dc_replace(turn, expects_audio=False, audio_claim=None)

    relay = pipeline.BotTextRelay(
        get_language=lambda: "en",
        may_stream=lambda: True,
        reply_streams=cast(Any, _StubPublisher()),
        reply_ended=lambda generation, handed_on: ended.append((generation, handed_on)),
    )

    async def capture_push(
        frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        del direction
        pushed.append(frame)

    monkeypatch.setattr(relay, "push_frame", capture_push)

    async def scenario_run() -> None:
        finalizing: asyncio.Future[pipeline.PersistedVoiceTurn | None] = (
            asyncio.get_running_loop().create_future()
        )
        handle = pipeline._ReplyStreamHandle(  # pyright: ignore[reportPrivateUsage]
            generation=7,
            execution_id="stream:pc:err-barge",
            opening=S1,
            requested_voice="en",
            closed=True,
            finalizing=finalizing,
            final_end=LLMFullResponseEndFrame(),
        )
        relay._stream = handle  # pyright: ignore[reportPrivateUsage]
        relay._committing = handle  # pyright: ignore[reportPrivateUsage]

        end = LLMFullResponseEndFrame()
        relay._start_stream_close(  # pyright: ignore[reportPrivateUsage]
            handle, final_text=None, reason=None, end=end, direction=DOWN,
        )
        cut_task = asyncio.create_task(relay.process_frame(ErrorFrame(error="provider disconnected"), DOWN))
        await asyncio.sleep(0.02)
        relay.note_stream_barge_in()
        finalizing.set_result(
            pipeline.PersistedVoiceTurn(
                id=42,
                session_id="s-err-barge",
                expects_audio=True,
                text=(S1 + S2).strip(),
                language="en",
                audio_claim="claim-42",
                synthesis_id=handle.execution_id,
            )
        )
        await cut_task

    asyncio.run(scenario_run())
    assert settled_calls == ["stream:pc:err-barge"]
    binds = [
        frame for frame in pushed if isinstance(frame, pipeline._BindSynthesisTurnFrame)  # pyright: ignore[reportPrivateUsage]
    ]
    assert len(binds) == 1
    assert binds[0].interrupted_reason == "barge_in"
    assert ended == [(7, True)]


def test_interruption_joins_the_cut_started_by_the_next_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))
    bind_entered, release_bind = asyncio.Event(), asyncio.Event()

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        if isinstance(frame, pipeline._BindSynthesisTurnFrame) and not bind_entered.is_set():  # pyright: ignore[reportPrivateUsage]
            bind_entered.set()
            await release_bind.wait()
        if isinstance(frame, OutputTransportMessageUrgentFrame):
            rig.heard.frames.append((time.monotonic(), frame))

    monkeypatch.setattr(rig.relay, "push_frame", capture)
    monkeypatch.setattr(rig.relay, "_enable_direct_mode", True)

    async def drive() -> None:
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
        generation_two = {pipeline._REPLY_GENERATION: 2}  # pyright: ignore[reportPrivateUsage]
        second_start = asyncio.create_task(rig.relay.process_frame(_start(metadata=generation_two), DOWN))
        await asyncio.wait_for(bind_entered.wait(), timeout=5)
        second_start.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second_start
        interruption = asyncio.create_task(rig.relay.process_frame(InterruptionFrame(), DOWN))
        await asyncio.sleep(0)
        release_bind.set()
        await asyncio.wait_for(interruption, timeout=5)
        assert rig.seed is not None
        await asyncio.to_thread(rig.seed, "c-stream-2")
        await rig.relay.process_frame(_start(metadata=generation_two), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=_LATER_REPLY), DOWN)
        await rig.relay.process_frame(_end(generation_two), DOWN)

    asyncio.run(drive())
    assert [m["text"] for m in rig.heard.messages("transcript")] == [S1, _LATER_REPLY]
    assert ended == [(1, True), (2, True)]


@pytest.mark.parametrize("terminal", [EndFrame, CancelFrame])
def test_teardown_stops_handoff_while_an_interruption_waits_for_the_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: type[EndFrame] | type[CancelFrame],
) -> None:
    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))
    entered, release = _gate_finalize(rig)
    pushed: list[Frame] = []

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        pushed.append(frame)

    monkeypatch.setattr(rig.relay, "push_frame", capture)
    monkeypatch.setattr(rig.relay, "_enable_direct_mode", True)

    async def drive() -> None:
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
        ending = asyncio.create_task(rig.relay.process_frame(_end(), DOWN))
        try:
            await _until(entered.is_set, "the commit entered the store")
            cut = asyncio.create_task(rig.relay.process_frame(InterruptionFrame(), DOWN))
            await _until(lambda: any(isinstance(f, InterruptionFrame) for f in pushed), "interruption sent")
            stopping = asyncio.create_task(rig.relay.process_frame(terminal(), DOWN))
            await asyncio.sleep(0)
        finally:
            release.set()
        await asyncio.wait_for(asyncio.gather(ending, cut, stopping), timeout=5)
        assert any(isinstance(f, terminal) for f in pushed)

    asyncio.run(drive())
    assert [
        f for f in pushed
        if isinstance(f, (pipeline._BindSynthesisTurnFrame, LLMFullResponseEndFrame))  # pyright: ignore[reportPrivateUsage]
        or (isinstance(f, OutputTransportMessageUrgentFrame) and f.message.get("type") == "transcript")
    ] == []
    assert ended == [(1, False)]
    assert len(_assistant_turns(rig.store, rig.session_id)) == 1
    assert _open_streams(rig.store) == 0


def test_error_and_model_end_report_one_delivered_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))
    entered, release = _gate_finalize(rig, reason="error")

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        pass

    monkeypatch.setattr(rig.relay, "push_frame", capture)

    async def drive() -> None:
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
        error = asyncio.create_task(rig.relay.process_frame(ErrorFrame(error="provider disconnected"), DOWN))
        try:
            await _until(entered.is_set, "the cut is committing")
            ending = asyncio.create_task(rig.relay.process_frame(_end(), DOWN))
            await asyncio.sleep(0)
        finally:
            release.set()
        await asyncio.wait_for(asyncio.gather(error, ending), timeout=5)

    asyncio.run(drive())
    assert ended == [(1, True)]


def test_cancelling_the_end_waiter_after_delivery_does_not_report_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))
    waiter: asyncio.Task[None] | None = None
    sent: list[LLMFullResponseEndFrame] = []

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        if isinstance(frame, LLMFullResponseEndFrame):
            sent.append(frame)
            assert waiter is not None
            waiter.cancel()

    monkeypatch.setattr(rig.relay, "push_frame", capture)

    async def drive() -> None:
        nonlocal waiter
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
        waiter = asyncio.create_task(rig.relay.process_frame(_end(), DOWN))
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiter, timeout=5)

    asyncio.run(drive())
    assert len(sent) == 1
    assert ended == [(1, True)]


@pytest.mark.parametrize("failure_kind", ["sqlite_error", "lost_lease_interrupted"])
def test_tail_append_failure_closes_stream_clears_reservation_and_reports_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_kind: str,
) -> None:
    """A SQLite error during the final tail append, or an interruption during lost-lease
    cleanup of that tail, must still close the stream, leave no open reservation, emit
    a skip_tts end frame, and invoke `_reply_ended(1, False)` exactly once."""
    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))
    pushed: list[Frame] = []
    cancel_pushed = asyncio.Event()
    release_cancel = asyncio.Event()

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        del direction
        if (
            failure_kind == "lost_lease_interrupted"
            and isinstance(frame, pipeline._CancelSynthesisFrame)  # pyright: ignore[reportPrivateUsage]
            and not cancel_pushed.is_set()
        ):
            cancel_pushed.set()
            await release_cancel.wait()
        pushed.append(frame)

    monkeypatch.setattr(rig.relay, "push_frame", capture)

    def broken_append(
        self: pipeline.MemoryStoreReplyStreams, stream: Any, text: str
    ) -> Any:
        del self, stream, text
        if failure_kind == "sqlite_error":
            raise sqlite3.OperationalError("database is locked")
        return None

    monkeypatch.setattr(pipeline.MemoryStoreReplyStreams, "append", broken_append)

    async def drive() -> None:
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
        if failure_kind == "sqlite_error":
            await rig.relay.process_frame(_end(), DOWN)
        else:
            end_task = asyncio.create_task(rig.relay.process_frame(_end(), DOWN))
            await _until(cancel_pushed.is_set, "lost-lease cancel pushed")
            end_task.cancel()
            with suppress(asyncio.CancelledError):
                await end_task
            cut_task = asyncio.create_task(rig.relay._cut_stream("interrupted", DOWN))  # pyright: ignore[reportPrivateUsage]
            await asyncio.sleep(0.02)
            release_cancel.set()
            await asyncio.wait_for(cut_task, timeout=5)

    asyncio.run(drive())
    assert ended == [(1, False)]
    end_frames = [frame for frame in pushed if isinstance(frame, LLMFullResponseEndFrame)]
    assert len(end_frames) == 1
    assert end_frames[0].skip_tts is True
    if failure_kind == "sqlite_error":
        assert rig.store.active_reply_streams(rig.session_id) == []


def test_cancelling_called_off_withdrawal_waiter_still_reports_generation_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Reply 2's start cuts a called-off opening and an interruption cancels that
    waiter while withdrawal runs in the store, withdrawal must still complete and
    `_reply_ended(1, False)` must fire once."""
    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))
    entered_withdraw, release_withdraw = threading.Event(), threading.Event()
    real_withdraw = pipeline.MemoryStoreReplyStreams.withdraw

    def gated_withdraw(self: pipeline.MemoryStoreReplyStreams, stream: Any) -> bool:
        entered_withdraw.set()
        assert release_withdraw.wait(10.0)
        return real_withdraw(self, stream)

    monkeypatch.setattr(pipeline.MemoryStoreReplyStreams, "withdraw", gated_withdraw)

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        del frame, direction

    monkeypatch.setattr(rig.relay, "push_frame", capture)

    async def drive() -> None:
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
        stream = rig.relay._stream  # pyright: ignore[reportPrivateUsage]
        assert stream is not None
        stream.cancelled.set()
        start2 = _start(metadata={pipeline._REPLY_GENERATION: 2})  # pyright: ignore[reportPrivateUsage]
        start2_task = asyncio.create_task(rig.relay.process_frame(start2, DOWN))
        try:
            await _until(entered_withdraw.is_set, "called-off withdrawal entered")
            start2_task.cancel()
            with suppress(asyncio.CancelledError):
                await start2_task
            cut_task = asyncio.create_task(rig.relay._cut_stream("interrupted", DOWN))  # pyright: ignore[reportPrivateUsage]
            await asyncio.sleep(0.02)
            release_withdraw.set()
            await asyncio.wait_for(cut_task, timeout=5)
        finally:
            release_withdraw.set()

    asyncio.run(drive())
    assert rig.store.active_reply_streams(rig.session_id) == []
    assert ended == [(1, False)]


def test_late_model_end_after_teardown_reports_undelivered_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A late `LLMFullResponseEndFrame` arriving after `EndFrame` teardown must emit no
    transcript and report `_reply_ended(1, False)`, never `True`."""
    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))
    pushed: list[Frame] = []

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        del direction
        pushed.append(frame)

    monkeypatch.setattr(rig.relay, "push_frame", capture)

    async def drive() -> None:
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text="Unfinished opening"), DOWN)
        await rig.relay.process_frame(EndFrame(), DOWN)
        await rig.relay.process_frame(_end(), DOWN)
        await rig.relay.process_frame(_end(), DOWN)

    asyncio.run(drive())
    transcripts = [
        frame
        for frame in pushed
        if isinstance(frame, OutputTransportMessageUrgentFrame)
        and frame.message.get("type") == "transcript"
    ]
    assert transcripts == []
    assert ended == [(1, False)]


def test_error_frame_during_tail_append_records_error_reason_and_discards_partial_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When an ErrorFrame arrives while the final tail append is in progress and suppresses
    voicing S2, the stored turn must carry `interrupted_reason='error'` and no truncated
    one-sentence WAV may be archived."""
    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))
    entered_append, release_append = threading.Event(), threading.Event()
    real_append = pipeline.MemoryStoreReplyStreams.append

    def gated_append(self: pipeline.MemoryStoreReplyStreams, stream: Any, text: str) -> Any:
        entered_append.set()
        assert release_append.wait(10.0)
        return real_append(self, stream, text)

    monkeypatch.setattr(pipeline.MemoryStoreReplyStreams, "append", gated_append)

    async def drive(worker: PipelineWorker) -> None:
        try:
            await worker.queue_frames(
                [_start(), LLMTextFrame(text=S1 + _S2_HEAD), LLMTextFrame(text=_S2_REST), _end()]
            )
            await _until(entered_append.is_set, "tail append entered")
            await worker.queue_frame(
                ErrorFrame(error="provider disconnected"), FrameDirection.UPSTREAM
            )
            await _until(
                lambda: (s := rig.relay._closing_stream) is not None and s.cut_reason == "error",  # pyright: ignore[reportPrivateUsage]
                "relay recorded error cut",
            )
        finally:
            release_append.set()
        await _until(lambda: bool(ended), "stream end reported")
        await asyncio.sleep(0.1)

    asyncio.run(_run(_processors(rig), drive))
    turns = _assistant_turns(rig.store, rig.session_id)
    assert len(turns) == 1
    assert turns[0]["interrupted_reason"] == "error"
    assert rig.voice.voiced == [S1]
    assert rig.archived == []


def test_tail_append_sqlite_lock_retries_withdrawal_so_reaper_never_publishes_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a real SQLite writer lock causes both the tail append and the first withdrawal
    attempt to fail, the relay must retain the reservation for retry so unlocking + EndFrame
    removes it and lease expiry never publishes the undelivered opening."""
    from collections.abc import Generator
    from contextlib import contextmanager

    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))
    pushed: list[Frame] = []

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        del direction
        pushed.append(frame)

    monkeypatch.setattr(rig.relay, "push_frame", capture)
    db_path = rig.store.db_path
    real_connect = rig.store._connect  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def short_timeout_connect() -> Generator[sqlite3.Connection]:
        with real_connect() as conn:
            conn.execute("PRAGMA busy_timeout = 50")
            yield conn

    monkeypatch.setattr(rig.store, "_connect", short_timeout_connect)

    async def drive() -> None:
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
        blocker = sqlite3.connect(db_path, isolation_level=None)
        try:
            blocker.execute("BEGIN IMMEDIATE")
            await rig.relay.process_frame(_end(), DOWN)
            assert ended == [(1, False)]
        finally:
            blocker.execute("ROLLBACK")
            blocker.close()
        await rig.relay.process_frame(EndFrame(), DOWN)

    asyncio.run(drive())
    assert ended == [(1, False)]
    assert rig.store.active_reply_streams(rig.session_id) == []
    promoted = rig.store.reap_dead_reply_streams(
        now=time.time() + 60.0, queue_display=False,
    )
    assert promoted == []
    assert _assistant_turns(rig.store, rig.session_id) == []


def test_lock_held_past_end_frame_retries_still_withdraws_after_unlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a SQLite writer lock outlasts all inline teardown retries during `EndFrame`,
    an orphan withdrawal owner must keep retrying after unlock so lease expiry never
    publishes the undelivered opening."""
    from collections.abc import Generator
    from contextlib import contextmanager

    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        del frame, direction

    monkeypatch.setattr(rig.relay, "push_frame", capture)
    db_path = rig.store.db_path
    real_connect = rig.store._connect  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def short_timeout_connect() -> Generator[sqlite3.Connection]:
        with real_connect() as conn:
            conn.execute("PRAGMA busy_timeout = 50")
            yield conn

    monkeypatch.setattr(rig.store, "_connect", short_timeout_connect)

    async def drive() -> None:
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
        blocker = sqlite3.connect(db_path, isolation_level=None)
        try:
            blocker.execute("BEGIN IMMEDIATE")
            await rig.relay.process_frame(_end(), DOWN)
            assert ended == [(1, False)]
            # Hold the lock all the way through EndFrame's inline retry budget.
            await rig.relay.process_frame(EndFrame(), DOWN)
        finally:
            blocker.execute("ROLLBACK")
            blocker.close()
        await _until(
            lambda: rig.store.active_reply_streams(rig.session_id) == [],
            "orphan withdrawal cleared reservation after unlock",
            within_s=5.0,
        )

    asyncio.run(drive())
    promoted = rig.store.reap_dead_reply_streams(
        now=time.time() + 60.0, queue_display=False,
    )
    assert promoted == []
    assert _assistant_turns(rig.store, rig.session_id) == []


def test_bot_text_relay_cleanup_joins_retry_task_and_transfers_pending_withdrawal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling `BotTextRelay.cleanup()` without a terminal frame must stop and join the
    relay's retry task before returning while transferring any still-locked withdrawal
    so unlocking still deletes the reservation."""
    from collections.abc import Generator
    from contextlib import contextmanager

    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        del frame, direction

    monkeypatch.setattr(rig.relay, "push_frame", capture)
    db_path = rig.store.db_path
    real_connect = rig.store._connect  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def short_timeout_connect() -> Generator[sqlite3.Connection]:
        with real_connect() as conn:
            conn.execute("PRAGMA busy_timeout = 50")
            yield conn

    monkeypatch.setattr(rig.store, "_connect", short_timeout_connect)

    async def drive() -> None:
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
        blocker = sqlite3.connect(db_path, isolation_level=None)
        try:
            blocker.execute("BEGIN IMMEDIATE")
            await rig.relay.process_frame(_end(), DOWN)
            retry_task = rig.relay._withdraw_retry_task  # pyright: ignore[reportPrivateUsage]
            assert retry_task is not None
            assert not retry_task.done()
            await rig.relay.cleanup()
            assert retry_task.done()
            assert rig.relay._withdraw_retry_task is None  # pyright: ignore[reportPrivateUsage]
        finally:
            blocker.execute("ROLLBACK")
            blocker.close()
        await _until(
            lambda: rig.store.active_reply_streams(rig.session_id) == [],
            "transferred withdrawal cleared reservation after cleanup",
            within_s=5.0,
        )

    asyncio.run(drive())
    promoted = rig.store.reap_dead_reply_streams(
        now=time.time() + 60.0, queue_display=False,
    )
    assert promoted == []
    assert _assistant_turns(rig.store, rig.session_id) == []


def test_reaper_honors_pending_withdrawal_when_lock_outlasts_lease_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a SQLite writer lock outlasts both `EndFrame` retries and the stream lease,
    and the reaper acquires the writer lock first right after unlock, the reaper must
    delete the pending withdrawal instead of publishing S1 as an assistant turn."""
    from collections.abc import Generator
    from contextlib import contextmanager
    from dataclasses import replace as dc_replace

    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        del frame, direction

    monkeypatch.setattr(rig.relay, "push_frame", capture)
    db_path = rig.store.db_path
    real_connect = rig.store._connect  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def short_timeout_connect() -> Generator[sqlite3.Connection]:
        with real_connect() as conn:
            conn.execute("PRAGMA busy_timeout = 50")
            yield conn

    monkeypatch.setattr(rig.store, "_connect", short_timeout_connect)
    import threading

    blocker = sqlite3.connect(db_path, isolation_level=None)
    reaper_done = threading.Event()
    real_withdraw_active_sync = pipeline._withdraw_active_sync  # pyright: ignore[reportPrivateUsage]

    def gated_withdraw_active_sync(
        withdraw: Callable[[], bool], *, pc_id: str
    ) -> bool:
        reaper_done.wait(timeout=5.0)
        return real_withdraw_active_sync(withdraw, pc_id=pc_id)

    monkeypatch.setattr(pipeline, "_withdraw_active_sync", gated_withdraw_active_sync)

    async def drive() -> None:
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
        stream = rig.relay._stream  # pyright: ignore[reportPrivateUsage]
        assert stream is not None
        assert stream.stream is not None
        stream.stream = dc_replace(stream.stream, lease_expires_at=time.time() - 5.0)
        blocker.execute("BEGIN IMMEDIATE")
        await rig.relay.process_frame(_end(), DOWN)
        await rig.relay.process_frame(EndFrame(), DOWN)

    try:
        asyncio.run(drive())
        assert len(rig.store.active_reply_streams(rig.session_id)) == 1
        blocker.execute("ROLLBACK")
        blocker.close()
        promoted = rig.store.reap_dead_reply_streams(
            now=time.time() + 60.0, queue_display=False,
        )
    finally:
        reaper_done.set()
        with suppress(sqlite3.Error):
            blocker.execute("ROLLBACK")
        with suppress(sqlite3.Error):
            blocker.close()

    assert promoted == []
    assert rig.store.active_reply_streams(rig.session_id) == []
    assert _assistant_turns(rig.store, rig.session_id) == []


def test_orphan_withdrawal_does_not_retain_closed_event_loop(tmp_path: Path) -> None:
    """An orphan withdrawal still retrying under a SQLite lock must hold zero strong
    references to the closed event loop (even when the publisher's callbacks close over
    that loop), so the loop is garbage-collected immediately and the reservation is still
    withdrawn once the lock releases."""
    import gc
    import weakref
    from collections.abc import Generator
    from contextlib import contextmanager

    store = MemoryStore(tmp_path)
    db_path = store.db_path
    blocker = sqlite3.connect(db_path, isolation_level=None)
    session_id = ""

    def run_on_ephemeral_loop() -> weakref.ref[asyncio.AbstractEventLoop]:
        nonlocal session_id
        rig = _rig(tmp_path)
        session_id = rig.session_id
        loop = asyncio.new_event_loop()
        loop_ref = weakref.ref(loop)

        async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
            del frame, direction

        rig.relay.push_frame = capture
        real_connect = rig.store._connect  # pyright: ignore[reportPrivateUsage]

        @contextmanager
        def short_timeout_connect() -> Generator[sqlite3.Connection]:
            with real_connect() as conn:
                conn.execute("PRAGMA busy_timeout = 50")
                yield conn

        rig.store._connect = short_timeout_connect  # type: ignore[method-assign]
        publisher = rig.relay._reply_streams  # pyright: ignore[reportPrivateUsage]
        assert isinstance(publisher, pipeline.MemoryStoreReplyStreams)
        # Mirror run_bot, where the publisher's committed callback closes over the loop.
        publisher._committed = lambda *_args, _loop=loop: None  # type: ignore[assignment]

        async def drive() -> None:
            await rig.relay.process_frame(_start(), DOWN)
            await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
            blocker.execute("BEGIN IMMEDIATE")
            await rig.relay.process_frame(_end(), DOWN)
            await rig.relay.process_frame(EndFrame(), DOWN)

        try:
            loop.run_until_complete(drive())
        finally:
            loop.close()
        return loop_ref

    try:
        loop_ref = run_on_ephemeral_loop()
        gc.collect()
        gc.collect()
        assert loop_ref() is None, "closed event loop was retained by orphan withdrawal"
    finally:
        with suppress(sqlite3.Error):
            blocker.execute("ROLLBACK")
        with suppress(sqlite3.Error):
            blocker.close()

    deadline = time.monotonic() + 5.0
    while store.active_reply_streams(session_id) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert store.active_reply_streams(session_id) == []
    assert _assistant_turns(store, session_id) == []


def test_orphan_withdrawer_does_not_drop_entries_above_64() -> None:
    """Queueing more than 64 locked orphan withdrawals must preserve every entry
    until it commits instead of evicting the oldest pending withdrawal."""
    import threading

    withdrawer = pipeline._OrphanStreamWithdrawer()  # pyright: ignore[reportPrivateUsage]
    unlocked = threading.Event()
    completed: set[str] = set()
    completed_lock = threading.Lock()

    def _make_withdraw(sid: str) -> Callable[[], bool]:
        def _run() -> bool:
            if not unlocked.is_set():
                raise sqlite3.OperationalError("database is locked")
            with completed_lock:
                completed.add(sid)
            return True

        return _run

    total = 70
    for idx in range(total):
        withdrawer.enqueue(f"stream-{idx}", _make_withdraw(f"stream-{idx}"), pc_id="pc-test")

    unlocked.set()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        with completed_lock:
            if len(completed) == total:
                break
        time.sleep(0.02)

    assert completed == {f"stream-{idx}" for idx in range(total)}


def test_enospc_during_orphan_handoff_still_enqueues_and_withdraws_after_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If creating the pending-withdrawal marker fails with ENOSPC during teardown,
    the stream handle must not be dropped without enqueuing; once space returns and
    the SQLite lock releases, the reservation must still be withdrawn."""
    import errno
    from collections.abc import Generator
    from contextlib import contextmanager

    rig = _rig(tmp_path)

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        del frame, direction

    monkeypatch.setattr(rig.relay, "push_frame", capture)
    db_path = rig.store.db_path
    real_connect = rig.store._connect  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def short_timeout_connect() -> Generator[sqlite3.Connection]:
        with real_connect() as conn:
            conn.execute("PRAGMA busy_timeout = 50")
            yield conn

    monkeypatch.setattr(rig.store, "_connect", short_timeout_connect)

    disk_full = True
    real_note = rig.store.note_pending_reply_stream_withdrawal

    def flaky_note(
        stream_id: str,
        *,
        publisher_owner: str,
        lease_epoch: int,
        owner_generation: str,
    ) -> None:
        if disk_full:
            raise OSError(errno.ENOSPC, "No space left on device")
        real_note(
            stream_id,
            publisher_owner=publisher_owner,
            lease_epoch=lease_epoch,
            owner_generation=owner_generation,
        )

    monkeypatch.setattr(rig.store, "note_pending_reply_stream_withdrawal", flaky_note)
    blocker = sqlite3.connect(db_path, isolation_level=None)

    async def drive() -> None:
        await rig.relay.process_frame(_start(), DOWN)
        await rig.relay.process_frame(LLMTextFrame(text=S1 + _S2_HEAD), DOWN)
        blocker.execute("BEGIN IMMEDIATE")
        await rig.relay.process_frame(_end(), DOWN)
        await rig.relay.process_frame(EndFrame(), DOWN)

    try:
        asyncio.run(drive())
    finally:
        disk_full = False
        with suppress(sqlite3.Error):
            blocker.execute("ROLLBACK")
        with suppress(sqlite3.Error):
            blocker.close()

    deadline = time.monotonic() + 5.0
    while rig.store.active_reply_streams(rig.session_id) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert rig.store.active_reply_streams(rig.session_id) == []
    promoted = rig.store.reap_dead_reply_streams(now=time.time() + 60.0, queue_display=False)
    assert promoted == []
    assert _assistant_turns(rig.store, rig.session_id) == []


def _real_capture_v62_begin_frame(
    variant: str,
    *,
    turn_id: str,
    session_id: str,
) -> dict[str, object]:
    """Produce a real audio_turn begin frame from capture-v62/capture-runtime.js + ordered-dispatch.js."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    repo_root = Path(__file__).resolve().parents[3]
    script = """
import {CaptureRuntime} from "./src/therapy/server/static/capture-v62/capture-runtime.js";
import {OrderedDispatch} from "./src/therapy/server/static/capture-v62/ordered-dispatch.js";

const [variant, turnId, sessionId] = process.argv.slice(1);
const pcm = Int16Array.from([300, -300, 600, -600]);
const makePeer = (lease) => {
  const sent = [];
  return {
    lease, owner: "owner-1", session: sessionId, sent,
    channel: {readyState: "open", bufferedAmount: 0, send(text) { sent.push(JSON.parse(text)); }},
  };
};

if (variant === "ptt_live" || variant === "hands_free_live" || variant === "ptt_replayed") {
  const runtime = new CaptureRuntime({
    store: {
      ready: Promise.resolve(false),
      storageState: "never-opened",
      subscribe: () => () => {},
      wasDiscarded: () => false,
      hasResendableRecovery: () => false,
      markRecoveryEnd: () => {},
      markMemoryPublicationAttempted: () => {},
      settleMemoryPublication: () => {},
    },
    legacy: Promise.resolve([]),
    route: () => ({owner: "owner-1", session: sessionId, persona: "luna", accountId: null}),
    onEffect: () => {},
  });
  class StubWorker extends EventTarget {
    commands = [];
    postMessage(msg) { this.commands.push(msg); }
    terminate() {}
    emit(effect) { this.dispatchEvent(new MessageEvent("message", {data: {type: "effect", effect}})); }
  }
  await runtime.ready;
  const worker = new StubWorker();
  const graph = runtime.graph({
    worker,
    admit: async () => true,
    requestFrame: cb => cb(performance.now()),
    createProcessor: () => null,
    acquireClock: () => ({promise: new Promise(() => {}), release() {}}),
  });
  worker.emit({type: "ready", host: "stub"});
  const peer1 = makePeer("lease-1");
  runtime.setPeer(peer1);
  const armMode = variant === "hands_free_live" ? "auto" : "manual";
  const promoteMode = variant === "hands_free_live" ? "hands-free" : "hold";
  const nowUs = (performance.timeOrigin + performance.now()) * 1000;
  graph.input({type: "arm", id: turnId, mode: armMode, pressUs: nowUs, deliveredUs: nowUs});
  graph.input({type: "promote", id: turnId, mode: promoteMode});
  for (let i = 0; i < 10 && !peer1.sent.some(m => m.phase === "begin"); i++) {
    await new Promise(resolve => setTimeout(resolve, 5));
  }
  let begin = peer1.sent.find(m => m.phase === "begin");
  if (variant === "ptt_replayed") {
    graph.input({type: "release", id: turnId, atUs: nowUs + 200_000});
    const revision = worker.commands.at(-1)?.revision ?? 0;
    worker.emit({
      type: "publication", id: turnId, owner: "owner-1", session: sessionId,
      persona: "luna", accountId: null, revision, rate: 16000, pcm,
    });
    for (let i = 0; i < 20 && !peer1.sent.some(m => m.phase === "end"); i++) {
      await new Promise(resolve => setTimeout(resolve, 5));
    }
    const peer2 = makePeer("lease-2");
    runtime.setPeer(peer2);
    for (let i = 0; i < 10 && !peer2.sent.some(m => m.phase === "begin"); i++) {
      await new Promise(resolve => setTimeout(resolve, 5));
    }
    begin = peer2.sent.find(m => m.phase === "begin");
  }
  runtime.close();
  process.stdout.write(JSON.stringify(begin));
} else if (variant === "legacy_omitted") {
  const dispatch = new OrderedDispatch();
  const peer = makePeer("lease-legacy");
  dispatch.join({v62: [], legacy: []});
  dispatch.setPeer(peer);
  dispatch.reserve({id: turnId, owner: "owner-1", session: sessionId});
  process.stdout.write(JSON.stringify(peer.sent.find(m => m.phase === "begin")));
} else {
  throw new Error(`unknown variant: ${variant}`);
}
"""
    result = subprocess.run(
        [node, "--input-type=module", "-e", script, variant, turn_id, session_id],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return cast(dict[str, object], json.loads(result.stdout))


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize(
    ("variant", "early", "selected"),
    [
        ("ptt_live", True, False),
        ("ptt_replayed", True, False),
        ("hands_free_live", False, False),
        ("hands_free_live", True, True),
        ("legacy_omitted", False, False),
        ("legacy_omitted", False, True),
    ],
)
def test_capture_v62_wire_begin_drives_ptt_reply_streaming_in_running_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    variant: str,
    early: bool,
    selected: bool,
) -> None:
    """Exercise the capture-v62 wire payload, including an opted-in owner's legacy client."""
    del data_dir
    monkeypatch.setenv("THERAPY_HANDS_FREE_STREAMING_ACCOUNTS", "acct_owner" if selected else "acct_other")
    def owner(_root: Path) -> str:
        return "acct_owner"

    monkeypatch.setattr("therapy.lifecycle.account_for_root", owner)
    store = MemoryStore()
    session_id = store.create_session()
    turn = f"v62-{variant}-{uuid.uuid4().hex}"
    begin = _real_capture_v62_begin_frame(variant, turn_id=turn, session_id=session_id)
    pcm_b64 = base64.b64encode(b"\x10\x27\xf0\xd8" * 800).decode("ascii")
    heard_early: list[bool] = []

    async def script(scene: _Scene) -> None:
        await scene.handler(scene.transport, begin, "test-client")
        await scene.handler(
            scene.transport,
            {"type": "audio_turn", "phase": "chunk", "seq": 1, "rate": 16_000, "turn_id": turn, "pcm": pcm_b64},
            "test-client",
        )
        await scene.handler(
            scene.transport,
            {"type": "audio_turn", "phase": "end", "seq": 2, "rate": 16_000, "turn_id": turn},
            "test-client",
        )
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: bool(scene.voice) and len(scene.requests) >= 1, "the reply started", 10.0,
        )
        if early:
            try:
                await scenario._until(  # pyright: ignore[reportPrivateUsage]
                    lambda: _voice(scene).first_audio_at is not None, "S1 voiced early", 5.0,
                )
            except AssertionError:
                pass
        else:
            await asyncio.sleep(1.0)
        heard_early.append(_voice(scene).first_audio_at is not None)
        scene.gate.set()
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: len(scenario._recorded_assistant_transcripts()) == 1, "the reply shown", 10.0,  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.sleep(0.3)

    _streaming_scene(
        monkeypatch,
        "ptt",
        script,
        words=[S1 + _S2_HEAD, _S2_REST],
        resume_session_id=session_id,
    )
    assert heard_early == [early], (variant, begin, heard_early)


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize(
    ("variant", "second_mode", "early"),
    [
        ("ptt_live", "hands_free", True),
        ("hands_free_live", "manual", False),
    ],
)
def test_capture_v62_http_upload_race_still_records_capture_mode_from_begin(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    variant: str,
    second_mode: str,
    early: bool,
) -> None:
    """When HTTP POST /voice-turns/{id} stores voice_intake just before capture-v62's DC
    begin arrives, the server still remembers capture_mode from the valid begin frame
    (and does not let a later duplicate begin overwrite it)."""
    del data_dir
    store = MemoryStore()
    session_id = store.create_session()
    turn = f"v62-race-{variant}-{uuid.uuid4().hex}"
    begin = _real_capture_v62_begin_frame(variant, turn_id=turn, session_id=session_id)
    pcm = b"\x10\x27\xf0\xd8" * 800
    heard_early: list[bool] = []

    async def script(scene: _Scene) -> None:
        # HTTP POST wins the race to SQLite before DC begin reaches the pipeline.
        store.accept_voice_intake(session_id, turn, pcm, 16_000)
        await scene.handler(scene.transport, begin, "test-client")
        # A duplicate begin with a different capture_mode must not overwrite the first.
        await scene.handler(
            scene.transport,
            {**begin, "capture_mode": second_mode},
            "test-client",
        )
        await scene.handler(
            scene.transport,
            {"type": "audio_turn", "phase": "end", "seq": 1, "rate": 16_000, "turn_id": turn, "posted": True},
            "test-client",
        )
        pipeline.wake_voice_intake_owner(session_id)
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: bool(scene.voice) and len(scene.requests) >= 1, "the reply started", 10.0,
        )
        if early:
            try:
                await scenario._until(  # pyright: ignore[reportPrivateUsage]
                    lambda: _voice(scene).first_audio_at is not None, "S1 voiced early", 5.0,
                )
            except AssertionError:
                pass
        else:
            await asyncio.sleep(1.0)
        heard_early.append(_voice(scene).first_audio_at is not None)
        scene.gate.set()
        await scenario._until(  # pyright: ignore[reportPrivateUsage]
            lambda: len(scenario._recorded_assistant_transcripts()) == 1, "the reply shown", 10.0,  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.sleep(0.3)

    _streaming_scene(
        monkeypatch,
        "ptt",
        script,
        words=[S1 + _S2_HEAD, _S2_REST],
        resume_session_id=session_id,
    )
    assert heard_early == [early], (variant, begin, heard_early)


def test_natural_voice_groups_keep_a_short_streamed_reply_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    voice = _real_voice(monkeypatch, tmp_path, "elevenlabs")
    rig = _rig(tmp_path, relay_options={"speech_boundary": voice.service.speech_boundary})
    parts = [
        "I see.", " You were still trying to make sense of a long day when the call came,",
        " and the conversation carried on well past the time you usually stop working.",
        " That took a lot of energy.", " What part of that conversation is still on your mind now?",
    ]
    whole = "".join(parts)
    assert 200 < len(whole) < 300

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), *(LLMTextFrame(text=t) for t in parts), _end()])
        await _until(lambda: bool(rig.archived) and bool(rig.heard.messages("transcript")), "reply archived")

    asyncio.run(_run(_processors(rig, voice=voice.service), drive))
    assert voice.requests() == [whole]
    assert rig.heard.audio() == voice.pcm(whole)
    assert rig.archived[0][2] == rig.heard.audio()
    assert [t["text"] for t in _assistant_turns(rig.store, rig.session_id)] == [whole]


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("capture", ["manual", "hands_free"])
def test_running_luna_joins_a_short_opener_to_the_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, capture: str,
) -> None:
    voice = _real_voice(monkeypatch, data_dir, "elevenlabs")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data_dir))
    turn = f"stream-{uuid.uuid4().hex}"
    opening = "I see. You had already put a lot of thought into this."
    tail = " What happened when you tried it?"

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode=capture,
        )
        scene.gate.set()
        await _until(
            lambda: bool(scenario._recorded_assistant_transcripts()),  # pyright: ignore[reportPrivateUsage]
            "the reply shown", 10.0,
        )

    _streaming_scene(monkeypatch, "on", script, words=[opening, tail], voice=voice.service)
    assert voice.requests() == [opening + tail]
    assert [t["text"] for t in _stored_assistant(turn)] == [opening + tail]


def test_natural_voice_groups_stream_long_replies_after_a_short_opener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    voice = _real_voice(monkeypatch, tmp_path, "elevenlabs")
    rig = _rig(tmp_path, relay_options={"speech_boundary": voice.service.speech_boundary})
    opening = (
        "Oh. You were still trying to make sense of a long day when the call came,"
        " and the conversation carried on well past the time you usually stop working."
    )
    tail = (
        " You said you had already decided to speak with your manager about changing"
        " your work schedule so that you could spend more time with your family and friends"
        " in the evenings."
    )
    assert len(opening + tail) > 300

    async def drive(worker: PipelineWorker) -> None:
        await worker.queue_frames([_start(), LLMTextFrame(text=opening), LLMTextFrame(text=tail)])
        await _until(lambda: bool(rig.heard.audio()), "the first group before EOF")
        await worker.queue_frames([_end()])
        await _until(lambda: bool(rig.archived), "reply archived")

    asyncio.run(_run(_processors(rig, voice=voice.service), drive))
    assert voice.requests() == [opening, tail.strip()]
    assert voice.posted[1][1]["previous_text"] == opening
    assert rig.heard.audio() == voice.pcm(opening) + voice.pcm(tail)
    assert rig.archived[0][2] == rig.heard.audio()
    assert [t["text"] for t in _assistant_turns(rig.store, rig.session_id)] == [opening + tail]


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_streamed_audio_still_arriving_after_commit_is_never_replayed(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """Model EOF commits while the voice is still reading the first sentence."""
    import wave
    turn = f"stream-{uuid.uuid4().hex}"
    monkeypatch.setattr(pipeline, "_VOICE_REPLY_ARTIFACT_DEADLINE_S", 0.6)
    monkeypatch.setattr(pipeline, "_VOICE_REPLY_RETRY_BASE_S", 0.01)
    deadlines = scenario._deadline_events(monkeypatch)  # pyright: ignore[reportPrivateUsage]
    push = _StreamingTestTTS.push_frame

    async def speak(self: _StreamingTestTTS, frame: Frame, direction: FrameDirection = DOWN) -> None:
        if isinstance(frame, TTSAudioRawFrame):
            for _ in range(25):
                await push(self, TTSAudioRawFrame(
                    audio=frame.audio, sample_rate=_RATE, num_channels=1, context_id=frame.context_id,
                ), direction)
                await asyncio.sleep(0.04)
        else:
            await push(self, frame, direction)

    monkeypatch.setattr(_StreamingTestTTS, "push_frame", speak)

    async def script(scene: _Scene) -> None:
        await scenario._deliver_audio_turn(  # pyright: ignore[reportPrivateUsage]
            scene.handler, scene.transport, turn, capture_mode="hands_free",
        )
        await _until(lambda: bool(scene.voice) and _voice(scene).first_audio_at is not None, "first audio")
        scene.gate.set()
        await _until(lambda: bool(_stored_assistant(turn)), "the model finished before the voice")
        turn_id = _stored_assistant(turn)[0]["id"]
        store = MemoryStore()
        await _until(
            lambda: bool(deadlines) or bool(_rows(
                store, "SELECT id FROM turns WHERE id = ? AND audio_path IS NOT NULL", (turn_id,),
            )), "archive or expiry",
        )

    _streaming_scene(monkeypatch, "on", script, words=[S1 + _S2_HEAD, _S2_REST])
    assert not deadlines
    assert len(scenario._recorded_assistant_transcripts()) == 1  # pyright: ignore[reportPrivateUsage]
    transport = scenario._RecordingTransport.current  # pyright: ignore[reportPrivateUsage]
    assert transport is not None
    played = b"".join(f.audio for f in transport.output_processor.tts_audio)
    assert played == _pcm_for(S1) * 25 + _pcm_for(S2) * 25
    [reply] = _stored_assistant(turn)
    [row] = _rows(MemoryStore(), "SELECT audio_path FROM turns WHERE id = ?", (reply["id"],))
    with wave.open(str(data_dir / row["audio_path"]), "rb") as saved:
        assert saved.getframerate() == _RATE
        assert saved.readframes(saved.getnframes()) == played
