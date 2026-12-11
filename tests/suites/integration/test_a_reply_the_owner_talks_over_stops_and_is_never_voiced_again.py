"""A stored reply the owner talks over in hands-free stops at once, is settled as words,
and is never voiced again; the reply to what they went on to say is asked knowing how
much of it they heard (owner decision 2026-12-10, Phase 2).

Production mode: the real recogniser path against a supervised stand-in service, as
in `test_a_reply_waits_while_the_owner_holds_the_floor`. The voice is a stand-in that
voices the first reply's opening and then holds it, as a slow synthesis does
(`held`), or voices it whole while the output goes on playing it (`played`). The
output tells the pipeline when the bot starts and stops speaking, as the transport
does.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tests.suites.integration.inference_decoder_fixture import (
    FIRST_CLOSE_PCM,
    FIRST_CLOSE_TEXT,
    SECOND_CLOSE_PCM,
    SECOND_CLOSE_TEXT,
    THIRD_CLOSE_PCM,
    THIRD_CLOSE_TEXT,
)
from tests.suites.integration.test_voice_turn_pipeline import (
    _a_stand_in_recogniser,  # pyright: ignore[reportPrivateUsage]
    _a_stand_in_service,  # pyright: ignore[reportPrivateUsage]
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _durable_acceptance,  # pyright: ignore[reportPrivateUsage]
    _RecordingOutput,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _say_a_held_turn,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore, VoiceIntakeRecord

pytestmark = [
    pytest.mark.integration,
    pytest.mark.needs_container,
    pytest.mark.usefixtures("fixed_session_artifacts"),
]

_WATCHED_FOR_S = 60.0
_UNHEARD = (
    "[Your previous reply was cut off before the user heard it because they kept "
    "talking. Answer both their previous message and this one together as one "
    "cohesive reply.]"
)
_BARELY_HEARD = (
    "[Your reply above was cut off right as it started because the user kept "
    "talking. Answer both their previous message and this one together without "
    "repeating what they already heard.]"
)
_CONTINUATION = (
    "[The user sent multiple consecutive voice messages as one continuous thought. "
    "Answer all of them together in one cohesive reply.]"
)

type _Voice = Literal["held", "played"]


def _answer(number: int) -> str:
    return (
        f"Answer {number} begins gently and then goes on for a good while longer "
        "than anyone would wait to hear."
    )


def _first_words(text: str, count: int) -> str:
    return " ".join(text.split()[:count])


class _Voiced:
    """What the stand-in voice was asked to voice, and how often it was stopped."""

    def __init__(self, mode: _Voice) -> None:
        self.mode = mode
        self.turns: list[int | None] = []
        self.utterances = 0
        self.stopped = 0


class _OutputPlaying(_RecordingOutput):
    """The output, telling the pipeline when the bot starts and stops speaking: from
    its first audio until its voice stops, or, for the first reply with
    `linger_first`, until it is interrupted (still playing out after it was
    synthesized whole)."""

    def __init__(self) -> None:
        super().__init__()
        self.speaking = False
        self.linger_first = False
        self.voices_ended = 0
        self.interruptions: list[type[Frame]] = []
        self._cut = False
        #: Audio of a voice an interruption cut, arriving after it.
        self.audio_after_interruption = 0

    async def _stop_speaking(self) -> None:
        if self.speaking:
            self.speaking = False
            await self.push_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, InterruptionFrame):
                self.interruptions.append(type(frame))
                self._cut = True
                await self._stop_speaking()
            elif isinstance(frame, TTSStartedFrame):
                self._cut = False
            elif isinstance(frame, TTSAudioRawFrame):
                if self._cut:
                    self.audio_after_interruption += 1
                if not self.speaking:
                    self.speaking = True
                    await self.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
            elif isinstance(frame, TTSStoppedFrame):
                self.voices_ended += 1
                if not (self.linger_first and self.voices_ended == 1):
                    await self._stop_speaking()
        await super().process_frame(frame, direction)


class _PlayingTransport(_RecordingTransport):
    def __init__(self, *, webrtc_connection: object, params: object) -> None:
        super().__init__(webrtc_connection=webrtc_connection, params=params)
        self.output_processor = _OutputPlaying()
        _RecordingTransport.current = self


def _voice_for(voiced: _Voiced) -> Callable[..., FrameProcessor]:
    class _StandInVoice(pipeline._DeterministicTestTTS):  # pyright: ignore[reportPrivateUsage]
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, pipeline._SynthesisExecutionFrame):  # pyright: ignore[reportPrivateUsage]
                voiced.turns.append(frame.turn_id)
            await super().process_frame(frame, direction)

        async def _synthesize(self, context_id: str, direction: FrameDirection) -> None:
            voiced.utterances += 1
            if voiced.mode == "played" or voiced.utterances > 1:
                await super()._synthesize(context_id, direction)
                return
            await self.push_frame(TTSStartedFrame(context_id=context_id), direction)
            await self.push_frame(
                TTSAudioRawFrame(
                    audio=b"\x00\x00" * 2400, sample_rate=24_000, num_channels=1,
                    context_id=context_id,
                ),
                direction,
            )
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                voiced.stopped += 1
                raise

    def voice(_settings: object, **_: object) -> FrameProcessor:
        return _StandInVoice()

    return voice


def _intake(turn_id: str) -> VoiceIntakeRecord | None:
    return MemoryStore().voice_intake(turn_id, include_pcm=False)


def _answered(turn_id: str) -> int | None:
    intake = _intake(turn_id)
    return None if intake is None else intake.assistant_turn_id


def _state(turn_id: str) -> str | None:
    intake = _intake(turn_id)
    return None if intake is None else intake.state


@dataclass
class _Scene:
    handler: _AppMessageHandler
    transport: object
    log: Path
    requests: list[list[tuple[str, str]]]
    gates: dict[int, asyncio.Event]
    voiced: _Voiced
    events: list[tuple[str, object, object, object]]
    seq: dict[str, int] = field(default_factory=dict[str, int])

    @property
    def output(self) -> _OutputPlaying:
        transport = _RecordingTransport.current
        assert isinstance(transport, _PlayingTransport)
        return transport.output_processor

    async def say(self, turn_id: str, pcm: bytes) -> None:
        await _say_a_held_turn(self.handler, self.transport, turn_id, pcm)

    async def speaking(
        self, turn_id: str, *, active: bool, reason: str = "onset",
        heard_ms: object = 0, seq: int | None = None,
    ) -> None:
        if seq is None:
            self.seq[turn_id] = self.seq.get(turn_id, 0) + 1
            seq = self.seq[turn_id]
        await self.handler(
            self.transport,
            {
                "type": "user_speaking", "active": active, "turn_id": turn_id,
                "seq": seq, "reason": reason, "client_heard_ms": heard_ms,
            },
            "test-client",
        )

    async def decoded(self, which: str) -> None:
        await _until(
            lambda: self.log.exists() and f"start {which}" in self.log.read_text(),
            f"the {which} decode",
            15.0,
        )
        self.log.with_suffix(f".release-{which}").touch()


type _Script = Callable[[_Scene], Awaitable[None]]


def _run(
    monkeypatch: pytest.MonkeyPatch,
    script: _Script,
    *,
    voice: _Voice,
    held: frozenset[int] = frozenset(),
) -> tuple[_Scene, str]:
    """Run `script` against a fresh conversation, the model answering request n with
    `_answer(n)`, holding those `held` names until the scene sets their gate. Each
    request is recorded as its dialogue and its bracketed notes."""
    socket, log = _a_stand_in_recogniser(
        monkeypatch,
        warm_horizon_s=pipeline.pending_turn_admission_budget_s(),
        decoder="create_close_messages_decoder",
    )
    requests: list[list[tuple[str, str]]] = []
    gates: dict[int, asyncio.Event] = {}
    voiced = _Voiced(voice)
    events: list[tuple[str, object, object, object]] = []

    class Provider(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
                await super().process_frame(frame, direction)
                return
            await FrameProcessor.process_frame(self, frame, direction)
            said = [
                (str(message.get("role")), str(message.get("content")))
                for message in frame.context.get_messages()
                if isinstance(message, dict)
            ]
            requests.append(
                [(role, words) for role, words in said if role != "system" or words.startswith("[")]
            )
            number = len(requests)
            await self.push_frame(LLMFullResponseStartFrame())
            if number in held:
                await gates.setdefault(number, asyncio.Event()).wait()
            await self.push_frame(LLMTextFrame(text=_answer(number)))
            await self.push_frame(LLMFullResponseEndFrame())

    emit = pipeline.emit_event

    def record(event_name: str, **fields: Any) -> None:
        emit(event_name, **fields)
        events.append((event_name, fields.get("operation"), fields.get("outcome"), fields.get("assistant_turn_ids")))

    monkeypatch.setattr(pipeline, "emit_event", record)
    monkeypatch.setattr(pipeline, "make_llm_service", Provider)
    monkeypatch.setattr(pipeline, "_bind_connection_voice", _voice_for(voiced))
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _PlayingTransport)
    scenes: list[_Scene] = []

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        async with _a_stand_in_service(socket):
            await _durable_acceptance(handler, transport)
            scene = _Scene(handler, transport, log, requests, gates, voiced, events)
            scene.output.linger_first = voice == "played"
            scenes.append(scene)
            await script(scene)

    try:
        with finalizing_runner(5.0) as scenario_runner:
            _run_bot_with_delivery(monkeypatch, deliver, runner=scenario_runner)
    finally:
        print(f"\nrequests={requests}\nvoiced={voiced.turns} stopped={voiced.stopped}")
    (scene,) = scenes
    intake = _intake("first")
    assert intake is not None
    return scene, intake.session_id


def _stored_reply(reply_id: int) -> tuple[object, ...]:
    with sqlite3.connect(MemoryStore().db_path) as connection:
        row = connection.execute(
            "SELECT role, modality, text, audio_path FROM turns WHERE id = ?", (reply_id,)
        ).fetchone()
    assert row is not None
    return tuple(row)


async def _first_reply_on_air(scene: _Scene) -> int:
    await scene.say("first", FIRST_CLOSE_PCM)
    await scene.decoded("first")
    await _until(lambda: _answered("first") is not None, "the first reply stored", 15.0)
    await _until(lambda: scene.output.speaking, "the first reply heard", 15.0)
    reply = _answered("first")
    assert reply is not None
    return reply


async def _goes_on_with(scene: _Scene, turn_id: str, pcm: bytes, which: str) -> None:
    await scene.say(turn_id, pcm)
    await scene.speaking(turn_id, active=False, reason="endpoint")
    await scene.decoded(which)


def _the_barge_in(heard_ms: int) -> _Script:
    async def script(scene: _Scene) -> None:
        reply = await _first_reply_on_air(scene)
        before = _stored_reply(reply)
        await scene.speaking("second", active=True, heard_ms=heard_ms)
        # Before the barge-in has stopped anything, the page renews the floor, and a
        # message from before it arrives late; once it has, it renews it again.
        await scene.speaking("second", active=True, reason="heartbeat", heard_ms=heard_ms)
        await scene.speaking("second", active=True, heard_ms=heard_ms, seq=0)
        # Its recording opens on the live path at once, as the page's own capture does.
        await scene.say("second", SECOND_CLOSE_PCM)
        await _until(lambda: _state("first") == "completed", "the first reply settled", 10.0)
        assert scene.voiced.stopped == 1, "the first reply's voice went on"
        await scene.speaking("second", active=True, reason="heartbeat", heard_ms=heard_ms)
        assert _stored_reply(reply) == before
        await scene.speaking("second", active=False, reason="endpoint")
        await scene.decoded("second")
        await _until(lambda: _state("second") == "completed", "the second answered", _WATCHED_FOR_S)
        # The third is said once the second reply has played out, talking over nothing.
        await _until(
            lambda: scene.voiced.utterances == 2 and not scene.output.speaking,
            "the second reply played out",
            10.0,
        )
        await asyncio.sleep(0.3)
        await _goes_on_with(scene, "third", THIRD_CLOSE_PCM, "third")
        await _until(lambda: _state("third") == "completed", "the third answered", _WATCHED_FOR_S)

    return script


def _assert_settled_as_words(session_id: str, reply_id: int) -> None:
    store = MemoryStore()
    first = _intake("first")
    assert first is not None
    assert (first.state, first.status, first.claim_token) == ("completed", "completed", None)
    assert _stored_reply(reply_id) == ("assistant", "voice", _answer(1), None)
    assert reply_id in [p.assistant_turn_id for p in store.voice_reply_publications(session_id)]
    store.release_expired_voice_intake_claims()
    assert store.claim_pending_voice_replies(session_id, claimant="revoice") == []


@pytest.mark.parametrize(
    ("heard_ms", "expected"),
    [
        (300, [("user", FIRST_CLOSE_TEXT), ("system", _UNHEARD), ("user", SECOND_CLOSE_TEXT)]),
        (
            1200,
            [
                ("user", FIRST_CLOSE_TEXT),
                ("assistant", f"{_first_words(_answer(1), 3)} [cut off as user kept talking]"),
                ("system", _BARELY_HEARD),
                ("user", SECOND_CLOSE_TEXT),
            ],
        ),
        (
            5000,
            [
                ("user", FIRST_CLOSE_TEXT),
                ("assistant", f"{_first_words(_answer(1), 12)} [interrupted by user]"),
                ("user", SECOND_CLOSE_TEXT),
            ],
        ),
    ],
    ids=["unheard", "barely-begun", "heard-in-part"],
)
def test_a_reply_talked_over_stops_is_settled_as_words_and_the_next_knows_what_was_heard(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, heard_ms: int,
    expected: list[tuple[str, str]],
) -> None:
    """The first reply is stored and its voice under way when the owner speaks again.
    Its voice stops on the barge-in, once, whatever the page then renews or resends;
    it is settled as words, its stored words untouched, and never voiced again; the
    second reply is asked with the first as heard. Reddening values: the voice not
    stopped; an interruption other than the one barge-in; the first reply owed its
    voice, voiced again, or changed in the store; the second asked with the first
    whole."""
    del data_dir
    scene, session_id = _run(monkeypatch, _the_barge_in(heard_ms), voice="held")
    reply_id = _answered("first")
    assert reply_id is not None
    assert scene.output.interruptions == [pipeline._BargeInInterruptionFrame]  # pyright: ignore[reportPrivateUsage]
    assert scene.output.audio_after_interruption == 0
    _assert_settled_as_words(session_id, reply_id)
    assert ("voice.reply_settled", "barge_in", "settled", (reply_id,)) in scene.events
    # Its claim let go here as it was settled, never found lost to the store later.
    assert [e for e in scene.events if e[0] == "voice.claim_lost"] == []
    assert scene.voiced.turns.count(reply_id) == 1, scene.voiced.turns
    assert scene.requests[0] == [("user", FIRST_CLOSE_TEXT)]
    assert scene.requests[1] == expected, scene.requests[1]
    # Only that request was told: the conversation itself keeps the first reply whole.
    assert scene.requests[2] == [
        ("user", FIRST_CLOSE_TEXT),
        ("assistant", _answer(1)),
        ("user", SECOND_CLOSE_TEXT),
        ("assistant", _answer(2)),
        ("user", THIRD_CLOSE_TEXT),
    ], scene.requests[2]


def test_without_the_pages_count_the_bots_own_time_speaking_is_heard(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """The first reply is voiced whole and stored, and is still playing when the owner
    speaks over it: it stops, its stored voice and words stand, and the second reply
    is asked with what the bot's own clock says was heard, less the playout lag.
    Reddening values: the reply not stopped; the second asked with the first whole."""
    del data_dir

    async def script(scene: _Scene) -> None:
        reply = await _first_reply_on_air(scene)
        await _until(lambda: _stored_reply(reply)[3] is not None, "the first voice stored", 10.0)
        await asyncio.sleep(2.6)
        await scene.speaking("second", active=True, heard_ms=0)
        await _until(lambda: not scene.output.speaking, "the first reply stopped", 5.0)
        await _goes_on_with(scene, "second", SECOND_CLOSE_PCM, "second")
        await _until(
            lambda: _answered("second") is not None, "the second answered", _WATCHED_FOR_S
        )

    scene, _session_id = _run(monkeypatch, script, voice="played")
    reply_id = _answered("first")
    assert reply_id is not None
    assert scene.output.interruptions == [pipeline._BargeInInterruptionFrame]  # pyright: ignore[reportPrivateUsage]
    assert _stored_reply(reply_id)[2] == _answer(1)
    assert _stored_reply(reply_id)[3] is not None
    first, cut, second = scene.requests[1]
    assert (first, second) == (("user", FIRST_CLOSE_TEXT), ("user", SECOND_CLOSE_TEXT))
    role, words = cut
    assert role == "assistant"
    assert words.endswith(" [interrupted by user]"), words
    heard = words.removesuffix(" [interrupted by user]").split()
    assert 5 <= len(heard) <= 8, words
    assert heard == _answer(1).split()[: len(heard)]


def test_an_interruption_that_is_not_a_barge_in_still_voices_the_reply_again(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """The live microphone's own interruption, not the owner's barge-in, cuts the first
    reply's voice: it stays owed its voice and is voiced again whole from the store.
    Reddening values: the reply settled as words, or never voiced."""
    del data_dir
    monkeypatch.setattr(pipeline, "_VOICE_REPLY_ARTIFACT_DEADLINE_S", 0.5)

    async def script(scene: _Scene) -> None:
        reply = await _first_reply_on_air(scene)
        transport = _RecordingTransport.current
        assert transport is not None
        await transport.input_processor.queue_frame(InterruptionFrame())
        await _until(lambda: scene.voiced.stopped == 1, "the first voice stopped", 5.0)
        await asyncio.sleep(0.2)
        assert _state("first") == "transcribed"
        await _until(
            lambda: _stored_reply(reply)[3] is not None, "the first voiced again", _WATCHED_FOR_S
        )

    scene, _session_id = _run(monkeypatch, script, voice="held")
    reply_id = _answered("first")
    assert reply_id is not None
    assert scene.output.interruptions == [InterruptionFrame]
    assert scene.voiced.turns.count(reply_id) == 2, scene.voiced.turns
    assert _state("first") == "completed"
    assert _stored_reply(reply_id)[2] == _answer(1)


def test_a_barge_in_answered_by_a_reply_held_for_more_keeps_what_was_heard(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Phase 1 composed with Phase 2: the owner talks over the first reply, and while
    the reply to what they said is being written they go on again; that reply is held
    and the third message's request answers both. It is asked with the first reply as
    heard, its note before the message that cut in. Reddening values: the first reply
    whole in the coalesced request, or its note lost or misplaced."""
    del data_dir

    async def script(scene: _Scene) -> None:
        await _first_reply_on_air(scene)
        await scene.speaking("second", active=True, heard_ms=300)
        await _until(lambda: _state("first") == "completed", "the first settled", 10.0)
        await _goes_on_with(scene, "second", SECOND_CLOSE_PCM, "second")
        await _until(lambda: len(scene.requests) == 2, "the second asked", 15.0)
        await scene.speaking("third", active=True)
        await asyncio.sleep(pipeline.USER_FLOOR_CONFIRMED_S + 0.3)
        scene.gates.setdefault(2, asyncio.Event()).set()
        await _goes_on_with(scene, "third", THIRD_CLOSE_PCM, "third")
        await _until(
            lambda: _answered("third") is not None and _answered("second") is not None,
            "the second and third answered",
            _WATCHED_FOR_S,
        )

    scene, _session_id = _run(monkeypatch, script, voice="held", held=frozenset({2}))
    assert _answered("second") == _answered("third")
    assert scene.requests[-1] == [
        ("user", FIRST_CLOSE_TEXT),
        ("system", _CONTINUATION),
        ("system", _UNHEARD),
        ("user", SECOND_CLOSE_TEXT),
        ("user", THIRD_CLOSE_TEXT),
    ], scene.requests
