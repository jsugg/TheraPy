"""A reply not yet recorded waits while the owner holds the floor in hands-free, and
one reply answers what they said in pieces; nothing of theirs coming, the held reply
answers alone, as it would have.

Production mode: the real recogniser path against a supervised stand-in service, as
in `test_a_late_first_reply_leaves_no_message_unanswered`. The page's
`user_speaking` messages are sent on the data channel as the page sends them.
"""

from __future__ import annotations

import asyncio
import base64
import sqlite3
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.kokoro.tts import KokoroTTSSettings

from tests.suites.integration import test_voice_turn_pipeline
from tests.suites.integration.inference_decoder_fixture import (
    FIELD_ES_SWITCH,
    FIELD_ES_TAIL,
    FIELD_PT_TEXT,
    FIRST_CLOSE_PCM,
    FIRST_CLOSE_TEXT,
    SECOND_CLOSE_PCM,
    SECOND_CLOSE_TEXT,
    THIRD_CLOSE_PCM,
)
from tests.suites.integration.test_voice_turn_pipeline import (
    _a_stand_in_recogniser,  # pyright: ignore[reportPrivateUsage]
    _a_stand_in_service,  # pyright: ignore[reportPrivateUsage]
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _durable_acceptance,  # pyright: ignore[reportPrivateUsage]
    _is_assistant_transcript,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _say_a_held_turn,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.dialogue.policy import language_switch_note, reply_language_reminder
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore

pytestmark = [
    pytest.mark.integration,
    pytest.mark.needs_container,
    pytest.mark.usefixtures("fixed_session_artifacts"),
]

_WATCHED_FOR_S = 60.0


def _answer(number: int) -> str:
    return f"Answer {number}. Tell me more about that."


@dataclass
class _Scene:
    """One conversation's page and model, as a scenario drives and reads them."""

    handler: _AppMessageHandler
    transport: object
    first: str
    second: str
    log: Path
    requests: list[list[str]]
    gates: dict[int, asyncio.Event]
    timeline: list[str]
    started: float
    language_notes: list[list[str]]
    voice_settings: list[str]
    seq: dict[str, int] = field(default_factory=dict[str, int])

    def note(self, line: str) -> None:
        self.timeline.append(f"{time.monotonic() - self.started:7.3f} {line}")

    async def say(self, turn_id: str, pcm: bytes) -> None:
        await _say_a_held_turn(self.handler, self.transport, turn_id, pcm)
        self.note(f"SAID {turn_id}")

    async def audio_turn(self, phase: str, turn_id: str, seq: int, pcm: bytes = b"") -> None:
        message: dict[str, object] = {
            "type": "audio_turn", "phase": phase, "seq": seq, "rate": 16_000,
            "turn_id": turn_id,
        }
        if pcm:
            message["pcm"] = base64.b64encode(pcm).decode("ascii")
        await self.handler(self.transport, message, "test-client")

    async def speaking(self, turn_id: str, *, active: bool, reason: str = "onset") -> None:
        self.seq[turn_id] = self.seq.get(turn_id, 0) + 1
        await self.handler(
            self.transport,
            {
                "type": "user_speaking",
                "active": active,
                "turn_id": turn_id,
                "seq": self.seq[turn_id],
                "reason": reason,
                "client_heard_ms": 0,
            },
            "test-client",
        )
        self.note(f"SPEAKING {turn_id} active={active} reason={reason}")

    async def first_decoded(self) -> None:
        await _until(
            lambda: self.log.exists() and "start first" in self.log.read_text(),
            "the first decode",
            15.0,
        )
        self.log.with_suffix(".release-first").touch()

    def stored_user(self, turn_id: str) -> bool:
        intake = MemoryStore().voice_intake(turn_id, include_pcm=False)
        return intake is not None and intake.state == "transcribed"

    def answered(self, turn_id: str) -> int | None:
        intake = MemoryStore().voice_intake(turn_id, include_pcm=False)
        return None if intake is None else intake.assistant_turn_id

    def claim(self, turn_id: str) -> str | None:
        intake = MemoryStore().voice_intake(turn_id, include_pcm=False)
        return None if intake is None else intake.claim_token

    def shown(self) -> list[Mapping[str, object]]:
        transport = _RecordingTransport.current
        assert transport is not None
        return [
            cast("Mapping[str, object]", message)
            for message in transport.output_processor.messages
            if _is_assistant_transcript(message)
        ]


type _Script = Callable[[_Scene], Awaitable[None]]


def _run(
    monkeypatch: pytest.MonkeyPatch, name: str, script: _Script, *, held: set[int],
    answer: Callable[[int], str] = _answer,
) -> _Scene:
    """Run `script` against a fresh conversation. The model holds its answer to each
    request whose number `held` names until the scene sets that request's gate."""
    first, second = f"floor-first-{name}", f"floor-second-{name}"
    socket, log = _a_stand_in_recogniser(
        monkeypatch,
        warm_horizon_s=pipeline.pending_turn_admission_budget_s(),
        decoder="create_close_messages_decoder",
    )
    requests: list[list[str]] = []
    language_notes: list[list[str]] = []
    voice_settings: list[str] = []
    gates: dict[int, asyncio.Event] = {}
    timeline: list[str] = []
    started = time.monotonic()

    class Provider(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
                settings = getattr(frame, "delta", None)
                if isinstance(settings, KokoroTTSSettings):
                    voice_settings.append(str(settings.language))
                await super().process_frame(frame, direction)
                return
            await FrameProcessor.process_frame(self, frame, direction)
            requests.append(
                [
                    str(message.get("content"))
                    for message in frame.context.get_messages()
                    if isinstance(message, dict) and message.get("role") == "user"
                ]
            )
            number = len(requests)
            language_notes.append([
                str(message.get("content"))
                for message in frame.context.get_messages()
                if isinstance(message, dict) and message.get("role") == "system"
            ])
            timeline.append(
                f"{time.monotonic() - started:7.3f} MODEL request #{number}: {requests[-1]}"
            )
            await self.push_frame(LLMFullResponseStartFrame())
            if number in held:
                await gates.setdefault(number, asyncio.Event()).wait()
            await self.push_frame(LLMTextFrame(text=answer(number)))
            await self.push_frame(LLMFullResponseEndFrame())
            timeline.append(f"{time.monotonic() - started:7.3f} MODEL answered #{number}")

    def voice(_settings: object, **_: object) -> FrameProcessor:
        return pipeline._DeterministicTestTTS()  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(pipeline, "make_llm_service", Provider)
    monkeypatch.setattr(pipeline, "_bind_connection_voice", voice)
    emit = pipeline.emit_event

    def record(event_name: str, **fields: Any) -> None:
        emit(event_name, **fields)
        if event_name.startswith("voice.") and event_name not in {
            "voice.audio_turn_arrived",
            "voice.vad_params_applied",
        }:
            keep = {
                k: v
                for k, v in fields.items()
                if k in {"turn_id", "outcome", "reason", "operation", "held_by", "stage"}
            }
            timeline.append(f"{time.monotonic() - started:7.3f} EVENT {event_name} {keep}")

    monkeypatch.setattr(pipeline, "emit_event", record)
    scenes: list[_Scene] = []

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        async with _a_stand_in_service(socket):
            await _durable_acceptance(handler, transport)
            scene = _Scene(
                handler, transport, first, second, log, requests, gates, timeline, started,
                language_notes, voice_settings,
            )
            scenes.append(scene)
            await script(scene)

    try:
        with finalizing_runner(5.0) as scenario_runner:
            _run_bot_with_delivery(monkeypatch, deliver, runner=scenario_runner)
    finally:
        print(f"\n[{name}] requests={requests}")
        print("\n".join(timeline))
    (scene,) = scenes
    return scene


def _replies(scene: _Scene) -> list[tuple[int, str]]:
    store = MemoryStore()
    intake = store.voice_intake(scene.first, include_pcm=False)
    assert intake is not None
    return [
        (cast(int, turn["id"]), str(turn["text"]))
        for turn in store.session_turns(intake.session_id)
        if turn["role"] == "assistant"
    ]


def _covered_by(turn_id: str) -> list[tuple[object, ...]]:
    with sqlite3.connect(MemoryStore().db_path) as connection:
        return connection.execute(
            "SELECT covered_by_reply FROM turns WHERE client_turn_id = ? AND role = 'user'",
            (turn_id,),
        ).fetchall()


async def _until_answered(scene: _Scene, *turn_ids: str) -> None:
    await _until(
        lambda: all(scene.answered(turn_id) is not None for turn_id in turn_ids),
        f"{turn_ids} answered",
        _WATCHED_FOR_S,
    )


async def _quiet_for(scene: _Scene, seconds: float) -> None:
    """Nothing asked of the model for `seconds`: asserted throughout."""
    asked = len(scene.requests)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        assert len(scene.requests) == asked, f"asked while held: {scene.requests}"
        await asyncio.sleep(0.05)


@pytest.mark.parametrize("slow_second", [False, True], ids=["prompt", "slow-second"])
def test_a_message_recognized_while_the_owner_speaks_asks_nothing_until_both_are_in(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, slow_second: bool
) -> None:
    """Stage 0: the first message's words are stored while the owner is speaking
    again; its reply is not asked for until the second message is in, and then once,
    for both. `slow-second`: the second's words take 1.5 s to come back, longer than
    the model takes. Reddening values: a request while the owner speaks; other than
    one request holding both messages in order; other than one stored reply, bound to
    both recordings and shown once for both."""
    del data_dir

    async def script(scene: _Scene) -> None:
        if slow_second:
            scene.log.with_suffix(".hold-second").touch()
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.speaking(scene.second, active=True)
        await scene.first_decoded()
        await _until(lambda: scene.stored_user(scene.first), "the first stored", 15.0)
        await _quiet_for(scene, 1.0)
        assert scene.answered(scene.first) is None
        await scene.say(scene.second, SECOND_CLOSE_PCM)
        await scene.speaking(scene.second, active=False, reason="endpoint")
        if slow_second:
            await _until(
                lambda: "start second" in scene.log.read_text(), "the second decode", 15.0
            )
            await _quiet_for(scene, 1.5)
            scene.log.with_suffix(".release-second").touch()
        await _until_answered(scene, scene.first, scene.second)

    scene = _run(
        monkeypatch, "stage0-slow" if slow_second else "stage0", script, held=set()
    )
    assert scene.requests == [[FIRST_CLOSE_TEXT, SECOND_CLOSE_TEXT]], scene.requests
    replies = _replies(scene)
    assert replies == [(scene.answered(scene.second), _answer(1))], replies
    assert scene.answered(scene.first) == scene.answered(scene.second)
    assert _covered_by(scene.first) == [(scene.answered(scene.second),)]
    assert [m.get("reply_to_voice_turn_ids") for m in scene.shown()] == [
        [scene.first, scene.second]
    ], scene.shown()


def test_a_reply_being_written_when_the_second_message_begins_waits_for_its_words(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Stage 2: the first reply is being written when the second message begins, and
    the model would finish it before the second's words come back. It is stopped and
    held; the second's request answers both. Reddening values: the first reply
    recorded on its own; other than one stored reply bound to both recordings."""
    del data_dir

    async def script(scene: _Scene) -> None:
        scene.log.with_suffix(".hold-second").touch()
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.first_decoded()
        await _until(lambda: bool(scene.requests), "the first asked", 15.0)
        await scene.say(scene.second, SECOND_CLOSE_PCM)
        await _until(lambda: "start second" in scene.log.read_text(), "the second decode", 15.0)
        scene.gates.setdefault(1, asyncio.Event()).set()
        await asyncio.sleep(1.5)
        assert scene.answered(scene.first) is None, "the first reply recorded on its own"
        scene.log.with_suffix(".release-second").touch()
        await _until_answered(scene, scene.first, scene.second)

    scene = _run(monkeypatch, "stage2-slow", script, held={1})
    assert scene.requests == [[FIRST_CLOSE_TEXT], [FIRST_CLOSE_TEXT, SECOND_CLOSE_TEXT]]
    assert _replies(scene) == [(scene.answered(scene.second), _answer(2))]
    assert scene.answered(scene.first) == scene.answered(scene.second)


@pytest.mark.parametrize(
    ("first_dispatched", "reverse"),
    [(False, False), (True, False), (True, True)],
    ids=["unbegun", "precommit", "precommit-reverse"],
)
def test_the_whole_coalesced_thought_chooses_the_reply_language(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, first_dispatched: bool, reverse: bool,
) -> None:
    del data_dir
    monkeypatch.setenv("THERAPY_INFERENCE_CLOSE_LANGUAGE_FIXTURE", "reverse" if reverse else "field")
    pieces = [FIELD_ES_TAIL, FIELD_PT_TEXT] if reverse else [FIELD_PT_TEXT, FIELD_ES_TAIL]
    portuguese = "Entendo o que você disse e podemos falar mais sobre isso."
    spanish = "Claro, podemos seguir hablando en español si lo prefieres."
    coalesced_index = int(first_dispatched)

    async def script(scene: _Scene) -> None:
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        if first_dispatched:
            await scene.first_decoded()
            await _until(lambda: bool(scene.requests), "first request in flight", 15.0)
            await scene.speaking(scene.second, active=True)
        else:
            await scene.speaking(scene.second, active=True)
            await scene.first_decoded()
            await _until(lambda: scene.stored_user(scene.first), "first words parked", 15.0)
            assert not scene.requests
        await scene.say(scene.second, SECOND_CLOSE_PCM)
        await scene.speaking(scene.second, active=False, reason="endpoint")
        await _until_answered(scene, scene.first, scene.second)
        await _until(lambda: bool(scene.shown()), "Portuguese reply shown", 10.0)
        assert scene.answered(scene.first) == scene.answered(scene.second)
        assert scene.requests[coalesced_index] == pieces
        assert not any("language:es" in line for line in scene.timeline)
        notes = scene.language_notes[coalesced_index]
        assert language_switch_note("pt") in notes or reply_language_reminder("pt") in notes
        assert language_switch_note("es") not in notes
        assert scene.voice_settings[-1:] == ["pt"]
        assert scene.shown()[-1].get("language") == "pt"

        third = "genuine-spanish-switch"
        await scene.say(third, THIRD_CLOSE_PCM)
        await _until_answered(scene, third)
        await _until(lambda: len(scene.shown()) >= 2, "Spanish reply shown", 10.0)
        assert scene.requests[-1][-1] == FIELD_ES_SWITCH
        assert scene.voice_settings[-1:] == ["es"]
        assert sum("language:es" in line for line in scene.timeline) == 1
        assert scene.shown()[-1].get("language") == "es"

    Path(".local").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=".local", prefix="floor-") as socket_dir:
        monkeypatch.setattr(test_voice_turn_pipeline, "_unbound_socket", lambda: Path(socket_dir) / "s")
        _run(
            monkeypatch, "language", script, held={1} if first_dispatched else set(),
            answer=lambda number: portuguese if number <= coalesced_index + 1 else spanish,
        )


def _cough(*, stray_interruption: bool) -> _Script:
    async def script(scene: _Scene) -> None:
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.first_decoded()
        await _until(lambda: bool(scene.requests), "the first asked", 15.0)
        began = time.monotonic()
        await scene.speaking("cough", active=True)
        scene.gates.setdefault(1, asyncio.Event()).set()
        await _until(
            lambda: any("MODEL answered #1" in line for line in scene.timeline),
            "the first answer written",
            10.0,
        )
        await asyncio.sleep(0.3)
        assert scene.answered(scene.first) is None, "recorded while the floor was held"
        assert not scene.shown(), scene.shown()
        if stray_interruption:
            transport = _RecordingTransport.current
            assert transport is not None
            await transport.input_processor.queue_frame(InterruptionFrame())
            await asyncio.sleep(0.3)
            assert scene.claim(scene.first) is not None, "its claim let go"
        await scene.speaking("cough", active=False, reason="cancelled")
        assert time.monotonic() - began < pipeline.USER_FLOOR_CONFIRMED_S + 0.6
        await _until_answered(scene, scene.first)

    return script


@pytest.mark.parametrize("stray_interruption", [False, True], ids=["cough", "stray"])
def test_a_finished_reply_held_for_a_cough_is_recorded_as_written(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, stray_interruption: bool
) -> None:
    """Stage 1: the owner makes a sound while the reply is being written; the finished
    reply waits unrecorded, and when the page says it was nothing, the words already
    written are recorded: one request in all. `stray`: an interruption passes through
    the pipeline while it waits. Reddening values: a reply recorded while the floor is
    held; a second request; the reply's claim let go, or its words lost."""
    del data_dir
    scene = _run(
        monkeypatch,
        "stray" if stray_interruption else "cough",
        _cough(stray_interruption=stray_interruption),
        held={1},
    )
    assert scene.requests == [[FIRST_CLOSE_TEXT]], scene.requests
    assert _replies(scene) == [(scene.answered(scene.first), _answer(1))]
    assert [(m.get("id"), m.get("text")) for m in scene.shown()] == _replies(scene)


def test_a_held_reply_answers_alone_when_the_second_message_has_nothing_in_it(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Stage 2 and an empty second recording: the first reply, stopped as the second
    began, is asked for again, alone, and answers the first. Reddening values: the
    first left unanswered or answered with the deadline's apology; a reply stored for
    the empty recording."""
    del data_dir

    async def script(scene: _Scene) -> None:
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.first_decoded()
        await _until(lambda: bool(scene.requests), "the first asked", 15.0)
        await scene.audio_turn("begin", scene.second, 0)
        await scene.audio_turn("end", scene.second, 1)
        await _until_answered(scene, scene.first)

    scene = _run(monkeypatch, "empty-second", script, held={1})
    assert scene.requests == [[FIRST_CLOSE_TEXT], [FIRST_CLOSE_TEXT]], scene.requests
    assert _replies(scene) == [(scene.answered(scene.first), _answer(2))]


def test_typed_words_while_a_reply_is_held_are_answered_with_it(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """The owner holds the floor, then types instead: the typed message's request
    takes the held reply over, and one reply answers both. Reddening values: two
    replies; the voice message unanswered or answered apart."""
    del data_dir
    typed = "Actually, let me type it."

    async def script(scene: _Scene) -> None:
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.speaking(scene.second, active=True)
        await scene.first_decoded()
        await _until(lambda: scene.stored_user(scene.first), "the first stored", 15.0)
        await _quiet_for(scene, 0.5)
        await scene.handler(scene.transport, {"type": "user_text", "text": typed}, "c")
        await _until_answered(scene, scene.first)

    scene = _run(monkeypatch, "typed", script, held=set())
    assert scene.requests == [[FIRST_CLOSE_TEXT, typed]], scene.requests
    assert _replies(scene) == [(scene.answered(scene.first), _answer(1))]


def test_a_floor_never_released_lapses_and_the_held_reply_answers_alone(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """T5: the page goes quiet without releasing the floor; it lapses after its TTL
    and the held reply answers the first message alone. Reddening values: the reply
    asked before the TTL, or never (a floor that never lapses)."""
    del data_dir
    asked_after: list[float] = []

    async def script(scene: _Scene) -> None:
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.speaking(scene.second, active=True)
        taken = time.monotonic()
        await scene.first_decoded()
        await _until(lambda: bool(scene.requests), "the held reply asked", 20.0)
        asked_after.append(time.monotonic() - taken)
        await _until_answered(scene, scene.first)

    scene = _run(monkeypatch, "ttl", script, held=set())
    assert scene.requests == [[FIRST_CLOSE_TEXT]], scene.requests
    ttl = pipeline.USER_FLOOR_TTL_S
    assert ttl - 0.5 <= asked_after[0] < ttl + 3, asked_after
    assert _replies(scene) == [(scene.answered(scene.first), _answer(1))]


def test_a_floor_renewed_past_the_no_progress_wait_keeps_the_first_message_owed(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """The owner speaks on, the page renewing the floor every 2 s, for longer than the
    backstop's no-progress wait; then the page says it was nothing. Reddening values:
    the first refused as unheard, answered with an apology, or asked for while held."""
    del data_dir

    async def script(scene: _Scene) -> None:
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.speaking(scene.second, active=True)
        await scene.first_decoded()
        await _until(lambda: scene.stored_user(scene.first), "the first stored", 15.0)
        renewed_until = time.monotonic() + pipeline._TURN_NO_PROGRESS_S + 2  # pyright: ignore[reportPrivateUsage]
        while time.monotonic() < renewed_until:
            assert not scene.requests, scene.requests
            await asyncio.sleep(2.0)
            await scene.speaking(scene.second, active=True, reason="heartbeat")
        await scene.speaking(scene.second, active=False, reason="cancelled")
        await _until_answered(scene, scene.first)

    scene = _run(monkeypatch, "heartbeat", script, held=set())
    assert not [line for line in scene.timeline if "voice.turn_refused" in line]
    assert scene.requests == [[FIRST_CLOSE_TEXT]], scene.requests
    assert _replies(scene) == [(scene.answered(scene.first), _answer(1))]


def test_the_owner_leaving_lets_a_held_reply_go_at_once(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """T5: the owner leaves while holding the floor; the held reply goes ahead then,
    not at the floor's TTL. Reddening values: the reply asked a TTL later, or never."""
    del data_dir
    asked_after: list[float] = []

    async def script(scene: _Scene) -> None:
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.speaking(scene.second, active=True)
        await scene.first_decoded()
        await _until(lambda: scene.stored_user(scene.first), "the first stored", 15.0)
        await _quiet_for(scene, 0.3)
        transport = _RecordingTransport.current
        assert transport is not None
        deliver = pipeline.owner_left_deliver(transport.webrtc_connection)
        assert deliver is not None
        left = time.monotonic()

        async def leave() -> None:
            await deliver()

        task = asyncio.create_task(leave())
        await _until(lambda: bool(scene.requests), "the held reply asked", 10.0)
        asked_after.append(time.monotonic() - left)
        await _until_answered(scene, scene.first)
        with suppress(asyncio.CancelledError, TimeoutError):
            await asyncio.wait_for(task, 10.0)

    scene = _run(monkeypatch, "owner-left", script, held=set())
    assert asked_after[0] < 1.0, asked_after
    assert scene.requests == [[FIRST_CLOSE_TEXT]], scene.requests


def test_a_recording_still_arriving_on_the_data_channel_keeps_the_floor(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """T5: no `user_speaking` at all (an older page): the second recording's pieces,
    arriving over the data channel for longer than the floor's TTL, keep its floor, so
    the first message's reply waits for it and one reply answers both. Reddening
    values: the first answered alone while the second still arrives."""
    del data_dir

    async def script(scene: _Scene) -> None:
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.audio_turn("begin", scene.second, 0)
        await scene.first_decoded()
        await _until(lambda: scene.stored_user(scene.first), "the first stored", 15.0)
        seq = 1
        arriving_until = time.monotonic() + pipeline.USER_FLOOR_TTL_S + 2
        while time.monotonic() < arriving_until:
            assert not scene.requests, f"asked while the second arrives: {scene.requests}"
            # One sample of silence a second: a slow upload of the recording's opening.
            await scene.audio_turn("chunk", scene.second, seq, b"\x00\x00")
            seq += 1
            await asyncio.sleep(1.0)
        await scene.audio_turn("chunk", scene.second, seq, SECOND_CLOSE_PCM)
        await scene.audio_turn("end", scene.second, seq + 1)
        await _until_answered(scene, scene.first, scene.second)

    scene = _run(monkeypatch, "dc-chunks", script, held=set())
    assert scene.requests == [[FIRST_CLOSE_TEXT, SECOND_CLOSE_TEXT]], scene.requests
    assert scene.answered(scene.first) == scene.answered(scene.second)
    assert len(_replies(scene)) == 1, _replies(scene)


def test_a_reply_its_chain_let_go_of_is_not_held_again_by_the_owner_speaking_on(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """The chain's cap lets the held reply go while the owner still speaks; they stop,
    then speak again while that reply is being written. It is recorded as written, not
    stopped and held again, and the chain does not start over while it is in flight.
    Reddening values: a second request for the first message; the first unanswered
    while the owner speaks again."""
    del data_dir
    monkeypatch.setattr(pipeline, "FLOOR_HOLD_CHAIN_CAP_S", 2.0)

    async def heartbeat(scene: _Scene, turn_id: str, seconds: float) -> None:
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            await asyncio.sleep(0.5)
            await scene.speaking(turn_id, active=True, reason="heartbeat")

    async def script(scene: _Scene) -> None:
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.speaking(scene.second, active=True)
        await scene.first_decoded()
        await _until(lambda: scene.stored_user(scene.first), "the first stored", 15.0)
        let_go_by = time.monotonic() + 10.0
        while not scene.requests:
            assert time.monotonic() < let_go_by, "the chain's cap never let the reply go"
            await heartbeat(scene, scene.second, 0.5)
        await scene.speaking(scene.second, active=False, reason="cancelled")
        await asyncio.sleep(0.5)
        await scene.speaking("third", active=True)
        await heartbeat(scene, "third", pipeline.USER_FLOOR_CONFIRMED_S + 1.0)
        scene.gates.setdefault(1, asyncio.Event()).set()
        answered_by = time.monotonic() + 3.0
        while scene.answered(scene.first) is None:
            assert time.monotonic() < answered_by, "the let-go reply was held again"
            await heartbeat(scene, "third", 0.5)
        await scene.speaking("third", active=False, reason="cancelled")

    scene = _run(monkeypatch, "let-go", script, held={1})
    assert scene.requests == [[FIRST_CLOSE_TEXT]], scene.requests
    assert _replies(scene) == [(scene.answered(scene.first), _answer(1))]


def test_a_reply_held_for_a_cough_is_counted_once(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Stage 1's held reply, recorded when the floor is let go, is one conversation
    turn. Reddening values: `therapy_conversation_turns_total` counted when its words
    were held and again when they were recorded."""
    del data_dir
    from therapy.observability import telemetry

    counted: list[str] = []
    record_metric = telemetry.record_metric

    def count(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "therapy_conversation_turns_total":
            counted.append(name)
        return record_metric(name, *args, **kwargs)

    monkeypatch.setattr(telemetry, "record_metric", count)
    scene = _run(monkeypatch, "counted", _cough(stray_interruption=False), held={1})
    assert _replies(scene) == [(scene.answered(scene.first), _answer(1))]
    assert len(counted) == 1, counted


def test_a_request_taking_over_a_let_go_reply_does_not_start_the_chain_over(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """The chain's cap lets the held reply go; the owner stops, then says a second
    message while that reply is still being written, and its request takes the first
    over. Speaking on, they do not hold that one: the chain they began has waited as
    long as one may. Reddening values: both messages unanswered while the owner
    speaks on (the chain started over when the floor was let go, with the first reply
    still in flight)."""
    del data_dir
    monkeypatch.setattr(pipeline, "FLOOR_HOLD_CHAIN_CAP_S", 2.0)

    async def heartbeat(scene: _Scene, turn_id: str, seconds: float) -> None:
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            await asyncio.sleep(0.5)
            await scene.speaking(turn_id, active=True, reason="heartbeat")

    async def script(scene: _Scene) -> None:
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.speaking("cough", active=True)
        await scene.first_decoded()
        await _until(lambda: scene.stored_user(scene.first), "the first stored", 15.0)
        let_go_by = time.monotonic() + 10.0
        while not scene.requests:
            assert time.monotonic() < let_go_by, "the chain's cap never let the reply go"
            await heartbeat(scene, "cough", 0.5)
        await scene.speaking("cough", active=False, reason="cancelled")
        await asyncio.sleep(0.5)
        await scene.speaking(scene.second, active=True)
        await scene.say(scene.second, SECOND_CLOSE_PCM)
        await _until(lambda: len(scene.requests) == 2, "the second asked", 15.0)
        scene.gates.setdefault(1, asyncio.Event()).set()
        await scene.speaking("on", active=True)
        await heartbeat(scene, "on", pipeline.USER_FLOOR_CONFIRMED_S + 1.0)
        scene.gates.setdefault(2, asyncio.Event()).set()
        answered_by = time.monotonic() + 3.0
        while scene.answered(scene.second) is None:
            assert time.monotonic() < answered_by, "held again: the chain started over"
            await heartbeat(scene, "on", 0.5)
        await scene.speaking("on", active=False, reason="cancelled")

    scene = _run(monkeypatch, "take-over-let-go", script, held={1, 2})
    assert scene.requests == [[FIRST_CLOSE_TEXT], [FIRST_CLOSE_TEXT, SECOND_CLOSE_TEXT]], (
        scene.requests
    )
    assert scene.answered(scene.first) == scene.answered(scene.second)


def test_a_manual_http_posted_second_turn_keeps_the_floor_past_ttl_and_coalesces(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Field 2026-12-24: manual PTT turns uploaded via HTTP (`voice_turn_upload_v1`)
    send `audio_turn(begin)` with `capture_mode: 'manual'`, zero data-channel chunks,
    and `audio_turn(end, posted=True)` after HTTP acceptance. With `user_speaking`
    heartbeats carrying `capture_mode: 'manual'`, a 6+ s hold past USER_FLOOR_TTL_S
    keeps the floor without dropping `capture_mode: 'manual'`, and `posted=True`
    completes the floor handoff cleanly so one reply answers both turns in order.
    """
    del data_dir
    monkeypatch.setattr(pipeline, "FLOOR_HOLD_CHAIN_CAP_S", 1.0)
    observed_modes: list[tuple[str, str | None]] = []
    real_stream_check = pipeline.reply_streams_for

    def spy_stream(mode: Any, capture_mode: str | None) -> bool:
        observed_modes.append((str(mode), capture_mode))
        return real_stream_check(mode, capture_mode)

    monkeypatch.setattr(pipeline, "reply_streams_for", spy_stream)
    monkeypatch.setenv("THERAPY_REPLY_STREAMING", "ptt")

    async def script(scene: _Scene) -> None:
        await scene.say(scene.first, FIRST_CLOSE_PCM)
        await scene.handler(
            scene.transport,
            {
                "type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16_000,
                "turn_id": scene.second, "capture_mode": "manual", "live": True,
            },
            "test-client",
        )
        seq = 1
        await scene.handler(
            scene.transport,
            {
                "type": "user_speaking", "active": True, "turn_id": scene.second,
                "seq": seq, "reason": "onset", "capture_mode": "manual", "client_heard_ms": 0,
            },
            "test-client",
        )
        await scene.first_decoded()
        await _until(lambda: scene.stored_user(scene.first), "the first stored", 15.0)
        hold_until = time.monotonic() + pipeline.USER_FLOOR_TTL_S + 1.5
        while time.monotonic() < hold_until:
            assert not scene.requests, f"asked while manual hold still speaking: {scene.requests}"
            await asyncio.sleep(1.5)
            seq += 1
            await scene.handler(
                scene.transport,
                {
                    "type": "user_speaking", "active": True, "turn_id": scene.second,
                    "seq": seq, "reason": "heartbeat", "capture_mode": "manual", "client_heard_ms": 0,
                },
                "test-client",
            )
        seq += 1
        await scene.handler(
            scene.transport,
            {
                "type": "user_speaking", "active": False, "turn_id": scene.second,
                "seq": seq, "reason": "endpoint", "capture_mode": "manual", "client_heard_ms": 0,
            },
            "test-client",
        )
        # Simulate HTTP POST voice-turns upload + empty posted close on data channel.
        intake = MemoryStore().voice_intake(scene.first, include_pcm=False)
        assert intake is not None
        MemoryStore().accept_voice_intake(
            intake.session_id, scene.second, SECOND_CLOSE_PCM, 16_000, capture_mode="manual",
        )
        await scene.handler(
            scene.transport,
            {
                "type": "audio_turn", "phase": "end", "seq": 1, "rate": 16_000,
                "turn_id": scene.second, "posted": True,
            },
            "test-client",
        )
        await _until_answered(scene, scene.first, scene.second)

    scene = _run(monkeypatch, "manual-http-floor", script, held=set())
    assert scene.requests == [[FIRST_CLOSE_TEXT, SECOND_CLOSE_TEXT]], scene.requests
    assert scene.answered(scene.first) == scene.answered(scene.second)
    assert len(_replies(scene)) == 1, _replies(scene)
    assert any(mode == "ptt" and cap == "manual" for mode, cap in observed_modes), observed_modes
    assert all(cap != "hands_free" for _, cap in observed_modes), observed_modes
    for event in ("floor_acquire", "floor_refresh", "floor_release", "tts_admit", "tts_first_bytes", "audio_dequeue"):
        assert any(f"voice.{event} " in line and scene.second in line for line in scene.timeline), scene.timeline


@pytest.mark.parametrize("order", ["live", "delayed-begin", "previous-begin"])
def test_a_manual_release_waits_through_the_empty_stream_close_and_delayed_http_upload(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, order: str,
) -> None:
    del data_dir

    async def script(scene: _Scene) -> None:
        async def onset(turn_id: str) -> None:
            await scene.handler(scene.transport, {
                "type": "user_speaking", "turn_id": turn_id, "seq": 0,
                "reason": "onset", "capture_mode": "manual", "active": True,
            }, "test-client")

        async def begin(turn_id: str) -> None:
            await scene.handler(scene.transport, {
                "type": "audio_turn", "turn_id": turn_id, "phase": "begin",
                "seq": 0, "rate": 16_000, "capture_mode": "manual", "live": True,
            }, "test-client")

        if order == "previous-begin":
            await onset(scene.first)
            await scene.speaking(scene.first, active=False, reason="endpoint")
            await onset(scene.second)
            await _say_a_held_turn(
                scene.handler, scene.transport, scene.first, FIRST_CLOSE_PCM, capture_mode="manual",
            )
        else:
            await scene.say(scene.first, FIRST_CLOSE_PCM)
            await onset(scene.second)
        if order == "live":
            await begin(scene.second)
        await scene.first_decoded()
        await _until(lambda: scene.stored_user(scene.first), "first words parked", 15.0)
        await scene.speaking(scene.second, active=False, reason="endpoint")
        # A stalled source yields a retained draft. Its empty stream closes before HTTP acceptance.
        await asyncio.sleep(2)
        await scene.speaking(scene.second, active=False, reason="sending")
        if order != "live":
            await begin(scene.second)
        await scene.audio_turn("end", scene.second, 1)
        await asyncio.sleep(2)
        await scene.speaking(scene.second, active=False, reason="sending")
        await asyncio.sleep(1.4)
        assert not scene.requests, "the first reply started while the second recording was sending"
        assert not _replies(scene)
        assert not any("first_pcm_sent" in line for line in scene.timeline)
        intake = MemoryStore().voice_intake(scene.first, include_pcm=False)
        assert intake is not None
        MemoryStore().accept_voice_intake(
            intake.session_id, scene.second, SECOND_CLOSE_PCM, 16_000, capture_mode="manual",
        )
        await _until_answered(scene, scene.first, scene.second)

    scene = _run(monkeypatch, "manual-delayed-http", script, held=set())
    assert scene.requests == [[FIRST_CLOSE_TEXT, SECOND_CLOSE_TEXT]]
    assert scene.answered(scene.first) == scene.answered(scene.second)
    assert _replies(scene) == [(scene.answered(scene.second), _answer(1))]
    assert _covered_by(scene.first) == [(scene.answered(scene.second),)]
    assert [m.get("reply_to_voice_turn_ids") for m in scene.shown()] == [[scene.first, scene.second]]
