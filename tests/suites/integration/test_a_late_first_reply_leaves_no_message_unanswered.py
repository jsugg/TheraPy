"""A voice message accepted while the reply to the one before it is still being
produced is answered, once, however long the model takes with the first.

Production mode: the real recogniser path against a supervised stand-in service.
The stand-in model holds its first answer until the second message has begun and
`late_s` more, either before it says it has begun or, as the hosted providers do,
after. A first reply not yet recorded when the second message begins is held back,
and one reply answers both (owner decision 2026-12-10).
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, cast

import pytest
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from tests.suites.integration.inference_decoder_fixture import (
    FIRST_CLOSE_PCM,
    FIRST_CLOSE_TEXT,
    SECOND_CLOSE_PCM,
    SECOND_CLOSE_TEXT,
)
from tests.suites.integration.test_voice_turn_pipeline import (
    _a_stand_in_recogniser,  # pyright: ignore[reportPrivateUsage]
    _a_stand_in_service,  # pyright: ignore[reportPrivateUsage]
    _answer_keyed_to,  # pyright: ignore[reportPrivateUsage]
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _Connection,  # pyright: ignore[reportPrivateUsage]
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
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore

pytestmark = [
    pytest.mark.integration,
    pytest.mark.needs_container,
    pytest.mark.usefixtures("fixed_session_artifacts"),
]

_ANSWERED_AFTER_THE_LATE_REPLY_WITHIN_S = 20.0
_WATCHED_FOR_S = 120.0
_FIRST_ANSWER = "A long day, then. What made it long?"
_OPENING_WORDS = "Hello. "
_SECOND_ANSWER = "Tired too. Where do you feel it most?"


def _row(turn_id: str) -> tuple[object, ...] | None:
    intake = MemoryStore().voice_intake(turn_id, include_pcm=False)
    if intake is None:
        return None
    return (
        intake.state,
        intake.attempts,
        intake.outcome,
        intake.claim_token is not None,
        intake.assistant_turn_id,
    )


def _sent_to_the_page() -> list[object]:
    transport = _RecordingTransport.current
    assert transport is not None
    return list(transport.output_processor.messages)


@pytest.mark.parametrize(
    "framing",
    ["late-to-begin", "begun-then-late", "blank-then-late", "worded-then-late"],
    ids=lambda framing: framing,
)
@pytest.mark.parametrize("late_s", [0.0, 0.15, 0.6, 2.0, 5.0])
def test_a_message_accepted_while_the_first_reply_is_late_is_answered_once(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    late_s: float,
    framing: str,
) -> None:
    """`blank-then-late`: a whitespace-only chunk first, which is no word.
    `worded-then-late`: a first word streamed before the hold, as a hosted model
    streams its opening while the owner starts speaking again.

    Observation window: from the first message sent until both are answered or
    `_WATCHED_FOR_S`; then the store, the wire and the model's requests are read once.
    Reddening values: the first answered with the deadline's apology and the second
    about 90 s after it was sent, as at 339cd791; with `late_s` above 0, anything but
    one stored reply, the model's answer to a request holding both messages, bound
    to both recordings and shown once; a third request. With `late_s` 0 the first
    answer is released at once and the second sent once it is on the wire: the
    control, two replies in order."""
    del data_dir
    # Unique per case: a turn delivered by an earlier case in this process reads as
    # one already answered, and its barge-in never happens.
    FIRST, SECOND = f"late-first-{late_s}-{framing}", f"late-second-{late_s}-{framing}"
    socket, log = _a_stand_in_recogniser(
        monkeypatch,
        warm_horizon_s=pipeline.pending_turn_admission_budget_s(),
        decoder="create_close_messages_decoder",
    )
    started = time.monotonic()
    timeline: list[str] = []

    def note(line: str) -> None:
        timeline.append(f"{time.monotonic() - started:7.3f} {line}")

    requests: list[list[str]] = []
    second_begun = asyncio.Event()
    at_the_relay: list[str] = []
    before_the_hold = {
        "late-to-begin": [],
        "begun-then-late": ["start"],
        "blank-then-late": ["start", "\n "],
        "worded-then-late": ["start", _OPENING_WORDS],
    }[framing]
    first_answer = (
        f"{_OPENING_WORDS}{_FIRST_ANSWER}"
        if framing == "worded-then-late"
        else _FIRST_ANSWER
    )

    class Provider(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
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
            note(f"MODEL request #{len(requests)}: {requests[-1][-3:]}")
            first = len(requests) == 1
            if first and framing != "late-to-begin":
                await self.push_frame(LLMFullResponseStartFrame())
            if first and framing == "blank-then-late":
                await self.push_frame(LLMTextFrame(text="\n "))
            if first and framing == "worded-then-late":
                await self.push_frame(LLMTextFrame(text=_OPENING_WORDS))
            if first and late_s:
                await second_begun.wait()
                await asyncio.sleep(late_s)
            if first:
                note("MODEL first answer released")
            if not first or framing == "late-to-begin":
                await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(
                LLMTextFrame(text=_FIRST_ANSWER if first else _SECOND_ANSWER)
            )
            await self.push_frame(LLMFullResponseEndFrame())

    class Relay(pipeline.BotTextRelay):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if direction != FrameDirection.DOWNSTREAM:
                return
            if isinstance(frame, LLMFullResponseStartFrame):
                at_the_relay.append("start")
            elif isinstance(frame, LLMTextFrame):
                at_the_relay.append(frame.text)

    def voice(_settings: object, **_: object) -> FrameProcessor:
        return pipeline._DeterministicTestTTS()  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(pipeline, "make_llm_service", Provider)
    monkeypatch.setattr(pipeline, "BotTextRelay", Relay)
    monkeypatch.setattr(pipeline, "_bind_connection_voice", voice)
    emit = pipeline.emit_event

    def record(event_name: str, **fields: Any) -> None:
        emit(event_name, **fields)
        if event_name.startswith("voice."):
            keep = {
                k: v
                for k, v in fields.items()
                if k
                in {
                    "turn_id",
                    "client_turn_id",
                    "outcome",
                    "reason",
                    "kind",
                    "phase",
                    "state",
                    "error_type",
                }
            }
            note(f"EVENT {event_name} {keep}")

    monkeypatch.setattr(pipeline, "emit_event", record)
    accepted_at: dict[str, float] = {}
    answered_at: dict[str, float] = {}
    second_begun_at: list[float] = []
    release = log.with_suffix(".release-first")

    async def watch_store() -> None:
        last: dict[str, object] = {}
        while True:
            for turn_id in (FIRST, SECOND):
                row = _row(turn_id)
                if row != last.get(turn_id):
                    last[turn_id] = row
                    note(
                        f"STORE {turn_id} (state, attempts, outcome, claimed, reply)={row}"
                    )
                    if row is not None and row[4] is not None:
                        answered_at.setdefault(turn_id, time.monotonic())
            await asyncio.sleep(0.05)

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        async def witnessing(transport: object, message: object, sender: str) -> None:
            await handler(transport, message, sender)
            payload = cast("Mapping[str, object]", message)
            if payload.get("turn_id") == SECOND and payload.get("phase") == "begin":
                note("SECOND begin handled")
                second_begun_at.append(time.monotonic())
                second_begun.set()

        watcher = asyncio.create_task(watch_store())
        try:
            async with _a_stand_in_service(socket):
                await _durable_acceptance(handler, transport)
                await _say_a_held_turn(handler, transport, FIRST, FIRST_CLOSE_PCM)
                accepted_at[FIRST] = time.monotonic()
                note("SENT first")
                await _until(
                    lambda: log.exists() and "start first" in log.read_text(),
                    "the first decode",
                    15.0,
                )
                release.touch()
                await _until(lambda: bool(requests), "the first dispatched", 20.0)
                if late_s:
                    await _until(
                        lambda: at_the_relay == before_the_hold,
                        f"the relay holding {before_the_hold}",
                        10.0,
                    )
                else:
                    await _until(
                        lambda: any(
                            _is_assistant_transcript(message)
                            for message in _sent_to_the_page()
                        ),
                        "the first answer on the wire",
                        10.0,
                    )
                await _say_a_held_turn(witnessing, transport, SECOND, SECOND_CLOSE_PCM)
                accepted_at[SECOND] = time.monotonic()
                note("SENT second")
                deadline = time.monotonic() + _WATCHED_FOR_S
                while (
                    len(answered_at) < 2
                    and time.monotonic() < deadline
                    and not watcher.done()
                ):
                    await asyncio.sleep(0.05)
        finally:
            if watcher.done():
                watcher.result()
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher

    try:
        with finalizing_runner(5.0) as scenario_runner:
            _run_bot_with_delivery(monkeypatch, deliver, runner=scenario_runner)
    finally:
        note(f"END rows first={_row(FIRST)} second={_row(SECOND)}")
        print(f"\n[late {late_s} {framing}] requests={requests}")
        print("\n".join(timeline))

    assert set(answered_at) == {FIRST, SECOND}, (
        f"left unanswered for {_WATCHED_FOR_S} s: { ({FIRST, SECOND} - set(answered_at)) }"
    )
    store = MemoryStore()
    first_intake = store.voice_intake(FIRST, include_pcm=False)
    second_intake = store.voice_intake(SECOND, include_pcm=False)
    assert first_intake is not None
    assert second_intake is not None
    assert first_intake.session_id == second_intake.session_id
    turns = store.session_turns(first_intake.session_id)
    replies = [
        (turn["id"], str(turn["text"])) for turn in turns if turn["role"] == "assistant"
    ]
    assert pipeline.reply_deadline_note() not in [text for _, text in replies], replies
    shown = [
        cast("Mapping[str, object]", message)
        for message in _sent_to_the_page()
        if _is_assistant_transcript(message)
    ]
    wired = [(payload.get("id"), payload.get("text")) for payload in shown]
    assert wired == replies, f"replies on the wire: {wired}"
    assert len(requests) == 2, f"model requests: {requests}"
    assert requests == [
        [FIRST_CLOSE_TEXT],
        [FIRST_CLOSE_TEXT, SECOND_CLOSE_TEXT],
    ], requests
    if not late_s:
        assert replies == [
            (first_intake.assistant_turn_id, first_answer),
            (second_intake.assistant_turn_id, _SECOND_ANSWER),
        ], f"stored replies, in commit order: {replies}"
    else:
        assert replies == [(second_intake.assistant_turn_id, _SECOND_ANSWER)], (
            f"stored replies, in commit order: {replies}"
        )
        assert first_intake.assistant_turn_id == second_intake.assistant_turn_id, (
            first_intake,
            second_intake,
        )
        assert [payload.get("reply_to_voice_turn_ids") for payload in shown] == [
            [FIRST, SECOND]
        ], shown
        with sqlite3.connect(store.db_path) as connection:
            covered = connection.execute(
                "SELECT covered_by_reply FROM turns WHERE client_turn_id = ?"
                " AND role = 'user'",
                (FIRST,),
            ).fetchall()
        assert covered == [(second_intake.assistant_turn_id,)], covered
        assert second_begun_at
        assert second_begun_at[0] < min(answered_at.values()), (
            "the second began only after a reply was stored"
        )
    waited = answered_at[SECOND] - accepted_at[SECOND]
    assert waited < late_s + _ANSWERED_AFTER_THE_LATE_REPLY_WITHIN_S, (
        f"the second waited {waited:.1f} s"
    )


@pytest.mark.parametrize("returns", [False, True], ids=["stays", "returns"])
def test_a_voice_message_begun_while_a_typed_reply_has_no_word_yet_is_answered_once(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, returns: bool
) -> None:
    """The same rule for a typed message: the model has begun its reply to typed A
    and holds its words until voice message B has begun and 2 s more.

    One reply whose request holds both messages covers both (lead's ruling): A's own
    reply has no word yet when B's request takes over from it.

    Observation window: from A sent until B is answered or `_WATCHED_FOR_S`; then the
    store and the model's requests are read once. Reddening values: other than one
    stored reply, from a request holding A's and B's words once each and in order;
    the deadline's apology; B answered 20 s or more after it was sent; A still owed
    a reply by the return path's own rule (`owed_reconnect_reply`).

    `returns`: the owner then comes back to the conversation, and the return path
    (`_answer_owed_turn`) runs to its end. Reddening values: anything asked of the
    model, said or stored for A on the return."""
    del data_dir
    late_s = 2.0
    TYPED, SECOND = "I typed this first.", "typed-then-voice-second"
    socket, _log = _a_stand_in_recogniser(
        monkeypatch,
        warm_horizon_s=pipeline.pending_turn_admission_budget_s(),
        decoder="create_close_messages_decoder",
    )
    started = time.monotonic()
    timeline: list[str] = []

    def note(line: str) -> None:
        timeline.append(f"{time.monotonic() - started:7.3f} {line}")

    requests: list[list[str]] = []
    second_begun = asyncio.Event()
    at_the_relay: list[str] = []

    class Provider(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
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
            note(f"MODEL request #{len(requests)}: {requests[-1][-3:]}")
            first = len(requests) == 1
            await self.push_frame(LLMFullResponseStartFrame())
            if first:
                await second_begun.wait()
                await asyncio.sleep(late_s)
                note("MODEL first answer released")
            await self.push_frame(
                LLMTextFrame(text=_FIRST_ANSWER if first else _SECOND_ANSWER)
            )
            await self.push_frame(LLMFullResponseEndFrame())

    class Relay(pipeline.BotTextRelay):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if direction == FrameDirection.DOWNSTREAM and isinstance(
                frame, LLMFullResponseStartFrame
            ):
                at_the_relay.append("start")

    def voice(_settings: object, **_: object) -> FrameProcessor:
        return pipeline._DeterministicTestTTS()  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(pipeline, "make_llm_service", Provider)
    monkeypatch.setattr(pipeline, "BotTextRelay", Relay)
    monkeypatch.setattr(pipeline, "_bind_connection_voice", voice)
    emit = pipeline.emit_event

    obligations: list[tuple[object, object]] = []

    def record(event_name: str, **fields: Any) -> None:
        emit(event_name, **fields)
        if event_name == "voice.reply_obligation":
            obligations.append((fields.get("operation"), fields.get("outcome")))
        if event_name.startswith("voice."):
            keep = {
                k: v
                for k, v in fields.items()
                if k in {"turn_id", "client_turn_id", "outcome", "reason", "phase"}
            }
            note(f"EVENT {event_name} {keep}")

    monkeypatch.setattr(pipeline, "emit_event", record)
    sent_at: list[float] = []

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        async def witnessing(transport: object, message: object, sender: str) -> None:
            await handler(transport, message, sender)
            payload = cast("Mapping[str, object]", message)
            if payload.get("turn_id") == SECOND and payload.get("phase") == "begin":
                note("SECOND begin handled")
                second_begun.set()

        async with _a_stand_in_service(socket):
            await _durable_acceptance(handler, transport)
            await handler(transport, {"type": "user_text", "text": TYPED}, "c")
            note("SENT typed")
            await _until(lambda: bool(requests), "the typed message dispatched", 20.0)
            await _until(lambda: at_the_relay == ["start"], "A's reply begun", 10.0)
            await _say_a_held_turn(witnessing, transport, SECOND, SECOND_CLOSE_PCM)
            sent_at.append(time.monotonic())
            note("SENT second")
            deadline = time.monotonic() + _WATCHED_FOR_S
            while _row(SECOND) is None or _row(SECOND)[4] is None:  # pyright: ignore[reportOptionalSubscript]
                if time.monotonic() >= deadline:
                    break
                await asyncio.sleep(0.05)
            note(f"STORE second={_row(SECOND)}")

    before_the_return: list[tuple[object, ...]] = []
    said_on_return: list[object] = []

    async def come_back(handler: _AppMessageHandler, transport: object) -> None:
        del handler, transport
        async with _a_stand_in_service(socket):
            for task in asyncio.all_tasks():
                if task.get_name() == "therapy-reply-obligation":
                    note("RETURN obligation armed")
                    await task
            if ("fire", "sent") in obligations:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not any(
                    _is_assistant_transcript(message) for message in _sent_to_the_page()
                ):
                    await asyncio.sleep(0.05)
            said_on_return.extend(
                message
                for message in _sent_to_the_page()
                if _is_assistant_transcript(message)
            )

    try:
        with finalizing_runner(5.0) as scenario_runner:
            _run_bot_with_delivery(monkeypatch, deliver, runner=scenario_runner)
        if returns:
            intake = MemoryStore().voice_intake(SECOND, include_pcm=False)
            assert intake is not None
            before_the_return.extend(
                tuple(turn.values())
                for turn in MemoryStore().session_turns(intake.session_id)
            )
            asked_before = len(requests)
            note("RETURN")
            with finalizing_runner(5.0) as scenario_runner:
                _run_bot_with_delivery(
                    monkeypatch,
                    come_back,
                    new_session=False,
                    resume_session_id=intake.session_id,
                    resume_session_resolved=True,
                    runner=scenario_runner,
                )
            after = [
                tuple(turn.values())
                for turn in MemoryStore().session_turns(intake.session_id)
            ]
            print(f"\n[return] obligations={obligations} said={said_on_return}")
            assert requests[asked_before:] == [], f"asked on the return: {requests}"
            assert said_on_return == [], f"said on the return: {said_on_return}"
            assert after == before_the_return, f"stored on the return: {after}"
            return
    finally:
        second_intake = MemoryStore().voice_intake(SECOND, include_pcm=False)
        turns = (
            [
                (turn["id"], turn["role"], turn["text"], turn.get("answers_turn_id"))
                for turn in MemoryStore().session_turns(second_intake.session_id)
            ]
            if second_intake is not None
            else []
        )
        print(f"\n[typed then voice] requests={requests}\nturns={turns}")
        print("\n".join(timeline))

    assert second_intake is not None
    (typed_row,) = [
        turn_id for turn_id, role, text, _ in turns if role == "user" and text == TYPED
    ]
    owed = MemoryStore().owed_reconnect_reply(
        second_intake.session_id, turn_id=cast(int, typed_row)
    )
    print(f"owed_reconnect_reply(A's row {typed_row}) = {owed}")
    replies = [
        (turn_id, text) for turn_id, role, text, _ in turns if role == "assistant"
    ]
    assert replies == [(second_intake.assistant_turn_id, _SECOND_ANSWER)], turns
    assert pipeline.reply_deadline_note() not in [text for _, text in replies], replies
    assert len(requests) == 2, f"model requests: {requests}"
    answered_by = requests[1]
    assert answered_by.count(TYPED) == 1, answered_by
    (said,) = [i for i, user in enumerate(answered_by) if SECOND_CLOSE_TEXT in user]
    assert answered_by.index(TYPED) < said, answered_by
    answered = next(
        float(line.split()[0]) for line in timeline if line.split()[1:2] == ["STORE"]
    )
    waited = answered - (sent_at[0] - started)
    assert waited < _ANSWERED_AFTER_THE_LATE_REPLY_WITHIN_S, (
        f"B answered {waited:.1f} s after it was sent"
    )
    assert owed is None, f"A is still owed a reply: row {owed}"


@pytest.mark.parametrize(
    ("first_kind", "second_kind"),
    [("typed", "typed"), ("voice", "typed")],
    ids=["typed-then-typed", "voice-then-typed"],
)
def test_a_message_sent_while_another_reply_has_no_word_yet_is_not_owed_after(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, first_kind: str, second_kind: str
) -> None:
    """Neighbours of the typed-then-voice case: A's reply has begun and holds its
    words until B is sent and 2 s more. Recorded: requests, stored turns, intake rows.

    Observation window: from A sent until the last request is answered or
    `_WATCHED_FOR_S`; then the owner returns and the return path runs to its end.
    Reddening values: the deadline's apology; a user row still owed by
    `owed_reconnect_reply`; a voice intake not completed with a reply; anything asked,
    said or stored on the return."""
    del data_dir
    assert second_kind == "typed"
    late_s = 2.0
    FIRST = f"neighbour-first-{first_kind}"
    TYPED_A, TYPED_B = "I typed this first.", "And I typed this after."
    socket, log = _a_stand_in_recogniser(
        monkeypatch,
        warm_horizon_s=pipeline.pending_turn_admission_budget_s(),
        decoder="create_close_messages_decoder",
    )
    started = time.monotonic()
    timeline: list[str] = []

    def note(line: str) -> None:
        timeline.append(f"{time.monotonic() - started:7.3f} {line}")

    requests: list[list[str]] = []
    answered: list[int] = []
    second_sent = asyncio.Event()
    at_the_relay: list[str] = []

    class Provider(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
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
            note(f"MODEL request #{number}: {requests[-1][-3:]}")
            await self.push_frame(LLMFullResponseStartFrame())
            if number == 1:
                await second_sent.wait()
                await asyncio.sleep(late_s)
                note("MODEL first answer released")
            await self.push_frame(
                LLMTextFrame(text=_FIRST_ANSWER if number == 1 else _SECOND_ANSWER)
            )
            await self.push_frame(LLMFullResponseEndFrame())
            answered.append(number)

    class Relay(pipeline.BotTextRelay):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if direction == FrameDirection.DOWNSTREAM and isinstance(
                frame, LLMFullResponseStartFrame
            ):
                at_the_relay.append("start")

    def voice(_settings: object, **_: object) -> FrameProcessor:
        return pipeline._DeterministicTestTTS()  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(pipeline, "make_llm_service", Provider)
    monkeypatch.setattr(pipeline, "BotTextRelay", Relay)
    monkeypatch.setattr(pipeline, "_bind_connection_voice", voice)
    emit = pipeline.emit_event
    obligations: list[tuple[object, object]] = []

    def record(event_name: str, **fields: Any) -> None:
        emit(event_name, **fields)
        if event_name == "voice.reply_obligation":
            obligations.append((fields.get("operation"), fields.get("outcome")))
        if event_name.startswith("voice."):
            keep = {
                k: v
                for k, v in fields.items()
                if k in {"turn_id", "client_turn_id", "outcome", "reason", "phase"}
            }
            note(f"EVENT {event_name} {keep}")

    monkeypatch.setattr(pipeline, "emit_event", record)
    session: list[str] = []

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        async with _a_stand_in_service(socket):
            await _durable_acceptance(handler, transport)
            if first_kind == "typed":
                await handler(transport, {"type": "user_text", "text": TYPED_A}, "c")
            else:
                await _say_a_held_turn(handler, transport, FIRST, FIRST_CLOSE_PCM)
                await _until(
                    lambda: log.exists() and "start first" in log.read_text(),
                    "the first decode",
                    15.0,
                )
                log.with_suffix(".release-first").touch()
            note("SENT first")
            await _until(lambda: bool(requests), "the first dispatched", 20.0)
            await _until(lambda: at_the_relay == ["start"], "A's reply begun", 10.0)
            await handler(transport, {"type": "user_text", "text": TYPED_B}, "c")
            note("SENT second")
            second_sent.set()
            deadline = time.monotonic() + _WATCHED_FOR_S
            while time.monotonic() < deadline and not (
                len(requests) >= 2 and answered and answered[-1] == len(requests)
            ):
                await asyncio.sleep(0.05)
            note(f"SETTLED requests={len(requests)} answered={answered}")

    said_on_return: list[object] = []

    async def come_back(handler: _AppMessageHandler, transport: object) -> None:
        del handler, transport
        async with _a_stand_in_service(socket):
            for task in asyncio.all_tasks():
                if task.get_name() == "therapy-reply-obligation":
                    note("RETURN obligation armed")
                    await task
            if ("fire", "sent") in obligations:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not any(
                    _is_assistant_transcript(message) for message in _sent_to_the_page()
                ):
                    await asyncio.sleep(0.05)
            said_on_return.extend(
                message
                for message in _sent_to_the_page()
                if _is_assistant_transcript(message)
            )

    def stored() -> list[tuple[object, ...]]:
        return [
            (turn["id"], turn["role"], turn["text"], turn.get("covered_by_reply"))
            for turn in MemoryStore().session_turns(session[0])
        ]

    before: list[tuple[object, ...]] = []
    owed: list[int | None] = []
    try:
        with finalizing_runner(5.0) as scenario_runner:
            _run_bot_with_delivery(monkeypatch, deliver, runner=scenario_runner)
        store = MemoryStore()
        session.extend(str(row["id"]) for row in store.sessions())
        assert len(session) == 1, session
        before.extend(stored())
        owed.append(store.owed_reconnect_reply(session[0]))
        asked = len(requests)
        note("RETURN")
        with finalizing_runner(5.0) as scenario_runner:
            _run_bot_with_delivery(
                monkeypatch,
                come_back,
                new_session=False,
                resume_session_id=session[0],
                resume_session_resolved=True,
                runner=scenario_runner,
            )
    finally:
        intake = MemoryStore().voice_intake(FIRST, include_pcm=False)
        print(
            f"\n[{first_kind} then {second_kind}] requests={requests}"
            f"\nturns={before}\nowed={owed} intake={intake}"
            f"\nobligations={obligations} said on return={said_on_return}"
        )
        print("\n".join(timeline))

    texts = [text for _, role, text, _ in before if role == "assistant"]
    assert pipeline.reply_deadline_note() not in texts, before
    assert owed == [None], f"owed after both were answered: {owed}, turns={before}"
    if first_kind == "voice":
        assert intake is not None
        assert intake.state == "completed", intake
        assert intake.assistant_turn_id is not None, intake
    assert requests[asked:] == [], f"asked on the return: {requests}"
    assert said_on_return == [], f"said on the return: {said_on_return}"
    assert stored() == before, f"stored on the return: {stored()}"


def test_a_typed_message_answered_elsewhere_before_the_voice_reply_covering_it(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Typed A, then voice B while A's reply has no word: B's request replaces A's and
    its reply covers A. Before B's reply is written, a second connection to the same
    conversation (another tab) opens: A is owed then, so its return courtesy answers A.
    Then B's words are released, and its commit meets A already answered.

    Observation window: from A sent until B's intake completes or `_WATCHED_FOR_S`,
    the second connection run to its end inside it; then the store and both wires are
    read once. Reddening values: A or B answered other than exactly once; B's answer
    lost or stored twice; anything left owed; a reply on a wire that is not stored
    with the same words."""
    del data_dir
    TYPED, SECOND = "I typed this first.", "answered-elsewhere-second"
    courtesy_answer = "About what you typed: tell me more."
    socket, _log = _a_stand_in_recogniser(
        monkeypatch,
        warm_horizon_s=pipeline.pending_turn_admission_budget_s(),
        decoder="create_close_messages_decoder",
    )
    started = time.monotonic()
    timeline: list[str] = []

    def note(line: str) -> None:
        timeline.append(f"{time.monotonic() - started:7.3f} {line}")

    requests: list[list[str]] = []
    second_begun = asyncio.Event()
    answered_elsewhere = asyncio.Event()
    at_the_relay: list[str] = []

    class Provider(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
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
            note(f"MODEL request #{number}: {requests[-1][-3:]}")
            await self.push_frame(LLMFullResponseStartFrame())
            if number == 1:
                await second_begun.wait()
                await asyncio.sleep(2.0)
            elif number == 2:
                await answered_elsewhere.wait()
            note(f"MODEL answer #{number} released")
            words = {1: _FIRST_ANSWER, 2: _SECOND_ANSWER, 3: courtesy_answer}
            await self.push_frame(LLMTextFrame(text=words.get(number, _SECOND_ANSWER)))
            await self.push_frame(LLMFullResponseEndFrame())

    class Relay(pipeline.BotTextRelay):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if direction == FrameDirection.DOWNSTREAM and isinstance(
                frame, LLMFullResponseStartFrame
            ):
                at_the_relay.append("start")

    def voice(_settings: object, **_: object) -> FrameProcessor:
        return pipeline._DeterministicTestTTS()  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(pipeline, "make_llm_service", Provider)
    monkeypatch.setattr(pipeline, "BotTextRelay", Relay)
    monkeypatch.setattr(pipeline, "_bind_connection_voice", voice)
    emit = pipeline.emit_event

    def record(event_name: str, **fields: Any) -> None:
        emit(event_name, **fields)
        if event_name.startswith("voice.") or "error" in fields:
            keep = {
                k: v
                for k, v in fields.items()
                if k
                in {"turn_id", "outcome", "reason", "operation", "error_type", "pc_id"}
            }
            note(f"EVENT {event_name} {keep}")

    monkeypatch.setattr(pipeline, "emit_event", record)
    transports: list[_RecordingTransport] = []
    session: list[str] = []
    typed_row: list[int] = []

    def a_answered() -> bool:
        return bool(typed_row) and bool(_answer_keyed_to(typed_row[0]))

    async def the_other_tab(handler: _AppMessageHandler, transport: object) -> None:
        del handler
        transports.append(cast(_RecordingTransport, transport))
        for task in asyncio.all_tasks():
            if task.get_name() == "therapy-reply-obligation":
                note("TAB obligation armed")
                await task
        await _until(a_answered, "A answered by the other tab's return", 20.0)
        note("TAB A answered")
        answered_elsewhere.set()

    async def first_tab(handler: _AppMessageHandler, transport: object) -> None:
        transports.append(cast(_RecordingTransport, transport))

        async def witnessing(transport: object, message: object, sender: str) -> None:
            await handler(transport, message, sender)
            payload = cast("Mapping[str, object]", message)
            if payload.get("turn_id") == SECOND and payload.get("phase") == "begin":
                note("SECOND begin handled")
                second_begun.set()

        async with _a_stand_in_service(socket):
            await _durable_acceptance(handler, transport)
            await handler(transport, {"type": "user_text", "text": TYPED}, "c")
            note("SENT typed")
            await _until(lambda: bool(requests), "the typed message dispatched", 20.0)
            await _until(lambda: at_the_relay == ["start"], "A's reply begun", 10.0)
            await _say_a_held_turn(witnessing, transport, SECOND, SECOND_CLOSE_PCM)
            note("SENT second")
            await _until(lambda: len(requests) >= 2, "B's request at the model", 20.0)
            intake = MemoryStore().voice_intake(SECOND, include_pcm=False)
            assert intake is not None
            session.append(intake.session_id)
            typed_row.extend(
                cast(int, turn["id"])
                for turn in MemoryStore().session_turns(session[0])
                if turn["role"] == "user" and turn["text"] == TYPED
            )
            note(f"TAB opens: owed={MemoryStore().owed_reconnect_reply(session[0])}")
            other = asyncio.create_task(
                pipeline.run_bot(
                    cast(SmallWebRTCConnection, _Connection()),
                    new_session=False,
                    resume_session_id=session[0],
                    resume_session_resolved=True,
                )
            )
            try:
                await asyncio.wait_for(asyncio.shield(other), 60.0)
            finally:
                answered_elsewhere.set()
            note("TAB closed")
            deadline = time.monotonic() + _WATCHED_FOR_S
            while time.monotonic() < deadline:
                row = _row(SECOND)
                if row is not None and row[0] == "completed":
                    break
                await asyncio.sleep(0.05)
            note(f"STORE second={_row(SECOND)}")

    deliveries = [first_tab, the_other_tab]

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        await deliveries.pop(0)(handler, transport)

    try:
        with finalizing_runner(5.0) as scenario_runner:
            _run_bot_with_delivery(monkeypatch, deliver, runner=scenario_runner)
    finally:
        rows = (
            [
                (t["id"], t["role"], t["text"], t.get("answers_turn_id"))
                for t in MemoryStore().session_turns(session[0])
            ]
            if session
            else []
        )
        wired = [
            [
                (m.get("id"), m.get("text"))
                for m in (
                    cast("Mapping[str, object]", message)
                    for message in t.output_processor.messages
                    if _is_assistant_transcript(message)
                )
            ]
            for t in transports
        ]
        print(
            f"\n[answered elsewhere] requests={requests}\nturns={rows}\nwired={wired}"
        )
        print("\n".join(timeline))

    replies = [
        (turn_id, text) for turn_id, role, text, _ in rows if role == "assistant"
    ]
    intake = MemoryStore().voice_intake(SECOND, include_pcm=False)
    assert intake is not None
    assert intake.state == "completed", intake
    keyed_to_a = _answer_keyed_to(typed_row[0])
    assert keyed_to_a == [courtesy_answer], f"A's answers: {keyed_to_a}"
    bound = [text for turn_id, text in replies if turn_id == intake.assistant_turn_id]
    assert bound == [_SECOND_ANSWER], f"B's answer: {bound}, replies={replies}"
    assert len(replies) == 2, f"stored replies: {replies}"
    assert MemoryStore().owed_reconnect_reply(session[0]) is None, rows
    for on_the_wire in wired:
        for said in on_the_wire:
            assert said in replies, f"said, not stored: {said}; stored {replies}"


def test_a_return_courtesy_replaced_before_its_first_word_never_answers_it_twice(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """A courtesy never replaces a request in flight (it is admitted with
    `may_replace=False`), so the replacement there is the other way round: typed A was
    left unanswered when its connection went; on the owner's return the courtesy for
    A begins and has no word yet when voice message B begins, and B's request replaces
    it (`take_over`'s early return for a reconnect token). Then the owner returns again.

    Observation window: from the return until B's intake completes or
    `_WATCHED_FOR_S`, then 10 s more for an answer to A on that connection; then the
    second return run to its end; then the store and the wires are read once.
    Reddening values: B answered other than once; A answered more than once, or
    still owed after the second return; a reply said that is not stored."""
    del data_dir
    TYPED, SECOND = "I typed this before I left.", "courtesy-replaced-second"
    socket, _log = _a_stand_in_recogniser(
        monkeypatch,
        warm_horizon_s=pipeline.pending_turn_admission_budget_s(),
        decoder="create_close_messages_decoder",
    )
    store = MemoryStore()
    session = store.create_session()
    typed_row = store.add_turn(session, "user", "text", "en", TYPED)
    started = time.monotonic()
    timeline: list[str] = []

    def note(line: str) -> None:
        timeline.append(f"{time.monotonic() - started:7.3f} {line}")

    requests: list[list[str]] = []
    second_begun = asyncio.Event()
    at_the_relay: list[str] = []

    class Provider(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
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
            note(f"MODEL request #{number}: {requests[-1][-3:]}")
            await self.push_frame(LLMFullResponseStartFrame())
            if number == 1:
                await second_begun.wait()
                await asyncio.sleep(2.0)
            note(f"MODEL answer #{number} released")
            await self.push_frame(
                LLMTextFrame(text=f"Answer {number}: {requests[-1][-1]}")
            )
            await self.push_frame(LLMFullResponseEndFrame())

    class Relay(pipeline.BotTextRelay):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if direction == FrameDirection.DOWNSTREAM and isinstance(
                frame, LLMFullResponseStartFrame
            ):
                at_the_relay.append("start")

    def voice(_settings: object, **_: object) -> FrameProcessor:
        return pipeline._DeterministicTestTTS()  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(pipeline, "make_llm_service", Provider)
    monkeypatch.setattr(pipeline, "BotTextRelay", Relay)
    monkeypatch.setattr(pipeline, "_bind_connection_voice", voice)
    emit = pipeline.emit_event

    def record(event_name: str, **fields: Any) -> None:
        emit(event_name, **fields)
        if event_name.startswith("voice."):
            keep = {
                k: v
                for k, v in fields.items()
                if k in {"turn_id", "outcome", "reason", "operation", "error_type"}
            }
            note(f"EVENT {event_name} {keep}")

    monkeypatch.setattr(pipeline, "emit_event", record)
    wires: list[list[tuple[object, object]]] = []

    def said(transport: object) -> list[tuple[object, object]]:
        return [
            (payload.get("id"), payload.get("text"))
            for payload in (
                cast("Mapping[str, object]", message)
                for message in cast(
                    _RecordingTransport, transport
                ).output_processor.messages
                if _is_assistant_transcript(message)
            )
        ]

    async def come_back(handler: _AppMessageHandler, transport: object) -> None:
        async def witnessing(transport: object, message: object, sender: str) -> None:
            await handler(transport, message, sender)
            payload = cast("Mapping[str, object]", message)
            if payload.get("turn_id") == SECOND and payload.get("phase") == "begin":
                note("SECOND begin handled")
                second_begun.set()

        async with _a_stand_in_service(socket):
            await _until(lambda: bool(requests), "A's courtesy at the model", 20.0)
            await _until(lambda: at_the_relay == ["start"], "A's courtesy begun", 10.0)
            await _say_a_held_turn(witnessing, transport, SECOND, SECOND_CLOSE_PCM)
            note("SENT second")
            deadline = time.monotonic() + _WATCHED_FOR_S
            while time.monotonic() < deadline:
                row = _row(SECOND)
                if row is not None and row[0] == "completed":
                    break
                await asyncio.sleep(0.05)
            note(f"STORE second={_row(SECOND)}")
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and not _answer_keyed_to(typed_row):
                await asyncio.sleep(0.05)
            note(
                f"A after the return: answers={_answer_keyed_to(typed_row)} "
                f"owed={MemoryStore().owed_reconnect_reply(session)}"
            )
        wires.append(said(transport))

    async def come_back_again(handler: _AppMessageHandler, transport: object) -> None:
        del handler
        async with _a_stand_in_service(socket):
            for task in asyncio.all_tasks():
                if task.get_name() == "therapy-reply-obligation":
                    note("RETURN AGAIN obligation armed")
                    await task
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and len(requests) > asked_before[0]:
                if said(transport):
                    break
                await asyncio.sleep(0.05)
        wires.append(said(transport))

    def stored() -> list[tuple[object, ...]]:
        return [
            (turn["id"], turn["role"], turn["text"])
            for turn in MemoryStore().session_turns(session)
        ]

    asked_before: list[int] = []
    try:
        for delivery in (come_back, come_back_again):
            if delivery is come_back_again:
                asked_before.append(len(requests))
                note("RETURN AGAIN")
            with finalizing_runner(5.0) as scenario_runner:
                _run_bot_with_delivery(
                    monkeypatch,
                    delivery,
                    new_session=False,
                    resume_session_id=session,
                    resume_session_resolved=True,
                    runner=scenario_runner,
                )
    finally:
        print(
            f"\n[courtesy replaced] requests={requests}\nturns={stored()}"
            f"\nkeyed to A={_answer_keyed_to(typed_row)} wires={wires}"
        )
        print("\n".join(timeline))

    intake = MemoryStore().voice_intake(SECOND, include_pcm=False)
    assert intake is not None
    assert intake.state == "completed", intake
    replies = [
        (turn_id, text) for turn_id, role, text in stored() if role == "assistant"
    ]
    keyed = _answer_keyed_to(typed_row)
    owed = MemoryStore().owed_reconnect_reply(session)
    bound = [text for turn_id, text in replies if turn_id == intake.assistant_turn_id]
    assert len(bound) == 1, f"B's answer: {bound}, replies={replies}"
    assert len(keyed) == 1, f"answers keyed to A: {keyed}, replies={replies}"
    assert len(replies) == 2, f"stored replies: {replies}"
    assert owed is None, f"owed after the second return: row {owed}"
    for on_the_wire in wires:
        for line in on_the_wire:
            assert line in replies, f"said, not stored: {line}; stored {replies}"


_CHAINS = {
    "typed-voice-typed": ("typed", "voice", "typed"),
    "typed-typed-voice": ("typed", "typed", "voice"),
    "typed-voice-voice": ("typed", "voice", "voice"),
    "typed-voice-typed-voice": ("typed", "voice", "typed", "voice"),
    "courtesy-voice-typed": ("left", "voice", "typed"),
    "typed-voice-write-fails": ("typed", "voice"),
}


@pytest.mark.parametrize("chain", list(_CHAINS))
def test_each_message_of_a_chain_sent_while_the_reply_has_no_word_is_answered_once(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, chain: str
) -> None:
    """Each message after the first is sent while the request before it has begun and
    has no word yet; every request holds its words until the last message is sent.
    `left`: typed A was left unanswered by an earlier connection, so the chain starts
    with A's return courtesy, whose row the next request excludes (the successor's
    context filter). `write-fails`: the first commit of a combined reply fails once.
    Then the owner returns.

    Observation window: from the first message until every request is answered and
    every recording completed, or `_WATCHED_FOR_S`; then the return run to its end;
    then the store is read once. Reddening values: a user row answered other than
    exactly once (keyed answer, `covered_by_reply`, or intake binding); anything owed
    after the chain, except the excluded row of `left`, or after the return; the
    deadline's apology; the return asking anything when nothing was owed before it,
    or answering more than what was owed."""
    del data_dir
    kinds = _CHAINS[chain]
    socket, log = _a_stand_in_recogniser(
        monkeypatch,
        warm_horizon_s=pipeline.pending_turn_admission_budget_s(),
        decoder="create_close_messages_decoder",
    )
    log.with_suffix(".release-first").touch()
    voices = iter(
        [
            (f"chain-{chain}-first-voice", FIRST_CLOSE_PCM),
            (f"chain-{chain}-second-voice", SECOND_CLOSE_PCM),
        ]
    )
    plan: list[tuple[str, str, bytes]] = []
    for index, kind in enumerate(kinds):
        if kind == "voice":
            turn_id, pcm = next(voices)
            plan.append(("voice", turn_id, pcm))
        else:
            plan.append((kind, f"Typed message {index + 1} of {chain}.", b""))
    store = MemoryStore()
    session: list[str] = []
    if kinds[0] == "left":
        session.append(store.create_session())
        store.add_turn(session[0], "user", "text", "en", plan[0][1])
    commits: list[tuple[int, ...]] = []
    if chain.endswith("write-fails"):
        commit = MemoryStore.commit_voice_reply

        def fail_once(self: MemoryStore, *args: Any, **kwargs: Any) -> Any:
            commits.append(tuple(kwargs.get("covered_turn_ids", ())))
            if len(commits) == 1:
                raise OSError("a transient write failure of the combined reply")
            return commit(self, *args, **kwargs)

        monkeypatch.setattr(MemoryStore, "commit_voice_reply", fail_once)
    started = time.monotonic()
    timeline: list[str] = []

    def note(line: str) -> None:
        timeline.append(f"{time.monotonic() - started:7.3f} {line}")

    requests: list[list[str]] = []
    answered: list[int] = []
    starts: list[int] = []
    all_sent = asyncio.Event()

    class Provider(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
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
            note(f"MODEL request #{number}: {requests[-1]}")
            await self.push_frame(LLMFullResponseStartFrame())
            await all_sent.wait()
            await self.push_frame(LLMTextFrame(text=f"Answer {number}."))
            await self.push_frame(LLMFullResponseEndFrame())
            answered.append(number)
            note(f"MODEL answer #{number} released")

    class Relay(pipeline.BotTextRelay):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if direction == FrameDirection.DOWNSTREAM and isinstance(
                frame, LLMFullResponseStartFrame
            ):
                starts.append(len(requests))

    def voice(_settings: object, **_: object) -> FrameProcessor:
        return pipeline._DeterministicTestTTS()  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(pipeline, "make_llm_service", Provider)
    monkeypatch.setattr(pipeline, "BotTextRelay", Relay)
    monkeypatch.setattr(pipeline, "_bind_connection_voice", voice)
    emit = pipeline.emit_event
    obligations: list[tuple[object, object]] = []

    def record(event_name: str, **fields: Any) -> None:
        emit(event_name, **fields)
        if event_name == "voice.reply_obligation":
            obligations.append((fields.get("operation"), fields.get("outcome")))
        if event_name.startswith("voice."):
            keep = {
                k: v
                for k, v in fields.items()
                if k in {"turn_id", "outcome", "reason", "error_type"}
            }
            note(f"EVENT {event_name} {keep}")

    monkeypatch.setattr(pipeline, "emit_event", record)
    recordings = [turn_id for kind, turn_id, _ in plan if kind == "voice"]

    def completed() -> bool:
        return all(
            (row := _row(turn_id)) is not None and row[0] == "completed"
            for turn_id in recordings
        )

    async def a_request_begun(before: int) -> None:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not (
            len(requests) > before and starts and starts[-1] == len(requests)
        ):
            await asyncio.sleep(0.05)
        note(f"requests={len(requests)} begun={starts}")

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        async with _a_stand_in_service(socket):
            await _durable_acceptance(handler, transport)
            for kind, words, pcm in plan:
                before = len(requests)
                if kind == "typed":
                    await handler(transport, {"type": "user_text", "text": words}, "c")
                elif kind == "voice":
                    await _say_a_held_turn(handler, transport, words, pcm)
                note(f"SENT {kind} {words}")
                await a_request_begun(before)
            all_sent.set()
            deadline = time.monotonic() + _WATCHED_FOR_S
            while time.monotonic() < deadline and not (
                completed() and answered and answered[-1] == len(requests)
            ):
                await asyncio.sleep(0.05)
            note(f"SETTLED answered={answered} completed={completed()}")

    async def come_back(handler: _AppMessageHandler, transport: object) -> None:
        del handler, transport
        async with _a_stand_in_service(socket):
            for task in asyncio.all_tasks():
                if task.get_name() == "therapy-reply-obligation":
                    await task
            if ("fire", "sent") in obligations[fired_before[0] :]:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not (
                    len(requests) > asked_before[0]
                    and answered
                    and answered[-1] == len(requests)
                ):
                    await asyncio.sleep(0.05)

    def settlement() -> list[tuple[object, ...]]:
        with sqlite3.connect(MemoryStore().db_path) as connection:
            return connection.execute(
                "SELECT id, role, text, client_turn_id, answers_turn_id, covered_by_reply "
                "FROM turns WHERE session_id = ? ORDER BY id",
                (session[0],),
            ).fetchall()

    asked_before: list[int] = []
    fired_before: list[int] = []
    before: list[tuple[object, ...]] = []
    owed_before: list[int | None] = []
    try:
        with finalizing_runner(5.0) as scenario_runner:
            if session:
                _run_bot_with_delivery(
                    monkeypatch,
                    deliver,
                    new_session=False,
                    resume_session_id=session[0],
                    resume_session_resolved=True,
                    runner=scenario_runner,
                )
            else:
                _run_bot_with_delivery(monkeypatch, deliver, runner=scenario_runner)
                session.extend(str(row["id"]) for row in MemoryStore().sessions())
        assert len(session) == 1, session
        before.extend(settlement())
        owed_before.append(MemoryStore().owed_reconnect_reply(session[0]))
        asked_before.append(len(requests))
        fired_before.append(len(obligations))
        note(f"RETURN owed={owed_before[0]}")
        with finalizing_runner(5.0) as scenario_runner:
            _run_bot_with_delivery(
                monkeypatch,
                come_back,
                new_session=False,
                resume_session_id=session[0],
                resume_session_resolved=True,
                runner=scenario_runner,
            )
    finally:
        print(
            f"\n[chain {chain}] requests={requests} commits={commits}"
            f"\nbefore the return={before}\nowed before the return={owed_before}"
            f"\nafter={settlement() if session else None}\nobligations={obligations}"
        )
        print("\n".join(timeline))

    after = settlement()
    replies = {row[0]: row[2] for row in after if row[1] == "assistant"}
    assert pipeline.reply_deadline_note() not in replies.values(), replies
    for row_id, role, text, client_turn_id, _key, covered in after:
        if role != "user":
            continue
        keyed = [r[0] for r in after if r[4] == row_id]
        intake = (
            MemoryStore().voice_intake(str(client_turn_id), include_pcm=False)
            if client_turn_id in recordings
            else None
        )
        bound = [] if intake is None else [intake.assistant_turn_id]
        answers = {*keyed, *([covered] if covered is not None else []), *bound}
        assert len(answers) == 1, (
            f"row {row_id} {text!r} answered by {answers}: {after}"
        )
    assert MemoryStore().owed_reconnect_reply(session[0]) is None, after
    asked_on_return = requests[asked_before[0] :]
    if kinds[0] != "left":
        assert owed_before[0] is None, f"owed after the chain: row {owed_before[0]}"
    if owed_before[0] is None:
        assert asked_on_return == [], f"asked on the return: {asked_on_return}"
        assert after == before, f"stored on the return: {after}"
    else:
        assert len(asked_on_return) == 1, f"asked on the return: {asked_on_return}"
    if kinds[0] == "left":
        (left,) = [row for row in after if row[2] == plan[0][1]]
        assert left[5] is None, f"the excluded row was marked covered: {left}"
