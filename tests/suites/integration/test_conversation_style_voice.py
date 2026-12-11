"""Conversation style in a live voice conversation: start, live switch, rebuilds, SER."""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path

import pytest
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from tests.fixtures.metrics import MetricCall
from tests.suites.integration import test_emotion_voice_path as emotion_voice
from tests.suites.integration import test_voice_turn_pipeline as voice
from tests.utils.fake_ser import FakeAnalyser, ser_record
from therapy.dialogue import styles
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import (
    PersistedVoiceTurn,
    UserTurnAssembler,
    UserTurnBuffer,
)
from therapy.memory import MemoryStore
from therapy.memory.store import EmotionAnchor, EmotionRecording
from therapy.perception.ser_adapter import EmotionReadings

pytestmark = pytest.mark.integration

SHORT = "# Conversation style: Short and clear"
OPEN = "# Conversation style: Open conversation"
POINT = "# Conversation style: Straight to the point"
SWITCHED = "The user switched style to"


def _style_message(style: str = "ignored") -> dict[str, object]:
    return {"type": "conversation_style", "style": style}


def _typed_turns(
    monkeypatch: pytest.MonkeyPatch,
    steps: list[tuple[str | None, list[dict[str, object]], str]],
    *,
    stored: str = "standard",
) -> list[voice._Dispatch]:  # pyright: ignore[reportPrivateUsage]
    """Run one conversation: before each typed turn, store a style (or not) and
    send the channel messages given; one dispatch per turn comes back."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", voice._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
    dispatched = voice._record_dispatches(monkeypatch)  # pyright: ignore[reportPrivateUsage]
    store = MemoryStore()
    store.set_conversation_style(stored)  # type: ignore[arg-type]
    session_id = store.create_session()

    async def deliver(handler: voice._AppMessageHandler, transport: object) -> None:  # pyright: ignore[reportPrivateUsage]
        for count, (style, messages, text) in enumerate(steps, 1):
            if style is not None:
                await asyncio.to_thread(store.set_conversation_style, style)  # type: ignore[arg-type]
            for message in messages:
                await handler(transport, message, "test-client")
            await handler(transport, {"type": "user_text", "text": text}, "test-client")
            assert await voice._await_assistant_turns(session_id, count)  # pyright: ignore[reportPrivateUsage]

    voice._run_bot_with_delivery(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, deliver, new_session=False, resume_session_id=session_id,
    )
    words = [text for _, _, text in steps]
    return [d for d in dispatched if any(text in d.said("user") for text in words)]


def _prompt(dispatch: voice._Dispatch) -> str:  # pyright: ignore[reportPrivateUsage]
    return dispatch.said("system")[0]


def _notes(dispatch: voice._Dispatch) -> list[str]:  # pyright: ignore[reportPrivateUsage]
    return [content for content in dispatch.said("system") if content.startswith(SWITCHED)]


def test_a_style_chosen_before_the_call_shapes_the_first_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    del data_dir
    [first] = _typed_turns(monkeypatch, [(None, [], "Hello there.")], stored="short_clear")
    assert SHORT in _prompt(first)
    assert _notes(first) == []


def test_a_live_switch_rebuilds_the_prompt_and_notes_the_next_reply_once(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, metric_calls: list[MetricCall],
) -> None:
    del data_dir
    first, second, third = _typed_turns(monkeypatch, [
        (None, [], "First words."),
        ("short_clear", [_style_message("to_the_point")], "Second words."),
        ("to_the_point", [_style_message(), _style_message()], "Third words."),
    ])
    assert OPEN in _prompt(first)
    assert SHORT in _prompt(second)
    assert POINT in _prompt(third)
    assert _notes(second) == [styles.style_switch_note("short_clear", "en")]
    assert _notes(third) == [
        styles.style_switch_note("short_clear", "en"),
        styles.style_switch_note("to_the_point", "en"),
    ]
    for note in _notes(third):
        assert "For your next reply" in note
    accepted = [
        call for call in metric_calls
        if call[0] == "therapy_app_messages_total"
        and call[2].get("type_class") == "conversation_style"
    ]
    assert [call[2]["outcome"] for call in accepted] == ["accepted"] * 3


def test_a_message_naming_an_unchanged_style_appends_nothing(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """The handler trusts the store, not the payload: only a stored change counts."""
    del data_dir
    first, second = _typed_turns(monkeypatch, [
        (None, [_style_message("short_clear")], "First words."),
        (None, [_style_message("standard"), _style_message("to_the_point")], "Second words."),
    ], stored="standard")
    for dispatch in (first, second):
        assert OPEN in _prompt(dispatch)
        assert _notes(dispatch) == []


def test_a_crisis_country_change_keeps_the_style(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    del data_dir
    monkeypatch.delenv("THERAPY_CRISIS_CONTACTS", raising=False)
    monkeypatch.delenv("THERAPY_CRISIS_RESOURCES", raising=False)
    first, second = _typed_turns(monkeypatch, [
        (None, [], "First words."),
        ("short_clear", [_style_message(), {"type": "crisis_country", "country": "BR"}], "Second words."),
    ])
    assert OPEN in _prompt(first)
    assert "CVV crisis support: 188" in _prompt(second)
    assert SHORT in _prompt(second)


def test_a_recovery_job_answers_in_the_stored_style(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    store = MemoryStore()
    store.set_conversation_style("short_clear")
    session_id = store.create_session(persona="alder")
    built: list[str] = []
    real = pipeline.build_system_prompt

    def recording(*args: object, **kwargs: object) -> str:
        prompt = real(*args, **kwargs)  # type: ignore[arg-type]
        built.append(prompt)
        return prompt

    monkeypatch.setattr(pipeline, "build_system_prompt", recording)

    async def drive(driven: object) -> None:
        del driven

    run = voice._run_bot_driven(  # pyright: ignore[reportPrivateUsage]
        monkeypatch, drive, session_id=session_id, pc_id="style-recovery",
        join_s=10.0, recovering=True,
    )
    assert run.returned, run
    assert run.failure is None, run
    assert built, "the recovery job built no prompt"
    assert SHORT in built[0]
    assert "Alder" in built[0]


@pytest.mark.parametrize(("stored", "noted"), [("short_clear", False), ("standard", True)])
def test_short_and_clear_sends_no_tone_note_but_still_stores_the_reading(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, stored: str, noted: bool,
) -> None:
    MemoryStore(data_dir).set_conversation_style(stored)  # type: ignore[arg-type]
    seen, session = emotion_voice._voice_turn(monkeypatch, data_dir, FakeAnalyser(["ok"]))  # pyright: ignore[reportPrivateUsage]

    [request] = seen
    notes = [m for m in request if "voice may sound sad" in str(m.get("content"))]
    assert len(notes) == (1 if noted else 0)
    assert (SHORT if stored == "short_clear" else OPEN) in str(request[0]["content"])
    store = MemoryStore(data_dir)
    [turn] = [t for t in store.session_transcript(session) if t["role"] == "user"]
    assert isinstance(turn["id"], int)
    assert [reading["status"] for reading in store.emotion_readings(turn["id"])] == ["ok"]


CLIENT_TURN = "5b4a0c3e-9d0f-4b8a-8f73-0c2d7a1e9b11"
RECORDING = EmotionRecording("s", CLIENT_TURN, "original", "claim", 16_000, 16_000, "a" * 64)


@pytest.mark.parametrize("notes_on", [True, False])
def test_the_assembler_claims_every_reading_and_notes_only_when_allowed(
    monkeypatch: pytest.MonkeyPatch, notes_on: bool,
) -> None:
    stored: list[tuple[int, dict[str, object]]] = []

    def store(anchor: int | EmotionAnchor, record: dict[str, object]) -> None:
        stored.append((anchor.turn_id if isinstance(anchor, EmotionAnchor) else anchor, record))

    readings = EmotionReadings(FakeAnalyser(["ok"]), store)
    readings.start(RECORDING, b"\x10\x00" * 16_000)
    assert readings.wait_idle(5)
    buffer = UserTurnBuffer()
    buffer.add_text("Words.", "en", CLIENT_TURN)

    def persist(
        audio: bytes, text: str, language: str, client_turn_id: str | None,
        claim_token: str | None = None,
    ) -> PersistedVoiceTurn:
        return PersistedVoiceTurn(
            id=5, session_id="s", emotion_recording=RECORDING,
            emotion_anchor=EmotionAnchor(5, "s", "timestamp", CLIENT_TURN, "original", text, RECORDING),
        )

    assembler = UserTurnAssembler(
        buffer, persist_client_turn=persist, emotion=readings,
        emotion_notes=lambda: notes_on,
    )
    forwarded: list[LLMContextFrame] = []

    async def collect(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        if isinstance(frame, LLMContextFrame):
            forwarded.append(frame)

    monkeypatch.setattr(assembler, "push_frame", collect)
    history = [{"role": "system", "content": "prompt"}]
    asyncio.run(assembler.process_frame(
        LLMContextFrame(context=LLMContext(messages=copy.deepcopy(history))),  # type: ignore[arg-type]
        FrameDirection.DOWNSTREAM,
    ))
    [frame] = forwarded
    roles = [m["role"] for m in frame.context.get_messages()]  # type: ignore[index]
    assert roles == (["system", "system", "user"] if notes_on else ["system", "user"])
    assert readings.wait_idle(5)
    assert stored == [(5, ser_record("ok", duration_s=1.0))]
    readings.close()
