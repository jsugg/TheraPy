from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from pipecat.frames.frames import Frame, OutputTransportMessageUrgentFrame
from pipecat.processors.frame_processor import FrameDirection

from therapy.integrations.pipecat.pipeline import (
    _OrderedAnswerDisplay,  # pyright: ignore[reportPrivateUsage]
)
from therapy.memory.store import (
    MemoryStore,
    _peaks_from_pcm,  # pyright: ignore[reportPrivateUsage]
    track_display_delivery,
)
from therapy.voice.protocol import session_state_message


class _Display(_OrderedAnswerDisplay):
    def __init__(self, store: MemoryStore) -> None:
        super().__init__(store, lambda: True, "peer")
        self.sent: list[dict[str, object]] = []

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        assert direction == FrameDirection.DOWNSTREAM
        assert isinstance(frame, OutputTransportMessageUrgentFrame)
        self.sent.append(cast(dict[str, object], frame.message))

    async def send(self, message: dict[str, object], *, replay: bool = False) -> None:
        frame = OutputTransportMessageUrgentFrame(message=message)
        if replay:
            frame.metadata["therapy.display_replay"] = True
        await self.process_frame(frame, FrameDirection.DOWNSTREAM)


@pytest.fixture
def answer(tmp_path: Path) -> tuple[MemoryStore, dict[str, object]]:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    question = store.add_turn(session, "user", "text", "en", "Question")
    with track_display_delivery():
        result = store.commit_answer(session, question, "text", "en", "Answer")
    assert result.turn_id is not None
    return store, {
        "type": "transcript",
        "role": "assistant",
        "session_id": session,
        "id": result.turn_id,
        "text": "Answer",
        "language": "en",
    }


def _acknowledge(store: MemoryStore, display: _Display) -> None:
    (message,) = (event for event in display.sent if event["type"] == "transcript")
    session, answer_id, token = (
        message["session_id"],
        message["id"],
        message["display_token"],
    )
    assert isinstance(session, str)
    assert isinstance(answer_id, int)
    assert isinstance(token, str)
    assert store.acknowledge_answer_display(
        session, answer_id, token, display.generation
    )


def test_retry_attaches_audio_once_to_acknowledged_text(
    answer: tuple[MemoryStore, dict[str, object]],
) -> None:
    store, text = answer

    async def scenario() -> None:
        display = _Display(store)
        await display.send(text)
        _acknowledge(store, display)

        voiced = {**text, "has_audio": True, "peaks": "0.4"}
        await display.send(voiced)
        await display.send(voiced)

        assert display.sent[1:] == [
            {
                **voiced,
                "type": "transcript_audio",
                "owner_generation": display.generation,
            }
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "first_audio", ["none", "inline", "attachment", "attachment-first"]
)
def test_duplicate_answer_replays_are_suppressed(
    answer: tuple[MemoryStore, dict[str, object]], first_audio: str
) -> None:
    store, text = answer

    async def scenario() -> None:
        display = _Display(store)
        voiced = {**text, "has_audio": True}
        attachment = {**voiced, "type": "transcript_audio"}
        if first_audio == "attachment-first":
            await display.send(attachment)
        await display.send(voiced if first_audio == "inline" else text)
        _acknowledge(store, display)
        if first_audio == "attachment":
            await display.send(attachment)
            assert [message["type"] for message in display.sent] == [
                "transcript",
                "transcript_audio",
            ]

        before_replays = list(display.sent)
        replay = text if first_audio == "none" else voiced
        await display.send(replay)
        await display.send(replay, replay=True)
        assert display.sent == before_replays

    asyncio.run(scenario())


def test_new_peer_can_replay_a_delivered_answer_once(
    answer: tuple[MemoryStore, dict[str, object]],
) -> None:
    store, text = answer
    voiced = {**text, "has_audio": True}

    async def scenario() -> None:
        original = _Display(store)
        await original.send(voiced)
        _acknowledge(store, original)

        resumed = _Display(store)
        await resumed.send(voiced)
        assert resumed.sent == []
        await resumed.send(voiced, replay=True)
        await resumed.send(voiced, replay=True)
        assert resumed.sent == [
            {**voiced, "owner_generation": resumed.generation, "presentation_seq": 2}
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "snapshot_has_audio", [False, True], ids=["text-only", "voiced"]
)
def test_snapshot_reply_receives_only_missing_audio(
    answer: tuple[MemoryStore, dict[str, object]], snapshot_has_audio: bool
) -> None:
    store, text = answer
    session, answer_id = text["session_id"], text["id"]
    assert isinstance(session, str)
    assert isinstance(answer_id, int)
    voiced = {**text, "has_audio": True}
    attachment = {**voiced, "type": "transcript_audio"}

    async def scenario() -> None:
        original = _Display(store)
        await original.send(text)
        _acknowledge(store, original)
        if snapshot_has_audio:
            assert store.set_turn_audio(session, answer_id, b"\x01\x00" * 160)

        resumed = _Display(store)
        await resumed.send(
            dict(
                session_state_message(session, True, store.session_transcript(session))
            )
        )
        expected = (
            []
            if snapshot_has_audio
            else [{**attachment, "owner_generation": resumed.generation}]
        )
        await resumed.send(voiced)
        assert resumed.sent[1:] == expected
        await resumed.send(attachment)
        assert resumed.sent[1:] == expected

        await resumed.send(text, replay=True)
        await resumed.send(voiced, replay=True)
        await resumed.send(voiced)
        assert resumed.sent[1:] == expected

    asyncio.run(scenario())


def _varying_pcm(sample_rate: int = 16_000) -> bytes:
    """Speech-shaped mono int16 PCM: quiet lead-in, loud burst, pause, loud peak, quiet tail."""
    segments = [
        np.zeros(sample_rate // 2, dtype="<i2"),
        (
            np.sin(2 * np.pi * 440 * np.arange(sample_rate // 2) / sample_rate) * 24_000
        ).astype("<i2"),
        np.zeros(sample_rate // 4, dtype="<i2"),
        (
            np.sin(2 * np.pi * 660 * np.arange(sample_rate // 2) / sample_rate) * 30_000
        ).astype("<i2"),
        np.zeros(sample_rate // 2, dtype="<i2"),
    ]
    return b"".join(segment.tobytes() for segment in segments)


def test_live_user_and_assistant_voice_transcripts_carry_stored_peaks(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    user_pcm = _varying_pcm(16_000)
    assistant_pcm = _varying_pcm(24_000)
    expected_user_peaks = _peaks_from_pcm(user_pcm)
    expected_assistant_peaks = _peaks_from_pcm(assistant_pcm)

    user_turn_id = store.add_turn(
        session, "user", "voice", "en", "Hello there", audio=user_pcm
    )
    with track_display_delivery():
        first_reply = store.commit_answer(
            session, user_turn_id, "voice", "en", "Inline reply."
        )
    assert first_reply.turn_id is not None
    assert store.set_turn_audio(session, first_reply.turn_id, assistant_pcm, 24_000)

    second_question = store.add_turn(session, "user", "text", "en", "Second question")
    with track_display_delivery():
        second_reply = store.commit_answer(
            session, second_question, "voice", "en", "Two-step reply."
        )
    assert second_reply.turn_id is not None
    assert store.set_turn_audio(session, second_reply.turn_id, assistant_pcm, 24_000)

    async def scenario() -> None:
        display = _Display(store)
        await display.send(
            {
                "type": "transcript",
                "role": "user",
                "modality": "voice",
                "session_id": session,
                "id": user_turn_id,
                "text": "Hello there",
                "language": "en",
                "has_audio": True,
            }
        )
        await display.send(
            {
                "type": "transcript",
                "role": "assistant",
                "modality": "voice",
                "session_id": session,
                "id": first_reply.turn_id,
                "text": "Inline reply.",
                "language": "en",
                "has_audio": True,
            }
        )
        # Acknowledge the first assistant reply so the ordered display outbox admits the second.
        first_msg = display.sent[-1]
        assert store.acknowledge_answer_display(
            session,
            cast(int, first_msg["id"]),
            cast(str, first_msg["display_token"]),
            display.generation,
        )
        await display.send(
            {
                "type": "transcript",
                "role": "user",
                "modality": "text",
                "session_id": session,
                "id": second_question,
                "text": "Second question",
                "language": "en",
            }
        )
        await display.send(
            {
                "type": "transcript",
                "role": "assistant",
                "modality": "voice",
                "session_id": session,
                "id": second_reply.turn_id,
                "text": "Two-step reply.",
                "language": "en",
                "audio_pending": True,
            }
        )
        await display.send(
            {
                "type": "transcript_audio",
                "role": "assistant",
                "modality": "voice",
                "session_id": session,
                "id": second_reply.turn_id,
                "text": "Two-step reply.",
                "language": "en",
                "has_audio": True,
            }
        )

        user_wire, inline_wire, text_wire, preview_wire, attachment_wire = display.sent
        assert user_wire.get("peaks") == expected_user_peaks
        assert user_wire.get("audio_duration_ms") == 2250
        user_values = list(base64.b64decode(cast(str, user_wire["peaks"])))
        assert len(user_values) == 40
        assert max(user_values) > 200
        assert min(user_values) == 0

        assert inline_wire.get("peaks") == expected_assistant_peaks
        assert inline_wire.get("audio_duration_ms") == 2250
        assert "peaks" not in text_wire
        assert "peaks" not in preview_wire
        assert attachment_wire.get("peaks") == expected_assistant_peaks
        assert attachment_wire.get("audio_duration_ms") == 2250

    asyncio.run(scenario())


def test_interrupted_head_replay_carries_stored_peaks(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    pcm = _varying_pcm(24_000)
    expected_peaks = _peaks_from_pcm(pcm)

    first_user = store.add_turn(session, "user", "text", "en", "First")
    with track_display_delivery():
        first_answer = store.commit_answer(session, first_user, "voice", "en", "First answer.")
    assert first_answer.turn_id is not None
    assert store.set_turn_audio(session, first_answer.turn_id, pcm, 24_000)

    second_user = store.add_turn(session, "user", "text", "en", "Second")
    with track_display_delivery():
        second_answer = store.commit_answer(session, second_user, "text", "en", "Second answer.")
    assert second_answer.turn_id is not None

    # Simulate the first answer's publisher exiting before receiving display acknowledgement.
    assert (
        store.reserve_answer_display(
            session, first_answer.turn_id, "a" * 32, store.transcript_generation()
        )
        == "reserved"
    )
    with store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        conn.execute(
            "UPDATE answer_display_outbox SET publisher_owner = ?, publisher_expires = 0 WHERE answer_id = ?",
            ("exited-publisher", first_answer.turn_id),
        )
        conn.commit()

    async def scenario() -> None:
        display = _Display(store)
        await display._relay_interrupted_head(  # pyright: ignore[reportPrivateUsage]
            session, second_answer.turn_id
        )
        replayed = [m for m in display.sent if m.get("id") == first_answer.turn_id]
        assert len(replayed) == 1
        assert replayed[0].get("peaks") == expected_peaks
        assert replayed[0].get("audio_duration_ms") == 2250

    asyncio.run(scenario())
