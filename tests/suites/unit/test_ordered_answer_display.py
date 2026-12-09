from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest
from pipecat.frames.frames import Frame, OutputTransportMessageUrgentFrame
from pipecat.processors.frame_processor import FrameDirection

from therapy.integrations.pipecat.pipeline import (
    _OrderedAnswerDisplay,  # pyright: ignore[reportPrivateUsage]
)
from therapy.memory.store import MemoryStore, track_display_delivery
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
