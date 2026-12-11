"""A reply held while the owner holds the floor keeps the tone note of each message it
answers: one reply for two messages is asked with both notes, each before its own
message; a held reply let go to answer alone is asked with its own.

SER switched on against a fake analyser, as in `test_emotion_voice_path`.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration import test_emotion_voice_path as ser_path
from tests.suites.integration import test_voice_turn_pipeline as voice
from tests.utils.fake_ser import FakeAnalyser
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore
from therapy.perception.ser_adapter import SWITCH

FIRST_WORDS = "The first thing I wanted to say."
SECOND_WORDS = "And the second thing, said right after."
NOTE = "voice may sound sad"


def _asked(
    monkeypatch: pytest.MonkeyPatch, data_dir: object, *, second: bool
) -> list[list[dict[str, object]]]:
    """The owner speaks again before the first message's request: with `second`, the
    second message follows; without, the page says it was nothing."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv(SWITCH, "1")
    analyser = FakeAnalyser()

    def from_environment(env: object) -> FakeAnalyser:
        return analyser

    monkeypatch.setattr(pipeline, "analyser_from_environment", from_environment)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", voice._RecordingTransport)  # pyright: ignore[reportPrivateUsage]
    decoded = asyncio.Event()
    utterances = [(FIRST_WORDS, "en", 0.99), (SECOND_WORDS, "en", 0.99)]
    ser_path._stub_whisper(monkeypatch, data_dir, utterances, blocked_until=decoded)  # type: ignore[arg-type]
    seen: list[list[dict[str, object]]] = []

    class Capture(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, LLMContextFrame):
                seen.append(json.loads(json.dumps(frame.context.get_messages())))
            await super().process_frame(frame, direction)

    monkeypatch.setattr(pipeline, "DeterministicTestLLM", Capture)

    async def speaking(handler: object, transport: object, *, seq: int, active: bool, reason: str) -> None:
        await handler(  # type: ignore[operator]
            transport,
            {"type": "user_speaking", "active": active, "turn_id": "ser-second",
             "seq": seq, "reason": reason, "client_heard_ms": 0},
            "test-client",
        )

    async def deliver(handler: object, transport: object) -> None:
        await voice._deliver_audio_turn(handler, transport, "ser-first")  # type: ignore[arg-type]
        assert await voice._await_acks(1) == 1  # pyright: ignore[reportPrivateUsage]
        session = str(voice._recorded_acks()[0]["session_id"])  # type: ignore[index]
        await speaking(handler, transport, seq=1, active=True, reason="onset")
        decoded.set()
        deadline = asyncio.get_running_loop().time() + 10.0
        while not [t for t in MemoryStore().session_turns(session) if t["role"] == "user"]:
            assert asyncio.get_running_loop().time() < deadline, "the first never stored"
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.5)
        assert seen == [], f"asked while the owner held the floor: {seen}"
        if second:
            await voice._deliver_audio_turn(handler, transport, "ser-second")  # type: ignore[arg-type]
            await speaking(handler, transport, seq=2, active=False, reason="endpoint")
        else:
            await speaking(handler, transport, seq=2, active=False, reason="cancelled")
        assert await voice._await_assistant_turns(session, 1, timeout=20.0)  # pyright: ignore[reportPrivateUsage]
        readings = pipeline._emotion_readings[str(data_dir)]  # pyright: ignore[reportPrivateUsage]
        assert await asyncio.to_thread(readings.wait_idle, 5)

    try:
        voice._run_bot_with_delivery(monkeypatch, deliver)  # type: ignore[arg-type]
    finally:
        readings = pipeline._emotion_readings.pop(str(data_dir), None)  # pyright: ignore[reportPrivateUsage]
        if readings is not None:
            readings.close()
    asyncio.run(pipeline.drain_session_finalizers(5.0))
    return seen


def _order(messages: list[dict[str, object]]) -> list[str]:
    """Each tone note and user message, in the order the model reads them."""
    marks: list[str] = []
    for message in messages:
        content = str(message.get("content"))
        if message.get("role") == "system" and NOTE in content:
            marks.append("note")
        elif message.get("role") == "user":
            marks.append(content)
    return marks


def test_one_reply_for_two_messages_is_asked_with_both_tone_notes(
    monkeypatch: pytest.MonkeyPatch, data_dir: object
) -> None:
    """Reddening values: other than one request; a tone note missing, or out of its
    place before its own message."""
    seen = _asked(monkeypatch, data_dir, second=True)
    assert len(seen) == 1, seen
    assert _order(seen[0])[-4:] == ["note", FIRST_WORDS, "note", SECOND_WORDS], seen[0]


def test_a_held_reply_answering_alone_keeps_its_tone_note(
    monkeypatch: pytest.MonkeyPatch, data_dir: object
) -> None:
    """Reddening values: other than one request; its tone note missing."""
    seen = _asked(monkeypatch, data_dir, second=False)
    assert len(seen) == 1, seen
    assert _order(seen[0])[-2:] == ["note", FIRST_WORDS], seen[0]
