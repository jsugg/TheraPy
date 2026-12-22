"""A message said before the last reply has been spoken is answered knowing that reply.

A reply's words join the model's context as they are spoken. Two recordings that waited out a
lost connection got two replies, and the second was written without the first, which it repeated.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TextFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration.test_voice_turn_pipeline import (
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _simulate_stt_on_release,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore

SAID = ("I am testing again.", "Hello?", "Thank you.")
WITHIN_S = 10.0


@pytest.mark.parametrize("streaming", ["off", "on"])
def test_a_message_before_the_last_reply_is_spoken_is_answered_knowing_it(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, streaming: str
) -> None:
    """Reddening value: the second request without the first reply. The third request, made once
    every voice has finished, checks that no reply entered twice."""
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_REPLY_STREAMING", streaming)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    _simulate_stt_on_release(monkeypatch, SAID)
    model_free, voices_free = asyncio.Event(), asyncio.Event()
    requests: list[list[tuple[str, str]]] = []

    class _HeldModel(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
                await super().process_frame(frame, direction)
                return
            requests.append([
                (str(message.get("role")), str(message.get("content")))
                for message in frame.context.get_messages()
                if isinstance(message, dict) and message.get("role") != "system"
            ])
            reply = f"This is reply number {len(requests)}."
            await model_free.wait()
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame(text=reply))
            await self.push_frame(LLMFullResponseEndFrame())

    class _HeldVoice(pipeline._DeterministicTestTTS):  # pyright: ignore[reportPrivateUsage]
        """Hands a reply's words on once it has spoken them, as the real voices do."""

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, (TextFrame, LLMFullResponseEndFrame)):
                await voices_free.wait()
            await super().process_frame(frame, direction)

    monkeypatch.setattr(pipeline, "DeterministicTestLLM", _HeldModel)
    monkeypatch.setattr(pipeline, "_DeterministicTestTTS", _HeldVoice)
    session_id = MemoryStore().create_session()

    def record() -> None:
        MemoryStore().accept_voice_intake(session_id, str(uuid.uuid4()), b"\x10\x27\xf0\xd8" * 800, 16_000)
        pipeline.wake_voice_intake_owner(session_id)

    def replies() -> list[str]:
        return [str(turn["text"]) for turn in MemoryStore().session_turns(session_id) if turn["role"] == "assistant"]

    async def until(condition: Callable[[], bool], what: str) -> None:
        await _until(condition, what, WITHIN_S)

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        del handler, transport
        try:
            record()
            await until(lambda: len(requests) == 1, "the first request")
            record()
            model_free.set()
            await until(lambda: len(requests) == 2, "the second request")
            voices_free.set()
            await until(lambda: len(replies()) == 2, "the second reply stored")
            await asyncio.sleep(1)
            record()
            await until(lambda: len(requests) == 3, "the third request")
        finally:
            model_free.set()
            voices_free.set()

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(
            monkeypatch, deliver, new_session=False, resume_session_id=session_id,
            resume_session_resolved=True, runner=runner,
        )

    first, second = replies()[:2]
    assert requests[1] == [("user", SAID[0]), ("assistant", first), ("user", SAID[1])]
    assert requests[2] == [
        ("user", SAID[0]), ("assistant", first), ("user", SAID[1]), ("assistant", second), ("user", SAID[2]),
    ]
