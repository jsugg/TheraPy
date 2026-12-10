"""The words the live voice archiver sends ahead of a reply's voice, as it sends them."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

from pipecat.frames.frames import (
    Frame,
    OutputTransportMessageUrgentFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from therapy.integrations.pipecat import pipeline

__all__ = ["words_ahead_of_voice"]


def words_ahead_of_voice(turn_id: int, session_id: str, text: str) -> dict[str, object]:
    """Run the real archiver until it releases the reply's words while its voice is still
    being made, and return that message (its voice never lands here)."""
    pushed: list[Frame] = []
    def persist(_turn: int, _claim: str | None, _pcm: bytes, _rate: int) -> bool:
        return True

    archiver = pipeline.AssistantVoiceArchiver(persist=persist, text_hold_s=0.01)

    async def collect(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        del direction
        pushed.append(frame)

    archiver.push_frame = collect
    execution_id = f"execution-{turn_id}"

    async def speak() -> None:
        down = FrameDirection.DOWNSTREAM
        await archiver.process_frame(
            pipeline._SynthesisExecutionFrame(  # pyright: ignore[reportPrivateUsage]
                turn_id=turn_id, claim_token=None, execution_id=execution_id,
            ),
            down,
        )
        await archiver.process_frame(TTSStartedFrame(context_id=execution_id), down)
        await archiver.process_frame(
            TTSAudioRawFrame(audio=b"\x01\x02", sample_rate=24_000, num_channels=1, context_id=execution_id),
            down,
        )
        await archiver.process_frame(
            OutputTransportMessageUrgentFrame(
                message={
                    "type": "transcript", "role": "assistant", "language": "en", "text": text,
                    "id": turn_id, "session_id": session_id, "audio_pending": True,
                    "_synthesis_id": execution_id,
                }
            ),
            down,
        )
        for _ in range(200):
            if any(isinstance(frame, OutputTransportMessageUrgentFrame) for frame in pushed):
                return
            await asyncio.sleep(0.005)
        raise AssertionError("the archiver never released the words")

    # Its own thread and loop: a sync Playwright test already runs one in this thread.
    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(asyncio.run, speak()).result()
    [words] = [frame.message for frame in pushed if isinstance(frame, OutputTransportMessageUrgentFrame)]
    return dict(words)
