"""AC-4: a reply whose synthesis is slow is not reported finished before its audio.

Pipecat's TTS base treats a few seconds with nothing queued as the end of the
reply and pushes ``TTSStoppedFrame``. On a loaded host a sentence can take
longer than that to synthesize, and the archiver, which finalizes on that
frame, published the reply text-only while its audio was still being made
(2026-10-10 red: the audio played and was never archived).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.services.kokoro.tts import KokoroTTSSettings
from pipecat.tests.utils import run_test

from therapy.integrations.pipecat import pipeline

#: Just past pipecat's 3 s idle default; the 2026-10-10 fallback took 9.2 s.
SYNTHESIS_S = 3.5


class _SlowVoice(pipeline._SharedVoiceKokoroTTSService):  # pyright: ignore[reportPrivateUsage]
    """The production voice, with a synthesis that is slow to its first audio."""

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame]:
        del text
        await asyncio.sleep(SYNTHESIS_S)
        yield TTSAudioRawFrame(
            audio=b"\x01\x02" * 240,
            sample_rate=24_000,
            num_channels=1,
            context_id=context_id,
        )


def test_a_slow_sentence_is_not_reported_finished_before_its_audio() -> None:
    pipeline.prewarm_tts()
    voice = _SlowVoice(
        settings=KokoroTTSSettings(
            voice=pipeline.voice_for("en", None),
            language=pipeline.LANGUAGE_ENUM["en"],
        )
    )

    downstream, _ = asyncio.run(
        run_test(
            voice,
            frames_to_send=[
                LLMFullResponseStartFrame(),
                TextFrame(text="I am here."),
                LLMFullResponseEndFrame(),
            ],
        )
    )

    order = [
        type(frame).__name__
        for frame in downstream
        if isinstance(frame, TTSAudioRawFrame | TTSStoppedFrame)
    ]
    print(f"AC4_SLOW_SENTENCE order={order} synthesis_s={SYNTHESIS_S}", flush=True)
    assert order[:1] == ["TTSAudioRawFrame"], (
        f"the reply was reported finished before its first audio: {order}"
    )
    assert order.count("TTSStoppedFrame") == 1, f"one reply, one stop: {order}"
    assert order[-1] == "TTSStoppedFrame", f"the reply never reported its end: {order}"
