# ruff: noqa
# type: ignore
"""Worker warm-up for the measurement: scripted words and a stored clip as the voice."""

import asyncio
import os
import time
import wave
from itertools import count
from pathlib import Path

import numpy as np
import pytest
from pipecat.frames.frames import (
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)

NUMBERS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
CLIPS = ("one_sentence_16k.wav", "dia-largo.wav", "como-estas.wav", "hola-alder.wav")


def last_words(frame):
    for message in reversed(frame.context.get_messages()):
        if message.get("role") == "user":
            content = message.get("content")
            text = content if isinstance(content, str) else " ".join(p.get("text", "") for p in content or [])
            return text.strip().split("\n")[-1][-120:]
    return ""


def create():
    def warm(index):
        from tests.suites.integration.test_voice_turn_pipeline import _simulate_stt_on_release
        from therapy.integrations.pipecat import pipeline
        from therapy.voice.workers.service import _warmup_steps

        def words():
            for turn in count():
                yield f"Place {NUMBERS[(index - 1) % 10]}, message {NUMBERS[turn % 10]}. I had a long day."

        _simulate_stt_on_release(pytest.MonkeyPatch(), words(), delay_s=0.4, quality="high")

        async def answer(self, frame, direction):
            await super(pipeline.DeterministicTestLLM, self).process_frame(frame, direction)
            if not isinstance(frame, LLMContextFrame):
                await self.push_frame(frame, direction)
                return
            delay = Path(os.environ["MEASURE_DELAY"])
            if delay.exists():
                await asyncio.sleep(float(delay.read_text() or 0))
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame(text=f"I heard you say: {last_words(frame)}"))
            await self.push_frame(LLMFullResponseEndFrame())

        clip = Path(os.environ["MEASURE_CLIPS"]) / CLIPS[(index - 1) % 4]
        with wave.open(str(clip), "rb") as source:
            said = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(float)
        at = np.arange(int(len(said) * 1.5)) / 1.5
        voice = np.interp(at, np.arange(len(said)), said).astype("<i2").tobytes()

        async def synthesize(self, context_id, direction):
            await self.push_frame(TTSStartedFrame(context_id=context_id), direction)
            for start in range(0, len(voice), 9600):
                await self.push_frame(
                    TTSAudioRawFrame(
                        audio=voice[start : start + 9600], sample_rate=24_000, num_channels=1, context_id=context_id
                    ),
                    direction,
                )
            await self.push_frame(TTSStoppedFrame(context_id=context_id), direction)

        pipeline.DeterministicTestLLM.process_frame = answer
        pipeline._DeterministicTestTTS._synthesize = synthesize
        durations = {}
        for name, check in _warmup_steps():
            started = time.monotonic()
            check()
            durations[name] = (time.monotonic() - started) * 1000
        return durations

    return warm
