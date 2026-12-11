from __future__ import annotations

import asyncio
from collections.abc import Callable

import numpy as np
import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.kokoro.tts import KokoroTTSSettings
from pipecat.transcriptions.language import Language

from tests.utils.type_contracts import MetricCall
from therapy.inference import client as inference
from therapy.inference.client import SynthesisStream
from therapy.inference.protocol import Frame as ServiceFrame
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.observability import MetricsFrameAdapter


class _ScriptedSynthesis:
    def __init__(self, batches: list[list[int]], now: list[float]) -> None:
        self.batches = iter(batches)
        self.now = now
        self.requests: list[str] = []

    def synthesize(self, text: str, **_kwargs: str) -> SynthesisStream:
        sizes = next(self.batches)
        index = len(self.requests)
        self.requests.append(text.strip())

        async def start() -> None:
            self.now[0] = 100.25 + index
            for sequence, size in enumerate(sizes):
                samples = np.full(size, 0.25, dtype=np.float32)
                stream.deliver(
                    ServiceFrame(
                        header={
                            "type": "audio",
                            "id": "test",
                            "seq": sequence,
                            "sample_rate": 24_000,
                        },
                        payload=samples.astype("<f4").tobytes(),
                    )
                )
            stream.deliver(
                ServiceFrame(header={"type": "done", "id": "test"}, payload=b"")
            )

        stream = SynthesisStream(deadline_s=2.0, start=start, cancel=lambda: None)
        return stream


def _voice(
    monkeypatch: pytest.MonkeyPatch, synthesis: _ScriptedSynthesis
) -> pipeline._SharedVoiceKokoroTTSService:  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    monkeypatch.setattr(inference, "inference_client", lambda: synthesis)
    monkeypatch.setattr(
        "pipecat.processors.metrics.frame_processor_metrics.time.time",
        lambda: synthesis.now[0],
    )
    return pipeline._SharedVoiceKokoroTTSService(  # pyright: ignore[reportPrivateUsage]
        settings=KokoroTTSSettings(voice="af_heart", language=Language.EN)
    )


def _through_worker(
    voice: pipeline._SharedVoiceKokoroTTSService,  # pyright: ignore[reportPrivateUsage]
    text: str,
    before_run: Callable[[], None] = lambda: None,
) -> list[TTSAudioRawFrame]:
    audio: list[TTSAudioRawFrame] = []

    class Forwarder(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame):
                audio.append(frame)
            await self.push_frame(frame, direction)

    async def scenario() -> None:
        worker = PipelineWorker(
            Pipeline([voice, Forwarder()]),
            params=PipelineParams(
                enable_metrics=True,
                audio_out_sample_rate=16_000,
                send_initial_empty_metrics=False,
            ),
            observers=[MetricsFrameAdapter()],
            enable_rtvi=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        before_run()
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frames(
                [
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )
            await asyncio.wait_for(running, 3.0)
        finally:
            if not running.done():
                await worker.cancel()
                await running

    asyncio.run(scenario())
    return audio


def _samples(calls: list[MetricCall]) -> list[MetricCall]:
    return [
        call for call in calls if call[0] == "therapy_tts_time_to_first_audio_seconds"
    ]


def test_a_silent_first_sentence_keeps_the_context_clock_until_the_audible_second(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    now = [100.0]
    synthesis = _ScriptedSynthesis([[], [2_400]], now)
    voice = _voice(monkeypatch, synthesis)

    audio = _through_worker(voice, "First sentence. Second sentence.")

    assert synthesis.requests == ["First sentence.", "Second sentence."]
    assert sum(len(frame.audio) for frame in audio) > 0
    assert len({frame.context_id for frame in audio}) == 1
    assert _samples(metric_calls) == [
        (
            "therapy_tts_time_to_first_audio_seconds",
            1.25,
            {"language_group": "unknown", "outcome": "success"},
        )
    ]


@pytest.mark.parametrize("conversion", ["empty", "failure"])
@pytest.mark.parametrize("later_audio", [False, True])
def test_first_audio_waits_for_nonempty_converted_output(
    monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
    conversion: str,
    later_audio: bool,
) -> None:
    now = [100.0]
    first_size = 2 if conversion == "empty" else 2_400
    batches = (
        [[first_size, 2_400]]
        if later_audio and conversion == "empty"
        else [[first_size]]
    )
    if later_audio and conversion == "failure":
        batches.append([2_400])
    synthesis = _ScriptedSynthesis(batches, now)
    voice = _voice(monkeypatch, synthesis)
    real_resampler = voice._resampler  # pyright: ignore[reportPrivateUsage]

    class Resampler:
        calls = 0

        async def resample(
            self, audio: bytes, input_rate: int, output_rate: int
        ) -> bytes:
            call = self.calls
            self.calls += 1
            now[0] = 100.25 + call
            if call == 0 and conversion == "failure":
                raise RuntimeError("synthetic conversion failure")
            return await real_resampler.resample(audio, input_rate, output_rate)

    monkeypatch.setattr(voice, "_resampler", Resampler())
    text = (
        "First sentence. Second sentence."
        if later_audio and conversion == "failure"
        else "First sentence."
    )

    audio = _through_worker(voice, text)

    assert (sum(len(frame.audio) for frame in audio) > 0) == later_audio
    assert _samples(metric_calls) == (
        [
            (
                "therapy_tts_time_to_first_audio_seconds",
                1.25,
                {"language_group": "unknown", "outcome": "success"},
            )
        ]
        if later_audio
        else []
    )
