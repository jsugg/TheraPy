# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest
from pipecat.frames.frames import MetricsFrame
from pipecat.metrics.metrics import TTFBMetricsData

from tests.suites.integration import test_spoken_text_pipecat as f
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)


@pytest.mark.parametrize(
    ("reply", "muted"),
    [
        ("🎉", False),
        ("🎉", True),
        ("An ordinary reply.", True),
        ("🎉! First sentence.", False),
    ],
)
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_silent_response_cancels_ttfb_without_success(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    reply: str,
    muted: bool,
) -> None:
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(
        f.pipeline, "SmallWebRTCTransport", f.scenario._RecordingTransport
    )
    synthesis = f._install_production_voice(monkeypatch)
    ended = asyncio.Event()
    services: list[Any] = []
    initial: list[float] = []
    audio_starts: list[float] = []
    samples: list[float] = []
    measuring = False
    original_process = f.pipeline._SharedVoiceKokoroTTSService.process_frame
    original_audio = f.pipeline._SharedVoiceKokoroTTSService._audio_frame
    original_tts = f.pipeline._SharedVoiceKokoroTTSService.run_tts
    original_push = f.pipeline._SharedVoiceKokoroTTSService.push_frame

    async def tts(self: Any, text: str, context_id: str) -> Any:
        if not initial:
            initial.append(self._first_audio_metrics[context_id]._start_ttfb_time)
        async for frame in original_tts(self, text, context_id):
            yield frame

    async def audio(self: Any, *args: Any) -> Any:
        audio_starts.append(self._first_audio_metrics[args[2]]._start_ttfb_time)
        return await original_audio(self, *args)

    async def push(self: Any, frame: f.Frame, *args: Any, **kwargs: Any) -> Any:
        if measuring and isinstance(frame, MetricsFrame):
            samples.extend(
                metric.value
                for metric in frame.data
                if isinstance(metric, TTFBMetricsData) and metric.processor == self.name
            )
        return await original_push(self, frame, *args, **kwargs)

    async def watch(self: Any, frame: f.Frame, direction: f.FrameDirection) -> None:
        nonlocal measuring
        if (
            isinstance(frame, f.LLMFullResponseStartFrame)
            and direction == f.FrameDirection.DOWNSTREAM
        ):
            measuring = True
        await original_process(self, frame, direction)
        if (
            isinstance(frame, f.LLMFullResponseEndFrame)
            and direction == f.FrameDirection.DOWNSTREAM
        ):
            services.append(self)
            ended.set()

    class Reply(f.pipeline.DeterministicTestLLM):
        async def process_frame(
            self, frame: f.Frame, direction: f.FrameDirection
        ) -> None:
            if not isinstance(frame, f.LLMContextFrame):
                await super().process_frame(frame, direction)
                return
            await f.FrameProcessor.process_frame(self, frame, direction)
            start = f.LLMFullResponseStartFrame()
            start.skip_tts = muted
            await self.push_frame(start)
            text_frame = f.LLMTextFrame(text=reply)
            text_frame.skip_tts = muted
            await self.push_frame(text_frame)
            end = f.LLMFullResponseEndFrame()
            end.skip_tts = muted
            await self.push_frame(end)

    monkeypatch.setattr(f.pipeline._SharedVoiceKokoroTTSService, "push_frame", push)
    monkeypatch.setattr(f.pipeline._SharedVoiceKokoroTTSService, "run_tts", tts)
    monkeypatch.setattr(f.pipeline._SharedVoiceKokoroTTSService, "_audio_frame", audio)
    monkeypatch.setattr(f.pipeline._SharedVoiceKokoroTTSService, "process_frame", watch)
    monkeypatch.setattr(f.pipeline, "make_llm_service", Reply)

    async def deliver(handler: Any, transport: object) -> None:
        if muted:
            await handler(transport, {"type": "voice_replies", "enabled": False}, "c")
        await handler(transport, {"type": "user_text", "text": "Please answer."}, "c")
        await asyncio.wait_for(ended.wait(), 5)
        service = services[0]
        assert service._metrics._start_ttfb_time == 0
        audible = reply.startswith("🎉!")
        if audible:
            assert audio_starts == initial
            assert initial[0] > 0
            assert len(samples) == 1
            assert samples[0] > 0
        else:
            previous = service._metrics._last_ttfb_time
            if muted:
                print(
                    "muted TEXT control",
                    synthesis.requests,
                    "pending",
                    service._metrics._start_ttfb_time,
                    "sample",
                    previous,
                )
            assert synthesis.requests == []
            assert previous == 0
            assert samples == []
            await service.process_frame(
                f.pipeline.InterruptionFrame(), f.FrameDirection.DOWNSTREAM
            )
            assert service._metrics._last_ttfb_time == previous
            assert samples == []

    with f.finalizing_runner(5) as runner:
        f.scenario._run_bot_with_delivery(monkeypatch, deliver, runner=runner)


@pytest.mark.parametrize(
    "sentences",
    [("An ordinary reply.",), ("First sentence.", "Last sentence.")],
)
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_ordinary_reply_emits_first_audio_before_response_end_reset(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    sentences: tuple[str, ...],
) -> None:
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(
        f.pipeline, "SmallWebRTCTransport", f.scenario._RecordingTransport
    )
    f._install_production_voice(monkeypatch)
    events: list[str] = []
    samples: list[float] = []
    bootstrap: list[float] = []
    measuring = False
    ended = asyncio.Event()

    class Synthesis(f._DelegatedSynthesis):
        def synthesize(self, text: str, **kwargs: Any) -> f.SynthesisStream:
            stream = super().synthesize(text, **kwargs)
            wording = text.strip()
            events.append("request:" + wording)

            def deliver_pcm() -> None:
                events.append("pcm:" + wording)
                pcm = f.np.full(2400, 0.25, dtype=f.np.float32)
                stream.deliver(f._service_audio(0, pcm))
                stream.deliver(f._SERVICE_DONE)

            asyncio.get_running_loop().call_later(0.025, deliver_pcm)
            return stream

    synthesis = Synthesis()
    monkeypatch.setattr(f.inference, "inference_client", lambda: synthesis)
    voice = f.pipeline._SharedVoiceKokoroTTSService
    original_process = voice.process_frame
    original_push = voice.push_frame

    async def push(self: Any, frame: f.Frame, *args: Any, **kwargs: Any) -> Any:
        if isinstance(frame, MetricsFrame):
            for metric in frame.data:
                if (
                    isinstance(metric, TTFBMetricsData)
                    and metric.processor == self.name
                ):
                    if measuring:
                        events.append("first-audio-sample")
                        samples.append(metric.value)
                    else:
                        bootstrap.append(metric.value)
        return await original_push(self, frame, *args, **kwargs)

    async def process(self: Any, frame: f.Frame, direction: f.FrameDirection) -> None:
        nonlocal measuring
        if isinstance(frame, f.LLMFullResponseStartFrame):
            measuring = True
            events.append("response-start")
        boundary = isinstance(frame, f.LLMFullResponseEndFrame) and (
            direction == f.FrameDirection.DOWNSTREAM
        )
        if boundary:
            events.append("end-enter")
        await original_process(self, frame, direction)
        if boundary:
            events.append("end-return")
            ended.set()

    monkeypatch.setattr(voice, "push_frame", push)
    monkeypatch.setattr(voice, "process_frame", process)

    class Reply(f.pipeline.DeterministicTestLLM):
        async def process_frame(
            self, frame: f.Frame, direction: f.FrameDirection
        ) -> None:
            if not isinstance(frame, f.LLMContextFrame):
                await super().process_frame(frame, direction)
                return
            await f.FrameProcessor.process_frame(self, frame, direction)
            await self.push_frame(f.LLMFullResponseStartFrame())
            await self.push_frame(f.LLMTextFrame(text=" ".join(sentences)))
            await self.push_frame(f.LLMFullResponseEndFrame())

    monkeypatch.setattr(f.pipeline, "make_llm_service", Reply)

    async def deliver(handler: Any, transport: object) -> None:
        await handler(transport, {"type": "user_text", "text": "Please answer."}, "c")
        await asyncio.wait_for(ended.wait(), 5)

    with f.finalizing_runner(5) as runner:
        f.scenario._run_bot_with_delivery(monkeypatch, deliver, runner=runner)

    print(
        json.dumps(
            {
                "sentences": sentences,
                "bootstrap": bootstrap,
                "samples": samples,
                "events": events,
            }
        )
    )
    assert [r["text"].strip() for r in synthesis.requests] == list(sentences)
    assert len(samples) == 1
    assert all(math.isfinite(sample) and sample > 0 for sample in samples)
    assert events.index("end-enter") < events.index("pcm:" + sentences[-1])
    assert events.index("pcm:" + sentences[-1]) < events.index("end-return")
    assert events.index("first-audio-sample") < events.index("end-return")
