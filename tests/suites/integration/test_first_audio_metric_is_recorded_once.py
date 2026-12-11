import asyncio

import pytest
from pipecat.frames.frames import EndFrame, Frame, LLMTextFrame, MetricsFrame
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.observers.base_observer import FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tests.utils.type_contracts import MetricCall
from therapy.integrations.pipecat.observability import MetricsFrameAdapter


@pytest.mark.parametrize("fails_after_pcm", [False, True])
def test_a_first_audio_measurement_is_consumed_once_across_forwarding_stages(
    metric_calls: list[MetricCall], fails_after_pcm: bool
) -> None:
    from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame

    forwarded = asyncio.Event()
    pushes: list[int] = []

    class ObservingAdapter(MetricsFrameAdapter):
        async def on_push_frame(self, data: FramePushed) -> None:
            if isinstance(data.frame, MetricsFrame) and any(
                isinstance(item, TTFBMetricsData) for item in data.frame.data
            ):
                pushes.append(data.frame.id)
            await super().on_push_frame(data)

    class MeasuredTTS(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMTextFrame):
                await self.push_frame(
                    MetricsFrame([TTFBMetricsData(processor=self.name, value=0.25)])
                )
                await self.push_frame(
                    TTSAudioRawFrame(
                        audio=b"\x01\x00" * 160, sample_rate=16_000, num_channels=1
                    )
                )
                if fails_after_pcm:
                    await self.push_frame(ErrorFrame("synthetic failure"))
            await self.push_frame(frame, direction)

    class Forwarder(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)
            if isinstance(frame, LLMTextFrame):
                forwarded.set()

    async def scenario() -> None:
        worker = PipelineWorker(
            Pipeline([MeasuredTTS(), Forwarder()]),
            params=PipelineParams(enable_metrics=True),
            observers=[ObservingAdapter()],
            enable_rtvi=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frames([LLMTextFrame("Hello.")])
            await asyncio.wait_for(forwarded.wait(), 2.0)
            await worker.queue_frames([EndFrame()])
            await asyncio.wait_for(running, 2.0)
        finally:
            if not running.done():
                await worker.cancel()
                await running

    asyncio.run(scenario())
    assert len(pushes) >= 2
    assert len(set(pushes)) == 1
    assert [
        call
        for call in metric_calls
        if call[0] == "therapy_tts_time_to_first_audio_seconds"
    ] == [
        (
            "therapy_tts_time_to_first_audio_seconds",
            0.25,
            {"language_group": "unknown", "outcome": "success"},
        )
    ]
