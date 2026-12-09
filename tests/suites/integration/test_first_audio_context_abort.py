import asyncio

import pytest
from pipecat.frames.frames import (
    AggregatedTextFrame,
    CancelFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    StartFrame,
    TTSStartedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.text.base_text_aggregator import AggregationType

from tests.suites.integration.test_first_audio_belongs_to_its_context import (
    _samples,  # pyright: ignore[reportPrivateUsage]
    _ScriptedSynthesis,  # pyright: ignore[reportPrivateUsage]
    _voice,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.type_contracts import MetricCall
from therapy.integrations.pipecat.observability import MetricsFrameAdapter


def test_a_cut_discards_the_context_clock_before_service_cleanup(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    async def scenario() -> None:
        voice = _voice(monkeypatch, _ScriptedSynthesis([[], [], []], [100.0]))
        pending = voice._first_audio_metrics  # pyright: ignore[reportPrivateUsage]
        ready = asyncio.Event()
        started: asyncio.Queue[str] = asyncio.Queue()
        after_cuts: asyncio.Queue[tuple[int, set[str]]] = asyncio.Queue()

        class Receiver(FrameProcessor):
            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                await super().process_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    ready.set()
                elif isinstance(frame, TTSStartedFrame):
                    assert frame.context_id is not None
                    started.put_nowait(frame.context_id)
                elif isinstance(frame, (InterruptionFrame, CancelFrame)):
                    after_cuts.put_nowait((frame.id, set(pending)))
                await self.push_frame(frame, direction)

        worker = PipelineWorker(
            Pipeline([voice, Receiver()]),
            params=PipelineParams(
                enable_metrics=True, send_initial_empty_metrics=False
            ),
            observers=[MetricsFrameAdapter()],
            enable_rtvi=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        collected: list[set[str]] = []
        try:
            async with asyncio.timeout(7):
                await ready.wait()
                for i in range(3):
                    await worker.queue_frames(
                        [
                            LLMFullResponseStartFrame(),
                            AggregatedTextFrame(
                                f"Fragment {i}.", AggregationType.SENTENCE
                            ),
                        ]
                    )
                    assert await started.get() in pending
                    if i < 2:
                        cut = InterruptionFrame()
                        await worker.queue_frames([cut])
                        frame_id, remaining = await after_cuts.get()
                        assert frame_id == cut.id
                    else:
                        await worker.cancel()
                        _, remaining = await after_cuts.get()
                    collected.append(remaining)
                await running
        finally:
            if not running.done():
                await worker.cancel()
                await running
        assert _samples(metric_calls) == []
        assert collected == [set(), set(), set()]

    asyncio.run(scenario())
