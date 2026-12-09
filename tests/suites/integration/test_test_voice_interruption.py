"""The test-mode voice owns synthesis through Pipecat interruptions."""

from __future__ import annotations

import asyncio
import gc

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from therapy.integrations.pipecat import pipeline


def test_an_interruption_finishes_test_voice_synthesis_before_forwarding() -> None:
    """At the forwarded interruption, synthesis is cancelled, never left for GC."""

    async def scenario() -> None:
        started, interrupted = asyncio.Event(), asyncio.Event()
        tasks: list[asyncio.Task[None]] = []
        cancelled_at_push: list[bool] = []
        exits: list[type[BaseException]] = []
        interruption = InterruptionFrame()

        class Voice(pipeline._DeterministicTestTTS):  # pyright: ignore[reportPrivateUsage]
            async def _synthesize(
                self, context_id: str, direction: FrameDirection
            ) -> None:
                task = asyncio.current_task()
                assert task is not None
                tasks.append(task)
                started.set()
                try:
                    await asyncio.Event().wait()
                except BaseException as exc:
                    exits.append(type(exc))
                    raise

            async def push_frame(
                self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
            ) -> None:
                if frame is interruption:
                    [synthesis] = tasks
                    cancelled_at_push.append(synthesis.cancelled())
                await super().push_frame(frame, direction)

        class Collector(FrameProcessor):
            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                await super().process_frame(frame, direction)
                if frame is interruption:
                    interrupted.set()
                await self.push_frame(frame, direction)

        voice = Voice()
        worker = PipelineWorker(Pipeline([voice, Collector()]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frames(
                [LLMTextFrame(text="Held reply."), LLMFullResponseEndFrame()]
            )
            await asyncio.wait_for(started.wait(), 5.0)
            await worker.queue_frame(interruption)
            await asyncio.wait_for(interrupted.wait(), 5.0)
            [synthesis] = tasks
            assert cancelled_at_push == [True], (
                "voice forwarded interruption before cancelling synthesis"
            )
            assert synthesis.done(), "interruption left synthesis pending"
            assert synthesis.cancelled()
            assert synthesis not in asyncio.all_tasks()
            assert voice._active_synthesis is None  # pyright: ignore[reportPrivateUsage]
            tasks.clear()
            del synthesis
            gc.collect()
            assert exits == [asyncio.CancelledError]
            assert GeneratorExit not in exits
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await worker.cancel()
            await running

    asyncio.run(scenario())
