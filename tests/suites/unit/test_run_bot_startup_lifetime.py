"""Startup exits must stop owned work before releasing the session graph."""

from __future__ import annotations

import asyncio
import gc
import weakref
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol, cast

import pytest
from pipecat.frames.frames import EndFrame, Frame
from pipecat.workers.base_worker import WorkerParams

from tests.suites.integration import (
    test_a_failed_second_start_leaves_the_first_pipeline_its_session as start_tests,
)
from tests.suites.integration import test_voice_turn_pipeline as voice_tests
from therapy.integrations.pipecat import observability, pipeline
from therapy.integrations.pipecat.headless import HeadlessEndpoint, HeadlessTransport


class _TransportHandlers(Protocol):
    handlers: dict[str, object]


class _Transport(HeadlessTransport):
    def __init__(self, *, webrtc_connection: object, params: object) -> None:
        super().__init__()


def _no_finalization(
    session_id: str, owner: object, _parent: object, *, data_dir: Path | None = None,
) -> None:
    pipeline.live.release(session_id, owner)


async def _checkpoint() -> None:
    loop = asyncio.get_running_loop()
    checkpoint = loop.create_future()
    loop.call_soon(checkpoint.set_result, None)
    await checkpoint


@pytest.fixture
def isolated_bot(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    monkeypatch.setattr(pipeline, "_close_after_the_grace", _no_finalization)


@pytest.mark.parametrize("cancel_again", [False, True])
def test_startup_cancellation_joins_the_worker_before_unlinking(
    monkeypatch: pytest.MonkeyPatch, isolated_bot: None, cancel_again: bool,
) -> None:
    real_runner = pipeline.WorkerRunner
    runners: list[pipeline.WorkerRunner] = []
    setup = pipeline.PipelineWorker._setup  # pyright: ignore[reportPrivateUsage]
    cancel = pipeline.PipelineWorker.cancel

    class Runner(real_runner):
        def __init__(self, *, handle_sigint: bool) -> None:
            super().__init__(handle_sigint=handle_sigint)
            runners.append(self)

    monkeypatch.setattr(pipeline, "WorkerRunner", Runner)

    async def scenario() -> None:
        entered, proceed, stopping = asyncio.Event(), asyncio.Event(), asyncio.Event()
        graph: pipeline.Pipeline | None = None
        stages: list[pipeline.FrameProcessor] = []
        worker_task: asyncio.Task[object] | None = None

        async def held_setup(worker: pipeline.PipelineWorker, params: WorkerParams) -> None:
            nonlocal graph, stages, worker_task
            graph = next(stage for stage in worker.pipeline.processors if isinstance(stage, pipeline.Pipeline))
            stages = list(graph.processors)
            worker_task = asyncio.current_task()
            entered.set()
            bot.cancel()
            await proceed.wait()
            await setup(worker, params)

            async def end(worker: pipeline.PipelineWorker, frame: Frame) -> None:
                await worker.queue_frame(EndFrame())

            worker.add_event_handler("on_pipeline_started", end)  # pyright: ignore[reportUnknownMemberType]

        async def observed_cancel(worker: pipeline.PipelineWorker, *, reason: str | None = None) -> None:
            stopping.set()
            await cancel(worker, reason=reason)

        monkeypatch.setattr(pipeline.PipelineWorker, "_setup", held_setup)
        monkeypatch.setattr(pipeline.PipelineWorker, "cancel", observed_cancel)
        bot = asyncio.create_task(pipeline.run_bot(cast(pipeline.SmallWebRTCConnection, HeadlessEndpoint("startup-cancel"))))
        stopped = asyncio.create_task(stopping.wait())
        try:
            await asyncio.wait_for(entered.wait(), 5)
            done, _ = await asyncio.wait({bot, stopped}, timeout=5, return_when=asyncio.FIRST_COMPLETED)
            assert done, "startup cancellation neither stopped nor joined its worker"
            assert graph is not None
            assert graph.processors == stages, "the graph was detached while setup was still running"
            assert not bot.done(), "run_bot returned with a worker still in setup"
            if cancel_again:
                bot.cancel()
                await _checkpoint()
                assert not bot.done(), "repeated cancellation interrupted the runner join"
                assert graph.processors == stages
            proceed.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(bot), 10)
            assert worker_task is not None
            assert worker_task.done(), "the worker outlived its session"
            assert graph.processors == []
        finally:
            # Restore a prematurely detached graph so the failing baseline can stop.
            if graph is not None and not graph.processors and worker_task is not None and not worker_task.done():
                graph.processors.extend(stages)
                graph._link_processors()  # pyright: ignore[reportPrivateUsage]
            proceed.set()
            await asyncio.gather(bot, return_exceptions=True)
            if worker_task is not None:
                await asyncio.wait_for(asyncio.shield(worker_task), 10)
            stopped.cancel()
            await asyncio.gather(stopped, return_exceptions=True)
            for runner in runners:
                await runner.bus.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("exit_mode", ["telemetry-error", "cancelled-resume"])
def test_opening_recall_is_joined_on_exits_before_runner_registration(
    monkeypatch: pytest.MonkeyPatch, isolated_bot: None, data_dir: Path, exit_mode: str,
) -> None:
    references: list[weakref.ReferenceType[pipeline.ContextAssembler]] = []
    construct = pipeline.ContextAssembler.__init__
    offload = pipeline.run_in_thread

    def observe(self: pipeline.ContextAssembler, *args: object, **kwargs: object) -> None:
        cast(Callable[..., None], construct)(self, *args, **kwargs)
        references.append(weakref.ref(self))

    monkeypatch.setattr(pipeline.ContextAssembler, "__init__", observe)

    async def scenario() -> None:
        entered, reading, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def held_recall(self: object, assemble: object, topic: str) -> str | None:
            entered.set()
            await release.wait()
            return None

        async def held_read(workload: object, function: Callable[..., object], *args: object, **kwargs: object) -> object:
            if getattr(function, "__name__", "") == "owed_reconnect_reply":
                reading.set()
                await release.wait()
            return await cast(Callable[..., Awaitable[object]], offload)(workload, function, *args, **kwargs)

        def failed_telemetry(*args: object, **kwargs: object) -> None:
            raise RuntimeError("telemetry construction failed")

        monkeypatch.setattr(pipeline._OpeningMemoryNote, "_recall", held_recall)  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(pipeline, "run_in_thread", held_read)
        if exit_mode == "telemetry-error":
            monkeypatch.setattr(observability, "build_task_telemetry", failed_telemetry)
        store = pipeline.MemoryStore(data_dir)
        session = store.create_session()
        store.add_turn(session, "user", "text", "en", "A stored turn.")
        call = pipeline.run_bot(
            cast(pipeline.SmallWebRTCConnection, HeadlessEndpoint("pre-runner-recall")),
            resume_session_id=session, resume_session_resolved=True,
        )
        bot: asyncio.Task[None] | None = None
        try:
            if exit_mode == "telemetry-error":
                with pytest.raises(RuntimeError, match="telemetry construction failed"):
                    await call
            else:
                bot = asyncio.create_task(call)
                async with asyncio.timeout(5):
                    await entered.wait()
                    await reading.wait()
                bot.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await bot
            await _checkpoint()
            assert len(references) == 1
            pending = [task.get_name() for task in asyncio.all_tasks() if task.get_name() == "therapy-opening-memory"]
            gc.collect()
            assert (pending, references[0]() is None) == ([], True), "opening recall outlived the failed build"
        finally:
            if bot is not None:
                bot.cancel()
            pending_tasks = [task for task in asyncio.all_tasks() if task.get_name() == "therapy-opening-memory"]
            for task in pending_tasks:
                task.cancel()
            release.set()
            await asyncio.gather(*([] if bot is None else [bot]), *pending_tasks, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("transport_type", [start_tests._Transport, voice_tests._RecordingTransport])  # pyright: ignore[reportPrivateUsage]
def test_existing_transport_doubles_reach_the_runner_and_keep_unrelated_handlers(
    monkeypatch: pytest.MonkeyPatch, isolated_bot: None, transport_type: type[object],
) -> None:
    instances: list[object] = []
    reached: list[bool] = []

    def transport(*args: object, **kwargs: object) -> object:
        instance = cast(Callable[..., object], transport_type)(*args, **kwargs)
        instances.append(instance)
        return instance

    async def unrelated(*args: object) -> None:
        pass

    class Runner:
        def __init__(self, *, handle_sigint: bool) -> None:
            pass

        async def add_workers(self, worker: object) -> None:
            pass

        async def run(self) -> None:
            reached.append(True)
            handlers = cast(_TransportHandlers, instances[0]).handlers
            handlers["on_app_message"] = unrelated

    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", transport)
    monkeypatch.setattr(pipeline, "WorkerRunner", Runner)
    try:
        asyncio.run(pipeline.run_bot(cast(pipeline.SmallWebRTCConnection, HeadlessEndpoint("existing-double"))))
        assert reached == [True]
        handlers = cast(_TransportHandlers, instances[0]).handlers
        assert handlers["on_app_message"] is unrelated
        assert "on_client_disconnected" not in handlers
    finally:
        voice_tests._RecordingTransport.current = None  # pyright: ignore[reportPrivateUsage]
