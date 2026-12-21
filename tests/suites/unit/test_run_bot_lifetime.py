"""Session teardown releases commit tasks and the objects their context owns."""

from __future__ import annotations

import asyncio
import gc
import sqlite3
import threading
import weakref
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast

import pytest
from pipecat.frames.frames import OutputTransportMessageUrgentFrame
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.headless import HeadlessEndpoint, HeadlessTransport
from therapy.knowledge.context import TurnContext


def test_close_joins_an_opening_recall_already_in_its_thread() -> None:
    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        finished = threading.Event()

        def assemble(topic: str, session_id: str) -> TurnContext:
            loop.call_soon_threadsafe(entered.set)
            if release.wait(5):
                finished.set()
            raise RuntimeError("recall unavailable")

        opening = pipeline._OpeningMemoryNote(assemble, "", "session")  # pyright: ignore[reportPrivateUsage]
        try:
            await asyncio.wait_for(entered.wait(), 5)
            closing = asyncio.create_task(opening.close())
            done, _ = await asyncio.wait({closing}, timeout=0.1)
            assert not done
            release.set()
            await asyncio.wait_for(closing, 5)
            assert finished.is_set()
        finally:
            release.set()
            await opening.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("generation", "exit_mode", "keep_transport"),
    [(0, "finished", False), (2, "finished", False), (2, "finished", True),
     (0, "raised", True), (0, "cancelled", True),
     (0, "build-failed", True), (0, "teardown-failed", True)],
)
def test_finished_bot_releases_its_session_objects(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, generation: int, exit_mode: str, keep_transport: bool,
) -> None:
    references: dict[str, weakref.ReferenceType[object]] = {}
    closing_sessions: list[str] = []
    assembler_init = pipeline.ContextAssembler.__init__
    display_init = pipeline._OrderedAnswerDisplay.__init__  # pyright: ignore[reportPrivateUsage]
    opening_init = pipeline._OpeningMemoryNote.__init__  # pyright: ignore[reportPrivateUsage]
    queued_recalls: list[object] = []

    def opening(self: object, assemble: object, topic: str, session_id: str) -> None:
        # Cancellation of the future does not dequeue the executor's callable.
        queued_recalls.append(assemble)
        cast(Callable[..., None], opening_init)(self, assemble, topic, session_id)

    def assembler(self: pipeline.ContextAssembler, *args: object, **kwargs: object) -> None:
        cast(Callable[..., None], assembler_init)(self, *args, **kwargs)
        references["assembler"] = weakref.ref(self)

    def display(self: object, *args: object, **kwargs: object) -> None:
        cast(Callable[..., None], display_init)(self, *args, **kwargs)
        references["display"] = weakref.ref(self)

    class ObservedCommit(pipeline._DurableCommit):  # pyright: ignore[reportPrivateUsage]
        def __init__(self, *args: object, **kwargs: object) -> None:
            cast(Callable[..., None], super().__init__)(*args, **kwargs)
            references["commit"] = weakref.ref(self)

    transports: list[HeadlessTransport] = []

    def unrelated(*args: object) -> None:
        pass

    class Transport(HeadlessTransport):
        def __init__(self, *, webrtc_connection: object, params: object) -> None:
            super().__init__()
            self.add_event_handler("on_app_message", unrelated)  # pyright: ignore[reportUnknownMemberType]
            self.output().add_event_handler("on_after_process_frame", unrelated)  # pyright: ignore[reportUnknownMemberType]
            if keep_transport:
                transports.append(self)

    def no_finalization(
        session_id: str, owner: object, _parent: object, *, data_dir: Path | None = None,
    ) -> None:
        closing_sessions.append(session_id)
        pipeline.live.release(session_id, owner)

    class Runner:
        def __init__(self, *, handle_sigint: bool) -> None:
            pass

        async def add_workers(self, worker: object) -> None:
            if exit_mode == "build-failed":
                gc.collect()
                raise RuntimeError("runner stopped")

        async def run(self) -> None:
            stage = cast(pipeline._OrderedAnswerDisplay, references["display"]())  # pyright: ignore[reportPrivateUsage]
            assert stage.previous is not None
            assert stage.previous.next is stage
            assert stage.next is not None
            assert stage.next.previous is stage
            message: dict[str, object] = {"type": "transcript", "role": "assistant"}
            frame = OutputTransportMessageUrgentFrame(message=message)
            stage._attach_receipt(frame, message, "session", 1, "receipt")  # pyright: ignore[reportPrivateUsage]
            assert frame.metadata["therapy.display_handoff"] == ("session", 1, "receipt")
            gc.collect()
            if exit_mode == "raised":
                raise RuntimeError("runner stopped")
            if exit_mode == "cancelled":
                raise asyncio.CancelledError

    close_finalizer = pipeline._ForegroundReplyFinalizer.close  # pyright: ignore[reportPrivateUsage]

    async def failed_teardown(self: pipeline._ForegroundReplyFinalizer) -> None:  # pyright: ignore[reportPrivateUsage]
        await close_finalizer(self)
        raise RuntimeError("teardown stopped")

    if exit_mode == "teardown-failed":
        monkeypatch.setattr(pipeline._ForegroundReplyFinalizer, "close", failed_teardown)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(pipeline, "_DurableCommit", ObservedCommit)
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline.ContextAssembler, "__init__", assembler)
    monkeypatch.setattr(pipeline._OpeningMemoryNote, "__init__", opening)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(pipeline._OrderedAnswerDisplay, "__init__", display)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", Transport)
    monkeypatch.setattr(pipeline, "WorkerRunner", Runner)
    monkeypatch.setattr(pipeline, "_close_after_the_grace", no_finalization)

    async def scenario() -> None:
        bot = pipeline.run_bot(cast(SmallWebRTCConnection, HeadlessEndpoint("lifetime")))
        if exit_mode in {"raised", "build-failed", "teardown-failed"}:
            with pytest.raises(RuntimeError, match="teardown stopped" if exit_mode == "teardown-failed" else "runner stopped"):
                await bot
        elif exit_mode == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await bot
        else:
            await bot
        # Drain already queued completion callbacks without closing the event loop.
        checkpoint = asyncio.get_running_loop().create_future()
        asyncio.get_running_loop().call_soon(checkpoint.set_result, None)
        await checkpoint
        gc.collect(generation)
        assert len(queued_recalls) == 1
        assert set(references) == ({"assembler", "display"} if exit_mode == "build-failed" else {"assembler", "display", "commit"})
        assert {name for name, reference in references.items() if reference() is not None} == set()
        assert all(not pipeline.live.is_active(session_id) for session_id in closing_sessions)
        for transport in transports:
            handlers = transport._event_handlers  # pyright: ignore[reportPrivateUsage]
            assert handlers["on_app_message"].handlers == [unrelated]
            assert handlers["on_client_disconnected"].handlers == []
            output_handlers = transport.output()._event_handlers  # pyright: ignore[reportPrivateUsage]
            assert output_handlers["on_after_process_frame"].handlers == [unrelated]

    enabled = gc.isenabled()
    gc.disable()
    try:
        asyncio.run(scenario())
    finally:
        gc.collect()
        if enabled:
            gc.enable()


@pytest.mark.parametrize("cancel_teardown", [False, True])
def test_teardown_joins_a_commit_whose_transaction_has_landed(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, cancel_teardown: bool,
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()
    original = pipeline.run_in_thread

    async def hold_completion(workload: object, function: Callable[..., object], *args: object, **kwargs: object) -> object:
        result = await cast(Callable[..., Awaitable[object]], original)(workload, function, *args, **kwargs)
        if getattr(function, "__name__", None) == "run":
            entered.set()
            await release.wait()
        return result

    monkeypatch.setattr(pipeline, "run_in_thread", hold_completion)

    async def scenario() -> None:
        store = pipeline.MemoryStore(data_dir)
        start = pipeline._PipelineStart(session_id=store.create_session())  # pyright: ignore[reportPrivateUsage]
        committing = asyncio.create_task(start.commit(store, pipeline._lease_clock_for(data_dir)))  # pyright: ignore[reportPrivateUsage]
        joining: asyncio.Task[None] | None = None
        try:
            await asyncio.wait_for(entered.wait(), 5)
            committing.cancel()
            await asyncio.gather(committing, return_exceptions=True)
            joining = asyncio.create_task(start.commit_landed())
            checkpoint = asyncio.get_running_loop().create_future()
            asyncio.get_running_loop().call_soon(checkpoint.set_result, None)
            await checkpoint
            assert not joining.done(), "teardown returned before the commit task finished"
            if cancel_teardown:
                for _ in range(2):
                    joining.cancel()
                    cancelled = asyncio.get_running_loop().create_future()
                    asyncio.get_running_loop().call_soon(cancelled.set_result, None)
                    await cancelled
                    assert not joining.done(), "cancellation abandoned the commit task"
            release.set()
            await asyncio.wait_for(joining, 5)
            assert not [task for task in asyncio.all_tasks() if task.get_name().startswith("voice-session-commit-")]
        finally:
            release.set()
            if joining is not None:
                await joining
            durable = start.durable_commit
            if durable is not None and durable.task is not None:
                await durable.task

    asyncio.run(scenario())


@pytest.mark.parametrize("abandoned", [False, True])
def test_executor_callback_releases_store_after_commit_or_abandonment(data_dir: Path, abandoned: bool) -> None:
    async def scenario() -> None:
        store = pipeline.MemoryStore(data_dir)
        commit = pipeline._DurableCommit(  # pyright: ignore[reportPrivateUsage]
            store, store.create_session(), 1, asyncio.get_running_loop()
        )
        # An executor can still hold the callback after its future has settled.
        callback = commit.run
        reference = weakref.ref(store)
        del store
        if abandoned:
            task = asyncio.create_task(asyncio.sleep(0, result=False))
            await task
            commit.abandon_unless_begun(task)
        else:
            assert await asyncio.to_thread(callback)
        assert reference() is None
        if abandoned:
            assert not await asyncio.to_thread(callback)

    asyncio.run(scenario())


def test_commit_teardown_breaks_the_inherited_start_context_cycle(data_dir: Path) -> None:
    async def commit() -> tuple[weakref.ReferenceType[pipeline.MemoryStore], weakref.ReferenceType[asyncio.Task[bool]]]:
        store = pipeline.MemoryStore(data_dir)
        start = pipeline._PipelineStart(session_id=store.create_session())  # pyright: ignore[reportPrivateUsage]
        token = pipeline._pipeline_start.set(start)  # pyright: ignore[reportPrivateUsage]
        try:
            await start.commit(store, pipeline._lease_clock_for(data_dir))  # pyright: ignore[reportPrivateUsage]
            durable = start.durable_commit
            assert durable is not None
            assert durable.task is not None
            references = weakref.ref(store), weakref.ref(durable.task)
            await start.commit_landed()
            return references
        finally:
            pipeline._pipeline_start.reset(token)  # pyright: ignore[reportPrivateUsage]
            pipeline.live.release(start.session_id, start.token)

    async def scenario() -> None:
        references = await commit()
        checkpoint = asyncio.get_running_loop().create_future()
        asyncio.get_running_loop().call_soon(checkpoint.set_result, None)
        await checkpoint
        retained = [reference() is not None for reference in references]
        gc.collect()
        assert all(reference() is None for reference in references)
        assert retained == [False, False], "the commit context kept its start/store/task in a cycle"

    enabled = gc.isenabled()
    gc.disable()
    try:
        asyncio.run(scenario())
    finally:
        if enabled:
            gc.enable()


def test_unknown_commit_outcome_leaves_no_active_commit_task(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    async def queued(*args: object, **kwargs: object) -> bool:
        entered.set()
        await release.wait()
        return False

    monkeypatch.setattr(pipeline, "run_in_thread", queued)
    monkeypatch.setattr(pipeline, "_COMMIT_OUTCOME_WAIT_S", 0.0)

    async def scenario() -> None:
        store = pipeline.MemoryStore(data_dir)
        start = pipeline._PipelineStart(session_id=store.create_session())  # pyright: ignore[reportPrivateUsage]
        committing = asyncio.create_task(start.commit(store, pipeline._lease_clock_for(data_dir)))  # pyright: ignore[reportPrivateUsage]
        try:
            await asyncio.wait_for(entered.wait(), 5)
            committing.cancel()
            await asyncio.gather(committing, return_exceptions=True)
            await start.commit_landed()
            assert start.finalizes is False
            assert not [task for task in asyncio.all_tasks() if task.get_name().startswith("voice-session-commit-")]
        finally:
            release.set()
            durable = start.durable_commit
            if durable is not None and durable.task is not None:
                await durable.task

    asyncio.run(scenario())


def test_timed_out_teardown_does_not_stop_a_transaction_already_in_its_thread(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    release, finished = threading.Event(), threading.Event()
    original = pipeline.MemoryStore.commit_session_lease
    monkeypatch.setattr(pipeline, "_COMMIT_OUTCOME_WAIT_S", 0.0)

    async def scenario() -> None:
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()

        def held(store: pipeline.MemoryStore, session: str, lease: int) -> bool:
            loop.call_soon_threadsafe(entered.set)
            try:
                assert release.wait(5), "the test did not release the transaction"
                return original(store, session, lease)
            finally:
                finished.set()

        monkeypatch.setattr(pipeline.MemoryStore, "commit_session_lease", held)
        store = pipeline.MemoryStore(data_dir)
        session = store.create_session()
        start = pipeline._PipelineStart(session_id=session)  # pyright: ignore[reportPrivateUsage]
        committing = asyncio.create_task(start.commit(store, pipeline._lease_clock_for(data_dir)))  # pyright: ignore[reportPrivateUsage]
        try:
            await asyncio.wait_for(entered.wait(), 5)
            committing.cancel()
            await asyncio.gather(committing, return_exceptions=True)
            await start.commit_landed()
            assert start.finalizes is False
            assert start.settled is True
            assert not [task for task in asyncio.all_tasks() if task.get_name().startswith("voice-session-commit-")]
            assert store.session_lease(session) == 0
        finally:
            release.set()
            assert await asyncio.to_thread(finished.wait, 5)
        assert store.session_lease(session) > 0
        assert start.committed is False

    asyncio.run(scenario())


def test_commit_teardown_consumes_a_failed_transaction(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    def failed(store: pipeline.MemoryStore, session: str, lease: int) -> bool:
        raise sqlite3.OperationalError("commit failed")

    monkeypatch.setattr(pipeline.MemoryStore, "commit_session_lease", failed)

    async def scenario() -> None:
        store = pipeline.MemoryStore(data_dir)
        start = pipeline._PipelineStart(session_id=store.create_session())  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(sqlite3.OperationalError, match="commit failed"):
            await start.commit(store, pipeline._lease_clock_for(data_dir))  # pyright: ignore[reportPrivateUsage]
        await start.commit_landed()
        assert start.durable_commit is None
        assert start.committed is False
        assert not [task for task in asyncio.all_tasks() if task.get_name().startswith("voice-session-commit-")]

    asyncio.run(scenario())
