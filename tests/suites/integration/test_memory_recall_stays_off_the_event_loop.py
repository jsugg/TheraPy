"""Memory recall never runs on the event loop, nor holds up a connection (S1 fix).

`f09a4f1` moved recall into the shared inference process. `run_bot` still asked
for a resumed conversation's opening memory note synchronously while building
the connection, on the loop, so a recall queued behind live speech held main's
loop for its whole 120 s deadline (e2e shard 16: `event_loop.stalled` 120166 ms
in `recall._receive_exactly`). Lead decision: the opening note is recalled in the
background from the build, bounded and fail-soft, and joins the context before
the first reply that no turn has refreshed memory for — the reconnect reply.

Test-mode pipelines that the production `run_bot` constructs; the recall is a stand-in
assembler the test holds and releases. Container-only, as the pipecat stack is.

Symbols this fix adds are reached inside the tests that need them, so each test
reds on its own before the fix instead of the module failing to collect.
"""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Generator
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest
from pipecat.frames.frames import EndFrame, Frame, LLMContextFrame
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from tests.suites.integration.test_voice_turn_pipeline import (
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _await_assistant_turns,  # pyright: ignore[reportPrivateUsage]
    _Connection,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _seed_resumed_session,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.inference.client import InferenceUnavailable
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.context import MEMORY_MARKER
from therapy.memory.store import MemoryStore

_NOTE = f"{MEMORY_MARKER}\nThey were talking about the garden."
#: How long the stand-in recall holds when nobody releases it.
_HOLD_S = 3.0
#: How long the loop is watched after the build while the recall is still held.
_HELD_WINDOW_S = 0.5
#: A loop that misses its 10 ms tick by this much is not answering anyone.
_LOOP_LAG_CEILING_S = 0.1


class _HeldRecall:
    """A `ContextAssembler` stand-in whose recall answers when the test says so."""

    def __init__(self, *, fails_with: BaseException | None = None) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.answered = threading.Event()
        self.on_a_loop: bool | None = None
        self.topics: list[str] = []
        self._fails_with = fails_with

    def build(self, *args: object, **kwargs: object) -> _HeldRecall:
        del args, kwargs
        return self

    def assemble(
        self, topic: str, session_id: str, *, require_stored_session: bool = False
    ) -> dict[str, object]:
        del session_id, require_stored_session
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self.on_a_loop = False
        else:
            self.on_a_loop = True
        self.topics.append(topic)
        self.entered.set()
        try:
            if self._fails_with is not None:
                raise self._fails_with
            self.release.wait(_HOLD_S)
            return {
                "note": _NOTE,
                "graph": {},
                "episodes": [],
                "insight": None,
                "resolution": None,
                "research": "",
            }
        finally:
            self.answered.set()


def _first_reply_messages(
    monkeypatch: pytest.MonkeyPatch,
    observe: Callable[[LLMContextFrame], None] | None = None,
) -> list[list[object]]:
    """Every context the stand-in model is asked to answer, as it was asked."""
    asked: list[list[object]] = []

    class _RecordingLLM(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, LLMContextFrame):
                if observe is not None:
                    observe(frame)
                asked.append(deepcopy(list(frame.context.get_messages())))
            await super().process_frame(frame, direction)

    monkeypatch.setattr(pipeline, "DeterministicTestLLM", _RecordingLLM)
    return asked


def _memory_notes(messages: list[object]) -> list[str]:
    notes: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = cast("dict[str, object]", message).get("content")
        if isinstance(content, str) and content.startswith(MEMORY_MARKER):
            notes.append(content)
    return notes


def _events(stream: io.StringIO, name: str) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for line in stream.getvalue().splitlines():
        record: object = json.loads(line)
        if isinstance(record, dict):
            payload = cast("dict[str, object]", record)
            if payload.get("event.name") == name:
                found.append(payload)
    return found


def _resumed_test_mode(monkeypatch: pytest.MonkeyPatch, recall: _HeldRecall) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    monkeypatch.setattr(pipeline, "ContextAssembler", recall.build)
    monkeypatch.setattr(pipeline, "_REPLY_OBLIGATION_GRACE_S", 0.05)


def test_a_held_recall_neither_runs_on_the_loop_nor_holds_up_the_connection(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, broad_log: io.StringIO
) -> None:
    """(a) While the opening recall is held, the build finishes and the loop ticks.

    Observation window: from the moment the built pipeline starts running to
    `_HELD_WINDOW_S` later, the stand-in recall still unanswered throughout;
    the loop is sampled every 10 ms from before `run_bot` starts. A build that
    waited on its recall, even bounded, finds it already ended (`memory.recall`
    logged) when it completes. Mutation: await the recall inline in the build
    (off the loop, on the connect path) -> RED.
    """
    del data_dir
    recall = _HeldRecall()
    _resumed_test_mode(monkeypatch, recall)
    session_id = _seed_resumed_session(
        "Tell me about the garden.", assistant_reply="Gladly."
    )
    built: dict[str, object] = {}
    samples: list[tuple[float, float]] = []
    real_runner = WorkerRunner

    class _HoldingRunner:
        def __init__(self, *, handle_sigint: bool) -> None:
            self._runner = real_runner(handle_sigint=handle_sigint)
            self._worker: PipelineWorker | None = None

        async def add_workers(self, worker: PipelineWorker) -> None:
            self._worker = worker
            await self._runner.add_workers(worker)

        async def run(self) -> None:
            worker = self._worker
            assert worker is not None
            built["at"] = time.monotonic()
            built["while_held"] = not recall.answered.is_set()
            built["recall_ended"] = len(_events(broad_log, "memory.recall"))

            async def watch_then_stop() -> None:
                await asyncio.sleep(_HELD_WINDOW_S)
                built["window_end"] = time.monotonic()
                built["still_held"] = not recall.answered.is_set()
                recall.release.set()
                await worker.queue_frames([EndFrame()])

            stopping = asyncio.create_task(watch_then_stop())
            try:
                await self._runner.run()
            finally:
                await stopping

    monkeypatch.setattr(pipeline, "WorkerRunner", _HoldingRunner)

    async def scenario() -> None:
        stop = asyncio.Event()

        async def probe() -> None:
            while not stop.is_set():
                started = time.monotonic()
                await asyncio.sleep(0.01)
                samples.append((started, time.monotonic() - started - 0.01))

        probing = asyncio.create_task(probe())
        await asyncio.sleep(0.02)
        try:
            await pipeline.run_bot(
                cast(SmallWebRTCConnection, _Connection()),
                new_session=False,
                resume_session_id=session_id,
            )
        finally:
            recall.release.set()
            stop.set()
            await probing

    with finalizing_runner(5.0) as scenario_runner:
        scenario_runner.run(scenario())

    window_start = cast("float | None", built.get("at"))
    window_end = cast("float | None", built.get("window_end"))
    lags = [
        lag
        for started, lag in samples
        if window_start is not None
        and window_end is not None
        and window_start <= started <= window_end
    ]
    deciding = {
        "recall_on_a_loop": recall.on_a_loop,
        "recall_topics": recall.topics,
        "built_while_held": built.get("while_held"),
        "recall_ended_before_built": built.get("recall_ended"),
        "still_held_at_window_end": built.get("still_held"),
        "window_samples": len(lags),
        "worst_lag_ms": round(max(lags, default=0.0) * 1000, 1),
        "worst_lag_overall_ms": round(
            max((lag for _, lag in samples), default=0.0) * 1000, 1
        ),
    }
    print("OPENING_RECALL_LOOP " + json.dumps(deciding, sort_keys=True), flush=True)

    assert recall.topics == ["Tell me about the garden."]
    assert recall.on_a_loop is False, "the opening recall ran on the event loop"
    assert built.get("while_held") is True, "the connection waited for its recall"
    assert built.get("recall_ended") == 0, "the build waited for its recall to end"
    assert built.get("still_held") is True, "the recall was not held for the window"
    assert lags, "the loop was never sampled while the recall was held"
    assert max(lags) < _LOOP_LAG_CEILING_S, "the loop stalled while recall was held"


def test_the_opening_note_reaches_the_first_reply_when_recall_answers_in_time(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, broad_log: io.StringIO
) -> None:
    """(b) A note recalled after the build still joins the reconnect reply.

    The first model call after a reconnect answers the owed turn without a
    per-turn refresh, so it is the one the opening note is for. Mutation: never
    add the settled note before that call -> the reply is asked without it -> RED.
    """
    del data_dir
    recall = _HeldRecall()
    _resumed_test_mode(monkeypatch, recall)
    asked = _first_reply_messages(monkeypatch)
    session_id = _seed_resumed_session("I still need an answer.")
    recalled_after_the_build: list[bool] = []

    async def reconnect(handler: _AppMessageHandler, transport: object) -> None:
        recalled_after_the_build.append(not recall.answered.is_set())
        recall.release.set()
        await handler(transport, {"type": "client_ready"}, "test-client")
        assert len(await _await_assistant_turns(session_id, 1)) == 1

    with finalizing_runner(5.0) as scenario_runner:
        try:
            _run_bot_with_delivery(
                monkeypatch, reconnect, new_session=False, resume_session_id=session_id,
                runner=scenario_runner,
            )
        finally:
            recall.release.set()

    recalls = [r.get("outcome") for r in _events(broad_log, "memory.recall")]
    print(
        "OPENING_NOTE "
        + json.dumps(
            {
                "recalled_after_the_build": recalled_after_the_build,
                "replies_asked": len(asked),
                "first_reply_notes": _memory_notes(asked[0]) if asked else None,
                "memory_recall": recalls,
            }
        ),
        flush=True,
    )
    assert recalled_after_the_build == [True], "the connection waited for its recall"
    assert asked, "the owed turn was never answered"
    assert _memory_notes(asked[0]) == [_NOTE], "the first reply lost its memory note"
    assert recalls == ["success"]


@pytest.mark.parametrize("failure", ["timeout", "unavailable"])
def test_a_recall_that_cannot_answer_in_time_leaves_the_reply_without_its_note(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    broad_log: io.StringIO,
    failure: str,
) -> None:
    """(c) Fail-soft: the reply goes ahead without the note, and the log says why.

    Mutation: drop the timeout branch -> a recall that ran out of time is
    logged as an unexplained error, not a timeout -> RED.
    """
    del data_dir
    recall = _HeldRecall(
        fails_with=InferenceUnavailable("socket") if failure == "unavailable" else None
    )
    _resumed_test_mode(monkeypatch, recall)
    monkeypatch.setattr(pipeline, "_OPENING_RECALL_DEADLINE_S", 0.2)
    asked = _first_reply_messages(monkeypatch)
    session_id = _seed_resumed_session("I still need an answer.")

    async def reconnect(handler: _AppMessageHandler, transport: object) -> None:
        await handler(transport, {"type": "client_ready"}, "test-client")
        assert len(await _await_assistant_turns(session_id, 1)) == 1

    with finalizing_runner(5.0) as scenario_runner:
        try:
            _run_bot_with_delivery(
                monkeypatch, reconnect, new_session=False, resume_session_id=session_id,
                runner=scenario_runner,
            )
        finally:
            recall.release.set()

    recalls = _events(broad_log, "memory.recall")
    print(
        "OPENING_RECALL_FAILED "
        + json.dumps(
            {
                "failure": failure,
                "replies_asked": len(asked),
                "first_reply_notes": _memory_notes(asked[0]) if asked else None,
                "memory_recall": [
                    (r.get("outcome"), r.get("error.type")) for r in recalls
                ],
            }
        ),
        flush=True,
    )
    assert asked, "the reconnect reply did not go ahead without its note"
    assert _memory_notes(asked[0]) == []
    assert [r.get("outcome") for r in recalls] == [failure]


class _ScriptedRecall:
    """A `ContextAssembler` stand-in answering each topic as the test scripts it."""

    def __init__(self, script: dict[str, str | BaseException | None]) -> None:
        self._script = script
        self.turns: list[tuple[str, str]] = []
        self.second_done = threading.Event()
        self.release = threading.Event()

    def build(self, *args: object, **kwargs: object) -> _ScriptedRecall:
        del args, kwargs
        return self

    def assemble(
        self, topic: str, session_id: str, *, require_stored_session: bool = False
    ) -> dict[str, object]:
        assert not topic or require_stored_session
        if topic:
            self.turns.append((session_id, topic))
        answer = self._script.get(topic)
        second = isinstance(answer, BaseException) or answer == "hold"
        try:
            if isinstance(answer, BaseException):
                raise answer
            if answer == "hold":
                self.release.wait(_HOLD_S)
                answer = f"{MEMORY_MARKER}\nrecalled late for {topic}"
            return {
                "note": answer,
                "graph": {},
                "episodes": [],
                "insight": None,
                "resolution": None,
                "research": "",
            }
        finally:
            if second:
                self.second_done.set()


@pytest.mark.parametrize(
    ("failure", "handoff"),
    [
        pytest.param("timeout", "settled", id="timeout"),
        pytest.param("unavailable", "settled", id="unavailable"),
        pytest.param("timeout", "held", id="timeout-still-running"),
        pytest.param("timeout", "writer", id="busy-at-handoff"),
    ],
)
def test_failed_turn_recall_answers_in_bound_without_carrying_over_a_previous_topic(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    broad_log: io.StringIO,
    failure: str,
    handoff: str,
) -> None:
    topics = ["Remember my garden?", "What is seven times eight?", "When is my piano lesson?"]
    first_note = f"{MEMORY_MARKER}\nThe garden needs weeding."
    fresh_note = f"{MEMORY_MARKER}\nTheir piano lesson is on Tuesday."
    recall = _ScriptedRecall(
        {
            topics[0]: first_note,
            topics[2]: fresh_note,
            topics[1]: (
                InferenceUnavailable("socket") if failure == "unavailable" else "hold"
            ),
        }
    )
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    monkeypatch.setattr(pipeline, "ContextAssembler", recall.build)
    monkeypatch.setattr(pipeline, "_TURN_RECALL_DEADLINE_S", 0.3)
    provider = pipeline._provider_request  # pyright: ignore[reportPrivateUsage]
    guard = MemoryStore.hold_memory_revision_guard
    requests: list[tuple[int, str, list[str]]] = []
    guarded: list[tuple[int, tuple[str, int, int] | None]] = []
    model: list[tuple[int, str]] = []
    worker_done: list[bool] = []

    def identity(frame: LLMContextFrame) -> tuple[int, str]:
        turn = frame.metadata.get(pipeline._POLICY_USER_TURN)  # pyright: ignore[reportPrivateUsage]
        if turn is None:
            turn = pipeline._answered_turn(frame)  # pyright: ignore[reportPrivateUsage]
        assert isinstance(turn, int)
        return turn, pipeline._newest_user_text(frame.context.get_messages())  # pyright: ignore[reportPrivateUsage]

    def request(frame: LLMContextFrame, **kwargs: Any) -> LLMContextFrame:
        result = provider(frame, **kwargs)
        requests.append((*identity(result), _memory_notes(list(result.context.get_messages()))))
        return result

    @contextmanager
    def at_handoff(store: MemoryStore) -> Generator[tuple[str, int, int] | None, None, None]:
        turn, user, _ = requests[-1]
        with ExitStack() as stack:
            writer = None
            if handoff == "writer" and user == topics[2]:
                path = store.db_path.resolve(strict=True)
                assert path.is_relative_to(data_dir.resolve())
                writer = stack.enter_context(
                    closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=0.5))
                )
                writer.execute("BEGIN IMMEDIATE")
            with guard(store) as revision:
                guarded.append((turn, revision))
                if writer is not None:
                    assert writer.in_transaction
                    writer.rollback()
                yield revision

    def observe(frame: LLMContextFrame) -> None:
        model.append(identity(frame))
        worker_done.append(recall.second_done.is_set())

    monkeypatch.setattr(pipeline, "_provider_request", request)
    monkeypatch.setattr(MemoryStore, "hold_memory_revision_guard", at_handoff)
    asked = _first_reply_messages(monkeypatch, observe)
    waited: list[float] = []

    async def three_turns(handler: _AppMessageHandler, transport: object) -> None:
        loop = asyncio.get_running_loop()

        async def replies(count: int) -> None:
            while len(asked) < count:
                await asyncio.sleep(0.01)

        for count, topic in enumerate(topics, 1):
            sent = loop.time()
            await handler(transport, {"type": "user_text", "text": topic}, "c")
            await asyncio.wait_for(replies(count), 5.0)
            if count == 2:
                waited.append(loop.time() - sent)
            if count == (3 if handoff == "held" else 2):
                recall.release.set()
                assert await asyncio.to_thread(recall.second_done.wait, 1.0)
            # Model entry precedes the assistant write, which can contend with the next guard.
            session_id = recall.turns[0][0]
            assert len(await _await_assistant_turns(session_id, count)) == count

    with finalizing_runner(5.0) as scenario_runner:
        try:
            _run_bot_with_delivery(monkeypatch, three_turns, runner=scenario_runner)
        finally:
            recall.release.set()

    turn_recalls = [
        (record.get("outcome"), record.get("error.type"))
        for record in _events(broad_log, "memory.recall")
        if record.get("operation") == "turn"
    ]
    second_notes = _memory_notes(asked[1]) if len(asked) > 1 else None
    print(
        "TURN_RECALL "
        + json.dumps(
            {
                "failure": failure,
                "waited_s": [round(value, 3) for value in waited],
                "second_reply_notes": second_notes,
                "handoff": handoff,
                "guarded": guarded,
                "worker_done": worker_done,
                "turn_recalls": turn_recalls,
            }
        ),
        flush=True,
    )
    assert waited, "the second turn was never answered"
    assert waited[0] < 0.3 + 1.0, "the reply waited past the recall bound"
    assert _memory_notes(asked[0]) == [first_note]
    assert second_notes == []
    assert [outcome for outcome, _ in turn_recalls] == ["success", failure, "success"]
    session_id = recall.turns[0][0]
    assert recall.turns == [(session_id, topic) for topic in topics]
    turns = MemoryStore(data_dir).session_turns(session_id)
    users = [(row["id"], row["text"]) for row in turns if row["role"] == "user"]
    assert model == users == [(turn, user) for turn, user, _ in requests]
    assert [user for _, user in model] == topics
    assert [notes for _, _, notes in requests] == [[first_note], [], [fresh_note]]
    assert worker_done[1:] == [failure == "unavailable", handoff != "held"]
    assert [turn for turn, _ in guarded] == [model[0][0], model[2][0]]
    assert guarded[0][1] is not None
    if handoff == "writer":
        assert guarded[1][1] is None
        assert _memory_notes(asked[2]) == []
    else:
        assert guarded[1][1] == guarded[0][1]
        assert _memory_notes(asked[2]) == [fresh_note]
    for index, prompt in enumerate(asked):
        assert "recalled late for" not in str(prompt)
        if index != 0:
            assert "The garden needs weeding." not in str(prompt)
        if index != 2 or handoff == "writer":
            assert "Their piano lesson is on Tuesday." not in str(prompt)
