"""While its sign-in is locked a call opens no new spoken turn (ruling D)."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable, Mapping
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputAudioRawFrame,
    LLMContextFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transcriptions.language import Language
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from tests.utils.pipecat_frames_harness import (
    _AppMessageHandler,
    _FakeConnection,
    _FakeTransport,
    _scripted_one_turn_params,
    _wait_for_user_aggregator_transcriptions,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.voice import peer_admission

pytestmark = pytest.mark.integration

_SPOKEN = b"\x21\x03" * 320


def _speech() -> list[Frame]:
    return [
        VADUserStartedSpeakingFrame(start_secs=0.0),
        InputAudioRawFrame(audio=_SPOKEN, sample_rate=16_000, num_channels=1),
        VADUserStoppedSpeakingFrame(stop_secs=0.2),
    ]


def _heard_by_recognition(admits: Callable[[str], bool], *, turns: int = 1) -> list[Frame]:
    heard: list[Frame] = []

    class _Recognition(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, (InputAudioRawFrame, VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)):
                heard.append(frame)
            await self.push_frame(frame, direction)

    async def scenario() -> None:
        worker = PipelineWorker(
            Pipeline(
                [pipeline._LockedSpeechGate("pc-1"), _Recognition()]  # pyright: ignore[reportPrivateUsage]
            ),
            enable_rtvi=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        for _ in range(turns):
            await worker.queue_frames(_speech())
        await worker.queue_frame(EndFrame())
        await running

    restore = peer_admission.install(admits)
    try:
        asyncio.run(scenario())
    finally:
        restore()
    return heard


def test_a_locked_calls_speech_never_reaches_recognition() -> None:
    asked: list[str] = []

    def locked(pc_id: str) -> bool:
        asked.append(pc_id)
        return False

    assert _heard_by_recognition(locked) == []
    assert asked == ["pc-1"]


def test_an_unlocked_calls_speech_reaches_recognition_whole() -> None:
    heard = _heard_by_recognition(lambda pc_id: True)

    assert [type(frame) for frame in heard] == [
        VADUserStartedSpeakingFrame,
        InputAudioRawFrame,
        VADUserStoppedSpeakingFrame,
    ]


def test_the_turn_under_way_when_the_lock_arrives_finishes_and_the_next_is_refused() -> None:
    answers = iter((True, False))

    heard = _heard_by_recognition(lambda pc_id: next(answers), turns=2)

    assert [type(frame) for frame in heard] == [
        VADUserStartedSpeakingFrame,
        InputAudioRawFrame,
        VADUserStoppedSpeakingFrame,
    ]


def _spoken_call(
    monkeypatch: pytest.MonkeyPatch, answers: list[bool], *, said: str = "No me dejes solo.",
    language: Language = Language.ES,
) -> tuple[list[type[Frame]], list[str], list[str]]:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _FakeTransport)
    turn_end = {"ready": False}
    monkeypatch.setattr(pipeline, "user_aggregator_params", lambda: _scripted_one_turn_params(turn_end))
    transcribed = _wait_for_user_aggregator_transcriptions(monkeypatch, 1)
    pending = list(answers)
    asked: list[str] = []

    def admission(pc_id: str) -> bool:
        asked.append(pc_id)
        return pending.pop(0) if len(pending) > 1 else pending[0]

    restore = peer_admission.install(admission)
    real_runner = WorkerRunner
    messages: list[object] = []

    class _SpeakingRunner:
        def __init__(self, *, handle_sigint: bool) -> None:
            self._runner = real_runner(handle_sigint=handle_sigint)
            self._worker: PipelineWorker | None = None

        async def add_workers(self, worker: PipelineWorker) -> None:
            self._worker = worker
            await self._runner.add_workers(worker)

        async def run(self) -> None:
            worker = self._worker
            transport = _FakeTransport.current
            assert worker is not None
            assert transport is not None
            handler = cast(_AppMessageHandler, transport.handlers["on_app_message"])
            await handler(transport, {"type": "voice_replies", "enabled": False}, "test-client")
            output = transport.output()
            base_process = type(output).process_frame

            async def observe(frame: Frame, direction: FrameDirection) -> None:
                if isinstance(frame, OutputTransportMessageUrgentFrame):
                    messages.append(frame.message)
                await base_process(output, frame, direction)

            monkeypatch.setattr(output, "process_frame", observe)

            async def speak() -> None:
                try:
                    await worker.queue_frames([VADUserStartedSpeakingFrame()])
                    await asyncio.sleep(0.1)
                    await worker.queue_frames(
                        [TranscriptionFrame(text=said, user_id="user", timestamp="2026-11-28T00:00:00Z", language=language)]
                    )
                    with_transcript = asyncio.ensure_future(transcribed.wait())
                    await asyncio.wait({with_transcript}, timeout=2.0)
                    turn_end["ready"] = True
                    await worker.queue_frames([VADUserStoppedSpeakingFrame()])
                    await asyncio.sleep(0.3)
                finally:
                    await worker.queue_frames([EndFrame()])

            speaking = asyncio.create_task(speak())
            try:
                await self._runner.run()
            finally:
                await speaking

    monkeypatch.setattr(pipeline, "WorkerRunner", _SpeakingRunner)
    model_heard: list[type[Frame]] = []
    real_process = pipeline.DeterministicTestLLM.process_frame

    async def model_spy(llm: pipeline.DeterministicTestLLM, frame: Frame, direction: FrameDirection) -> None:
        model_heard.append(type(frame))
        await real_process(llm, frame, direction)

    monkeypatch.setattr(pipeline.DeterministicTestLLM, "process_frame", model_spy)
    try:
        with finalizing_runner(5.0) as runner:
            runner.run(pipeline.run_bot(cast(SmallWebRTCConnection, _FakeConnection()), new_session=True))
    finally:
        restore()
    import os

    from therapy.database import database_path

    db_path = database_path(Path(os.environ.get("THERAPY_DATA_DIR", "./data")))
    persisted: list[str] = []
    if db_path.exists():
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as connection:
            persisted = [
                str(value) for (value,) in connection.execute(
                    "SELECT role || ':' || modality FROM turns"
                )
            ]
    shown = [
        cast("Mapping[str, object]", message).get("text")
        for message in messages
        if isinstance(message, Mapping)
        and cast("Mapping[str, object]", message).get("type") == "transcript"
        and cast("Mapping[str, object]", message).get("role") == "user"
    ]
    return model_heard, persisted, [str(text) for text in shown] + [f"asked:{pc}" for pc in asked]


def test_a_locked_call_asks_the_model_nothing_for_what_is_said(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    model_heard, persisted, shown = _spoken_call(monkeypatch, [False])

    assert "asked:test-pc" in shown
    assert LLMContextFrame not in model_heard
    assert [turn for turn in persisted if turn.startswith("user:")] == []
    assert [text for text in shown if not text.startswith("asked:")] == []


def test_an_unlocked_call_asks_the_model_for_what_is_said(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    model_heard, persisted, shown = _spoken_call(monkeypatch, [True])

    assert "asked:test-pc" in shown
    assert LLMContextFrame in model_heard
    assert "user:voice" in persisted
    assert "No me dejes solo." in shown


def _used_while(
    monkeypatch: pytest.MonkeyPatch, answers: list[bool], *, said: str = "No me dejes solo."
) -> list[str]:
    used: list[str] = []
    restore = peer_admission.install_use(used.append)
    try:
        _spoken_call(monkeypatch, answers, said=said)
    finally:
        restore()
    return used


def test_an_accepted_spoken_turn_counts_as_use_of_its_call(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    assert _used_while(monkeypatch, [True]) == ["test-pc"]


def test_a_refused_spoken_turn_is_no_use(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    assert _used_while(monkeypatch, [False]) == []


def test_speech_that_opens_no_accepted_turn_is_no_use(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    assert _used_while(monkeypatch, [True], said="") == []
