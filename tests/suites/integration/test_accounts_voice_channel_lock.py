"""A call whose sign-in locks takes no new work over its data channel (rule B3)."""

from __future__ import annotations

import base64
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from pipecat.frames.frames import EndFrame
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from tests.utils.pipecat_frames_harness import (
    _AppMessageHandler,
    _FakeConnection,
    _FakeTransport,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.observability import telemetry
from therapy.voice import peer_admission

pytestmark = pytest.mark.integration


PCM = base64.b64encode(b"\x01\x00" * 1600).decode()
MESSAGES: tuple[dict[str, object], ...] = (
    {"type": "client_ready"},
    {"type": "user_text", "text": "Hoy me siento cansado."},
    {"type": "audio_turn", "phase": "begin", "seq": 0, "rate": 16000, "turn_id": "t-locked"},
    {"type": "audio_turn", "phase": "chunk", "seq": 1, "pcm": PCM},
    {"type": "audio_turn", "phase": "end", "seq": 2, "turn_id": "t-locked"},
    {"type": "retry_reply", "user_turn_id": 1, "failed_turn_id": 2},
)
HELD_TURN = MESSAGES[2:5]


def _drive(
    monkeypatch: pytest.MonkeyPatch,
    admits: bool | list[bool],
    messages: tuple[dict[str, object], ...] = MESSAGES,
) -> tuple[list[str], list[tuple[str, dict[str, str]]], list[str], list[str]]:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _FakeTransport)
    asked: list[str] = []
    pending = [admits] if isinstance(admits, bool) else list(admits)

    def admission(pc_id: str) -> bool:
        asked.append(pc_id)
        return pending.pop(0) if len(pending) > 1 else pending[0]

    restore = peer_admission.install(admission)
    real_runner = WorkerRunner

    class _DrivingRunner:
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
            for message in messages:
                await handler(transport, message, "test-client")
            await worker.queue_frames([EndFrame()])
            await self._runner.run()

    monkeypatch.setattr(pipeline, "WorkerRunner", _DrivingRunner)
    persisted: list[str] = []
    real_add_turn = pipeline.MemoryStore.add_turn

    def add_turn(store: pipeline.MemoryStore, session_id: str, role: str, modality: str, *args: object, **kwargs: object) -> int:
        persisted.append(f"{role}:{modality}")
        return cast(Callable[..., int], real_add_turn)(store, session_id, role, modality, *args, **kwargs)

    monkeypatch.setattr(pipeline.MemoryStore, "add_turn", add_turn)
    store_calls: list[str] = []
    for name in ("session_voice_intakes", "retry_reconnect_failure", "voice_intake"):
        real = getattr(pipeline.MemoryStore, name)

        def spy(*args: object, _real: object = real, _name: str = name, **kwargs: object) -> object:
            store_calls.append(_name)
            return cast(Callable[..., object], _real)(*args, **kwargs)

        monkeypatch.setattr(pipeline.MemoryStore, name, spy)
    metrics: list[tuple[str, dict[str, str]]] = []
    real_metric = telemetry.record_metric

    def record_metric(name: str, value: float, attributes: dict[str, str] | None = None) -> None:
        metrics.append((name, dict(attributes or {})))
        real_metric(name, value, attributes)

    monkeypatch.setattr(telemetry, "record_metric", record_metric)
    try:
        with finalizing_runner(5.0) as runner:
            runner.run(pipeline.run_bot(cast(SmallWebRTCConnection, _FakeConnection()), new_session=True))
    finally:
        restore()
    return persisted, metrics, store_calls, asked


def test_a_locked_peer_admits_no_typed_or_held_turn_and_replays_nothing(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    persisted, metrics, store_calls, asked = _drive(monkeypatch, admits=False)

    assert "test-pc" in asked
    assert [turn for turn in persisted if turn.startswith("user:")] == []
    assert store_calls == []
    assert ("therapy_turn_unanswered_total", {"reason": "locked"}) in metrics
    assert ("therapy_app_messages_total", {"type_class": "text", "outcome": "rejected"}) in metrics
    assert ("therapy_app_messages_total", {"type_class": "client_ready", "outcome": "accepted"}) not in metrics


def test_an_unlocked_peer_takes_the_same_messages(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    persisted, metrics, store_calls, _ = _drive(monkeypatch, admits=True)

    assert "user:text" in persisted
    assert "session_voice_intakes" in store_calls
    assert "retry_reconnect_failure" in store_calls
    assert ("therapy_turn_unanswered_total", {"reason": "locked"}) not in metrics




def test_a_held_turn_begun_before_the_lock_is_refused_at_its_end(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    persisted, metrics, store_calls, asked = _drive(monkeypatch, [True, False], HELD_TURN)

    assert "voice_intake" not in store_calls
    assert [turn for turn in persisted if turn.startswith("user:")] == []
    assert ("therapy_turn_unanswered_total", {"reason": "locked"}) in metrics
    assert asked == ["test-pc", "test-pc"]


def test_a_held_turn_still_admitted_at_its_end_is_taken(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir
    _, metrics, store_calls, asked = _drive(monkeypatch, [True, True], HELD_TURN)

    assert asked == ["test-pc", "test-pc"]
    assert "voice_intake" in store_calls
    assert ("therapy_turn_unanswered_total", {"reason": "locked"}) not in metrics
