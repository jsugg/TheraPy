# ruff: noqa: F403, F405
"""A conversation reopened after sixteen Spanish turns, answered in English.

Field test, real phone: the owner reloaded, carried on in English, and the
model answered in Spanish. Whatever already holds the relay's language when
the first turn arrives must not leave that turn with only the mild reminder
while every reply the model can see is Spanish.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pipecat")

from tests.utils.pipecat_frames_harness import *

ENGLISH = "Okay, I would like to continue this conversation in English now."
SPANISH_HISTORY = [("user", "es"), ("assistant", "es")] * 8


def _anchors_of_first_english_turn(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    pin: str | None,
    history: list[tuple[str, str]] = SPANISH_HISTORY,
) -> list[str]:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _FakeTransport)
    store = pipeline.MemoryStore(data_dir)
    session_id = store.create_session()
    for index, (role, language) in enumerate(history):
        store.add_turn(session_id, role, "text", language, f"Turno {index}.")

    switches: list[str] = []
    real_switch_note = pipeline.language_switch_note

    def switch_note_spy(language: str) -> str:
        switches.append(language)
        return real_switch_note(language)

    monkeypatch.setattr(pipeline, "language_switch_note", switch_note_spy)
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
            await handler(transport, {"type": "client_ready"}, "test-client")
            await handler(
                transport, {"type": "reply_language", "language": pin}, "test-client"
            )
            switches.clear()
            await handler(
                transport, {"type": "user_text", "text": ENGLISH}, "test-client"
            )
            await worker.queue_frames([EndFrame()])
            await self._runner.run()

    monkeypatch.setattr(pipeline, "WorkerRunner", _DrivingRunner)
    connection = cast(SmallWebRTCConnection, _FakeConnection())
    with finalizing_runner(5.0) as scenario_runner:
        scenario_runner.run(
            pipeline.run_bot(
                connection, resume_session_id=session_id, resume_session_resolved=True
            )
        )
    return switches


def test_the_first_english_turn_of_a_resumed_spanish_conversation_is_a_switch(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    assert _anchors_of_first_english_turn(monkeypatch, data_dir, None) == ["en"]


def test_a_pin_replayed_on_reconnect_does_not_hide_the_spanish_history(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    assert _anchors_of_first_english_turn(monkeypatch, data_dir, "en") == ["en"]


def test_the_latest_reply_decides_not_an_earlier_one(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    history = [("user", "en"), ("assistant", "en"), *SPANISH_HISTORY]
    assert _anchors_of_first_english_turn(monkeypatch, data_dir, "en", history) == [
        "en"
    ]


def test_a_reply_already_in_english_needs_no_switch_whatever_the_owner_said(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    history = [*SPANISH_HISTORY, ("assistant", "en")]
    assert _anchors_of_first_english_turn(monkeypatch, data_dir, "en", history) == []
