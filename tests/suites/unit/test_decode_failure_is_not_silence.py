"""A decoder with no result must not be mistaken for one that heard silence."""

import asyncio
from collections import deque
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from tests.suites.integration.test_voice_turn_pipeline import (
    exercise_exhausted_decode_against_silence_backstop,
)
from therapy.inference import client
from therapy.integrations.pipecat import pipeline
from therapy.voice.fence import fenced_session


@pytest.mark.parametrize(
    ("error", "expected_outcome", "refund"),
    [
        ("admission_deadline", "not_dispatched", True),
        ("deadline", "result_unknown", False),
        ("decode", "result_unknown", False),
        (None, "empty", None),
    ],
)
def test_a_missing_decode_result_is_not_silence(
    monkeypatch: pytest.MonkeyPatch, error: str | None,
    expected_outcome: str, refund: bool | None,
) -> None:
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    deferred: list[tuple[str, str | None, str, bool]] = []
    outcomes: list[object] = []

    def recover(turn: str, claim: str | None, kind: str, uncounted: bool) -> bool:
        deferred.append((turn, claim, kind, uncounted))
        return True

    calls = 0

    class Recogniser:
        async def transcribe(self, _pcm: bytes, **_options: object) -> pipeline.DecodedUtterance:
            nonlocal calls
            calls += 1
            assert error is not None, "actual silence did not need a decode"
            raise client.InferenceUnavailable(error)

    def observe(name: str, **fields: object) -> None:
        if name == "voice.recording_heard_out":
            outcomes.append(fields["outcome"])

    monkeypatch.setattr(client, "inference_client", Recogniser)
    monkeypatch.setattr(pipeline, "emit_event", observe)
    stt = pipeline.MultilingualWhisperSTTService(on_outage=recover)
    named = pipeline._HeardRecording("speech", "scheduler", "held")  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(stt, "_recordings_awaiting_a_decode", deque([named]))
    monkeypatch.setattr(stt, "push_frame", AsyncMock())
    pcm = (b"\x00\x00" if error is None else b"\xff\x7f") * 1_600
    async def decode() -> None:
        with fenced_session(lambda: True):
            assert [frame async for frame in stt.run_stt(pcm)] == []

    asyncio.run(decode())
    assert calls == int(error is not None)
    assert outcomes == [expected_outcome]
    if error is None:
        assert deferred == []
    else:
        assert refund is not None
        assert deferred == [("speech", "held", error, refund)]


@pytest.mark.parametrize("kind", ["deadline", "decode"], ids=["parked-last-claim", "decoder-exception"])
def test_accepted_failure_cannot_be_overwritten_by_silence(
    kind: str, monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """Real SQLite and turn handling, with an in-process inference client fake."""
    del data_dir
    exercise_exhausted_decode_against_silence_backstop(monkeypatch, kind, with_service=False)
