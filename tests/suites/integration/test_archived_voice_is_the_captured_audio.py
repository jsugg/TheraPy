"""The archived user WAV is the recording the page captured, byte for byte.

Production mode: real Silero VAD and Pipecat's SegmentedSTTService in front of a
stand-in recogniser. The capture is real speech with room noise around it, a pause
long enough for the VAD to close a segment, and digital silence at its start. What
the owner plays back and the duration label they read must be that capture: no
warm-up zeros, no recogniser pre-roll, no pause or tail dropped.
"""

from __future__ import annotations

import asyncio
import base64
import sqlite3
import wave
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.processors.frame_processor import FrameProcessor

from tests.suites.integration.inference_decoder_fixture import (
    HEARD_ANY_VOICE,
    HEARD_LIVE,
)
from tests.suites.integration.test_voice_turn_pipeline import (
    _a_stand_in_recogniser,  # pyright: ignore[reportPrivateUsage]
    _a_stand_in_service,  # pyright: ignore[reportPrivateUsage]
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _is_assistant_transcript,  # pyright: ignore[reportPrivateUsage]
    _is_user_transcript,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.fake_ser import FakeAnalyser
from tests.utils.type_contracts import HttpTestClient
from tests.utils.voice_claim_seed import expire_seeded_voice_claim
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import (
    MemoryStore,
    _peaks_from_pcm,  # pyright: ignore[reportPrivateUsage]
)
from therapy.perception.ser_adapter import SWITCH
from therapy.server import app as app_module

pytestmark = [
    pytest.mark.integration,
    pytest.mark.usefixtures("fixed_session_artifacts"),
]

_RATE = 16_000
_SPEECH = Path(__file__).resolve().parents[2] / "data" / "audio" / "one_sentence_16k.wav"

type Path_ = Literal["live", "burst", "scheduler", "posted", "recovered"]


def _seconds(seconds: float) -> int:
    return int(seconds * _RATE)


def _capture() -> bytes:
    """Digital silence, room noise, speech, a pause the VAD closes on, speech, noise."""
    with wave.open(str(_SPEECH), "rb") as source:
        speech = np.frombuffer(source.readframes(source.getnframes()), dtype=np.int16)
    noise = np.random.default_rng(9).integers(-40, 41, size=_seconds(4.0), dtype=np.int16)
    parts = [
        np.zeros(_seconds(0.05), dtype=np.int16),
        noise[: _seconds(0.3)],
        speech,
        noise[_seconds(0.3) : _seconds(3.3)],
        speech,
        noise[_seconds(3.3) : _seconds(3.7)],
    ]
    return np.concatenate(parts).astype("<i2").tobytes()


CAPTURE = _capture()


def _leading_zero_samples(pcm: bytes) -> int:
    samples = np.frombuffer(pcm, dtype="<i2")
    nonzero = np.flatnonzero(samples)
    return int(nonzero[0]) if nonzero.size else samples.size


async def _send_on_the_channel(
    handler: _AppMessageHandler, transport: object, turn_id: str, *, paced: bool,
) -> None:
    """Half-second chunks as the page sends them; `paced` at capture speed."""

    async def send(phase: str, seq: int, pcm: bytes | None = None) -> None:
        message: dict[str, object] = {
            "type": "audio_turn", "phase": phase, "seq": seq, "rate": _RATE, "turn_id": turn_id,
        }
        if pcm is not None:
            message["pcm"] = base64.b64encode(pcm).decode("ascii")
        await handler(transport, message, "test-client")

    await send("begin", 0)
    step = _RATE  # bytes: half a second
    seq = 1
    for start in range(0, len(CAPTURE), step):
        if paced:
            await asyncio.sleep(0.55)
        await send("chunk", seq, CAPTURE[start : start + step])
        seq += 1
    await send("end", seq)


def _post(session_id: str, turn_id: str) -> int:
    client = cast(HttpTestClient, TestClient(app_module.app))
    response = client.post(
        f"/api/sessions/{session_id}/voice-turns/{turn_id}",
        content=CAPTURE,
        headers={"Content-Type": "application/octet-stream"},
    )
    return response.status_code


def _messages() -> list[Mapping[str, object]]:
    transport = _RecordingTransport.current
    assert transport is not None
    return [
        cast("Mapping[str, object]", message)
        for message in transport.output_processor.messages
        if isinstance(message, Mapping)
    ]


@pytest.mark.parametrize(
    ("path", "emotion"),
    [
        ("live", False), ("burst", False), ("scheduler", False), ("posted", False),
        ("recovered", False), ("scheduler", True),
    ],
    ids=["live", "burst", "scheduler", "posted", "recovered", "scheduler-emotion"],
)
def test_the_archived_voice_message_is_the_captured_audio(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, path: Path_, emotion: bool,
) -> None:
    """Observation: the stored WAV, the user transcript's duration label, the store's
    duration, read once the turn is answered (bounded 60 s).

    Paths: `live` is a turn sent at capture speed on the open channel; `burst` the
    same turn sent all at once (a page resending after reconnect); `scheduler` an
    intake accepted and handed to its owner; `posted` the HTTP route; `recovered` an
    intake a crashed owner left claimed. With `emotion`, voice-tone readings are on:
    the reading is made of the captured audio and bound to the stored message.

    Reddening values at d6b44e38: the archive is the audio STT was fed. Every path
    replays its intake as a burst, so each archive starts with 400 ms of warm-up zeros
    (1 s for `recovered`, whose pre-roll also holds the previous replay's trailing
    silence) and the label reads 10955 ms (11555 ms) for a 10555 ms capture."""
    turn = f"archive-fidelity-{path}{'-emotion' if emotion else ''}"
    analyser = FakeAnalyser()
    if emotion:
        monkeypatch.setenv(SWITCH, "1")

        def from_environment(_env: object) -> FakeAnalyser:
            return analyser

        monkeypatch.setattr(pipeline, "analyser_from_environment", from_environment)
    socket, _log = _a_stand_in_recogniser(
        monkeypatch,
        warm_horizon_s=pipeline.pending_turn_admission_budget_s(),
        decoder="create_any_voice_decoder",
    )

    def voice(_settings: object, **_: object) -> FrameProcessor:
        return pipeline._DeterministicTestTTS()  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(pipeline, "_bind_connection_voice", voice)
    warmed_up: list[object] = []
    fallbacks: list[object] = []
    emit = pipeline.emit_event

    def note_replay(event_name: str, **fields: Any) -> None:
        emit(event_name, **fields)
        if event_name == "voice.held_turn_replayed" and fields.get("turn_id") == turn:
            warmed_up.append(fields.get("warmed_up"))
        if event_name == "voice.archive_fallback":
            fallbacks.append(fields.get("cause"))

    monkeypatch.setattr(pipeline, "emit_event", note_replay)
    store = MemoryStore()
    session: str | None = None
    if path != "live" and path != "burst":
        session = store.create_session()
    if path == "recovered":
        assert session is not None
        store.accept_voice_intake(session, turn, CAPTURE, _RATE)
        [claim] = store.claim_pending_voice_intakes(session, claimant="crashed-owner")
        expire_seeded_voice_claim(store, claim)
        store.release_expired_voice_intake_claims()
    if path == "posted":
        monkeypatch.setattr(app_module, "_store", MemoryStore)
        monkeypatch.setattr(app_module, "_voice_gateway", None)

    def answered() -> bool:
        messages = _messages()
        return any(
            _is_user_transcript(message) and message.get("turn_id") == turn for message in messages
        ) and any(_is_assistant_transcript(message) for message in messages)

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        async with _a_stand_in_service(socket):
            if path in ("live", "burst"):
                await _send_on_the_channel(handler, transport, turn, paced=path == "live")
            elif path == "scheduler":
                assert session is not None
                store.accept_voice_intake(session, turn, CAPTURE, _RATE)
                assert pipeline.wake_voice_intake_owner(session)
            elif path == "posted":
                assert session is not None
                assert await asyncio.to_thread(_post, session, turn) == 202
                # What the worker gateway does for the route in production.
                assert pipeline.wake_voice_intake_owner(session)
            await _until(answered, "the turn answered", 60.0)
            if emotion:
                readings = pipeline._emotion_readings[str(data_dir)]  # pyright: ignore[reportPrivateUsage]
                assert await asyncio.to_thread(readings.wait_idle, 5)

    try:
        with finalizing_runner(5.0) as runner:
            _run_bot_with_delivery(
                monkeypatch,
                deliver,
                runner=runner,
                new_session=session is None,
                resume_session_id=session,
                resume_session_resolved=session is not None,
            )
    finally:
        readings = pipeline._emotion_readings.pop(str(data_dir), None)  # pyright: ignore[reportPrivateUsage]
        if readings is not None:
            readings.close()

    store = MemoryStore()
    intake = store.voice_intake(turn, include_pcm=False)
    assert intake is not None
    assert intake.sample_count * 2 == len(CAPTURE), "the intake did not store the capture"
    [transcript] = [
        message for message in _messages()
        if _is_user_transcript(message) and message.get("turn_id") == turn
    ]
    assert HEARD_ANY_VOICE in str(transcript.get("text"))
    turn_id = transcript.get("id")
    assert isinstance(turn_id, int)
    archive = store.turn_audio_path(intake.session_id, turn_id)
    assert archive is not None, "the turn has no archived audio"
    with wave.open(str(archive), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, _RATE)
        archived = wav.readframes(wav.getnframes())

    captured_ms = len(CAPTURE) // 2 * 1000 // _RATE
    print(
        f"[{path}] captured {len(CAPTURE) // 2} samples, archived {len(archived) // 2}; "
        f"leading zeros captured {_leading_zero_samples(CAPTURE)}, "
        f"archived {_leading_zero_samples(archived)}; "
        f"label {transcript.get('audio_duration_ms')} ms, captured {captured_ms} ms; "
        f"replay warmed up {warmed_up}"
    )
    assert _leading_zero_samples(archived) == _leading_zero_samples(CAPTURE), (
        "playback starts with silence the capture did not have, or lost the capture's own"
    )
    assert transcript.get("audio_duration_ms") == captured_ms, "the duration label is not the capture's"
    assert transcript.get("peaks") == _peaks_from_pcm(CAPTURE), (
        "the live user transcript omitted or altered the captured waveform peaks"
    )
    assert store.turn_audio_duration_ms(intake.session_id, turn_id) == captured_ms
    assert archived == CAPTURE, "the archived voice message is not the captured audio"
    assert fallbacks == []
    if emotion:
        assert [pcm for pcm, _rate in analyser.calls] == [CAPTURE], "SER did not read the captured audio"
        anchor = store.emotion_anchor(turn_id, turn)
        assert anchor is not None, "the stored message has no anchor for its reading"
        assert len(store.emotion_readings(turn_id)) == 1, "the reading was not bound to the message"


_LIVE_SPEECH = Path(__file__).resolve().parents[2] / "data" / "audio" / "como-estas.wav"


def test_words_heard_on_the_live_microphone_keep_their_audio(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """Live-microphone speech whose decode is still running when a held recording
    arrives is drained with that recording (its fragments are unnamed, and the
    oldest named turn takes them). Its words are stored with the recording's, so
    its audio must be in the archive too.

    Observation: the user transcript and the stored WAV, once the recording is
    answered (bounded 60 s). Reddening value at c81d04a2b: the archive is the
    recording's intake alone, without the live speech its words came from."""
    del data_dir
    turn = "archive-fidelity-with-live-speech"
    socket, log = _a_stand_in_recogniser(
        monkeypatch,
        warm_horizon_s=pipeline.pending_turn_admission_budget_s(),
        decoder="create_any_voice_decoder",
    )

    def voice(_settings: object, **_: object) -> FrameProcessor:
        return pipeline._DeterministicTestTTS()  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(pipeline, "_bind_connection_voice", voice)
    fallbacks: list[tuple[object, object]] = []
    emit = pipeline.emit_event

    def note_fallback(event_name: str, **fields: Any) -> None:
        emit(event_name, **fields)
        if event_name == "voice.archive_fallback":
            fallbacks.append((fields.get("turn_id"), fields.get("cause")))

    monkeypatch.setattr(pipeline, "emit_event", note_fallback)
    with wave.open(str(_LIVE_SPEECH), "rb") as source:
        live = source.readframes(source.getnframes())
    quiet = np.random.default_rng(3).integers(-40, 41, size=_seconds(1.6), dtype=np.int16)
    live_capture = live + quiet.astype("<i2").tobytes()

    def answered() -> bool:
        messages = _messages()
        return any(
            _is_user_transcript(message) and message.get("turn_id") == turn for message in messages
        ) and any(_is_assistant_transcript(message) for message in messages)

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        recording = _RecordingTransport.current
        assert recording is not None
        async with _a_stand_in_service(socket):
            log.with_suffix(".slow-live").write_text("3")
            frame_bytes = 640
            for start in range(0, len(live_capture), frame_bytes):
                await recording.input_processor.push_frame(
                    InputAudioRawFrame(
                        audio=live_capture[start : start + frame_bytes],
                        sample_rate=_RATE,
                        num_channels=1,
                    )
                )
            await _until(lambda: log.exists() and bool(log.read_text()), "the live decode", 15.0)
            await _send_on_the_channel(handler, transport, turn, paced=False)
            await _until(answered, "the recording answered", 60.0)

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, deliver, runner=runner)

    store = MemoryStore()
    intake = store.voice_intake(turn, include_pcm=False)
    assert intake is not None
    transcripts = [
        message for message in _messages()
        if _is_user_transcript(message)
    ]
    [transcript] = [message for message in transcripts if message.get("turn_id") == turn]
    turn_id = transcript.get("id")
    assert isinstance(turn_id, int)
    archive = store.turn_audio_path(intake.session_id, turn_id)
    assert archive is not None
    with wave.open(str(archive), "rb") as wav:
        archived = wav.readframes(wav.getnframes())
    print(
        f"archived {len(archived) // 2} samples; live speech in it: {live in archived}; "
        f"capture in it: {CAPTURE in archived}"
    )
    assert HEARD_LIVE in str(transcript.get("text")), "the live speech was not drained with the recording"
    assert live in archived, "the archive lacks the live speech whose words the message holds"
    assert CAPTURE in archived, "the archive lacks the recording"
    assert fallbacks == [(turn, "unnamed_audio")], "the fallback was silent"


def test_a_recording_archived_from_what_stt_was_fed_says_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Every fallback from the captured recording is reported, with its cause."""
    causes: list[tuple[object, object]] = []

    def note(event_name: str, **fields: Any) -> None:
        if event_name == "voice.archive_fallback":
            causes.append((fields.get("turn_id"), fields.get("cause")))

    monkeypatch.setattr(pipeline, "emit_event", note)
    captured = pipeline._captured_recording  # pyright: ignore[reportPrivateUsage]
    store = MemoryStore(tmp_path)
    session = store.create_session()
    pcm = CAPTURE[: 2 * _seconds(0.5)]
    store.accept_voice_intake(session, "fallback", pcm, _RATE)
    [claim] = store.claim_pending_voice_intakes(session, claimant="owner")
    assert claim.claim_token is not None

    assert captured(store, "fallback", claim.claim_token) == pcm
    assert causes == []
    assert captured(store, "fallback", "another-claim") is None
    assert captured(store, "never-accepted", claim.claim_token) is None
    with closing(sqlite3.connect(store.db_path)) as db, db:
        db.execute("UPDATE voice_intake SET pcm = X'' WHERE client_turn_id = 'fallback'")
    assert captured(store, "fallback", claim.claim_token) is None
    assert causes == [
        ("fallback", "claim_mismatch"),
        ("never-accepted", "claim_mismatch"),
        ("fallback", "no_pcm"),
    ]
