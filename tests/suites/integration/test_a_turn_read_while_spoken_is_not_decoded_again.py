"""The worker's transcribe of a turn reuses what the service decoded while it was spoken.

Main's segmenter sends the live turn's pieces to a real inference service
process over its socket; the worker's ordinary transcribe then names the turn,
and only the tail is decoded after the turn ends. The worker's only change is
naming the turn, and in-process STT is left as it was.
"""

from __future__ import annotations

import asyncio
import hashlib
import sys
import time
import uuid
import wave
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from tests.suites.integration.streamed_turn_decoder_fixture import name, read_decodes
from tests.utils.inference_warm import started, warm_hello
from tests.utils.voice_stream_client import Client, frames, serve
from tests.utils.voice_stream_client import sha256 as ws_sha256
from therapy.inference.client import InferenceClient
from therapy.inference.types import DecodedUtterance
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import MultilingualWhisperSTTService
from therapy.voice import streaming_stt
from therapy.voice.fence import own_session
from therapy.voice.stream_wire import MAX_FRAME_SAMPLES as FRAME_SAMPLES
from therapy.voice.stream_wire import PcmFrame, StreamEvent, TurnEnded

pytestmark = pytest.mark.integration

AUDIO = Path(__file__).resolve().parents[2] / "data" / "audio" / "streaming"
RATE = 16_000
TURN = "turn-live"
_DECODER = "tests.suites.integration.streamed_turn_decoder_fixture:create_decoder"
_SYNTH = "tests.suites.integration.inference_decoder_fixture:create_synthesizer"


def _pcm(clip: str = "es-3503_2162_000015.wav") -> bytes:
    with wave.open(str(AUDIO / clip)) as recording:
        return recording.readframes(recording.getnframes())


class _Stream:
    """A whole turn as server ingest streams it, stored with its digest."""

    rate = RATE

    def __init__(self, pcm: bytes) -> None:
        self.turn_id = TURN
        self._pcm = pcm

    async def events(self) -> AsyncIterator[StreamEvent]:
        for offset in range(0, len(self._pcm), 3_200):
            yield PcmFrame(offset // 2, self._pcm[offset : offset + 3_200])
            await asyncio.sleep(0)
        samples = len(self._pcm) // 2
        yield TurnEnded("accepted", None, 0, samples, samples, hashlib.sha256(self._pcm).hexdigest())

    async def __aiter__(self) -> AsyncIterator[PcmFrame]:
        async for event in self.events():
            if isinstance(event, PcmFrame):
                yield event

    async def final_span(self) -> tuple[int, int] | None:
        return 0, len(self._pcm) // 2


@asynccontextmanager
async def _service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[tuple[Path, Path]]:
    socket_path = Path("/tmp") / f"therapy-inference-{uuid.uuid4().hex}.sock"
    log_path = tmp_path / "decodes.log"
    monkeypatch.setenv("THERAPY_INFERENCE_DECODER_FACTORY", _DECODER)
    monkeypatch.setenv("THERAPY_INFERENCE_SYNTHESIZER_FACTORY", _SYNTH)
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_LOG_PATH", str(log_path))
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "therapy.inference", "--socket", str(socket_path),
    )
    client = InferenceClient(socket_path, deadline_s=5.0)
    try:
        await started(socket_path.exists, "service socket was not created")
        await warm_hello(client)
        yield socket_path, log_path
    finally:
        await client.close()
        if process.returncode is None:
            process.terminate()
            with suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), 3.0)
        if process.returncode is None:
            process.kill()
            await process.wait()


def test_the_service_reuses_the_pieces_and_decodes_only_the_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pcm = _pcm()
    replayed = np.zeros(RATE // 2, dtype=np.int16).tobytes() + pcm
    pieces = streaming_stt.plan_pieces(pcm)

    async def exercise() -> tuple[DecodedUtterance, list[tuple[str, str]], list[tuple[str, str]]]:
        async with _service(tmp_path, monkeypatch) as (socket_path, log_path):
            main = InferenceClient(socket_path, deadline_s=5.0)
            worker = InferenceClient(socket_path, deadline_s=5.0)
            try:
                async def piece(audio: bytes, language: str | None, span: tuple[int, int]) -> DecodedUtterance:
                    return await main.transcribe(
                        audio, no_speech=streaming_stt.NO_SPEECH, priority="live_stt",
                        language=language, turn_id=TURN, turn_piece=span,
                    )

                async def forget() -> None:
                    await main.forget_turn(TURN)

                await streaming_stt.LiveSegmenter(piece, forget).run(_Stream(pcm))
                before = read_decodes(log_path)
                heard = await worker.transcribe(
                    replayed, no_speech=streaming_stt.NO_SPEECH, priority="live_stt", turn_id=TURN,
                )
                return heard, before, read_decodes(log_path)[len(before):]
            finally:
                await main.close()
                await worker.close()

    heard, while_spoken, at_end = asyncio.run(exercise())

    expected = [name(pcm[s * 2 : e * 2]) for s, e in pieces]
    assert heard.text == " ".join(expected)
    assert [decoded for decoded, _ in at_end] == expected[-1:]
    assert set(expected[:-1]) <= {decoded for decoded, _ in while_spoken}


def test_a_forgotten_turn_is_decoded_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pcm = _pcm()

    async def exercise() -> DecodedUtterance:
        async with _service(tmp_path, monkeypatch) as (socket_path, _):
            client = InferenceClient(socket_path, deadline_s=5.0)
            try:
                start, end = streaming_stt.plan_pieces(pcm)[0]
                await client.transcribe(
                    pcm[start * 2 : end * 2], no_speech=streaming_stt.NO_SPEECH, priority="live_stt",
                    turn_id=TURN, turn_piece=(start, end),
                )
                await client.forget_turn(TURN)
                return await client.transcribe(
                    pcm, no_speech=streaming_stt.NO_SPEECH, priority="live_stt", turn_id=TURN,
                )
            finally:
                await client.close()

    assert asyncio.run(exercise()).text == name(pcm)


@dataclass(frozen=True)
class _Info:
    language: str
    language_probability: float


@dataclass(frozen=True)
class _Segment:
    text: str
    no_speech_prob: float = 0.05
    avg_logprob: float = -0.1
    compression_ratio: float = 1.0


class _Whisper:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, audio: object, **_: object) -> tuple[list[_Segment], _Info]:
        self.calls += 1
        return [_Segment(" whole turn words")], _Info("es", 0.97)


def _fake_whisper(monkeypatch: pytest.MonkeyPatch) -> _Whisper:
    whisper = _Whisper()

    def fake_load(stt: MultilingualWhisperSTTService) -> None:
        monkeypatch.setattr(stt, "_model", whisper)

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", fake_load)
    return whisper


@pytest.mark.parametrize("remote", [False, True], ids=["in_process", "inference_service"])
def test_the_worker_names_the_turn_to_the_service_and_nothing_else_changes(
    monkeypatch: pytest.MonkeyPatch, remote: bool,
) -> None:
    from therapy.inference import client as inference_client_module

    whisper = _fake_whisper(monkeypatch)
    asked: list[dict[str, object]] = []

    class _Service:
        async def transcribe(self, _audio: bytes, **options: object) -> DecodedUtterance:
            asked.append(options)
            return DecodedUtterance("whole turn words", "es", 0.97, 1, 0, False, no_speech_threshold=0.4)

    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: remote)
    monkeypatch.setattr(inference_client_module, "inference_client", _Service)

    async def scenario() -> list[str]:
        stt = MultilingualWhisperSTTService()
        stt._recordings_awaiting_a_decode.append(  # pyright: ignore[reportPrivateUsage]
            pipeline._HeardRecording(TURN, "live", None)  # pyright: ignore[reportPrivateUsage]
        )
        return [str(frame.text) async for frame in stt.run_stt(_pcm())]

    assert asyncio.run(scenario()) == ["whole turn words"]
    if remote:
        assert [options["turn_id"] for options in asked] == [TURN]
        assert whisper.calls == 0
    else:
        assert asked == []
        assert whisper.calls == 1


def test_pieces_are_judged_as_the_recogniser_judges_a_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same threshold and silent-clip line, or the worker could never reuse a piece."""
    _fake_whisper(monkeypatch)
    threshold = MultilingualWhisperSTTService()._settings.no_speech_prob  # pyright: ignore[reportPrivateUsage]

    assert threshold == streaming_stt.NO_SPEECH
    assert streaming_stt.SILENT_PEAK_ABS == pipeline._SILENT_CLIP_PEAK_ABS  # pyright: ignore[reportPrivateUsage]


async def _until(predicate: Callable[[], bool], message: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(message)
        await asyncio.sleep(0.02)


@pytest.mark.parametrize("cancel", [False, True], ids=["whole", "cancelled_mid_turn"])
def test_a_turn_streamed_over_the_websocket_is_read_from_its_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool,
) -> None:
    """The real /api/voice/stream route feeds main's segmenter as the app attaches it;
    the stored turn's transcribe, from the worker's conversation, reuses the pieces."""
    from therapy.memory import MemoryStore
    from therapy.server import app as app_module
    from therapy.voice import stream_ingest

    pcm = _pcm()
    session, turn_id = uuid.uuid4().hex, "t-ws"
    first_cut = streaming_stt.plan_segments(pcm)[1][0]
    cancelled = (first_cut - 2 * RATE, first_cut - RATE)
    stored = pcm[: cancelled[0] * 2] + pcm[cancelled[1] * 2 :] if cancel else pcm
    store = MemoryStore(tmp_path)
    hub = stream_ingest.IngestHub(stream_ingest.StoreAcceptor(lambda: store, lambda _: None))
    monkeypatch.setattr(app_module, "voice_stream_hub", hub)
    monkeypatch.setattr(app_module, "_store", lambda: store)
    monkeypatch.setattr(app_module, "_voice_gateway", None)
    monkeypatch.setenv("THERAPY_STREAMING_STT", "1")
    from therapy.inference import client as client_module

    monkeypatch.setattr(client_module, "_shared_client", None)

    async def exercise(socket_path: Path, log_path: Path) -> tuple[DecodedUtterance, list[str], list[str]]:
        monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(socket_path))
        detach = streaming_stt.attach(app_module.voice_stream_hub)
        assert detach is not None
        expected_while_spoken = [name(stored[s * 2 : e * 2]) for s, e in streaming_stt.plan_pieces(stored)][:-1]
        try:
            with serve(app_module.app) as server:
                client = await Client.open(server.url)
                await client.begin(turn_id, session)
                late = first_cut + 8 * FRAME_SAMPLES
                for first, chunk in frames(pcm):
                    if cancel and first >= late:
                        if first - FRAME_SAMPLES < late:
                            await client.send({
                                "type": "turn_mark", "turn_id": turn_id, "kind": "cancelled",
                                "first_sample": cancelled[0], "end_sample": cancelled[1],
                            })
                    await client.frame(0, first, chunk)
                    await asyncio.sleep(0.005)
                ack = await client.end(turn_id, 0, len(pcm) // 2, ws_sha256(stored))
                assert ack["status"] == "accepted", ack
                await client.ws.close()
                await _until(
                    lambda: set(expected_while_spoken) <= {d for d, _ in read_decodes(log_path)},
                    "main never sent the pieces before the tail",
                )
                before = [d for d, _ in read_decodes(log_path)]
                own_session(session)
                worker = InferenceClient(socket_path, deadline_s=5.0)
                try:
                    heard = await worker.transcribe(
                        np.zeros(RATE // 2, dtype=np.int16).tobytes() + stored,
                        no_speech=streaming_stt.NO_SPEECH, priority="live_stt", turn_id=turn_id,
                    )
                finally:
                    await worker.close()
                    shared = client_module._shared_client  # pyright: ignore[reportPrivateUsage]
                    if shared is not None:
                        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(shared.close(), server.loop))
                return heard, before, [d for d, _ in read_decodes(log_path)][len(before):]
        finally:
            detach()

    async def run_all() -> tuple[DecodedUtterance, list[str], list[str]]:
        async with _service(tmp_path, monkeypatch) as (socket_path, log_path):
            return await exercise(socket_path, log_path)

    heard, while_spoken, at_end = asyncio.run(run_all())

    intake = store.voice_intake(turn_id)
    assert intake is not None
    assert intake.pcm == stored
    pieces = [name(stored[s * 2 : e * 2]) for s, e in streaming_stt.plan_pieces(stored)]
    assert heard.text == " ".join(pieces)
    assert at_end == pieces[-1:]
    if cancel:
        assert name(pcm[: first_cut * 2]) in while_spoken, "the cancelled audio was never read while spoken"
