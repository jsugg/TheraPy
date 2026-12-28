# pyright: reportPrivateUsage=false
"""`THERAPY_STT=elevenlabs` reads a turn with Scribe, and the local recogniser is the floor.

Scribe hears a copy of the turn's 16 kHz PCM16 and nothing else changes: the
stored turn, its archive and what the emotion model reads are the bytes the
recogniser was given. A silent clip never opens a connection. Any Scribe
failure (a refused handshake, a closed socket, a timeout, an error message)
falls back to the local recogniser for that turn and rests Scribe for 60 s.

The Scribe here is a local WebSocket server speaking the documented wire
(tests/utils/scribe_server.py); the audio is real speech.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import math
import time
import traceback
import wave
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from pipecat.transcriptions.language import Language

from tests.utils.scribe_server import Heard, ScribeServer, scribe_server
from therapy.extensions import STTRoute
from therapy.inference import protocol
from therapy.inference.streamed_turns import StreamedTurns
from therapy.inference.types import DecodedUtterance
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import MultilingualWhisperSTTService
from therapy.perception.stt import TranscriptQuality
from therapy.speech import scribe
from therapy.voice import live_scribe
from therapy.voice.stream_wire import PcmFrame, SpanMark, StreamEvent, TurnEnded

pytestmark = pytest.mark.unit

AUDIO = Path(__file__).resolve().parents[2] / "data" / "audio" / "streaming"
RATE = 16_000
KEY = "sk-scribe-test-0123456789"
TURN = "turn-1"
TURN_KEY = ("default", "session-1", TURN)
CLIPS = {
    "en": ("en-1089-134691-0009.wav", "eng"),
    "es": ("es-3503_2162_000015.wav", "spa"),
    "pt": ("pt-12670_13511_000002.wav", "pt-BR"),
}


def _pcm(name: str) -> bytes:
    with wave.open(str(AUDIO / name)) as recording:
        assert recording.getframerate() == RATE
        assert recording.getnchannels() == 1
        return recording.readframes(recording.getnframes())


SPEECH = _pcm(CLIPS["es"][0])


def _first_loud(pcm: bytes) -> int:
    return int(np.flatnonzero(np.abs(np.frombuffer(pcm, dtype=np.int16).astype(np.int32)) >= 150)[0])

#: Two seconds just under the silent-clip line (peak 149).
SILENCE = np.random.default_rng(7).integers(-149, 150, RATE * 2).astype("<i2").tobytes()


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _stt(server: ScribeServer, clock: _Clock | None = None, *, result_timeout_s: float = 2.0) -> scribe.ScribeSTT:
    return scribe.ScribeSTT(
        KEY, url=server.url, clock=clock or _Clock(), connect_timeout_s=2.0, result_timeout_s=result_timeout_s,
    )


#: scribe_v3_live commits on its own once this much audio is uncommitted (seen live on 2026-12-14).
SCRIBE_AUTO_COMMIT = 35 * RATE * 2
WINDOW = 25 * RATE * 2
SPLIT_FROM = 18 * RATE * 2
TAIL = 3 * RATE * 2


def _long(seconds: int) -> bytes:
    """Real speech this long: the streaming clips one after another."""
    size = seconds * RATE * 2
    clips = itertools.cycle(sorted(AUDIO.glob("*.wav")))
    speech = b""
    while len(speech) < size:
        speech += _pcm(next(clips).name)
    return speech[:size]


def _label(audio: bytes) -> str:
    """Scribe's words for one segment, naming exactly the audio it was committed with."""
    return f"seg{hashlib.sha256(audio).hexdigest()[:8]}"


def _by_segment(audio: bytes) -> tuple[str, str]:
    return _label(audio), "eng"


def _committed(connection: Heard) -> list[bytes]:
    """The audio each commit of the client carried."""
    starts = [0, *connection.commits[:-1]]
    return [b"".join(connection.chunks[start:end]) for start, end in zip(starts, connection.commits, strict=True)]


def _energy(pcm: bytes) -> int:
    return int(np.square(np.frombuffer(pcm, dtype=np.int16).astype(np.int64)).sum())


def _cut_at_pauses(pcm: bytes, windows: list[bytes], *, live: bool) -> bool:
    """Every window but the last ends in the middle of the quietest 100 ms past 18 s it could end in."""
    rest = pcm
    for window in windows[:-1]:
        end = WINDOW - TAIL if live else min(WINDOW, len(rest) - TAIL)
        starts = range(SPLIT_FROM, end - 3_200 + 1, 3_200)
        energies = [_energy(rest[at : at + 3_200]) for at in starts]
        if len(window) != starts[energies.index(min(energies))] + 1_600:
            return False
        rest = rest[len(window) :]
    return True


# Path 1: a whole recording.


@pytest.mark.parametrize("language", ["en", "es", "pt"])
def test_a_whole_turn_is_streamed_in_100ms_chunks_and_read_with_its_language(language: str) -> None:
    clip, reported = CLIPS[language]
    pcm = _pcm(clip)

    async def scenario() -> tuple[scribe.ScribeTranscript, ScribeServer]:
        async with scribe_server(reply=lambda _: (f"words in {language}", reported)) as server:
            return await _stt(server).transcribe(pcm), server

    heard, server = asyncio.run(scenario())

    assert heard == scribe.ScribeTranscript(f"words in {language}", language)
    [connection] = server.connections
    assert connection.query == {
        "model_id": "scribe_v3_live", "audio_format": "pcm_16000",
        "commit_strategy": "manual", "include_language_detection": "true", "include_timestamps": "true",
    }
    assert connection.api_key == KEY
    assert connection.audio == pcm
    assert all(len(chunk) == 3_200 for chunk in connection.chunks[:-1])
    assert connection.commits == [len(connection.chunks)]


def test_a_forced_language_is_named_to_scribe() -> None:
    async def scenario() -> ScribeServer:
        async with scribe_server() as server:
            await _stt(server).transcribe(SPEECH, "pt-br")
            return server

    [connection] = asyncio.run(scenario()).connections
    assert connection.query["language_code"] == "pt"
    assert "include_language_detection" not in connection.query


@pytest.mark.parametrize(("words", "text", "quality"), [
    ([{"type": "word", "logprob": -1.4}, {"type": "spacing", "logprob": -2.0}], "hello", "low"),
    ([{"type": "word", "logprob": -0.2}, {"type": "spacing", "logprob": -2.0}], "hello", "high"),
    ([{"type": "word", "logprob": -1.4}] + [{"type": "word", "logprob": -0.2}] * 2, "hello there you", "mixed"),
    ([{"type": "word", "logprob": -1.4}] * 2 + [{"type": "word"}] * 2, "hello there you two", "low"),
    ([{"type": "word"}], "hello", "unknown"),
    ([{"type": "word", "logprob": -0.2}, {"type": "word"}], "hello there", "unknown"),
    ([], "  ", "empty"),
], ids=["low", "high", "mostly-sure", "half-unsure", "missing", "partial", "empty"])
def test_scribe_reports_only_the_confidence_supported_by_its_words(
    words: list[dict[str, object]], text: str, quality: str,
) -> None:
    async def scenario() -> scribe.ScribeTranscript:
        async with scribe_server(reply=lambda _: (text, "eng"), words=words) as server:
            return await _stt(server).transcribe(SPEECH)

    heard = asyncio.run(scenario())
    assert heard.text == text.strip()
    assert heard.quality == quality


@pytest.mark.parametrize("language", ["en", "es", "pt"])
def test_a_forced_language_is_read_from_the_committed_transcript_alone(language: str) -> None:
    """Without detection or timestamps Scribe sends no timestamped copy; the read must not wait for one."""
    pcm = _pcm(CLIPS[language][0])
    clock = _Clock()

    async def scenario() -> tuple[scribe.ScribeTranscript, float, bool]:
        async with scribe_server(reply=lambda _: (f" words in {language} ", "ignored")) as server:
            stt = _stt(server, clock, result_timeout_s=2.0)
            started = time.monotonic()
            heard = await stt.transcribe(pcm, language)
            return heard, time.monotonic() - started, stt.available

    heard, elapsed, available = asyncio.run(scenario())

    assert heard == scribe.ScribeTranscript(f"words in {language}", language)
    assert elapsed < 1.0
    assert available


def test_a_silent_clip_never_opens_a_connection() -> None:
    async def scenario() -> tuple[scribe.ScribeTranscript, ScribeServer]:
        async with scribe_server() as server:
            return await _stt(server).transcribe(SILENCE), server

    heard, server = asyncio.run(scenario())
    assert heard == scribe.ScribeTranscript("", None, "empty")
    assert server.connections == []


@pytest.mark.parametrize(
    ("options", "reason", "status"),
    [
        ({"mode": "refuse", "status": 401}, "HTTP 401", 401),
        ({"mode": "refuse", "status": 403}, "HTTP 403", 403),
        ({"mode": "refuse", "status": 429}, "HTTP 429", 429),
        ({"mode": "refuse", "status": 503}, "HTTP 503", 503),
        ({"mode": "close"}, "ws_closed", None),
        ({"mode": "hang"}, "timeout", None),
        ({"mode": "error", "error": "quota_exceeded"}, "quota_exceeded", 402),
    ],
    ids=["401", "403", "429", "503", "ws_close", "timeout", "error_message"],
)
def test_every_failure_raises_without_the_key_and_rests_scribe(
    options: dict[str, Any], reason: str, status: int | None,
) -> None:
    clock = _Clock()

    async def scenario() -> scribe.ScribeError:
        async with scribe_server(**options) as server:
            stt = _stt(server, clock, result_timeout_s=0.3)
            assert stt.available
            with pytest.raises(scribe.ScribeError) as raised:
                await stt.transcribe(SPEECH)
            assert not stt.available
            clock.now += scribe.COOLDOWN_S - 0.1
            assert not stt.available
            clock.now += 0.2
            assert stt.available
            return raised.value

    failure = asyncio.run(scenario())
    assert (failure.reason, failure.status) == (reason, status)
    assert failure.__cause__ is None
    assert failure.__suppress_context__
    assert KEY not in "".join(traceback.format_exception(failure))


def test_too_little_audio_activity_falls_back_without_resting_scribe() -> None:
    clock = _Clock()

    async def scenario() -> tuple[scribe.ScribeError, bool]:
        async with scribe_server(mode="error", error="insufficient_audio_activity") as server:
            stt = _stt(server, clock, result_timeout_s=0.3)
            with pytest.raises(scribe.ScribeError) as raised:
                await stt.transcribe(SPEECH)
            return raised.value, stt.available

    failure, available = asyncio.run(scenario())
    assert failure.reason == "insufficient_audio_activity"
    assert available


@pytest.mark.parametrize("seconds", [49, 70, 120])
def test_a_long_recording_is_read_whole_in_windows_that_end_at_pauses(seconds: int) -> None:
    """The owner's 49 s turn of 2026-12-14 was stored whole but read only to ~35 s, mid-sentence.

    Scribe commits on its own once ~35 s are uncommitted, even with manual
    commits, and the session took that first segment as the whole transcript.
    """
    pcm = _long(seconds)

    async def scenario() -> tuple[scribe.ScribeTranscript, ScribeServer]:
        async with scribe_server(
            reply=_by_segment, auto_commit_bytes=SCRIBE_AUTO_COMMIT, flip_timestamp_order=True,
        ) as server:
            return await _stt(server).transcribe(pcm), server

    heard, server = asyncio.run(scenario())

    [connection] = server.connections
    windows = _committed(connection)
    assert b"".join(windows) == connection.audio == pcm
    assert connection.auto_commits == [], "a window reached Scribe's own commit"
    assert connection.segments == windows
    assert heard == scribe.ScribeTranscript(" ".join(_label(window) for window in windows), "en")
    assert all(len(chunk) <= 3_200 for chunk in connection.chunks)
    assert all(SPLIT_FROM < len(window) <= WINDOW for window in windows[:-1])
    assert TAIL <= len(windows[-1]) <= WINDOW
    assert _cut_at_pauses(pcm, windows, live=False)


@pytest.mark.parametrize("language", [None, "en", "es", "pt"], ids=["detected", "en", "es", "pt"])
def test_every_segment_scribe_commits_on_its_own_inside_a_window_is_kept(
    monkeypatch: pytest.MonkeyPatch, language: str | None,
) -> None:
    """A segment's timestamped copy comes before or after its committed_transcript; a forced language ignores it."""
    monkeypatch.setattr(scribe, "_QUIET_S", 0.2)
    pcm = _long(49)

    async def scenario() -> tuple[scribe.ScribeTranscript, ScribeServer]:
        async with scribe_server(
            reply=_by_segment, auto_commit_bytes=8 * RATE * 2, flip_timestamp_order=True, always_timestamps=True,
        ) as server:
            return await _stt(server).transcribe(pcm, language), server

    heard, server = asyncio.run(scenario())

    [connection] = server.connections
    assert len(connection.auto_commits) >= 4
    assert b"".join(connection.segments) == connection.audio == pcm
    assert heard == scribe.ScribeTranscript(
        " ".join(_label(segment) for segment in connection.segments), language or "en",
    )


def test_the_transcript_is_every_segment_in_order_in_the_language_most_of_it_is_in() -> None:
    segments = [
        scribe.ScribeTranscript("hola", "es"),
        scribe.ScribeTranscript("", "pt"),
        scribe.ScribeTranscript("and then a much longer stretch", "en"),
        scribe.ScribeTranscript("y adiós", "es"),
    ]
    assert scribe._joined(segments) == scribe.ScribeTranscript("hola and then a much longer stretch y adiós", "en")
    joined: dict[tuple[TranscriptQuality, TranscriptQuality], TranscriptQuality] = {
        ("low", "low"): "low", ("low", "high"): "mixed", ("low", "unknown"): "mixed",
        ("mixed", "high"): "mixed", ("high", "high"): "high", ("high", "unknown"): "unknown",
    }
    for qualities, whole in joined.items():
        assert scribe._joined([scribe.ScribeTranscript("hola", "es", quality) for quality in qualities]).quality == whole
    assert scribe._joined([scribe.ScribeTranscript("", None), scribe.ScribeTranscript("", "pt")]) == (
        scribe.ScribeTranscript("", "pt", "empty")
    )
    weighted = scribe._joined([
        scribe.ScribeTranscript("abcd", "pt", "high", 0.6),
        scribe.ScribeTranscript("abcdefgh", "pt", "high", 0.9),
        scribe.ScribeTranscript("xy", "es", "high", 0.1),
    ])
    assert weighted.language == "pt"
    assert weighted.language_probability is not None
    assert math.isclose(weighted.language_probability, (4 * 0.6 + 8 * 0.9) / 12, abs_tol=1e-9)


@pytest.mark.parametrize("tail", ["silent", "noise"])
def test_a_quiet_last_window_neither_fails_nor_drops_the_speech(tail: str) -> None:
    """A silent window is not sent; Scribe's insufficient_audio_activity for a noise window answers its commit."""
    speech = SPEECH[: 15 * RATE * 2]
    quiet = (
        np.zeros(15 * RATE, dtype=np.int16) if tail == "silent"
        else np.random.default_rng(3).integers(-400, 401, 15 * RATE)
    ).astype("<i2").tobytes()
    pcm = speech + quiet
    clock = _Clock()

    async def scenario() -> tuple[scribe.ScribeTranscript, ScribeServer, bool]:
        async with scribe_server(reply=_by_segment, quiet_peak=1_000) as server:
            stt = _stt(server, clock)
            return await stt.transcribe(pcm), server, stt.available

    heard, server, available = asyncio.run(scenario())

    [connection] = server.connections
    [segment] = connection.segments
    assert len(segment) > len(speech)
    assert pcm.startswith(segment)
    assert heard == scribe.ScribeTranscript(_label(segment), "en")
    assert available
    assert connection.audio == (segment if tail == "silent" else pcm)


def test_a_throttled_commit_with_nothing_transcribed_still_fails_and_rests_scribe() -> None:
    first = _first_loud(SPEECH) * 2
    clip = SPEECH[first : first + 6_400]
    clock = _Clock()
    service = _Service()

    async def scenario() -> tuple[scribe.ScribeError, bool, bool]:
        async with scribe_server(throttle_empty_commit=True) as server:
            stt = _stt(server, clock)
            with pytest.raises(scribe.ScribeError) as raised:
                await stt.transcribe(clip)
            rested = not stt.available
            clock.now += scribe.COOLDOWN_S + 1
            await live_scribe.LiveScribe(stt, service.remember).run(_Stream(clip))
            return raised.value, rested, not stt.available

    failure, rested, rested_live = asyncio.run(scenario())

    assert failure.reason == "commit_throttled"
    assert rested
    assert service.remembered == []
    assert rested_live


# Configuration.


def test_local_is_the_default_and_unknown_backends_refuse_to_start() -> None:
    assert scribe.stt_from_environment({}) is None
    assert scribe.stt_from_environment({"THERAPY_STT": "local"}) is None
    with pytest.raises(ValueError, match="THERAPY_STT"):
        scribe.stt_from_environment({"THERAPY_STT": "whisperx"})


def test_elevenlabs_needs_a_key_and_never_shows_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scribe, "_DEFAULT_KEY_FILE", str(tmp_path / "absent"))
    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
        scribe.stt_from_environment({"THERAPY_STT": "elevenlabs"})
    stt = scribe.stt_from_environment({"THERAPY_STT": "elevenlabs", "ELEVENLABS_API_KEY": KEY})
    assert stt is not None
    assert stt.model == "scribe_v3_live"
    assert KEY not in repr(stt)


def test_key_files_resolve_stt_first_then_shared_then_default_then_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, secret in (("stt", "k-stt"), ("shared", "k-shared"), ("default", "k-default")):
        (tmp_path / name).write_text(f"{secret}\n")
    monkeypatch.setattr(scribe, "_DEFAULT_KEY_FILE", str(tmp_path / "default"))
    base = {"THERAPY_STT": "elevenlabs", "ELEVENLABS_API_KEY": "k-env", "THERAPY_ELEVENLABS_STT_MODEL": "scribe_x"}

    def key(environ: dict[str, str]) -> str:
        stt = scribe.stt_from_environment(environ)
        assert stt is not None
        assert stt.model == "scribe_x"
        return stt._api_key

    assert key({
        **base, "THERAPY_ELEVENLABS_STT_API_KEY_FILE": str(tmp_path / "stt"),
        "THERAPY_ELEVENLABS_API_KEY_FILE": str(tmp_path / "shared"),
    }) == "k-stt"
    assert key({**base, "THERAPY_ELEVENLABS_API_KEY_FILE": str(tmp_path / "shared")}) == "k-shared"
    assert key(base) == "k-default"
    monkeypatch.setattr(scribe, "_DEFAULT_KEY_FILE", str(tmp_path / "absent"))
    assert key(base) == "k-env"
    (tmp_path / "empty").write_text("")
    with pytest.raises(ValueError, match="empty"):
        scribe.stt_from_environment({**base, "THERAPY_ELEVENLABS_STT_API_KEY_FILE": str(tmp_path / "empty")})


# Path 1 inside the recogniser.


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
        self.heard: list[bytes] = []

    def transcribe(self, audio: np.ndarray, **_: object) -> tuple[list[_Segment], _Info]:
        self.heard.append((np.asarray(audio) * 32768.0).round().astype("<i2").tobytes())
        return [_Segment(" palabras locales")], _Info("es", 0.97)


class _Buffer:
    """The turn buffer: what the archive and the emotion model are given."""

    client_turn_id = None
    on_decoded_recording = None
    on_empty_recording = None

    def __init__(self) -> None:
        self.audio: list[bytes] = []

    def add_audio(self, audio: bytes, _turn: str | None) -> None:
        self.audio.append(audio)

    def note_rejection(self, _turn: str | None) -> None: ...


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> _Whisper:
    local = _Whisper()

    def fake_load(stt: MultilingualWhisperSTTService) -> None:
        monkeypatch.setattr(stt, "_model", local)

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", fake_load)
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: False)
    return local


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    seen: list[tuple[str, dict[str, Any]]] = []
    emit = pipeline.emit_event

    def record(name: str, **fields: Any) -> None:
        seen.append((name, fields))
        emit(name, **fields)

    monkeypatch.setattr(pipeline, "emit_event", record)
    return seen


def _use(monkeypatch: pytest.MonkeyPatch, stt: scribe.ScribeSTT | None) -> None:
    monkeypatch.setattr(scribe, "_configured", stt)
    monkeypatch.setattr(scribe, "_resolved", True)


async def _run_stt(audio: bytes, buffer: _Buffer | None = None) -> list[tuple[str, object]]:
    stt = MultilingualWhisperSTTService(turn_buffer=buffer)  # pyright: ignore[reportArgumentType]
    stt._recordings_awaiting_a_decode.append(pipeline._HeardRecording(TURN, "live", None))
    return [(str(frame.text), frame.language) async for frame in stt.run_stt(audio)]


def test_the_recogniser_reads_the_turn_with_scribe_and_keeps_every_byte(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    buffer = _Buffer()
    original = bytes(SPEECH)

    async def scenario() -> tuple[list[tuple[str, object]], ScribeServer]:
        async with scribe_server(reply=lambda _: ("hola desde scribe", "spa")) as server:
            _use(monkeypatch, _stt(server))
            return await _run_stt(SPEECH, buffer), server

    frames, server = asyncio.run(scenario())

    assert frames == [("hola desde scribe", Language.ES)]
    assert whisper.heard == []
    assert server.connections[0].audio == original
    assert buffer.audio == [original]
    assert original == SPEECH


def test_the_local_recogniser_is_untouched_when_stt_is_local(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    _use(monkeypatch, None)
    buffer = _Buffer()

    assert [text for text, _ in asyncio.run(_run_stt(SPEECH, buffer))] == ["palabras locales"]
    assert whisper.heard
    assert buffer.audio == [SPEECH]


def test_a_silent_turn_reaches_neither_scribe_nor_the_recogniser(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    async def scenario() -> tuple[list[tuple[str, object]], ScribeServer]:
        async with scribe_server() as server:
            _use(monkeypatch, _stt(server))
            return await _run_stt(SILENCE), server

    frames, server = asyncio.run(scenario())
    assert frames == []
    assert server.connections == []
    assert whisper.heard == []


@pytest.mark.parametrize(
    "options",
    [{"mode": "refuse", "status": 401}, {"mode": "close"}, {"mode": "hang"}],
    ids=["http_401", "ws_close", "timeout"],
)
def test_a_scribe_failure_falls_back_to_local_and_scribe_rests_60s(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
    events: list[tuple[str, dict[str, Any]]], options: dict[str, Any],
) -> None:
    clock = _Clock()
    buffer = _Buffer()

    async def scenario() -> tuple[list[list[str]], ScribeServer]:
        async with scribe_server(**options) as server:
            _use(monkeypatch, _stt(server, clock, result_timeout_s=0.3))
            texts = [[text for text, _ in await _run_stt(SPEECH, buffer)]]
            clock.now += 59.0
            texts.append([text for text, _ in await _run_stt(SPEECH, buffer)])
            assert len(server.connections) == 1, "Scribe was asked again while resting"
            clock.now += 1.5
            texts.append([text for text, _ in await _run_stt(SPEECH, buffer)])
            return texts, server

    texts, server = asyncio.run(scenario())

    assert texts == [["palabras locales"]] * 3
    assert len(server.connections) == 2
    assert whisper.heard == [SPEECH] * 3
    assert buffer.audio == [SPEECH] * 3
    fallbacks = [fields for name, fields in events if name == "stt.provider_fallback"]
    assert len(fallbacks) == 2
    assert all(fields["severity"] > 20 and fields["outcome"] == "fallback" for fields in fallbacks)
    assert KEY not in repr(events)


# Path 2: the live tee.


class _Stream:
    """A turn as server ingest streams it: 100 ms frames, marks, then `TurnEnded`."""

    rate = RATE

    def __init__(
        self, pcm: bytes, *, trim_tail: int = 0, cancel_at: int | None = None,
        status: Literal["accepted", "rejected"] = "accepted", pace_s: float = 0.0,
    ) -> None:
        self.turn_id = TURN
        self._pace_s = pace_s
        self._pcm = pcm
        self._trim_tail = trim_tail
        self._cancel_at = cancel_at
        self._status: Literal["accepted", "rejected"] = status
        self.before_end: Callable[[], Awaitable[None]] | None = None
        self.stored = b""

    async def events(self) -> AsyncIterator[StreamEvent]:
        total = len(self._pcm) // 2
        for index, first in enumerate(range(0, total, 1_600)):
            yield PcmFrame(first, self._pcm[first * 2 : (first + 1_600) * 2])
            if index == self._cancel_at:
                yield SpanMark("cancelled", 0, first)
            await asyncio.sleep(self._pace_s)
        end = total - self._trim_tail
        if self._trim_tail:
            yield SpanMark("trimmed", end, total)
        self.stored = self._pcm[: end * 2]
        if self.before_end is not None:
            await self.before_end()
        yield TurnEnded(self._status, None, 0, end, end, hashlib.sha256(self.stored).hexdigest())

    async def __aiter__(self) -> AsyncIterator[PcmFrame]:
        async for event in self.events():
            if isinstance(event, PcmFrame):
                yield event

    async def final_span(self) -> tuple[int, int] | None:
        return 0, len(self.stored) // 2


class _Service:
    """Main's `remember_transcript` into a real `StreamedTurns`, checked against the wire contract."""

    def __init__(self) -> None:
        self.turns = StreamedTurns()
        self.remembered: list[tuple[str, int, int, str, str | None, TranscriptQuality, float | None]] = []

    async def remember(
        self,
        sha256: str,
        samples: int,
        first_loud: int,
        text: str,
        language: str | None,
        quality: TranscriptQuality,
        language_probability: float | None = None,
    ) -> None:
        protocol.validate_message({
            "type": "remember_transcript", "account_id": "default", "session_id": "session-1",
            "turn_id": TURN, "sha256": sha256, "samples": samples, "first_loud": first_loud,
            "text": text, "language": language, "quality": quality,
            **({"language_probability": language_probability} if language_probability is not None else {}),
        }, b"")
        self.remembered.append((sha256, samples, first_loud, text, language, quality, language_probability))
        self.turns.remember_transcript(
            TURN_KEY, sha256=sha256, samples=samples, first_loud=first_loud, text=text, language=language,
            quality=quality, language_probability=language_probability,
        )


def _live(
    stream: _Stream, *, reply: Callable[[bytes], tuple[str, str]] | None = None, **server_options: Any,
) -> tuple[_Service, ScribeServer, list[int]]:
    service = _Service()
    sent_before_end: list[int] = []

    async def scenario() -> ScribeServer:
        async with scribe_server(reply=reply, **server_options) as server:

            async def before_end() -> None:
                if server.connections:
                    await asyncio.sleep(0.05)
                    sent_before_end.append(sum(len(c) for heard in server.connections for c in heard.chunks))

            stream.before_end = before_end
            await live_scribe.LiveScribe(_stt(server), service.remember).run(stream)
            return server

    return service, asyncio.run(scenario()), sent_before_end


def test_a_live_turn_is_streamed_as_spoken_and_committed_at_its_end() -> None:
    stream = _Stream(SPEECH)
    service, server, sent_before_end = _live(stream, reply=lambda _: ("hola en vivo", "spa"))

    [connection] = server.connections
    assert connection.audio == SPEECH
    assert sent_before_end, "frames waited for the turn's end"
    assert sent_before_end[0] > len(SPEECH) // 2, "frames waited for the turn's end"
    assert connection.commits == [len(connection.chunks)]
    assert connection.chunks[-1] == b""
    assert service.remembered == [
        (
            hashlib.sha256(SPEECH).hexdigest(), len(SPEECH) // 2, _first_loud(SPEECH),
            "hola en vivo", "es", "unknown", None,
        ),
    ]
    assert stream.stored == SPEECH


def test_the_worker_reuses_the_live_transcript_only_for_the_audio_scribe_heard() -> None:
    service, _, _ = _live(_Stream(SPEECH), reply=lambda _: ("hola en vivo", "spa"))
    replay_lead = np.zeros(RATE // 2, dtype=np.int16).tobytes()
    noisy_lead = np.full(RATE // 2, 900, dtype=np.int16).tobytes()

    assert service.turns.recall_transcript(TURN_KEY, SPEECH[:-3_200]) is None
    assert service.turns.recall_transcript(TURN_KEY, noisy_lead + SPEECH) is None
    assert service.turns.recall_transcript(TURN_KEY, SPEECH + noisy_lead) is None
    assert service.turns.recall_transcript(("default", "session-2", TURN), SPEECH) is None
    assert service.turns.recall_transcript(TURN_KEY, replay_lead + SPEECH) == (
        "hola en vivo", "es", "unknown", None,
    )
    assert service.turns.recall_transcript(TURN_KEY, replay_lead + SPEECH) is None, "kept after use"

    service, _, _ = _live(_Stream(SPEECH), reply=lambda _: ("hola en vivo", "spa"), language_probability=0.91)
    assert service.turns.recall_transcript(TURN_KEY, SPEECH) == ("hola en vivo", "es", "unknown", 0.91)
    service, _, _ = _live(_Stream(SPEECH), reply=lambda _: ("hola en vivo", "spa"))
    service.turns.forget(TURN_KEY)
    assert service.turns.recall_transcript(TURN_KEY, SPEECH) is None


#: The held-turn replay around a stored turn: warm-up silence before, release and trailing silence after.
_REPLAY_LEAD = np.zeros(RATE // 2, dtype=np.int16).tobytes()
_REPLAY_TAIL = np.zeros(RATE * 3 // 2, dtype=np.int16).tobytes()


@pytest.mark.parametrize("quiet_head", [False, True], ids=["loud_head", "quiet_head"])
def test_the_worker_recalls_the_live_transcript_inside_a_replay_with_trailing_silence(quiet_head: bool) -> None:
    pcm = (SILENCE[:6_400] if quiet_head else b"") + SPEECH + (SILENCE[:3_200] if quiet_head else b"")
    service, _, _ = _live(_Stream(pcm), reply=lambda _: ("hola en vivo", "spa"))
    replayed = _REPLAY_LEAD + pcm + _REPLAY_TAIL
    speech_after = _REPLAY_LEAD + pcm + SPEECH[:3_200] + _REPLAY_TAIL
    speech_before = SPEECH[-3_200:] + _REPLAY_LEAD + pcm + _REPLAY_TAIL

    assert service.turns.recall_transcript(TURN_KEY, speech_after) is None
    assert service.turns.recall_transcript(TURN_KEY, speech_before) is None
    assert service.turns.recall_transcript(TURN_KEY, replayed) == ("hola en vivo", "es", "unknown", None)


def test_a_trimmed_turn_keeps_no_live_transcript() -> None:
    stream = _Stream(SPEECH, trim_tail=8_000)
    service, server, _ = _live(stream)

    assert len(server.connections) == 1
    assert server.connections[0].commits == []
    assert service.remembered == []
    assert service.turns.recall_transcript(TURN_KEY, stream.stored) is None


@pytest.mark.parametrize("kind", ["cancelled", "rejected"])
def test_a_cancelled_or_refused_turn_keeps_no_live_transcript(kind: str) -> None:
    stream = _Stream(SPEECH, cancel_at=20) if kind == "cancelled" else _Stream(SPEECH, status="rejected")
    service, server, _ = _live(stream)
    assert service.remembered == []
    assert server.connections
    assert all(connection.commits == [] for connection in server.connections)


def test_a_silent_live_turn_never_opens_a_connection() -> None:
    service, server, _ = _live(_Stream(SILENCE))
    assert server.connections == []
    assert service.remembered == []


def test_audio_before_the_first_loud_frame_still_reaches_scribe() -> None:
    pcm = SILENCE[:6_400] + SPEECH
    service, server, _ = _live(_Stream(pcm))
    assert server.connections[0].audio == pcm
    assert service.remembered[0][:3] == (hashlib.sha256(pcm).hexdigest(), len(pcm) // 2, 3_200 + _first_loud(SPEECH))


@pytest.mark.parametrize(
    "options", [{"mode": "close"}, {"mode": "refuse", "status": 429}], ids=["ws_close", "http_429"],
)
def test_a_live_failure_keeps_nothing_and_rests_scribe(options: dict[str, Any]) -> None:
    service = _Service()

    async def scenario() -> scribe.ScribeSTT:
        async with scribe_server(**options) as server:
            stt = _stt(server)
            await live_scribe.LiveScribe(stt, service.remember).run(_Stream(SPEECH))
            return stt

    stt = asyncio.run(scenario())
    assert service.remembered == []
    assert not stt.available


def test_a_long_live_turn_keeps_reading_scribes_partials_while_it_streams() -> None:
    """Unread partials fill the socket's queue; reading stops and keepalive pings go unanswered."""
    stream = _Stream(SPEECH, pace_s=0.005)
    service, server, _ = _live(
        stream, reply=lambda _: ("hola en vivo", "spa"), partials=True, ping_interval=0.05, ping_timeout=0.25,
    )

    [connection] = server.connections
    assert server.partials_sent >= 40
    assert connection.audio == SPEECH
    assert connection.commits == [len(connection.chunks)]
    assert service.remembered == [
        (
            hashlib.sha256(SPEECH).hexdigest(), len(SPEECH) // 2, _first_loud(SPEECH),
            "hola en vivo", "es", "unknown", None,
        ),
    ]


def test_a_live_error_stops_the_stream_at_once_and_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def record(name: str, **fields: Any) -> None:
        seen.append((name, fields))

    monkeypatch.setattr(live_scribe, "emit_event", record)
    service = _Service()

    async def scenario() -> tuple[scribe.ScribeSTT, ScribeServer]:
        async with scribe_server(mode="error", error="quota_exceeded") as server:
            stt = _stt(server)
            await live_scribe.LiveScribe(stt, service.remember).run(_Stream(SPEECH, pace_s=0.005))
            return stt, server

    stt, server = asyncio.run(scenario())

    assert service.remembered == []
    assert not stt.available
    assert len(server.connections[0].chunks) < len(SPEECH) // 3_200 // 2, "the turn kept streaming after the error"
    [(name, fields)] = seen
    assert name == "stt.provider_fallback"
    assert fields["severity"] > 20
    assert fields["error_type"] == "quota_exceeded"
    assert fields["turn_id"] == TURN
    assert KEY not in repr(seen)


def test_a_long_live_turn_is_committed_at_its_pauses_before_scribe_commits_on_its_own() -> None:
    """Scribe's own commit at ~35 s cuts mid-sentence, and its reply can cross the release commit."""
    pcm = _long(49)
    service, server, _ = _live(
        _Stream(pcm), reply=_by_segment, auto_commit_bytes=SCRIBE_AUTO_COMMIT, flip_timestamp_order=True,
    )

    [connection] = server.connections
    windows = _committed(connection)
    assert connection.auto_commits == [], "a window reached Scribe's own commit"
    assert b"".join(windows) == connection.audio == pcm
    assert connection.segments == windows
    assert len(windows) == 3
    assert all(SPLIT_FROM < len(window) < WINDOW - TAIL for window in windows[:-1])
    assert _cut_at_pauses(pcm, windows, live=True)
    assert connection.chunks[-1] == b""
    assert service.remembered == [(
        hashlib.sha256(pcm).hexdigest(), len(pcm) // 2, _first_loud(pcm),
        " ".join(_label(window) for window in windows), "en", "unknown", None,
    )]


def test_a_long_live_turn_keeps_every_segment_scribe_commits_on_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scribe, "_QUIET_S", 0.2)
    pcm = _long(49)
    service, server, _ = _live(
        _Stream(pcm), reply=_by_segment, auto_commit_bytes=8 * RATE * 2, flip_timestamp_order=True,
    )

    [connection] = server.connections
    assert len(connection.auto_commits) >= 4
    assert b"".join(connection.segments) == connection.audio == pcm
    assert service.remembered == [(
        hashlib.sha256(pcm).hexdigest(), len(pcm) // 2, _first_loud(pcm),
        " ".join(_label(segment) for segment in connection.segments), "en", "unknown", None,
    )]


def test_a_release_just_after_scribe_commits_on_its_own_keeps_that_transcript() -> None:
    """Scribe throttles the release commit and closes when its own commit left nothing to commit."""
    pcm = _long(16)
    stream = _Stream(pcm)

    async def wait_for_auto_commit() -> None:
        await asyncio.sleep(0.05)

    stream.before_end = wait_for_auto_commit
    service, server, _ = _live(
        stream, reply=_by_segment, auto_commit_bytes=len(pcm) - 1_600, throttle_empty_commit=True,
    )

    [connection] = server.connections
    assert connection.auto_commits == [len(connection.chunks) - 1]
    assert connection.commits == [len(connection.chunks)]
    assert connection.segments == [pcm]
    assert service.remembered == [
        (hashlib.sha256(pcm).hexdigest(), len(pcm) // 2, _first_loud(pcm), _label(pcm), "en", "unknown", None),
    ]

    # A forced-language session ignores timestamped copies even when commit_throttled flushes on close.
    async def forced_throttled() -> tuple[scribe.ScribeTranscript, bool]:
        async with scribe_server(
            reply=_by_segment,
            auto_commit_bytes=len(pcm) - 1_600,
            throttle_empty_commit=True,
            always_timestamps=True,
        ) as forced_server:
            stt = _stt(forced_server)
            async with stt.session("es") as session:
                await session.hear(pcm)
                await asyncio.sleep(0.05)
                return await session.finish(), stt.available

    heard, available = asyncio.run(forced_throttled())
    assert heard == scribe.ScribeTranscript(_label(pcm), "es")
    assert available


class _Recall:
    """The worker's inference client: its recall of the live transcript, or none."""

    def __init__(self, turns: StreamedTurns) -> None:
        self.turns = turns
        self.asked = 0
        self.transcribed = 0

    async def recall_transcript(
        self, audio: bytes, *, turn_id: str, wait_s: float,
    ) -> tuple[str, str | None, TranscriptQuality, float | None] | None:
        self.asked += 1
        assert turn_id == TURN
        assert wait_s == 1.8
        return self.turns.recall_transcript(TURN_KEY, audio)

    async def transcribe(self, _audio: bytes, **_: object) -> DecodedUtterance:
        self.transcribed += 1
        return DecodedUtterance("palabras del servicio", "es", 0.97, 1, 0, False, no_speech_threshold=0.4)


@pytest.mark.parametrize("matches", [True, False], ids=["same_audio", "trimmed_audio"])
def test_the_recogniser_uses_the_live_transcript_when_the_audio_matches(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper, matches: bool,
) -> None:
    from therapy.inference import client as client_module

    turns = StreamedTurns()
    turns.remember_transcript(
        TURN_KEY, sha256=hashlib.sha256(SPEECH).hexdigest(), samples=len(SPEECH) // 2,
        first_loud=_first_loud(SPEECH), text="hola en vivo", language="es",
    )
    recall = _Recall(turns)
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    monkeypatch.setattr(client_module, "inference_client", lambda: recall)
    worker_audio = np.zeros(RATE // 2, dtype=np.int16).tobytes() + (SPEECH if matches else SPEECH[:-3_200])

    async def scenario() -> tuple[list[tuple[str, object]], ScribeServer]:
        async with scribe_server(reply=lambda _: ("hola por scribe", "spa")) as server:
            _use(monkeypatch, _stt(server))
            return await _run_stt(worker_audio), server

    frames, server = asyncio.run(scenario())

    assert recall.asked == 1
    assert recall.transcribed == 0
    assert whisper.heard == []
    if matches:
        assert [text for text, _ in frames] == ["hola en vivo"]
        assert server.connections == []
    else:
        assert [text for text, _ in frames] == ["hola por scribe"]
        assert server.connections[0].audio == worker_audio


def test_the_transcript_messages_follow_the_inference_contract() -> None:
    digest = hashlib.sha256(b"x").hexdigest()
    remember = {
        "type": "remember_transcript", "account_id": "a", "turn_id": TURN, "sha256": digest,
        "samples": 10, "first_loud": 9, "text": "hola", "language": "es",
    }
    protocol.validate_message(remember, b"")
    protocol.validate_message({**remember, "language_probability": 0.85}, b"")
    protocol.validate_message({"type": "recall_transcript", "id": "r", "account_id": "a", "turn_id": TURN}, b"\0\0")
    protocol.validate_message({"type": "recalled_transcript", "id": "r", "text": None, "language": None}, b"")
    protocol.validate_message({**remember, "quality": "mixed"}, b"")
    protocol.validate_message(
        {"type": "recalled_transcript", "id": "r", "text": "hola", "language": "es", "quality": "mixed"}, b"",
    )
    protocol.validate_message(
        {"type": "recalled_transcript", "id": "r", "text": "hola", "language": "es", "language_probability": 0.85},
        b"",
    )
    for bad, payload in (
        ({**remember, "sha256": "nope"}, b""),
        ({**remember, "samples": 0}, b""),
        ({**remember, "first_loud": 10}, b""),
        ({**remember, "first_loud": -1}, b""),
        ({**remember, "language_probability": 1.5}, b""),
        ({**remember, "language_probability": True}, b""),
        ({key: value for key, value in remember.items() if key != "first_loud"}, b""),
        (remember, b"\0\0"),
        ({"type": "recall_transcript", "id": "r", "account_id": "a", "turn_id": TURN}, b""),
        ({"type": "recalled_transcript", "id": "r", "text": "hola", "language": "es", "language_probability": -0.1}, b""),
    ):
        with pytest.raises(protocol.ProtocolError):
            protocol.validate_message(bad, payload)


def test_live_scribe_attaches_only_with_scribe_and_the_service(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Hub:
        def __init__(self) -> None:
            self.subscribed: list[object] = []

        def subscribe(self, callback: object) -> Callable[[], None]:
            self.subscribed.append(callback)
            return lambda: None

    hub = _Hub()
    _use(monkeypatch, None)
    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", "/tmp/x.sock")
    assert live_scribe.attach(hub) is None
    _use(monkeypatch, scribe.ScribeSTT(KEY))
    monkeypatch.delenv("THERAPY_INFERENCE_SOCKET")
    assert live_scribe.attach(hub) is None
    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", "/tmp/x.sock")
    assert live_scribe.attach(hub) is not None
    assert len(hub.subscribed) == 1


@pytest.mark.parametrize(("kind", "status"), [("auth_error", 401), ("quota_exceeded", 402), ("rate_limited", 429)])
def test_scribe_in_band_error_carries_http_status(kind: str, status: int) -> None:
    import json

    with pytest.raises(scribe.ScribeError) as raised:
        scribe._message(json.dumps({"message_type": kind, "message": KEY}))
    assert raised.value.status == status
    assert KEY not in str(raised.value)


def test_recall_rejects_an_earlier_assignment_of_the_same_route() -> None:
    kept = StreamedTurns()
    pcm = SPEECH
    original = "route-a:1:key-1:1"
    reassigned = "route-a:1:key-1:3"
    kept.remember_transcript(
        TURN_KEY, sha256=hashlib.sha256(pcm).hexdigest(), samples=len(pcm) // 2,
        first_loud=_first_loud(pcm), text="Old words", language="en", route_stamp=original,
    )
    assert kept.recall_transcript(TURN_KEY, pcm, route_stamp=reassigned) is None
    assert kept.recall_transcript(
        TURN_KEY, pcm, route_stamp=original, route_current=lambda _stamp: False,
    ) is None


def _speech_pool(
    monkeypatch: pytest.MonkeyPatch, primary: ScribeServer, reserve: ScribeServer, *,
    allow_local: bool = False, revoke: bool = False,
) -> list[tuple[str, str, int]]:
    from therapy import extensions
    from therapy.extensions import WorkerPolicy

    routes = [
        STTRoute(
            "elevenlabs", api_key=f"synthetic-{ref}", model="scribe_v3_live",
            credential_ref=ref, credential_generation=f"{ref}-gen", credential_pool=True,
            route_id="speech", route_stamp=f"speech:1:{ref}-gen:1",
            retention_policy="standard", zero_retention_params={"enable_logging": False},
            allow_local_fallback=allow_local,
        )
        for ref in ("primary", "reserve")
    ]
    reports: list[tuple[str, str, int]] = []

    def report(slot: str, ref: str, generation: str, status: int, _retry_after: float | None) -> None:
        assert slot == "stt"
        reports.append((ref, generation, status))

    def client(route: STTRoute, _default: object = None) -> scribe.ScribeSTT:
        server = primary if route.credential_ref == "primary" else reserve
        return _stt(server).with_route(route)

    monkeypatch.setattr(scribe, "for_route", client)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_stt=lambda _account: routes[len(reports) % 2],
        is_credential_available=lambda _s, ref, generation: not any(
            (r, g) == (ref, generation) for r, g, _ in reports
        ),
        is_route_current=lambda _a, _s, stamp: (
            not (reports and revoke) and any(r.route_stamp == stamp for r in routes)
        ),
        report_provider_status=report,
    ),))
    return reports


@pytest.mark.parametrize("status", [401, 402, 403, 429])
def test_batch_scribe_switches_credentials_on_refusal_without_changing_audio_or_language(
    monkeypatch: pytest.MonkeyPatch, status: int,
) -> None:
    async def scenario() -> None:
        async with (
            scribe_server(mode="refuse", status=status) as primary,
            scribe_server(reply=_by_segment) as reserve,
        ):
            reports = _speech_pool(monkeypatch, primary, reserve)
            result = await pipeline._heard_by_scribe(SPEECH, "es", 0.6, turn_id=None)
            assert result is not None
            assert (result.text, result.language) == (_label(SPEECH), "es")
            assert reports == [("primary", "primary-gen", status)]
            [refused] = primary.connections
            [accepted] = reserve.connections
            assert refused.audio == b""
            assert accepted.audio == SPEECH
            assert refused.api_key == "synthetic-primary"
            assert accepted.api_key == "synthetic-reserve"
            assert accepted.query == refused.query
            assert accepted.query["model_id"] == "scribe_v3_live"
            assert accepted.query["enable_logging"] == "false"

    asyncio.run(scenario())


@pytest.mark.parametrize("allow_local", [True, False])
def test_exhausted_scribe_pool_obeys_local_fallback_policy(
    monkeypatch: pytest.MonkeyPatch, allow_local: bool,
) -> None:
    async def scenario() -> None:
        async with (
            scribe_server(mode="error", error="quota_exceeded") as primary,
            scribe_server(mode="refuse", status=429) as reserve,
        ):
            reports = _speech_pool(monkeypatch, primary, reserve, allow_local=allow_local)
            request = pipeline._heard_by_scribe(SPEECH, None, 0.6, turn_id=None)
            if allow_local:
                assert await request is None
            else:
                with pytest.raises(pipeline._TranscriptionUnavailable):
                    await request
            assert reports == [("primary", "primary-gen", 402), ("reserve", "reserve-gen", 429)]
            assert len(primary.connections) == len(reserve.connections) == 1

    asyncio.run(scenario())


def test_a_writable_socket_cannot_starve_the_scribe_denial_reader() -> None:
    class RefusingSocket:
        sent = 0

        async def send(self, _message: str) -> None:
            self.sent += 1

        async def recv(self) -> str:
            assert self.sent
            return '{"message_type":"quota_exceeded"}'

        async def close(self) -> None: ...

    async def scenario() -> None:
        socket = RefusingSocket()
        session = scribe.ScribeSession(socket, 2.0, language=None)
        try:
            with pytest.raises(scribe.ScribeError, match="quota_exceeded"):
                await session.stream(SPEECH, commit=True)
            assert socket.sent == 1
        finally:
            await session.close()

    asyncio.run(scenario())


def test_a_quota_denial_after_one_segment_cannot_return_a_partial_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        async with scribe_server() as primary, scribe_server(reply=_by_segment) as reserve:
            reports = _speech_pool(monkeypatch, primary, reserve)

            async def partial(ws: Any, _heard: Heard, _audio: bytes) -> None:
                await ws.send('{"message_type":"committed_transcript","text":"first segment"}')
                await ws.send('{"message_type":"quota_exceeded"}')

            monkeypatch.setattr(primary, "_commit", partial)
            result = await pipeline._heard_by_scribe(SPEECH, None, 0.6, turn_id=None)
            assert result is not None
            assert result.text == _label(SPEECH)
            assert reports == [("primary", "primary-gen", 402)]
            [accepted] = reserve.connections
            assert accepted.audio == SPEECH

    asyncio.run(scenario())


def test_a_parallel_cooldown_after_transcription_does_not_resubmit_accepted_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        async with scribe_server() as primary, scribe_server() as reserve:
            reports = _speech_pool(monkeypatch, primary, reserve)

            def reply(pcm: bytes) -> tuple[str, str]:
                reports.append(("primary", "primary-gen", 429))
                return _by_segment(pcm)

            primary.reply = reply
            with pytest.raises(pipeline._TranscriptionUnavailable):
                await pipeline._heard_by_scribe(SPEECH, None, 0.6, turn_id=None)
            [accepted] = primary.connections
            assert accepted.audio == SPEECH
            assert reserve.connections == []

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["refuse", "error"])
def test_live_scribe_switches_before_release_and_worker_reuses_the_reserve_transcript(
    monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from therapy.inference import client as client_module

    class Client:
        turns = StreamedTurns()
        stamps: list[str] = []

        async def remember_transcript(self, turn_id: str, **fields: Any) -> None:
            assert turn_id == TURN
            self.stamps.append(fields["route_stamp"])
            self.turns.remember_transcript(TURN_KEY, **fields)

        async def recall_transcript(self, pcm: bytes, *, turn_id: str, route_stamp: str, wait_s: float) -> Any:
            assert turn_id == TURN
            assert wait_s == 1.8
            return self.turns.recall_transcript(TURN_KEY, pcm, route_stamp=route_stamp)

    client = Client()
    monkeypatch.setattr(client_module, "inference_client", lambda: client)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    pcm = SILENCE[:6400] + SPEECH

    async def scenario() -> None:
        async with (
            scribe_server(mode=mode, status=403, error="quota_exceeded") as primary,
            scribe_server(reply=_by_segment) as reserve,
        ):
            reports = _speech_pool(monkeypatch, primary, reserve)
            stream = _Stream(pcm, pace_s=0.005)

            before_release: list[int] = []

            async def before_end() -> None:
                before_release.extend(len(c.audio) for c in reserve.connections)

            stream.before_end = before_end
            await live_scribe._watch(stream, None)
            assert reports == [("primary", "primary-gen", 403 if mode == "refuse" else 402)]
            assert len(before_release) == 1
            assert before_release[0] > len(pcm) // 2
            assert client.stamps == ["speech:1:reserve-gen:1"]
            result = await pipeline._heard_by_scribe(pcm, None, 0.6, turn_id=TURN)
            assert result is not None
            assert result.text == _label(pcm)
            [accepted] = reserve.connections
            assert accepted.api_key == "synthetic-reserve"
            assert accepted.audio == pcm
            assert accepted.commits == [len(accepted.chunks)]

    asyncio.run(scenario())


def test_late_scribe_refusal_defers_to_the_complete_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    pcm = _long(8)

    async def scenario() -> None:
        async with scribe_server() as primary, scribe_server(reply=_by_segment) as reserve:
            reports = _speech_pool(monkeypatch, primary, reserve)

            class LateDenial(_Stream):
                async def events(self) -> AsyncIterator[StreamEvent]:
                    async for event in super().events():
                        if isinstance(event, PcmFrame) and event.first_sample >= 6 * RATE:
                            primary.mode = "error"
                        yield event

            route = live_scribe.resolve_stt("owner")
            stt = scribe.for_route(route)
            assert stt is not None
            replay = _Service()
            await live_scribe.LiveScribe(stt, replay.remember, account_id="owner", route=route).run(
                LateDenial(pcm, pace_s=0.005)
            )
            assert reports == [("primary", "primary-gen", 429)]
            assert replay.remembered == []
            assert reserve.connections == []
            result = await pipeline._heard_by_scribe(pcm, None, 0.6, turn_id=None)
            assert result is not None
            assert result.text == _label(pcm)
            [accepted] = reserve.connections
            assert accepted.audio == pcm

    asyncio.run(scenario())


@pytest.mark.parametrize("revoke", [True, False])
def test_live_scribe_never_preserves_cancelled_audio_or_switches_after_revocation(
    monkeypatch: pytest.MonkeyPatch, revoke: bool,
) -> None:
    async def scenario() -> None:
        async with scribe_server(mode="refuse", status=402) as primary, scribe_server() as reserve:
            reports = _speech_pool(monkeypatch, primary, reserve, revoke=revoke)
            route = live_scribe.resolve_stt("owner")
            stt = scribe.for_route(route)
            assert stt is not None
            replay = _Service()
            await live_scribe.LiveScribe(stt, replay.remember, account_id="owner", route=route).run(
                _Stream(SPEECH, cancel_at=20)
            )
            assert reports == [("primary", "primary-gen", 402)]
            assert replay.remembered == []
            assert len(reserve.connections) == (0 if revoke else 1)
            assert all(connection.commits == [] for connection in reserve.connections)

    asyncio.run(scenario())


def test_live_quota_failure_blocks_the_batch_request_for_that_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy import extensions
    from therapy.extensions import STTRoute, WorkerPolicy

    route = STTRoute(
        "elevenlabs", api_key=KEY, credential_ref="routed",
        credential_generation="2", route_stamp="stt:1:2:1",
        allow_local_fallback=False,
    )
    reported: list[tuple[str, str, str, int, float | None]] = []

    def report(slot: str, ref: str, generation: str, status: int, retry_after: float | None) -> None:
        reported.append((slot, ref, generation, status, retry_after))

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_stt=lambda _account: route,
        is_route_current=lambda _account, _slot, stamp: stamp == route.route_stamp,
        is_credential_available=lambda _slot, ref, generation: not any(
            old_ref == ref and old_generation == generation for _, old_ref, old_generation, _, _ in reported
        ),
        report_provider_status=report,
    ),))

    async def scenario() -> int:
        async with scribe_server(mode="error", error="quota_exceeded") as server:
            stt = _stt(server)
            replay = _Service()
            await live_scribe.LiveScribe(
                stt, replay.remember, account_id="account", route=route,
            ).run(_Stream(SPEECH, pace_s=0.005))
            def reopened(*_args: object) -> scribe.ScribeSTT:
                return _stt(server)

            monkeypatch.setattr(scribe, "for_route", reopened)
            with pytest.raises(pipeline._TranscriptionUnavailable):
                await pipeline._heard_by_scribe(SPEECH, None, 0.6, turn_id=None)
            assert replay.remembered == []
            return len(server.connections)

    assert asyncio.run(scenario()) == 1
    assert reported == [("stt", "routed", "2", 402, None)]


def test_live_revocation_before_commit_keeps_no_transcript(monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy import extensions
    from therapy.extensions import STTRoute, WorkerPolicy

    stamp = "stt:1:2:1"
    current = stamp
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        is_route_current=lambda _account, _slot, candidate: candidate == current,
    ),))
    replay = _Service()

    async def revoke() -> None:
        nonlocal current
        current = "stt:1:2:2"

    async def scenario() -> list[int]:
        async with scribe_server() as server:
            stream = _Stream(SPEECH)
            stream.before_end = revoke
            await live_scribe.LiveScribe(
                _stt(server), replay.remember, account_id="account",
                route=STTRoute("elevenlabs", route_stamp=stamp),
            ).run(stream)
            [connection] = server.connections
            return connection.commits

    assert asyncio.run(scenario()) == []
    assert replay.remembered == []


def test_scribe_cannot_send_after_a_pause_and_revocation(monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy import extensions
    from therapy.extensions import STTRoute, WorkerPolicy

    route = STTRoute("elevenlabs", route_stamp="stt:1:2:1")
    current = route.route_stamp
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        is_route_current=lambda _account, _slot, stamp: stamp == current,
    ),))
    send = scribe.ScribeSession.send

    async def paused(session: scribe.ScribeSession, pcm: bytes, *, commit: bool = False) -> None:
        nonlocal current
        await asyncio.sleep(0.26)
        current = "stt:1:2:2"
        await send(session, pcm, commit=commit)

    monkeypatch.setattr(scribe.ScribeSession, "send", paused)

    async def scenario() -> bytes:
        async with scribe_server() as server:
            replay = _Service()
            await live_scribe.LiveScribe(
                _stt(server), replay.remember, account_id="account", route=route,
            ).run(_Stream(SPEECH))
            [connection] = server.connections
            return connection.audio

    assert asyncio.run(scenario()) == b""


# Short-clip language-flip protection and Scribe language_probability propagation.

PT_SPEECH = _pcm(CLIPS["pt"][0])
ES_SPEECH = _pcm(CLIPS["es"][0])
EN_SPEECH = _pcm(CLIPS["en"][0])


def _clip_seconds(pcm: bytes, seconds: float) -> bytes:
    """Real speech sliced to exact duration in 16 kHz mono PCM16."""
    return pcm[: int(seconds * RATE) * 2]


def _established_stt(language: str, buffer: _Buffer | None = None) -> MultilingualWhisperSTTService:
    stt = MultilingualWhisperSTTService(turn_buffer=buffer)  # pyright: ignore[reportArgumentType]
    stt.current_language = language
    return stt


async def _decode_turn(
    stt: MultilingualWhisperSTTService, audio: bytes, turn_id: str = TURN,
) -> list[tuple[str, object]]:
    stt._recordings_awaiting_a_decode.append(pipeline._HeardRecording(turn_id, "live", None))
    return [(str(frame.text), frame.language) async for frame in stt.run_stt(audio)]


@pytest.mark.parametrize(
    ("seconds", "auto_text", "recovered_pt", "padded"),
    [
        (2.50, "Eh, mm, se carrega.", "É, me recarrega.", False),
        (4.59, "Y cuando estoy cansado, eh, estoy cansado, tipo.", "E quando tô cansado, tipo.", False),
        (2.50, "Vos para otro lugar.", "Vou pra outro lugar.", False),
        (4.59, "Y cuando estoy cansado, eh, estoy cansado, tipo.", "E quando tô cansado, tipo.", True),
    ],
    ids=["turn_390", "turn_393", "turn_394", "turn_393_replay_padded"],
)
def test_short_portuguese_clips_misdetected_as_spanish_redecode_anchored_to_portuguese(
    monkeypatch: pytest.MonkeyPatch,
    whisper: _Whisper,
    seconds: float,
    auto_text: str,
    recovered_pt: str,
    padded: bool,
) -> None:
    """Field 2026-12-19: short PT tails mis-transcribed as ES must re-decode anchored to PT."""
    clip = _clip_seconds(PT_SPEECH, seconds)
    if padded:
        clip = _REPLAY_LEAD + clip + _REPLAY_TAIL

    def respond(_audio: bytes, query: Mapping[str, str]) -> tuple[str, str]:
        if query.get("language_code") == "pt":
            return recovered_pt, "por"
        return auto_text, "spa"

    async def scenario() -> tuple[list[tuple[str, object]], MultilingualWhisperSTTService, ScribeServer]:
        async with scribe_server(reply_with_query=respond) as server:
            _use(monkeypatch, _stt(server))
            stt = _established_stt("pt")
            frames = await _decode_turn(stt, clip)
            return frames, stt, server

    frames, stt, server = asyncio.run(scenario())

    assert frames == [(recovered_pt, Language.PT)]
    assert stt.current_language == "pt"
    assert whisper.heard == []
    assert len(server.connections) == 2
    assert server.connections[0].query.get("include_language_detection") == "true"
    assert server.connections[1].query.get("language_code") == "pt"
    assert "include_language_detection" not in server.connections[1].query


def test_consecutive_field_portuguese_tails_both_recover_portuguese_without_flipping(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    """Field 2026-12-19 turns 393 (4.59 s) then 394 (2.50 s) back-to-back must both stay PT."""
    turn_393 = _clip_seconds(PT_SPEECH, 4.59)
    turn_394 = _clip_seconds(PT_SPEECH, 2.50)

    def respond(audio: bytes, query: Mapping[str, str]) -> tuple[str, str]:
        is_first = len(audio) == len(turn_393)
        if query.get("language_code") == "pt":
            return ("E quando tô cansado, tipo.", "por") if is_first else ("Vou pra outro lugar.", "por")
        return (
            ("Y cuando estoy cansado, eh, estoy cansado, tipo.", "spa")
            if is_first
            else ("Vos para otro lugar.", "spa")
        )

    async def scenario() -> tuple[
        list[tuple[str, object]], list[tuple[str, object]], MultilingualWhisperSTTService, ScribeServer,
    ]:
        async with scribe_server(reply_with_query=respond) as server:
            _use(monkeypatch, _stt(server))
            stt = _established_stt("pt")
            first = await _decode_turn(stt, turn_393, turn_id="turn-393")
            second = await _decode_turn(stt, turn_394, turn_id="turn-394")
            return first, second, stt, server

    first, second, stt, server = asyncio.run(scenario())

    assert first == [("E quando tô cansado, tipo.", Language.PT)]
    assert second == [("Vou pra outro lugar.", Language.PT)]
    assert stt.current_language == "pt"
    assert whisper.heard == []
    assert [conn.query.get("language_code") for conn in server.connections] == [None, "pt", None, "pt"]


_MIXED_ES = "Hoy me levanté muy temprano. Tenía una llamada con los compañeros de la oficina y estuvimos hablando."
_RECOVERED_PT = "Hoje acordei muito cedo. Tinha uma ligação com os colegas do escritório e ficamos conversando."
_TAIL_PT = "Depois eu fiquei tentando esclarecer umas coisas que não faziam sentido."


@pytest.mark.parametrize("mixed", [False, True], ids=["short", "mixed-windows"])
def test_live_scribe_recalled_pt_flip_redecodes_anchored_and_authorizes_route(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper, mixed: bool,
) -> None:
    """A LiveScribe auto-detect flip recalled by the worker re-decodes with route admission intact."""
    from therapy import extensions
    from therapy.extensions import STTRoute, WorkerPolicy
    from therapy.inference import client as client_module

    clip = _clip_seconds(PT_SPEECH * 12, 30 if mixed else 4.59)
    mistaken = "Y cuando estoy cansado, eh, estoy cansado, tipo."
    recovered = "E quando tô cansado, tipo."
    tail = ""
    if mixed:
        mistaken, recovered, tail = _MIXED_ES, _RECOVERED_PT, f" {_TAIL_PT}"
    worker_audio = _REPLAY_LEAD + clip + _REPLAY_TAIL
    route = STTRoute(
        "elevenlabs", api_key=KEY, credential_ref="routed-stt",
        credential_generation="gen-1", route_stamp="stt:1:1:1",
        allow_local_fallback=False,
    )
    route_checks: list[tuple[str, str, str]] = []
    admitted: list[str] = []

    turns = StreamedTurns()
    turns.remember_transcript(
        TURN_KEY,
        sha256=hashlib.sha256(clip).hexdigest(),
        samples=len(clip) // 2,
        first_loud=_first_loud(clip),
        text=mistaken + tail,
        language="es",
        route_stamp=route.route_stamp,
    )

    class _RoutedRecall:
        def __init__(self) -> None:
            self.asked = 0

        async def recall_transcript(
            self, audio: bytes, *, turn_id: str, wait_s: float, route_stamp: str | None = None,
        ) -> Any:
            self.asked += 1
            assert turn_id == TURN
            assert wait_s == 1.8
            return turns.recall_transcript(TURN_KEY, audio, route_stamp=route_stamp)

    recall = _RoutedRecall()
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    monkeypatch.setattr(client_module, "inference_client", lambda: recall)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_stt=lambda _owner: route,
        admit_speech_provider=lambda _owner, identity: admitted.append(identity.slot) or True,
        is_route_current=lambda owner, slot, stamp: (
            route_checks.append((owner, slot, stamp)) or stamp == route.route_stamp
        ),
    ),))

    def respond(audio: bytes, query: Mapping[str, str]) -> tuple[str, str]:
        assert query.get("language_code") == "pt"
        return (tail.strip() if mixed and len(audio) < 15 * RATE * 2 else recovered), "por"

    async def scenario() -> tuple[list[tuple[str, object]], ScribeServer]:
        async with scribe_server(reply_with_query=respond) as server:
            def routed_stt(*_args: object) -> scribe.ScribeSTT:
                return _stt(server)

            monkeypatch.setattr(scribe, "for_route", routed_stt)
            stt = _established_stt("pt")
            frames = await _decode_turn(stt, worker_audio)
            return frames, server

    frames, server = asyncio.run(scenario())

    assert frames == [(recovered + tail, Language.PT)]
    assert recall.asked == 1
    assert len(server.connections) == 1
    assert server.connections[0].query.get("language_code") == "pt"
    assert admitted
    assert any(slot == "batch_stt" and stamp == route.route_stamp for _, slot, stamp in route_checks)
    assert whisper.heard == []


def test_short_flip_anchored_redecode_keeps_user_words_when_redecode_is_empty(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    """An empty anchored re-decode must never silence the words already heard in pass 1."""
    clip = _clip_seconds(PT_SPEECH, 3.0)

    def respond(_audio: bytes, query: Mapping[str, str]) -> tuple[str, str]:
        if query.get("language_code") == "pt":
            return "", "por"
        return "Vos para otro lugar.", "spa"

    async def scenario() -> tuple[list[tuple[str, object]], ScribeServer]:
        async with scribe_server(reply_with_query=respond) as server:
            _use(monkeypatch, _stt(server))
            stt = _established_stt("pt")
            return await _decode_turn(stt, clip), server

    frames, server = asyncio.run(scenario())

    assert len(server.connections) == 2
    assert frames == [("Vos para otro lugar.", Language.PT)]
    assert whisper.heard == []


def test_scribe_parses_and_propagates_real_language_probability(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    """When Scribe sends language_probability, parse and honor it instead of hardcoding 1.0."""
    long_clip = _clip_seconds(PT_SPEECH, 8.0)

    async def direct_scenario() -> tuple[scribe.ScribeTranscript, DecodedUtterance | None]:
        async with scribe_server(
            reply=lambda _: ("Hoje foi um dia longo.", "por"),
            language_probability=0.87,
        ) as server:
            stt_client = _stt(server)
            transcript = await stt_client.transcribe(long_clip)
            _use(monkeypatch, stt_client)
            decoded = await pipeline._heard_by_scribe(long_clip, None, 0.6, turn_id=None)
            return transcript, decoded

    transcript, decoded = asyncio.run(direct_scenario())
    assert transcript.language == "pt"
    assert transcript.language_probability is not None
    assert math.isclose(transcript.language_probability, 0.87, abs_tol=1e-9)
    assert decoded is not None
    assert decoded.language == "pt"
    assert math.isclose(decoded.language_probability, 0.87, abs_tol=1e-9)

    # Low Scribe language_probability (<= 0.5) on a language flip re-decodes anchored to current.
    def low_prob_respond(_audio: bytes, query: Mapping[str, str]) -> tuple[str, str, float | None]:
        if query.get("language_code") == "pt":
            return "Hoje foi um dia bem puxado no trabalho.", "por", None
        return "Hoy fue un día muy pesado en el trabajo.", "spa", 0.42

    async def low_prob_scenario() -> tuple[list[tuple[str, object]], MultilingualWhisperSTTService, ScribeServer]:
        async with scribe_server(reply_with_query=low_prob_respond) as server:
            _use(monkeypatch, _stt(server))
            stt = _established_stt("pt")
            frames = await _decode_turn(stt, long_clip)
            return frames, stt, server

    frames, stt, server = asyncio.run(low_prob_scenario())
    assert frames == [("Hoje foi um dia bem puxado no trabalho.", Language.PT)]
    assert stt.current_language == "pt"
    assert len(server.connections) == 2
    assert server.connections[1].query.get("language_code") == "pt"
    assert whisper.heard == []


def test_longer_spanish_utterance_in_portuguese_session_switches_immediately(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    """A clear longer Spanish utterance (> 6 s) in a PT session switches on turn 1 without re-decode."""
    clip = _clip_seconds(ES_SPEECH, 7.5)
    spanish = "Hoy fue un día muy largo en el trabajo y la verdad necesito descansar un poco."

    async def scenario() -> tuple[list[tuple[str, object]], MultilingualWhisperSTTService, ScribeServer]:
        async with scribe_server(reply=lambda _: (spanish, "spa")) as server:
            _use(monkeypatch, _stt(server))
            stt = _established_stt("pt")
            frames = await _decode_turn(stt, clip)
            return frames, stt, server

    frames, stt, server = asyncio.run(scenario())

    assert frames == [(spanish, Language.ES)]
    assert stt.current_language == "es"
    assert len(server.connections) == 1
    assert whisper.heard == []


@pytest.mark.parametrize(
    ("session_lang", "phrase", "reported", "expected"),
    [
        ("pt", "Hablemos en español", "spa", Language.ES),
        ("pt", "Let's switch to English", "eng", Language.EN),
        ("pt", "Let's talk in English", "eng", Language.EN),
        ("pt", "Switch to Spanish", "eng", Language.EN),
        ("es", "Podemos falar em português", "por", Language.PT),
    ],
    ids=["hablemos_es", "switch_en", "talk_en", "switch_es_in_en", "falar_pt"],
)
def test_explicit_short_language_switch_requests_switch_immediately(
    monkeypatch: pytest.MonkeyPatch,
    whisper: _Whisper,
    session_lang: str,
    phrase: str,
    reported: str,
    expected: Language,
) -> None:
    """Short explicit switch requests switch cleanly on turn 1 without anchored re-decode."""
    clip = _clip_seconds(ES_SPEECH, 2.5)

    async def scenario() -> tuple[list[tuple[str, object]], MultilingualWhisperSTTService, ScribeServer]:
        async with scribe_server(reply=lambda _: (phrase, reported)) as server:
            _use(monkeypatch, _stt(server))
            stt = _established_stt(session_lang)
            frames = await _decode_turn(stt, clip)
            return frames, stt, server

    frames, stt, server = asyncio.run(scenario())

    assert frames == [(phrase, expected)]
    assert stt.current_language == expected.value
    assert len(server.connections) == 1
    assert whisper.heard == []


def test_clear_short_english_utterance_in_portuguese_session_switches_immediately(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    """Clear short English speech in a PT session switches immediately without re-decoding."""
    clip = _clip_seconds(EN_SPEECH, 2.5)
    english = "I had a rough day at work"

    async def scenario() -> tuple[list[tuple[str, object]], MultilingualWhisperSTTService, ScribeServer]:
        async with scribe_server(reply=lambda _: (english, "eng")) as server:
            _use(monkeypatch, _stt(server))
            stt = _established_stt("pt")
            frames = await _decode_turn(stt, clip)
            return frames, stt, server

    frames, stt, server = asyncio.run(scenario())

    assert frames == [(english, Language.EN)]
    assert stt.current_language == "en"
    assert len(server.connections) == 1
    assert whisper.heard == []


def test_two_consecutive_short_spanish_utterances_confirm_intentional_switch(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    """Two consecutive short clear Spanish utterances in a PT session confirm an intentional switch."""
    turn_1 = _clip_seconds(ES_SPEECH, 3.0)
    turn_2 = _clip_seconds(ES_SPEECH, 3.2)

    def respond(audio: bytes, query: Mapping[str, str]) -> tuple[str, str]:
        is_first = len(audio) == len(turn_1)
        if query.get("language_code") == "pt":
            # Simulate Scribe forcing PT orthography when anchored on turn 1.
            return ("Como estás hoje?", "por") if is_first else ("Preciso falar contigo.", "por")
        return ("¿Cómo estás hoy?", "spa") if is_first else ("Necesito hablar contigo.", "spa")

    async def scenario() -> tuple[
        list[tuple[str, object]], list[tuple[str, object]], MultilingualWhisperSTTService, ScribeServer,
    ]:
        async with scribe_server(reply_with_query=respond) as server:
            _use(monkeypatch, _stt(server))
            stt = _established_stt("pt")
            first = await _decode_turn(stt, turn_1, turn_id="es-1")
            second = await _decode_turn(stt, turn_2, turn_id="es-2")
            return first, second, stt, server

    first, second, stt, server = asyncio.run(scenario())

    assert first == [("Como estás hoje?", Language.PT)]
    assert second == [("Necesito hablar contigo.", Language.ES)]
    assert stt.current_language == "es"
    # Turn 1 ran auto + anchored PT; turn 2 confirmed intentional ES on pass 1 alone.
    assert [conn.query.get("language_code") for conn in server.connections] == [None, "pt", None]
    assert whisper.heard == []


def test_cold_start_session_adopts_short_opening_greeting_without_redecoding(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    """Unestablished fresh sessions must adopt a short non-English opening greeting immediately."""
    clip = _clip_seconds(PT_SPEECH, 2.5)

    async def scenario() -> tuple[list[tuple[str, object]], MultilingualWhisperSTTService, ScribeServer]:
        async with scribe_server(reply=lambda _: ("Oi, tudo bem?", "por")) as server:
            _use(monkeypatch, _stt(server))
            stt = MultilingualWhisperSTTService()
            frames = await _decode_turn(stt, clip)
            return frames, stt, server

    frames, stt, server = asyncio.run(scenario())

    assert frames == [("Oi, tudo bem?", Language.PT)]
    assert stt.current_language == "pt"
    assert len(server.connections) == 1
    assert whisper.heard == []


def test_short_pt_scribe_misdetection_produces_pt_transcript_frame_and_no_language_switch(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    """User-visible transcript frame and ReplyLanguage stay PT (no spurious Spanish divider)."""
    from pipecat.frames.frames import Frame
    from pipecat.processors.frame_processor import FrameDirection

    from therapy.dialogue.language_choice import ReplyLanguage

    turn_393 = _clip_seconds(PT_SPEECH, 4.59)
    turn_394 = _clip_seconds(PT_SPEECH, 2.50)

    def respond(audio: bytes, query: Mapping[str, str]) -> tuple[str, str]:
        is_first = len(audio) == len(turn_393)
        if query.get("language_code") == "pt":
            return ("E quando tô cansado, tipo.", "por") if is_first else ("Vou pra outro lugar.", "por")
        return (
            ("Y cuando estoy cansado, eh, estoy cansado, tipo.", "spa")
            if is_first
            else ("Vos para otro lugar.", "spa")
        )

    persisted: list[tuple[str, str]] = []
    sent_messages: list[dict[str, object]] = []

    async def scenario() -> tuple[ReplyLanguage, list[tuple[str, str]], list[dict[str, object]]]:
        async with scribe_server(reply_with_query=respond) as server:
            _use(monkeypatch, _stt(server))
            buffer = pipeline.UserTurnBuffer()
            stt = _established_stt("pt", buffer=buffer)  # type: ignore[arg-type]
            reply_language = ReplyLanguage(initial="pt", established=True)
            relay = pipeline.TurnRelay(
                pipeline.ReplyModality(),
                reply_language,
                turn_buffer=buffer,
            )

            async def drop_frame(_frame: Frame, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
                return None

            relay.push_frame = drop_frame  # type: ignore[method-assign]

            def persist_turn(_audio: bytes, text: str, language: str) -> pipeline.PersistedVoiceTurn:
                persisted.append((text, language))
                return pipeline.PersistedVoiceTurn(
                    id=len(persisted),
                    session_id="sess-pt",
                    text=text,
                    language=language,
                )

            assembler = pipeline.UserTurnAssembler(
                buffer,
                persist=persist_turn,
                pc_id="pc-test",
            )

            async def capture_assembler(
                frame: Frame, _direction: FrameDirection = FrameDirection.DOWNSTREAM,
            ) -> None:
                if isinstance(
                    frame,
                    (pipeline.OutputTransportMessageFrame, pipeline.OutputTransportMessageUrgentFrame),
                ):
                    sent_messages.append(dict(frame.message))

            assembler.push_frame = capture_assembler  # type: ignore[method-assign]

            for tid, audio in (("turn-393", turn_393), ("turn-394", turn_394)):
                stt._recordings_awaiting_a_decode.append(pipeline._HeardRecording(tid, "live", None))
                async for frame in stt.run_stt(audio):
                    await relay.process_frame(frame, FrameDirection.DOWNSTREAM)
                await assembler._drain_the_turn([], {})

            return reply_language, persisted, sent_messages

    reply_language, persisted_turns, messages = asyncio.run(scenario())

    assert persisted_turns == [
        ("E quando tô cansado, tipo.", "pt"),
        ("Vou pra outro lugar.", "pt"),
    ]
    transcripts = [m for m in messages if m.get("type") == "transcript"]
    assert [(m.get("text"), m.get("language")) for m in transcripts] == [
        ("E quando tô cansado, tipo.", "pt"),
        ("Vou pra outro lugar.", "pt"),
    ]
    assert reply_language.language == "pt"
    assert whisper.heard == []


@pytest.mark.parametrize(
    ("said", "tag", "language"),
    [
        ("Oi, Luna. Bom dia!", "ita", "pt"),
        ("Bom dia, Luna, como vai?", "glg", "pt"),
        ("Hola, ¿cómo estás?", "cat", "es"),
        ("Good morning", "cym", "en"),
        ("Buongiorno, come stai?", "ita", "it"),
        ("Ich bin heute müde.", "deu", "de"),
        ("Hoe gaat het met je?", "nld", "nl"),
    ],
)
def test_a_first_message_tagged_as_an_unsupported_language_is_tagged_by_its_words(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper, said: str, tag: str, language: str,
) -> None:
    def respond(_audio: bytes, _query: Mapping[str, str]) -> tuple[str, str]:
        return said, tag

    async def scenario() -> None:
        async with scribe_server(reply_with_query=respond) as server:
            _use(monkeypatch, _stt(server))
            stt = MultilingualWhisperSTTService()
            assert await _decode_turn(stt, _clip_seconds(PT_SPEECH, 2.5)) == [(said, Language(language))]

    asyncio.run(scenario())
    assert whisper.heard == []


def test_mixed_long_scribe_flip_rechecks_the_recording_before_switching(
    monkeypatch: pytest.MonkeyPatch, whisper: _Whisper,
) -> None:
    from therapy.dialogue.language_choice import ReplyLanguage, utterance_language

    clip = _clip_seconds(PT_SPEECH * 12, 30)
    assert len(clip) == 30 * RATE * 2
    mistaken, recovered, tail = _MIXED_ES, _RECOVERED_PT, _TAIL_PT
    assert utterance_language(f"{mistaken} {tail}")[0] == "es"

    def respond(audio: bytes, query: Mapping[str, str]) -> tuple[str, str]:
        if len(audio) < 15 * RATE * 2:
            return tail, "por"
        return (recovered, "por") if query.get("language_code") == "pt" else (mistaken, "spa")

    async def scenario() -> None:
        async with scribe_server(reply_with_query=respond) as server:
            _use(monkeypatch, _stt(server))
            stt = _established_stt("pt")
            frames = await _decode_turn(stt, clip)
            assert frames == [(f"{recovered} {tail}", Language.PT)]
            assert stt.current_language == "pt"
            assert ReplyLanguage(initial="pt", established=True).note_phrase(frames[0][0]) == "pt"
            assert [c.query.get("language_code") for c in server.connections] == [None, "pt"]
            assert [c.audio for c in server.connections] == [clip, clip]
            assert whisper.heard == []

    asyncio.run(scenario())
