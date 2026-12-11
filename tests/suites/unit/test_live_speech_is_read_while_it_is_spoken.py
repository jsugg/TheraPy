"""A turn's words are read while it is spoken, and come out exactly as its
stored audio reads.

The main process sends each closed piece of a live turn to the inference
service (`streaming_stt.LiveSegmenter`), which keeps what it decoded
(`StreamedTurns`). The worker's ordinary transcribe of the turn then reuses
those pieces and decodes only the rest. Here both ends run in one process
around the real `StreamedTurns`, with a stand-in decoder that names the exact
bytes and language it was asked about, so a piece decoded from the wrong
audio, a decode repeated or skipped, or a word from outside the stored turn
shows in the text. The audio is real speech from tests/data/audio/streaming.
"""

from __future__ import annotations

import asyncio
import hashlib
import wave
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from therapy.inference import protocol
from therapy.inference.streamed_turns import StreamedTurns
from therapy.inference.types import DecodedUtterance
from therapy.voice import streaming_stt
from therapy.voice.stream_wire import (
    CaptureChange,
    PcmFrame,
    SpanMark,
    StreamEvent,
    TurnAudioStream,
    TurnEnded,
)

pytestmark = pytest.mark.unit

AUDIO = Path(__file__).resolve().parents[2] / "data" / "audio" / "streaming"
RATE = 16_000
GAP = 1_600
TURN = "turn-1"
#: The turn as the service keys it: account, session, turn.
KEY = ("default", "session-1", TURN)
NO_SPEECH = streaming_stt.NO_SPEECH
#: Real Spanish read speech with several pauses longer than half a second.
PAUSED = "es-3503_2162_000015.wav"
#: Real English read speech, a different speaker, used as audio outside the turn.
OTHER = "en-1089-134691-0009.wav"
#: What a held-turn replay puts ahead of the stored audio (warm-up zeros and pre-roll).
PREROLL = np.zeros(int(0.4 * RATE), dtype=np.int16).tobytes()

Status = Literal["accepted", "rejected", "retryable", "abandoned"]


def _pcm(name: str) -> bytes:
    with wave.open(str(AUDIO / name)) as recording:
        assert recording.getframerate() == RATE
        assert recording.getnchannels() == 1
        return recording.readframes(recording.getnframes())


class _Stream:
    """A turn as server ingest streams it (docs/voice-stream-v2.md, `events()`).

    100 ms frames on the turn's timeline, extra records after the frame they
    follow, then the `trimmed` marks and `TurnEnded` with the stored digest.
    """

    rate = RATE

    def __init__(
        self,
        pcm: bytes,
        span: tuple[int, int] | None,
        *,
        gap_after: int | None = None,
        overlap_after: int | None = None,
        events: dict[int, list[StreamEvent]] | None = None,
        status: Status = "accepted",
        seconds_per_frame: float = 0.0,
    ) -> None:
        self.turn_id = TURN
        self._pcm = pcm
        self._span = span
        self._gap_after = gap_after
        self._overlap_after = overlap_after
        self._events = events or {}
        self._status: Status = status
        self._seconds_per_frame = seconds_per_frame
        self.stored = b""

    async def events(self) -> AsyncIterator[StreamEvent]:
        present: list[tuple[int, bytes]] = []
        offset = index = 0
        total = len(self._pcm) // 2
        while offset < total:
            end = min(offset + 1_600, total)
            present.append((offset, self._pcm[offset * 2 : end * 2]))
            yield PcmFrame(offset, self._pcm[offset * 2 : end * 2])
            for event in self._events.get(index, []):
                if isinstance(event, SpanMark) and event.kind == "cancelled":
                    present = _erased(present, event.first_sample, event.end_sample)
                yield event
            await asyncio.sleep(self._seconds_per_frame)
            offset = end
            if self._gap_after == index:
                yield SpanMark("gap", offset, offset + GAP)
                offset += GAP
            if self._overlap_after == index:
                offset -= 160
            index += 1
        if self._span is None:
            yield TurnEnded("abandoned", "posted", None, None, 0, None)
            return
        first, last = self._span
        for lo, hi in ((0, first), (last, offset)):
            if hi > lo:
                present = _erased(present, lo, hi)
                yield SpanMark("trimmed", lo, hi)
        self.stored = b"".join(pcm for _, pcm in present)
        yield TurnEnded(
            self._status, None, first, last, len(self.stored) // 2,
            hashlib.sha256(self.stored).hexdigest(),
        )

    async def __aiter__(self) -> AsyncIterator[PcmFrame]:
        async for event in self.events():
            if isinstance(event, PcmFrame):
                yield event

    async def final_span(self) -> tuple[int, int] | None:
        return self._span


def _erased(present: list[tuple[int, bytes]], lo: int, hi: int) -> list[tuple[int, bytes]]:
    kept: list[tuple[int, bytes]] = []
    for first, pcm in present:
        last = first + len(pcm) // 2
        for a, b in ((first, min(last, lo)), (max(first, hi), last)):
            if b > a:
                kept.append((a, pcm[(a - first) * 2 : (b - first) * 2]))
    return kept


def _name(pcm: bytes) -> str:
    return "w" + hashlib.sha256(pcm).hexdigest()[:10]


class _Decoder:
    """The service's decoder: names what it was asked to decode, in what language."""

    def __init__(self, *, language: str = "es", reject: str | None = None) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self._language = language
        self._reject = reject

    def __call__(self, pcm: bytes, no_speech: float, language: str | None) -> DecodedUtterance:
        self.calls.append((_name(pcm), language))
        return DecodedUtterance(
            text=_name(pcm),
            language=self._language,
            language_probability=0.93,
            segments=1,
            implausible=0,
            rejected=_name(pcm) == self._reject,
            no_speech_threshold=no_speech,
        )


class _Turn:
    """One live turn through main's segmenter, the service's cache and the worker's request."""

    def __init__(self, stream: _Stream, decoder: _Decoder | None = None) -> None:
        self.stream = stream
        self.decoder = decoder or _Decoder()
        self.service = StreamedTurns()
        self.forgotten = 0
        self.segmenter = streaming_stt.LiveSegmenter(self._piece, self._forget)
        self.asked_at_end: list[tuple[str, str | None]] = []

    async def _piece(self, pcm: bytes, language: str | None, span: tuple[int, int]) -> DecodedUtterance:
        await asyncio.sleep(0)
        result = self.service.decode(
            self.decoder, pcm, NO_SPEECH, language, turn_id=KEY, turn_piece=span,
        )
        assert isinstance(result, DecodedUtterance)
        return result

    async def _forget(self) -> None:
        self.forgotten += 1
        self.service.forget(KEY)

    def run(self, worker_audio: bytes | None = None, language: str | None = None) -> object:
        asyncio.run(self.segmenter.run(self.stream))
        before = len(self.decoder.calls)
        heard = self.service.decode(
            self.decoder, PREROLL + self.stream.stored if worker_audio is None else worker_audio,
            NO_SPEECH, language, turn_id=KEY, turn_piece=None,
        )
        self.asked_at_end = self.decoder.calls[before:]
        return heard


def _text(heard: object) -> str:
    assert isinstance(heard, DecodedUtterance)
    return heard.text


def _offline(stored: bytes) -> str:
    """What the stored turn alone reads as, decoded from scratch."""
    read = streaming_stt.read_stored_turn(stored, lambda pcm, language: _Decoder()(pcm, NO_SPEECH, language))
    assert read is not None
    return read.text


def _pieces(stored: bytes) -> list[str]:
    return [_name(stored[s * 2 : e * 2]) for s, e in streaming_stt.plan_pieces(stored)]


def _whole(audio: bytes) -> str:
    """Today's decode: the worker's audio as one recording."""
    return _name(audio)


def test_the_real_recording_has_pauses_to_cut_at() -> None:
    """Precondition for every test below: the speech really pauses."""
    assert len(streaming_stt.plan_segments(_pcm(PAUSED))) >= 3


def test_the_turn_reads_as_its_stored_audio_and_only_the_tail_waits_for_the_end() -> None:
    pcm = _pcm(PAUSED)
    turn = _Turn(_Stream(pcm, (0, len(pcm) // 2)))

    assert _text(turn.run()) == _offline(pcm)
    assert [name for name, _ in turn.asked_at_end] == _pieces(pcm)[-1:]
    assert turn.segmenter.sent_after_end == 0


def test_pieces_are_sent_while_the_turn_is_still_arriving() -> None:
    """Every piece but the tail reaches the service before the turn ends."""
    pcm = _pcm(PAUSED)
    stream = _Stream(pcm, (0, len(pcm) // 2), seconds_per_frame=0.002)
    turn = _Turn(stream)
    sent_before: list[str] = []

    class _Recording(_Stream):
        async def events(self) -> AsyncIterator[StreamEvent]:
            async for event in super().events():
                if isinstance(event, TurnEnded):
                    sent_before.extend(name for name, _ in turn.decoder.calls)
                yield event

    turn.stream = _Recording(pcm, (0, len(pcm) // 2), seconds_per_frame=0.002)
    turn.run()

    assert set(_pieces(turn.stream.stored)[:-1]) <= set(sent_before)


def test_audio_outside_the_stored_span_cannot_reach_the_transcript() -> None:
    """Provisional speech after the span streams in, then is trimmed."""
    pcm = _pcm(PAUSED)
    tail = _pcm(OTHER)[: RATE * 2 * 3]
    turn = _Turn(_Stream(pcm + tail, (0, len(pcm) // 2)))

    assert turn.stream.stored == b""
    assert _text(turn.run()) == _offline(pcm)
    assert turn.stream.stored == pcm


@pytest.mark.parametrize("trim_s", [2.0, 4.5])
def test_a_tail_trim_reads_exactly_as_the_trimmed_audio(trim_s: float) -> None:
    pcm = _pcm(PAUSED)
    total = len(pcm) // 2
    trimmed = pcm[: (total - int(trim_s * RATE)) * 2]
    turn = _Turn(_Stream(pcm, (0, len(trimmed) // 2)))

    assert _text(turn.run()) == _offline(trimmed)
    assert _offline(trimmed) != _offline(pcm)
    reused = [name for name in _pieces(trimmed) if name not in dict(turn.asked_at_end)]
    assert reused, "nothing decoded while it was spoken was reused"


def test_a_head_trim_is_decoded_whole_as_today() -> None:
    """The opening the pieces were found by is gone, so nothing is reused."""
    pcm = _pcm(PAUSED)
    turn = _Turn(_Stream(_pcm(OTHER)[: RATE * 2 * 2] + pcm, (2 * RATE, 2 * RATE + len(pcm) // 2)))
    heard = turn.run()

    assert turn.stream.stored == pcm
    assert _text(heard) == _whole(PREROLL + pcm)


def test_a_gap_in_the_stream_is_not_filled_with_invented_silence() -> None:
    pcm = _pcm(PAUSED)
    lost_from = 11 * 1_600
    arrived = pcm[: lost_from * 2] + pcm[(lost_from + GAP) * 2 :]
    turn = _Turn(_Stream(pcm, (0, len(pcm) // 2), gap_after=10))

    assert _text(turn.run()) == _offline(arrived)
    assert turn.stream.stored == arrived
    assert [name for name, _ in turn.asked_at_end] == _pieces(arrived)[-1:]


def test_a_cancelled_span_is_read_as_the_archive_holds_it() -> None:
    """Marked after its audio streamed, inside a piece already decoded."""
    pcm = _pcm(PAUSED)
    first_cut = streaming_stt.plan_segments(pcm)[1][0]
    cancelled = (first_cut - 2 * RATE, first_cut - RATE)
    archive = pcm[: cancelled[0] * 2] + pcm[cancelled[1] * 2 :]
    late = first_cut // 1_600 + 8
    events: dict[int, list[StreamEvent]] = {
        late: [SpanMark("cancelled", *cancelled)],
        late + 1: [SpanMark("reply_playing", 0, RATE), CaptureChange(late * 1_600 + 1_600, {"kind": "mstp"})],
    }
    turn = _Turn(_Stream(pcm, (0, len(pcm) // 2), events=events))
    heard = turn.run()

    assert turn.stream.stored == archive
    assert _text(heard) == _offline(archive)
    assert _name(pcm[: first_cut * 2]) in dict(turn.decoder.calls), "never decoded while spoken"
    assert turn.forgotten == 1
    assert [name for name, _ in turn.asked_at_end] == _pieces(archive)[-1:]


def test_a_cancellation_leaves_nothing_decoded_from_the_cancelled_audio() -> None:
    """Neither the service nor main keeps a piece that held cancelled samples."""
    pcm = _pcm(PAUSED)
    first_cut = streaming_stt.plan_segments(pcm)[1][0]
    cancelled = (first_cut - 2 * RATE, first_cut - RATE)
    late = first_cut // 1_600 + 8
    seen: list[set[str]] = []
    turn = _Turn(_Stream(pcm, (0, len(pcm) // 2)))

    class _Watching(_Stream):
        async def events(self) -> AsyncIterator[StreamEvent]:
            async for event in super().events():
                yield event
                if isinstance(event, SpanMark) and event.kind == "cancelled":
                    await asyncio.sleep(0)
                    kept = turn.service._turns.get(KEY)  # pyright: ignore[reportPrivateUsage]
                    seen.append({r.text for r in kept.pieces.values()} if kept else set())
                    seen.append({r.text for r in turn.segmenter._sent.values()})  # pyright: ignore[reportPrivateUsage]

    turn.stream = _Watching(pcm, (0, len(pcm) // 2), events={late: [SpanMark("cancelled", *cancelled)]})
    turn.run()

    held_cancelled = _name(pcm[: first_cut * 2])
    assert held_cancelled in dict(turn.decoder.calls)
    assert seen == [set(), set()]


def test_records_that_retract_nothing_change_nothing() -> None:
    pcm = _pcm(PAUSED)
    events: dict[int, list[StreamEvent]] = {
        3: [CaptureChange(4 * 1_600, {"kind": "worklet"}, "settings_changed")],
        40: [SpanMark("reply_playing", 30 * 1_600, 50 * 1_600)],
    }
    turn = _Turn(_Stream(pcm, (0, len(pcm) // 2), events=events))

    assert _text(turn.run()) == _offline(pcm)
    assert turn.forgotten == 0


@pytest.mark.parametrize("status", ["rejected", "retryable", "abandoned"])
def test_a_turn_that_was_not_stored_leaves_nothing_decoded(status: Status) -> None:
    pcm = _pcm(PAUSED)
    turn = _Turn(_Stream(pcm, (0, len(pcm) // 2), status=status))
    asyncio.run(turn.segmenter.run(turn.stream))

    assert turn.forgotten == 1
    assert not turn.service._turns  # pyright: ignore[reportPrivateUsage]


def test_audio_arriving_twice_leaves_the_turn_to_the_whole_turn_decode() -> None:
    pcm = _pcm(PAUSED)
    turn = _Turn(_Stream(pcm, (0, len(pcm) // 2), overlap_after=10))
    heard = turn.run(worker_audio=PREROLL + pcm)

    assert turn.forgotten == 1
    assert _text(heard) == _whole(PREROLL + pcm)


def test_the_first_pieces_language_is_used_for_the_rest() -> None:
    pcm = _pcm(PAUSED)
    turn = _Turn(_Stream(pcm, (0, len(pcm) // 2)), _Decoder(language="es"))
    heard = turn.run()

    first, *rest = streaming_stt.plan_pieces(pcm)
    asked = dict(turn.decoder.calls)
    assert asked[_name(pcm[first[0] * 2 : first[1] * 2])] is None
    assert {asked[_name(pcm[s * 2 : e * 2])] for s, e in rest} == {"es"}
    assert isinstance(heard, DecodedUtterance)
    assert heard.language == "es"


def test_a_turn_without_a_pause_is_decoded_whole() -> None:
    pcm = _pcm(PAUSED)
    first = streaming_stt.plan_segments(pcm)[0]
    unpaused = pcm[first[0] * 2 : (first[1] - RATE // 5) * 2]
    assert len(streaming_stt.plan_segments(unpaused)) == 1
    turn = _Turn(_Stream(unpaused, (0, len(unpaused) // 2)))

    assert _text(turn.run()) == _whole(PREROLL + unpaused)


def test_a_trim_that_leaves_no_pause_is_decoded_whole() -> None:
    """Pieces were sent while it was spoken, but the stored turn has no cut left."""
    pcm = _pcm(PAUSED)
    first = streaming_stt.plan_segments(pcm)[0]
    end = first[1] - RATE // 5
    stored = pcm[: end * 2]
    assert len(streaming_stt.plan_segments(stored)) == 1
    turn = _Turn(_Stream(pcm, (0, end)))

    assert _text(turn.run()) == _whole(PREROLL + stored)


def test_a_piece_decoded_in_another_language_is_not_reused() -> None:
    pcm = _pcm(PAUSED)
    tail_start, tail_end = streaming_stt.plan_pieces(pcm)[-1]
    tail = pcm[tail_start * 2 : tail_end * 2]
    turn = _Turn(_Stream(pcm, (0, len(pcm) // 2)), _Decoder(language="es"))
    asyncio.run(turn.segmenter.run(turn.stream))
    turn.service.decode(turn.decoder, tail, NO_SPEECH, "pt", turn_id=KEY, turn_piece=(tail_start, tail_end))
    before = len(turn.decoder.calls)
    turn.service.decode(turn.decoder, PREROLL + pcm, NO_SPEECH, None, turn_id=KEY, turn_piece=None)

    assert turn.decoder.calls[before:] == [(_name(tail), "es")]


def test_a_rejected_piece_leaves_the_turn_to_the_whole_turn_decode() -> None:
    pcm = _pcm(PAUSED)
    start, end = streaming_stt.plan_pieces(pcm)[-1]
    turn = _Turn(_Stream(pcm, (0, len(pcm) // 2)), _Decoder(reject=_name(pcm[start * 2 : end * 2])))

    assert _text(turn.run()) == _whole(PREROLL + pcm)


@pytest.mark.parametrize("case", ["language_given", "forgotten", "other_turn", "other_session"])
def test_a_request_the_pieces_do_not_cover_is_decoded_whole(case: str) -> None:
    pcm = _pcm(PAUSED)
    turn = _Turn(_Stream(pcm, (0, len(pcm) // 2)))
    asyncio.run(turn.segmenter.run(turn.stream))
    if case == "forgotten":
        turn.service.forget(KEY)
    heard = turn.service.decode(
        turn.decoder, PREROLL + pcm, NO_SPEECH, "es" if case == "language_given" else None,
        turn_id={"other_turn": ("default", "session-1", "turn-2"), "other_session": ("default", "session-2", TURN)}.get(case, KEY),
        turn_piece=None,
    )

    assert _text(heard) == _whole(PREROLL + pcm)


def test_a_silent_piece_is_never_sent_or_decoded() -> None:
    """As `run_stt` settles a clip peaking below 150 without Whisper, so is such a piece."""
    speech = np.frombuffer(_pcm(PAUSED), dtype=np.int16).astype(np.float64)
    hushed: bytes = np.round(speech * (140 / float(np.abs(speech).max()))).astype(np.int16).tobytes()
    assert len(streaming_stt.plan_segments(hushed)) >= 2
    turn = _Turn(_Stream(hushed, (0, len(hushed) // 2)))
    asyncio.run(turn.segmenter.run(turn.stream))

    assert turn.decoder.calls == []
    read = streaming_stt.read_stored_turn(hushed, lambda pcm, language: _Decoder()(pcm, NO_SPEECH, language))
    assert read is not None
    assert read.text == ""


def test_streaming_stays_off_unless_the_server_flag_and_the_inference_service_are_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subscribed: list[object] = []

    class _Hub:
        def subscribe(self, callback: Callable[[TurnAudioStream], None]) -> Callable[[], None]:
            subscribed.append(callback)
            return lambda: None

    monkeypatch.delenv("THERAPY_STREAMING_STT", raising=False)
    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", "/tmp/inference.sock")
    assert streaming_stt.attach(_Hub()) is None
    monkeypatch.setenv("THERAPY_STREAMING_STT", "1")
    monkeypatch.delenv("THERAPY_INFERENCE_SOCKET")
    assert streaming_stt.attach(_Hub()) is None
    assert subscribed == []
    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", "/tmp/inference.sock")
    assert streaming_stt.attach(_Hub()) is not None
    assert len(subscribed) == 1


def _transcribe_header(**extra: object) -> dict[str, object]:
    return {
        "type": "transcribe", "id": "r1", "account_id": "default", "priority": "live_stt",
        "no_speech": 0.4, "sample_rate": 16_000, "deadline_s": 5.0, **extra,
    }


@pytest.mark.parametrize("length", [129, 256])
def test_any_turn_id_the_server_accepts_can_name_a_decode(length: int) -> None:
    """The server takes turn ids of up to 256 characters; naming one must never fail a decode."""
    turn_id = "t" * length
    pcm = _pcm(PAUSED)[: 2 * RATE * 2]
    protocol.validate_message(_transcribe_header(turn_id=turn_id), pcm)
    protocol.validate_message(
        _transcribe_header(turn_id=turn_id, turn_piece=[0, 2 * RATE], sha256=hashlib.sha256(pcm).hexdigest()), pcm,
    )
    protocol.validate_message({"type": "forget_turn", "account_id": "default", "turn_id": turn_id}, b"")
    with pytest.raises(protocol.ProtocolError):
        protocol.validate_message(_transcribe_header(turn_id="t" * 257), pcm)


def test_a_piece_names_its_turn_its_exact_span_and_its_digest() -> None:
    pcm = _pcm(PAUSED)[: 2 * RATE * 2]
    digest = hashlib.sha256(pcm).hexdigest()
    protocol.validate_message(_transcribe_header(turn_id="t"), pcm)
    protocol.validate_message(_transcribe_header(turn_id="t", turn_piece=[0, 2 * RATE], sha256=digest), pcm)
    protocol.validate_message({"type": "forget_turn", "account_id": "default", "session_id": "s", "turn_id": "t"}, b"")
    for bad in (
        {"turn_piece": [0, 2 * RATE], "sha256": digest},
        {"turn_id": "t", "turn_piece": [0, 2 * RATE], "sha256": "0" * 64},
        {"turn_id": "t", "turn_piece": [0, 2 * RATE - 1], "sha256": digest},
        {"turn_id": "t", "turn_piece": [0, 2 * RATE]},
        {"turn_id": ""},
    ):
        with pytest.raises(protocol.ProtocolError):
            protocol.validate_message(_transcribe_header(**bad), pcm)


def test_a_cut_never_depends_on_audio_after_it() -> None:
    """Cuts found on 100 ms frames as they arrive are the cuts of the whole recording."""
    pcm = _pcm(PAUSED) + _pcm(OTHER)
    live = streaming_stt.Segmenter()
    for offset in range(0, len(pcm), 3_200):
        live.feed(pcm[offset : offset + 3_200])
    whole = streaming_stt.Segmenter()
    whole.feed(pcm)

    assert live.cuts == whole.cuts
    for end in whole.cuts:
        prefix = streaming_stt.Segmenter()
        prefix.feed(pcm[: (end + RATE) * 2])
        assert end in prefix.cuts


def test_segments_are_between_one_and_twenty_five_seconds() -> None:
    """Short pauses merge forward; speech with no pause is cut at its quietest moment."""
    rng = np.random.default_rng(7)
    unbroken = (rng.standard_normal(RATE * 70) * 3_000).astype(np.int16).tobytes()
    speech = _pcm(PAUSED)
    first = streaming_stt.plan_segments(speech)[0]
    pause = np.zeros(int(0.55 * RATE), dtype=np.int16).tobytes()
    word = speech[(first[0] + RATE) * 2 : (first[0] + RATE + RATE // 4) * 2]
    inside = (first[0] + 3 * RATE) * 2
    lone_word = speech[:inside] + pause + word + pause + speech[inside:]
    for pcm in (speech, _pcm(OTHER), unbroken, lone_word):
        segments = streaming_stt.plan_segments(pcm)
        lengths = [(e - s) / RATE for s, e in segments]
        assert all(length <= 25.0 for length in lengths), lengths
        assert all(length >= 1.0 for length in lengths), lengths
        assert segments[0][0] == 0
        dropped = np.frombuffer(pcm[segments[-1][1] * 2 :], dtype=np.int16).astype(np.float64)
        if dropped.size:
            loudest = max(
                np.sqrt((dropped[i : i + 320] ** 2).mean()) for i in range(0, dropped.size - 319, 320)
            )
            assert 20 * np.log10(loudest / 32768) < -35, "a spoken tail was dropped"
        assert all(a[1] == b[0] for a, b in zip(segments, segments[1:], strict=False))
    assert len(streaming_stt.plan_segments(unbroken)) >= 3


def test_everything_before_the_last_cut_is_read_in_pieces_of_at_most_twenty_five_seconds() -> None:
    """Up to the last cut, pieces keep a whole-turn decode's context; only the tail stands alone."""
    rng = np.random.default_rng(7)
    unbroken = (rng.standard_normal(RATE * 70) * 3_000).astype(np.int16).tobytes()
    for pcm in (_pcm(PAUSED), _pcm(OTHER) + _pcm(PAUSED) + _pcm(OTHER), unbroken):
        segments = streaming_stt.plan_segments(pcm)
        pieces = streaming_stt.plan_pieces(pcm)
        assert pieces[-1] == segments[-1]
        assert pieces[0][0] == 0
        assert all(a[1] == b[0] for a, b in zip(pieces, pieces[1:], strict=False))
        assert all((e - s) / RATE <= 25.0 for s, e in pieces), pieces
        cuts = {s for s, _ in segments}
        assert all(s in cuts for s, _ in pieces)
        if len(segments) > 1 and segments[-1][0] <= streaming_stt.MAX_SEGMENT_S * RATE:
            assert len(pieces) == 2


def test_a_tail_of_silence_is_not_decoded() -> None:
    """Holding the button past the last word adds no segment for Whisper to invent words in."""
    pcm = _pcm(PAUSED)
    held = pcm + np.zeros(int(1.5 * RATE), dtype=np.int16).tobytes()

    assert streaming_stt.plan_segments(held)[:-1] == streaming_stt.plan_segments(pcm)[:-1]
    assert streaming_stt.plan_segments(held)[-1][1] <= len(pcm) // 2 + RATE
