"""What the service decoded of each live turn while it was spoken (lane L8).

The main process sends a live turn's pieces as the owner speaks
(`streaming_stt.LiveSegmenter`); each is kept here by turn, digest, language
and threshold. When the worker's ordinary transcribe names the turn, the stored
turn is found in its audio by the first piece's opening samples, read with
`streaming_stt.read_stored_turn`, and every piece whose bytes were decoded
already is reused. Anything else is decoded as it always was.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, cast

import numpy as np

from therapy.extensions import InferenceRouteUnavailable
from therapy.inference.types import DecodedUtterance
from therapy.perception.stt import TranscriptQuality
from therapy.voice import streaming_stt

#: Turns kept at once; the oldest is dropped first.
_KEPT_TURNS: Final = 32
#: How much of the first piece locates the stored turn in the worker's audio.
_PROBE_BYTES: Final = 2 * 4_000

type _Decode = Callable[[bytes, float, str | None], object]
#: A turn as ingest keys it: (account, session, turn).
type TurnKey = tuple[str, str | None, str]
type _TranscriptEntry = tuple[str, int, int, str, str | None, TranscriptQuality, float | None, str | None]


@dataclass(slots=True)
class _Turn:
    pieces: dict[tuple[bytes, str | None, float], DecodedUtterance] = field(
        default_factory=dict[tuple[bytes, str | None, float], DecodedUtterance]
    )
    piece_stamps: dict[tuple[bytes, str | None, float], str | None] = field(
        default_factory=dict[tuple[bytes, str | None, float], str | None]
    )
    #: The opening samples of the turn's stored audio, from a piece at sample 0.
    probe: bytes | None = None
    probe_stamp: str | None = None
    #: Scribe's transcript of the turn (`live_scribe`): digest, samples and first loud sample of the
    #: audio it heard, then its text, language, quality, optional probability and route stamp.
    transcript: _TranscriptEntry | None = None


@dataclass(frozen=True, slots=True)
class MatchedTranscript:
    """A read-only transcript match ready to be consumed on the owning event loop."""

    turn: _Turn
    kept: _TranscriptEntry
    current: bool


class StreamedTurns:
    """Piece decodes by turn, shared by the recognition thread and the event loop."""

    def __init__(self) -> None:
        self._turns: OrderedDict[TurnKey, _Turn] = OrderedDict()
        self._lock = threading.Lock()

    def forget(self, turn_id: TurnKey) -> None:
        with self._lock:
            self._turns.pop(turn_id, None)

    def has_transcript(self, turn_id: TurnKey) -> bool:
        with self._lock:
            turn = self._turns.get(turn_id)
            return turn is not None and turn.transcript is not None

    def clear_transcript(self, turn_id: TurnKey, sha256: str | None) -> None:
        with self._lock:
            turn = self._turns.get(turn_id)
            if turn is not None and turn.transcript is not None and turn.transcript[0] != sha256:
                turn.transcript = None

    def decode(
        self,
        decoder: _Decode,
        payload: bytes,
        no_speech: float,
        language: str | None,
        *,
        turn_id: TurnKey | None,
        turn_piece: tuple[int, int] | None,
        route_stamp: str | None = None,
        route_current: Callable[[str | None], bool] | None = None,
    ) -> object:
        """Run one transcribe job, through what this turn already decoded where it applies."""
        def _require_current(candidate: str | None) -> None:
            if route_current is not None and not route_current(candidate):
                raise InferenceRouteUnavailable("not_admitted")

        _require_current(route_stamp)
        if turn_id is None:
            return decoder(payload, no_speech, language)
        if turn_piece is not None:
            result = decoder(payload, no_speech, language)
            _require_current(route_stamp)
            utterance = _utterance(result)
            if utterance is not None:
                self._keep(
                    turn_id, turn_piece, payload, no_speech, language, utterance, route_stamp=route_stamp,
                )
            return result
        stored = None if language is not None else self._stored(turn_id, payload, route_stamp=route_stamp)
        if stored is None:
            _require_current(route_stamp)
            return decoder(payload, no_speech, language)

        def piece(pcm: bytes, locked: str | None) -> DecodedUtterance:
            key = (hashlib.sha256(pcm).digest(), locked, no_speech)
            with self._lock:
                turn = self._turns.get(turn_id)
                found = None if turn is None else turn.pieces.get(key)
                stored_stamp = None if turn is None else turn.piece_stamps.get(key)
            if found is not None and stored_stamp == route_stamp and (
                route_current is None or route_current(stored_stamp)
            ):
                return found
            _require_current(route_stamp)
            result = _utterance(decoder(pcm, no_speech, locked))
            if result is None:
                raise TypeError("decoder did not return an utterance")
            return result

        read = streaming_stt.read_stored_turn(stored, piece)
        if read is not None:
            return read
        _require_current(route_stamp)
        return decoder(payload, no_speech, language)

    def remember_transcript(
        self, turn_id: TurnKey, *, sha256: str, samples: int, first_loud: int, text: str, language: str | None,
        quality: TranscriptQuality = "unknown", language_probability: float | None = None,
        route_stamp: str | None = None, route_current: Callable[[str | None], bool] | None = None,
    ) -> None:
        if route_current is not None and not route_current(route_stamp):
            return
        with self._lock:
            turn = self._turns.pop(turn_id, None) or _Turn()
            self._turns[turn_id] = turn
            turn.transcript = (
                sha256, samples, first_loud, text, language, quality, language_probability, route_stamp,
            )
            while len(self._turns) > _KEPT_TURNS:
                self._turns.popitem(last=False)

    def match_transcript(
        self, turn_id: TurnKey, payload: bytes, *, route_stamp: str | None = None,
        route_current: Callable[[str | None], bool] | None = None,
    ) -> MatchedTranscript | None:
        """Validate `payload` and route currency without consuming the kept transcript."""
        with self._lock:
            turn = self._turns.get(turn_id)
            kept = None if turn is None else turn.transcript
        if turn is None or kept is None:
            return None
        digest, samples, first_loud, _text, _language, _quality, _language_probability, stored_stamp = kept
        if stored_stamp != route_stamp:
            return None
        audio = np.frombuffer(payload[: len(payload) // 2 * 2], dtype=np.int16)
        loud = np.flatnonzero(np.abs(audio.astype(np.int32)) >= streaming_stt.SILENT_PEAK_ABS)
        if not loud.size:
            return None
        start = int(loud[0]) - first_loud
        if start < 0 or start + samples > audio.size or int(loud[-1]) >= start + samples:
            return None
        if hashlib.sha256(payload[start * 2 : (start + samples) * 2]).hexdigest() != digest:
            return None
        current = route_current is None or route_current(stored_stamp)
        return MatchedTranscript(turn, kept, current)

    def consume_transcript(
        self, turn_id: TurnKey, matched: MatchedTranscript,
    ) -> tuple[str, str | None, TranscriptQuality, float | None] | None:
        """Consume a previously matched transcript if the same entry is still stored."""
        with self._lock:
            if self._turns.get(turn_id) is not matched.turn or matched.turn.transcript is not matched.kept:
                return None
            matched.turn.transcript = None
            _, _, _, text, language, quality, language_probability, _ = matched.kept
            return (text, language, quality, language_probability) if matched.current else None

    def recall_transcript(
        self, turn_id: TurnKey, payload: bytes, *, route_stamp: str | None = None,
        route_current: Callable[[str | None], bool] | None = None,
    ) -> tuple[str, str | None, TranscriptQuality, float | None] | None:
        """The kept transcript when `payload` is the audio it was made of, given up on use.

        The worker's audio may lead and trail with replay silence; any sound
        outside that audio, or audio different from it, is not what Scribe heard.
        """
        matched = self.match_transcript(turn_id, payload, route_stamp=route_stamp, route_current=route_current)
        return None if matched is None else self.consume_transcript(turn_id, matched)

    def _keep(
        self,
        turn_id: TurnKey,
        span: tuple[int, int],
        payload: bytes,
        no_speech: float,
        language: str | None,
        result: DecodedUtterance,
        *,
        route_stamp: str | None = None,
    ) -> None:
        key = (hashlib.sha256(payload).digest(), language, no_speech)
        opening = payload[:_PROBE_BYTES]
        probe = span[0] == 0 and len(opening) == _PROBE_BYTES and not streaming_stt.silent(opening)
        with self._lock:
            turn = self._turns.pop(turn_id, None) or _Turn()
            self._turns[turn_id] = turn
            if turn.probe is not None and turn.probe_stamp != route_stamp:
                turn.pieces.clear()
                turn.piece_stamps.clear()
                turn.probe = None
                turn.probe_stamp = None
            turn.pieces[key] = result
            turn.piece_stamps[key] = route_stamp
            if probe:
                turn.probe = opening
                turn.probe_stamp = route_stamp
            while len(self._turns) > _KEPT_TURNS:
                self._turns.popitem(last=False)

    def _stored(self, turn_id: TurnKey, payload: bytes, *, route_stamp: str | None = None) -> bytes | None:
        """The stored turn inside the worker's audio, which may lead with replay silence."""
        with self._lock:
            turn = self._turns.get(turn_id)
            probe = None if turn is None or turn.probe_stamp != route_stamp else turn.probe
        if probe is None:
            return None
        at = payload.find(probe)
        while at != -1 and at % 2:
            at = payload.find(probe, at + 1)
        return None if at == -1 else payload[at:]


def _utterance(result: object) -> DecodedUtterance | None:
    """The decoder's result as an utterance (stand-in decoders return its fields)."""
    if isinstance(result, DecodedUtterance):
        return result
    if isinstance(result, dict):
        fields = cast(dict[str, object], result)
        try:
            return DecodedUtterance(**{
                key: tuple(cast(list[str], value)) if key == "rejected_by" else value
                for key, value in fields.items()
            })  # type: ignore[arg-type]
        except TypeError:
            return None
    return None
