"""Turn a turn's live audio into words while it is still being spoken.

Without this, Whisper starts after release and the owner waits for the whole
turn's decode (3.5-7 s in the field). Here, in the main process, the live
stream is cut at pauses and, at each cut, everything since the last closed
piece is sent to the inference service as one recording while the owner keeps
talking. The service keeps what it decoded. When the worker asks for the turn
(its ordinary transcribe, naming the turn), the service finds the stored turn
in that audio, plans it the same way, reuses every piece whose bytes it has
already decoded and decodes only the rest: in the common case, the tail after
the last cut. Up to that cut the words keep the context a whole-turn decode
gives them (pieces of up to 25 s); decoding every pause-to-pause segment on
its own lost words on real speech (lane L8 report).

The transcript is a function of the stored turn alone: the plan is computed
from the stored audio, and a cached decode is used only for the exact bytes
and language it was made for. A cancellation makes both sides drop everything
decoded of the turn so far.

Off unless ``THERAPY_STREAMING_STT=1`` in the main process, and only with the
inference service: in-process STT decodes the whole turn as before.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Final, Protocol

import numpy as np

from therapy.inference.types import DecodedUtterance
from therapy.perception.stt import is_supported, joined_transcript_quality
from therapy.voice.fence import DEFAULT_ACCOUNT_ID, own_session
from therapy.voice.stream_wire import PcmFrame, SpanMark, TurnAudioStream, TurnEnded

RATE: Final = 16_000
_WINDOW: Final = 320  # 20 ms
#: A pause is this much continuous quiet. The cut goes half-way into it, so each
#: side keeps at least half of it as padding.
PAUSE_S: Final = 0.5
#: Shorter segments merge forward: Whisper reads a lone word or two badly.
MIN_SEGMENT_S: Final = 1.0
#: Longer than this with no pause, the segment is cut at its quietest moment.
MAX_SEGMENT_S: Final = 25.0
_FORCED_CUT_LOOKBACK_S: Final = 10.0
#: Quiet means this far above the tracked noise floor, within these bounds.
_QUIET_ABOVE_FLOOR_DB: Final = 10.0
_QUIET_DB_MIN: Final = -60.0
_QUIET_DB_MAX: Final = -35.0
#: How fast the floor may rise per window while the signal stays above it.
_FLOOR_RISE_DB: Final = 0.02
_FLOOR_DB_MIN: Final = -90.0

#: The recogniser's `no_speech_prob` (Pipecat's default): pieces are decoded at it
#: so the worker's transcribe of the turn can reuse them.
NO_SPEECH: Final = 0.4
#: As `pipeline._SILENT_CLIP_PEAK_ABS`: quieter than this holds no speech.
SILENT_PEAK_ABS: Final = 150

_ENABLED_ENV: Final = "THERAPY_STREAMING_STT"


def enabled() -> bool:
    return os.environ.get(_ENABLED_ENV) == "1"


def _window_db(samples: np.ndarray) -> np.ndarray:
    n = samples.size // _WINDOW
    if n == 0:
        return np.empty(0)
    windows = samples[: n * _WINDOW].astype(np.float64).reshape(n, _WINDOW)
    rms = np.sqrt((windows * windows).mean(axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-9) / 32768.0)


class Segmenter:
    """Causal pause cutter: a cut, once made, never depends on later audio."""

    def __init__(self) -> None:
        self._pause_windows = round(PAUSE_S * RATE / _WINDOW)
        self._min_windows = round(MIN_SEGMENT_S * RATE / _WINDOW)
        self._max_windows = round(MAX_SEGMENT_S * RATE / _WINDOW)
        self._lookback_windows = round(_FORCED_CUT_LOOKBACK_S * RATE / _WINDOW)
        self._pending = np.empty(0, dtype=np.int16)
        self._db: list[float] = []
        self._quiet: list[bool] = []
        self._floor: float | None = None
        self._quiet_run = 0
        self._cut_in_this_pause = False
        self._last_cut = 0  # in windows
        self.cuts: list[int] = []  # in samples

    def feed(self, pcm: bytes) -> list[int]:
        """Take the next audio; return the cuts (sample offsets) it closed."""
        samples = np.concatenate((self._pending, np.frombuffer(pcm, dtype=np.int16)))
        whole = samples.size - samples.size % _WINDOW
        self._pending = samples[whole:].copy()
        new: list[int] = []
        for db in _window_db(samples[:whole]):
            cut = self._step(float(db))
            if cut is not None:
                self._last_cut = cut
                self.cuts.append(cut * _WINDOW)
                new.append(cut * _WINDOW)
        return new

    def _step(self, db: float) -> int | None:
        floor = self._floor
        if floor is None or db < floor:
            floor = max(db, _FLOOR_DB_MIN)
        else:
            floor = min(db, floor + _FLOOR_RISE_DB)
        self._floor = floor
        threshold = min(max(floor + _QUIET_ABOVE_FLOOR_DB, _QUIET_DB_MIN), _QUIET_DB_MAX)
        quiet = db < threshold
        index = len(self._db)
        self._db.append(db)
        self._quiet.append(quiet)
        if quiet:
            self._quiet_run += 1
        else:
            self._quiet_run = 0
            self._cut_in_this_pause = False
        if self._quiet_run >= self._pause_windows and not self._cut_in_this_pause:
            self._cut_in_this_pause = True
            cut = index + 1 - self._pause_windows // 2
            if cut - self._last_cut >= self._min_windows and self._spoken(self._last_cut, cut):
                return cut
        if index + 1 - self._last_cut >= self._max_windows:
            start = max(self._last_cut + self._min_windows, index + 1 - self._lookback_windows)
            span = self._db[start : index + 1]
            quietest = min(range(len(span)), key=lambda i: (span[i], -i))
            return start + quietest
        return None

    def _spoken(self, start: int, end: int) -> bool:
        return not all(self._quiet[start:end])

    def plan(self, total_samples: int) -> list[tuple[int, int]]:
        """Segments of the whole fed span, once it is known to end at `total_samples`.

        A tail with no sound above the quiet line is dropped; a short spoken one
        joins the segment before it.
        """
        bounds = [0, *self.cuts]
        tail_start = bounds[-1]
        tail_windows = (total_samples - tail_start) // _WINDOW
        first_tail_window = tail_start // _WINDOW
        tail_spoken = self._spoken(first_tail_window, first_tail_window + tail_windows)
        segments = list(zip(bounds, bounds[1:], strict=False))
        if total_samples <= tail_start:
            return segments
        if len(bounds) > 1 and not tail_spoken:
            return segments
        if len(bounds) > 1 and total_samples - tail_start < MIN_SEGMENT_S * RATE:
            segments[-1] = (segments[-1][0], total_samples)
            return segments
        segments.append((tail_start, total_samples))
        return segments


def plan_segments(pcm: bytes) -> list[tuple[int, int]]:
    """The segments a finished span is decoded in, as (start, end) sample offsets."""
    segmenter = Segmenter()
    segmenter.feed(pcm)
    return segmenter.plan(len(pcm) // 2)


def _chunks(segments: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Consecutive segments joined into pieces of at most `MAX_SEGMENT_S`.

    A piece closes only when the next segment would not fit, so a piece once
    closed never changes as more speech arrives.
    """
    if not segments:
        return []
    pieces: list[tuple[int, int]] = []
    start = segments[0][0]
    for first, end in segments:
        if end - start > MAX_SEGMENT_S * RATE and first > start:
            pieces.append((start, first))
            start = first
    pieces.append((start, segments[-1][1]))
    return pieces


def plan_pieces(pcm: bytes) -> list[tuple[int, int]]:
    """What a finished span is decoded as: everything up to the last cut, then the tail.

    Up to the last cut is read in pieces of up to `MAX_SEGMENT_S`, each as
    one recording, so the words keep the context a whole-turn decode gives
    them. Only the tail after the last cut is read on its own.
    """
    segments = plan_segments(pcm)
    if len(segments) < 2:
        return segments
    return [*_chunks(segments[:-1]), segments[-1]]


def _locked_language(decode: DecodedUtterance) -> str | None:
    if decode.language and is_supported(decode.language) and decode.language_probability > 0.5:
        return decode.language
    return None


def silent(pcm: bytes) -> bool:
    samples = np.frombuffer(pcm, dtype=np.int16)
    return not samples.size or int(np.abs(samples.astype(np.int32)).max()) < SILENT_PEAK_ABS


_NOTHING_HEARD: Final = DecodedUtterance(
    text="", language=None, language_probability=0.0, segments=0, implausible=0,
    rejected=False, no_speech_threshold=NO_SPEECH, quality="empty",
)


def _joined(decoded: list[DecodedUtterance]) -> DecodedUtterance | None:
    """One utterance from its pieces, or None when the whole-turn decode must judge it."""
    if not decoded or any(d.rejected for d in decoded):
        return None
    speaking = next((d for d in decoded if d.text and d.language), None)
    first = speaking or decoded[0]
    language = next(
        (language for d in decoded if (language := _locked_language(d)) is not None),
        first.language,
    )
    probability = next(
        (d.language_probability for d in decoded if d.language == language),
        first.language_probability,
    )
    return replace(
        first,
        text=" ".join(d.text.strip() for d in decoded if d.text.strip()),
        language=language,
        language_probability=probability,
        segments=sum(d.segments for d in decoded),
        implausible=sum(d.implausible for d in decoded),
        quality=joined_transcript_quality([d.quality for d in decoded if d.text.strip()]),
    )


def read_stored_turn(
    stored: bytes, decode: Callable[[bytes, str | None], DecodedUtterance],
) -> DecodedUtterance | None:
    """A stored turn read piece by piece, or None when only a whole-turn decode will do.

    `decode` is asked for each piece in order; the first piece that names a
    supported language locks it for the rest. A piece too quiet to hold speech
    is heard as nothing, as `run_stt` hears a silent clip.
    """
    pieces = plan_pieces(stored)
    if len(pieces) < 2:
        return None
    decoded: list[DecodedUtterance] = []
    language: str | None = None
    for start, end in pieces:
        piece = stored[start * 2 : end * 2]
        result = _NOTHING_HEARD if silent(piece) else decode(piece, language)
        decoded.append(result)
        if language is None:
            language = _locked_language(result)
    return _joined(decoded)


class _ReceivedAudio:
    """The samples received, on the turn's timeline.

    A gap stays a gap: nothing is invented to fill it. Erased samples are gone.
    """

    def __init__(self) -> None:
        self._frames: list[tuple[int, bytes]] = []
        self._next = 0

    def add(self, first_sample: int, pcm: bytes) -> bool:
        """Keep a frame; False if it overlaps audio already on the timeline."""
        if len(pcm) % 2 or first_sample < self._next:
            return False
        self._frames.append((first_sample, pcm))
        self._next = first_sample + len(pcm) // 2
        return True

    def erase(self, first_sample: int, end_sample: int) -> None:
        self._frames = [
            (lo, pcm[(lo - first) * 2 : (hi - first) * 2])
            for first, pcm in self._frames
            for lo, hi in (
                (first, min(first + len(pcm) // 2, first_sample)),
                (max(first, end_sample), first + len(pcm) // 2),
            )
            if hi > lo
        ]
        self._next = max(self._next, end_sample)

    def archive(self, start: int = 0, end: int | None = None) -> bytes:
        """The present samples from `start` to `end`, in timeline order."""
        stop = self._next if end is None else end
        return b"".join(
            pcm[(max(first, start) - first) * 2 : (min(first + len(pcm) // 2, stop) - first) * 2]
            for first, pcm in self._frames
            if first < stop and first + len(pcm) // 2 > start
        )


#: Decodes one piece of a live turn: its bytes, the language it is locked to
#: (None to detect it) and its [first, end) span of the stored samples so far.
PieceDecoder = Callable[[bytes, str | None, tuple[int, int]], Awaitable[DecodedUtterance]]


class LiveSegmenter:
    """Sends a live turn's pieces to be decoded as each pause closes one."""

    def __init__(self, decode_piece: PieceDecoder, forget: Callable[[], Awaitable[None]]) -> None:
        self._decode_piece = decode_piece
        self._forget = forget
        self._sending: asyncio.Task[None] | None = None
        #: Pieces already sent, by (digest, language), and the first piece's answer.
        self._sent: dict[tuple[bytes, str | None], DecodedUtterance] = {}
        #: Pieces sent before the turn ended, and after (the latter should be none).
        self.sent_before_end = 0
        self.sent_after_end = 0
        self._ended = False

    async def run(self, stream: TurnAudioStream) -> None:
        try:
            await self._run(stream)
        finally:
            await self._stop_sending()

    async def _run(self, stream: TurnAudioStream) -> None:
        if stream.rate != RATE:
            return
        audio = _ReceivedAudio()
        segmenter = Segmenter()
        archived = bytearray()
        async for item in stream.events():
            if isinstance(item, PcmFrame):
                if not audio.add(item.first_sample, item.pcm):
                    await self._drop()
                    return
                archived += item.pcm
                if not segmenter.feed(item.pcm):
                    continue
            elif isinstance(item, SpanMark):
                if item.kind != "cancelled":
                    continue
                audio.erase(item.first_sample, item.end_sample)
                # Nothing derived from cancelled samples may be kept (docs/voice-stream-v2.md).
                await self._drop()
                archived = bytearray(audio.archive())
                segmenter = Segmenter()
                segmenter.feed(bytes(archived))
            elif isinstance(item, TurnEnded):
                self._ended = True
                if item.status != "accepted":
                    await self._drop()
                elif self._sending is not None:
                    # Pieces still on their way are the ones the worker's request will look for.
                    await asyncio.gather(self._sending, return_exceptions=True)
                return
            else:
                continue
            if segmenter.cuts:
                closed = _chunks(list(zip([0, *segmenter.cuts], segmenter.cuts, strict=False)))
                self._sending = asyncio.ensure_future(self._send(self._sending, bytes(archived), closed))

    async def _send(
        self, previous: asyncio.Task[None] | None, pcm: bytes, pieces: list[tuple[int, int]],
    ) -> None:
        if previous is not None:
            await asyncio.gather(previous, return_exceptions=True)
        language: str | None = None
        for start, end in pieces:
            piece = pcm[start * 2 : end * 2]
            if silent(piece):
                result = _NOTHING_HEARD
            else:
                key = (hashlib.sha256(piece).digest(), language)
                result = self._sent.get(key)
                if result is None:
                    if self._ended:
                        self.sent_after_end += 1
                    else:
                        self.sent_before_end += 1
                    result = await self._decode_piece(piece, language, (start, end))
                    self._sent[key] = result
            if language is None:
                language = _locked_language(result)

    async def _stop_sending(self) -> None:
        if self._sending is not None:
            self._sending.cancel()
            await asyncio.gather(self._sending, return_exceptions=True)
            self._sending = None

    async def _drop(self) -> None:
        """Forget every piece decoded so far, here and in the service."""
        await self._stop_sending()
        self._sent.clear()
        await self._forget()


async def _watch(stream: TurnAudioStream) -> None:
    from therapy.inference.client import InferenceUnavailable, inference_client

    # The service keeps a turn's pieces by conversation; the worker's request names
    # its own, so a stream that does not say its session cannot be reused.
    session_id = getattr(stream, "session_id", None)
    account_id = getattr(stream, "account_id", DEFAULT_ACCOUNT_ID)
    if isinstance(session_id, str) and isinstance(account_id, str):
        own_session(session_id, account_id=account_id)
    from therapy import extensions
    from therapy.extensions import InferenceRouteUnavailable
    from therapy.inference_routing import (
        local_speech_permitted,
        resolve_stt,
        voice_account_id,
    )
    from therapy.speech import scribe

    route = None
    allow_local = True
    policies = extensions.worker_policies()
    has_speech_policy = any(
        policy.resolve_stt is not None
        or policy.admit_speech_provider is not None
        or policy.is_route_current is not None
        for policy in policies
    )
    has_current = any(policy.is_route_current is not None for policy in policies)
    owner = await asyncio.to_thread(voice_account_id, account_id)

    fallback_stamp: str | None = None
    try:
        if any(policy.resolve_stt is not None for policy in policies):
            route = await asyncio.to_thread(resolve_stt, owner)
        if route is None or route.provider == "elevenlabs":
            if route is not None:
                allow_local = route.allow_local_fallback
            stt = scribe.for_route(route)
            if stt is not None and stt.available:
                await asyncio.to_thread(scribe.admit_route, owner, "live_stt", route, stt)
                return
    except InferenceRouteUnavailable as error:
        allow_local = allow_local and error.allow_local_fallback
        fallback_stamp = error.route_stamp
    route_stamp = (
        (
            route.route_stamp if route is not None
            else (fallback_stamp if fallback_stamp is not None else ("" if has_current else None))
        )
        if has_speech_policy
        else None
    )
    if route_stamp == "" and not has_current:
        route_stamp = None

    def _local_live_stt_allowed() -> bool:
        if not has_speech_policy:
            return True
        return local_speech_permitted(owner, "live_stt", route_stamp=route_stamp)

    if not allow_local or (has_speech_policy and not await asyncio.to_thread(_local_live_stt_allowed)):
        return
    client = inference_client()

    async def forget() -> None:
        await client.forget_turn(stream.turn_id)

    revoked_local = False

    async def decode_piece(pcm: bytes, language: str | None, span: tuple[int, int]) -> DecodedUtterance:
        nonlocal revoked_local
        if has_speech_policy and (revoked_local or not await asyncio.to_thread(_local_live_stt_allowed)):
            if not revoked_local:
                revoked_local = True
                await forget()
            raise InferenceUnavailable("not_admitted")
        if route_stamp is not None:
            return await client.transcribe(
                pcm, no_speech=NO_SPEECH, priority="live_stt", language=language,
                turn_id=stream.turn_id, turn_piece=span, route_stamp=route_stamp,
            )
        return await client.transcribe(
            pcm, no_speech=NO_SPEECH, priority="live_stt", language=language,
            turn_id=stream.turn_id, turn_piece=span,
        )

    with contextlib.suppress(InferenceUnavailable):
        await LiveSegmenter(decode_piece, forget).run(stream)


class IngestHub(Protocol):
    def subscribe(self, callback: Callable[[TurnAudioStream], None]) -> Callable[[], None]: ...


class WatcherHandle:
    """Callable unsubscribe handle that also tracks and joins active streaming STT tasks."""

    def __init__(
        self,
        unsubscribe: Callable[[], None],
        watching: set[asyncio.Task[None]],
    ) -> None:
        self._unsubscribe = unsubscribe
        self._watching = watching
        self._unsubscribed = False

    def __call__(self) -> None:
        if not self._unsubscribed:
            self._unsubscribed = True
            self._unsubscribe()

    @property
    def active_count(self) -> int:
        return sum(1 for task in self._watching if not task.done())

    async def drain(self, timeout: float | None = None) -> bool:
        """Wait for currently active streaming STT tasks to finish without cancelling them."""
        tasks = tuple(task for task in self._watching if not task.done())
        if not tasks:
            return True
        pending = asyncio.gather(*tasks, return_exceptions=True)
        if timeout is None:
            await pending
            return self.active_count == 0
        try:
            await asyncio.wait_for(asyncio.shield(pending), timeout=timeout)
        except TimeoutError:
            return False
        return self.active_count == 0

    async def close(self, timeout: float | None = None) -> bool:
        """Stop subscribing to new turns and wait for in-flight decoders to settle."""
        self()
        return await self.drain(timeout=timeout)


def attach(hub: IngestHub) -> WatcherHandle | None:
    """Decode every live turn on `hub` while it is spoken; None when streaming STT is off.

    Main process only, with the inference service: the pieces go to it, and the
    worker's transcribe of the turn reuses them there.
    """
    if not enabled() or not os.environ.get("THERAPY_INFERENCE_SOCKET"):
        return None
    watching: set[asyncio.Task[None]] = set()

    def on_turn(stream: TurnAudioStream) -> None:
        task = asyncio.ensure_future(_watch(stream))
        watching.add(task)
        task.add_done_callback(watching.discard)

    return WatcherHandle(hub.subscribe(on_turn), watching)
