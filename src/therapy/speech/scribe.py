"""ElevenLabs Scribe realtime speech-to-text, an overlay on the local recogniser.

`THERAPY_STT` selects it (`local`, the default, or `elevenlabs`). Scribe only
ever hears a copy of the 16 kHz mono PCM16 the local pipeline keeps: the
stored turn, its archive and the emotion model read the same bytes as before.
A clip quieter than `SILENT_PEAK_ABS` never opens a connection.

Scribe commits on its own once about 35 s are uncommitted, even with
`commit_strategy=manual`, and a session can hold many committed segments. Audio
is therefore committed in windows of at most 25 s, each ending at its quietest
100 ms past 18 s, and every segment of the session is kept. Once something is
transcribed, `commit_throttled` or `insufficient_audio_activity` only says a
window had nothing (left) to commit.

An extension can pause a refused credential and admit another for the same
route. Other failures rest Scribe for `COOLDOWN_S` before local fallback.
Too little audio activity in one clip falls back without resting Scribe.
Selecting `elevenlabs` with no usable API key refuses to start. The key is sent
only in the `xi-api-key` header. Failures carry a status or a reason name.
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
import math
import os
import time
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    suppress,
)
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Final, Literal, Protocol, cast
from urllib.parse import urlencode
from uuid import uuid4

import numpy as np

from therapy.extensions import (
    InferenceRouteUnavailable,
    SpeechProviderIdentity,
    SpeechSlot,
    STTRoute,
    STTUsageDisposition,
    STTUsageReport,
    STTUsageSlot,
)
from therapy.inference_routing import (
    default_credential_ref,
    extension_manages_cooldowns,
    has_stt_usage_recorder,
    report_speech_status,
    report_stt_usage,
    require_credential,
    require_route_current,
    require_speech_admission,
)
from therapy.observability import clock as timing
from therapy.observability.logging import emit_event
from therapy.perception.stt import TranscriptQuality, quality_of_parts
from therapy.speech import providers

SCRIBE_URL: Final = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
SCRIBE_MODEL: Final = "scribe_v3_live"
COOLDOWN_S: Final = providers.ELEVENLABS_COOLDOWN_S
RATE: Final = 16_000
#: 100 ms of 16 kHz PCM16.
CHUNK_BYTES: Final = 3_200
#: As `pipeline._SILENT_CLIP_PEAK_ABS`: quieter than this holds no speech.
SILENT_PEAK_ABS: Final = 150
CONNECT_TIMEOUT_S: Final = 5.0
#: From a commit to its committed transcript.
RESULT_TIMEOUT_S: Final = 10.0
#: The most audio one commit carries, well below the ~35 s at which Scribe commits on its own.
_WINDOW_BYTES: Final = 25 * RATE * 2
#: A window ends at its quietest 100 ms after this much audio.
_SPLIT_FROM_BYTES: Final = 18 * RATE * 2
#: The least audio a window leaves for the next, so no commit is a sliver Scribe throttles.
_TAIL_BYTES: Final = 3 * RATE * 2
#: When Scribe has committed on its own, the segment counted as our last commit's answer may be
#: one of its own, so the session is read until no segment has come for this long.
_QUIET_S: Final = 2.0
#: A failed session is not waited on to close.
_CLOSE_TIMEOUT_S: Final = 1.0
_MAX_DETACHED_CLOSES = 32
_DETACHED_CLOSE_TIMEOUT_S = 2.0
_DETACHED_CLOSES: dict[asyncio.AbstractEventLoop, set[asyncio.Task[None]]] = {}
_MAX_PENDING_USAGE_REPORTS = 64
_PENDING_USAGE_REPORTS: dict[asyncio.AbstractEventLoop, set[asyncio.Task[None]]] = {}
_LOGGER = logging.getLogger(__name__)

_DEFAULT_KEY_FILE: Final = "/run/secrets/elevenlabs-api-key"
#: Server messages that end a session (ElevenLabs realtime event reference).
_ERRORS: Final = frozenset({
    "error", "auth_error", "quota_exceeded", "transcriber_error", "input_error",
    "invalid_request", "commit_throttled", "unaccepted_terms", "rate_limited",
    "queue_overflow", "resource_exhausted", "session_time_limit_exceeded",
    "chunk_size_exceeded", "insufficient_audio_activity",
})
#: Said of one clip, not of the service.
_NOT_RESTING: Final = frozenset({"insufficient_audio_activity"})
#: Scribe's answers to a commit with nothing (left) to transcribe; it closes after `commit_throttled`.
_NOTHING_TO_COMMIT: Final = frozenset({"commit_throttled", "insufficient_audio_activity"})
_ISO_639_3: Final[Mapping[str, str]] = {
    "eng": "en", "spa": "es", "por": "pt", "deu": "de", "ger": "de", "fra": "fr",
    "fre": "fr", "ita": "it", "cat": "ca", "glg": "gl", "nld": "nl", "dut": "nl",
}


class ScribeError(Exception):
    """Scribe failed; `reason` is a status, a server message type or a class name."""

    def __init__(self, reason: str, status: int | None = None) -> None:
        super().__init__(f"scribe failed: {reason}")
        self.reason = reason
        self.status = status

    @property
    def credential_denied(self) -> bool:
        return self.status in (401, 402, 403, 429)


@dataclass(frozen=True)
class ScribeTranscript:
    text: str
    #: `en`, `es`, `pt` (or another ISO 639-1 code), None when undetected.
    language: str | None
    quality: TranscriptQuality = "unknown"
    #: Real language detection probability reported by Scribe when present, else None.
    language_probability: float | None = None


@dataclass(slots=True)
class ScribeAttempt:
    """Route identity and audio counters captured at `ScribeSTT.session()` initiation."""

    attempt_id: str
    provider: str
    model: str
    credential_ref: str
    route_id: str
    route_stamp: str
    sent_pcm_bytes: int = 0
    attempted_pcm_bytes: int = 0

    def usage_report(
        self,
        *,
        account_id: str,
        slot: STTUsageSlot,
        disposition: STTUsageDisposition,
        turn_id: str | None = None,
        session_id: str | None = None,
        redecode: bool = False,
    ) -> STTUsageReport | None:
        pcm_bytes = (
            self.sent_pcm_bytes
            if disposition in ("delivered", "discarded")
            else self.attempted_pcm_bytes
        )
        if pcm_bytes <= 0:
            return None
        return STTUsageReport(
            account_id=account_id,
            attempt_id=self.attempt_id,
            slot=slot,
            provider=self.provider,
            model=self.model,
            credential_ref=self.credential_ref,
            route_id=self.route_id,
            route_stamp=self.route_stamp,
            audio_seconds=pcm_bytes / (RATE * 2),
            disposition=disposition,
            turn_id=turn_id,
            session_id=session_id,
            redecode=redecode,
        )


def _language_probability(value: object) -> float | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    ):
        return float(value)
    return None


def _transcript_quality(text: str, words: object) -> TranscriptQuality:
    if not text:
        return "empty"
    if not isinstance(words, list):
        return "unknown"
    scores: list[float] = []
    spoken = 0
    incomplete = False
    for word in cast(list[object], words):
        if not isinstance(word, dict):
            incomplete = True
            continue
        fields = cast(dict[str, object], word)
        if fields.get("type") in ("spacing", "audio_event"):
            continue
        spoken += 1
        score = fields.get("logprob")
        if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score) and score <= 0:
            scores.append(score)
        else:
            incomplete = True
    if doubtful := sum(score < -0.9 for score in scores):
        # Half the words, not their average: one word scored -30 would sink any average.
        return "low" if 2 * doubtful >= spoken else "mixed"
    return "high" if scores and not incomplete else "unknown"


def silent(pcm: bytes) -> bool:
    samples = np.frombuffer(pcm, dtype=np.int16)
    return not samples.size or int(np.abs(samples.astype(np.int32)).max()) < SILENT_PEAK_ABS


def _quietest(pcm: bytes, start: int, end: int) -> int:
    """The middle of the quietest 100 ms of `pcm[start:end]`."""
    blocks = (end - start) // CHUNK_BYTES
    samples = np.frombuffer(pcm, dtype=np.int16, count=blocks * CHUNK_BYTES // 2, offset=start)
    energy = np.square(samples.astype(np.int64)).reshape(blocks, -1).sum(axis=1)
    return start + int(np.argmin(energy)) * CHUNK_BYTES + CHUNK_BYTES // 2


def _windows(pcm: bytes) -> list[bytes]:
    """`pcm` in windows of at most 25 s, the last at least 3 s, each ending at its quietest 100 ms past 18 s."""
    windows: list[bytes] = []
    while len(pcm) > _WINDOW_BYTES:
        cut = _quietest(pcm, _SPLIT_FROM_BYTES, min(_WINDOW_BYTES, len(pcm) - _TAIL_BYTES))
        windows.append(pcm[:cut])
        pcm = pcm[cut:]
    windows.append(pcm)
    return windows


def _joined(segments: list[ScribeTranscript]) -> ScribeTranscript:
    """The segments' words in order, in the language most of their text is in."""
    spoken = [segment for segment in segments if segment.text]
    weights: dict[str, int] = {}
    for segment in spoken:
        if segment.language is not None:
            weights[segment.language] = weights.get(segment.language, 0) + len(segment.text)
    language = (
        max(weights, key=weights.__getitem__) if weights
        else next((segment.language for segment in segments if segment.language is not None), None)
    )
    prob_sum = 0.0
    prob_weight = 0
    for segment in spoken:
        if segment.language == language and segment.language_probability is not None:
            weight = len(segment.text)
            prob_sum += segment.language_probability * weight
            prob_weight += weight
    language_probability = (prob_sum / prob_weight) if prob_weight else None
    return ScribeTranscript(
        " ".join(segment.text for segment in spoken), language,
        quality_of_parts([segment.quality for segment in spoken]), language_probability,
    )


def normalize_language(code: object) -> str | None:
    if not isinstance(code, str) or not code.strip():
        return None
    primary = code.strip().lower().replace("_", "-").split("-", 1)[0]
    if len(primary) == 2:
        return primary
    return _ISO_639_3.get(primary)


class _Socket(Protocol):
    async def send(self, message: str, /) -> None: ...

    async def recv(self) -> str | bytes: ...

    async def close(self) -> None: ...


type Connect = Callable[[str, dict[str, str]], AbstractAsyncContextManager[_Socket]]


def _websockets_connect(url: str, headers: dict[str, str]) -> AbstractAsyncContextManager[_Socket]:
    from websockets.asyncio.client import connect

    class NoRedirect(connect):
        def process_redirect(self, exc: Exception) -> Exception | str:
            return exc

    return NoRedirect(
        url, additional_headers=headers, open_timeout=None, close_timeout=_CLOSE_TIMEOUT_S,
        max_size=2**20, proxy=None,
    )


async def _detach_socket_close(ws_cm: AsyncExitStack) -> None:
    async def close() -> None:
        # A failed handshake cannot invalidate a completed transcript.
        with suppress(Exception):
            async with asyncio.timeout(_DETACHED_CLOSE_TIMEOUT_S):
                await ws_cm.aclose()

    loop = asyncio.get_running_loop()
    pending = _DETACHED_CLOSES.setdefault(loop, set())
    if len(pending) >= _MAX_DETACHED_CLOSES:
        await close()
        return

    def finished(task: asyncio.Task[None]) -> None:
        pending.discard(task)
        if not pending:
            del _DETACHED_CLOSES[loop]

    task = loop.create_task(close())
    pending.add(task)
    task.add_done_callback(finished)


async def drain_usage_reports(timeout: float = 2.0) -> bool:
    """Wait up to `timeout` seconds for pending STT usage reports without cancelling them."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while tasks := tuple(_PENDING_USAGE_REPORTS.get(loop, ())):
        remaining = deadline - loop.time()
        if remaining <= 0:
            _LOGGER.warning("stt usage drain timed out with %d pending report(s)", len(tasks))
            return False
        _, pending = await asyncio.wait(tasks, timeout=remaining)
        if pending:
            _LOGGER.warning("stt usage drain timed out with %d pending report(s)", len(pending))
            return False
    return True


async def _drain_socket_closes(timeout: float) -> None:
    if tasks := tuple(_DETACHED_CLOSES.get(asyncio.get_running_loop(), ())):
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


async def drain_detached_closes(timeout: float = 2.0) -> None:
    await asyncio.gather(
        _drain_socket_closes(timeout),
        drain_usage_reports(timeout=timeout),
    )


def enqueue_attempt_usage(
    attempt: ScribeAttempt | None,
    *,
    account_id: str,
    slot: STTUsageSlot,
    disposition: STTUsageDisposition,
    turn_id: str | None = None,
    session_id: str | None = None,
    redecode: bool = False,
) -> asyncio.Task[None] | None:
    """Schedule delivery of an attempt's usage receipt independently of caller cancellation."""
    if attempt is None or not has_stt_usage_recorder():
        return None
    report = attempt.usage_report(
        account_id=account_id,
        slot=slot,
        disposition=disposition,
        turn_id=turn_id,
        session_id=session_id,
        redecode=redecode,
    )
    if report is None:
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        report_stt_usage(report)
        return None
    pending = _PENDING_USAGE_REPORTS.setdefault(loop, set())
    if len(pending) >= _MAX_PENDING_USAGE_REPORTS:
        _LOGGER.warning("stt usage report dropped: pending usage reports full")
        return None

    async def deliver() -> None:
        with suppress(Exception):
            await asyncio.to_thread(report_stt_usage, report)

    def finished(task: asyncio.Task[None]) -> None:
        pending.discard(task)
        if not pending and _PENDING_USAGE_REPORTS.get(loop) is pending:
            del _PENDING_USAGE_REPORTS[loop]

    task = loop.create_task(deliver())
    pending.add(task)
    task.add_done_callback(finished)
    return task


async def report_attempt_usage(
    attempt: ScribeAttempt | None,
    *,
    account_id: str,
    slot: STTUsageSlot,
    disposition: STTUsageDisposition,
    turn_id: str | None = None,
    session_id: str | None = None,
    redecode: bool = False,
) -> None:
    """Enqueue an attempt's usage receipt and await completion without letting caller cancel drop it."""
    task = enqueue_attempt_usage(
        attempt,
        account_id=account_id,
        slot=slot,
        disposition=disposition,
        turn_id=turn_id,
        session_id=session_id,
        redecode=redecode,
    )
    if task is not None:
        await asyncio.shield(task)


def schedule_attempt_usage(
    attempt: ScribeAttempt | None,
    *,
    account_id: str,
    slot: STTUsageSlot,
    disposition: STTUsageDisposition,
    turn_id: str | None = None,
    session_id: str | None = None,
    redecode: bool = False,
) -> None:
    enqueue_attempt_usage(
        attempt,
        account_id=account_id,
        slot=slot,
        disposition=disposition,
        turn_id=turn_id,
        session_id=session_id,
        redecode=redecode,
    )


def _failure(exc: BaseException) -> ScribeError:
    from websockets.exceptions import ConnectionClosed, InvalidStatus

    if isinstance(exc, ScribeError):
        return exc
    if isinstance(exc, InvalidStatus):
        status = exc.response.status_code
        return ScribeError(f"HTTP {status}", status)
    if isinstance(exc, ConnectionClosed):
        return ScribeError("ws_closed")
    if isinstance(exc, TimeoutError):
        return ScribeError("timeout")
    return ScribeError(type(exc).__name__)


def _message(raw: str | bytes) -> dict[str, object]:
    try:
        message = cast(object, json.loads(raw))
    except ValueError:
        raise ScribeError("bad_message") from None
    if not isinstance(message, dict):
        raise ScribeError("bad_message")
    fields = cast(dict[str, object], message)
    kind = fields.get("message_type")
    if isinstance(kind, str) and kind in _ERRORS:
        raise ScribeError(kind, {"auth_error": 401, "quota_exceeded": 402, "rate_limited": 429}.get(kind))
    return fields


class ScribeSession:
    """One open Scribe stream: audio in, every committed segment kept until it closes.

    The socket is read for as long as the session is open, so partial
    transcripts never back up and a server error ends the next send. A segment
    arriving while a commit of ours waits answers it; one arriving otherwise is
    a commit Scribe made on its own.
    """

    def __init__(
        self, socket: _Socket, result_timeout_s: float, *, language: str | None,
        authorize_send: Callable[[bool], Awaitable[None]] | None = None,
        attempt: ScribeAttempt | None = None,
    ) -> None:
        self._socket = socket
        self._result_timeout_s = result_timeout_s
        self._authorize_send = authorize_send
        self.attempt = attempt or ScribeAttempt(
            attempt_id=uuid4().hex,
            provider="elevenlabs",
            model=SCRIBE_MODEL,
            credential_ref="",
            route_id="",
            route_stamp="",
        )
        #: A forced language: Scribe then sends no `committed_transcript_with_timestamps`.
        self._language = language
        self._segments: list[ScribeTranscript] = []
        #: A segment's two messages, which Scribe sends in either order.
        self._plain: deque[tuple[str, object, float | None]] = deque()
        self._timed: deque[tuple[str, str | None, object, float | None]] = deque()
        self._commits = 0
        self._answered = 0
        self._uncommitted = 0
        #: Live audio past 18 s of a window, held until the window's quietest 100 ms is known.
        self._held = bytearray()
        self._failure: ScribeError | None = None
        self._progress = asyncio.Event()
        self._ended = asyncio.Event()
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            while True:
                try:
                    message = _message(await self._socket.recv())
                except ScribeError as error:
                    if error.reason not in _NOTHING_TO_COMMIT or not self._nothing_to_commit():
                        raise
                    continue
                kind = message.get("message_type")
                if kind == "committed_transcript":
                    self._take_plain(
                        str(message.get("text") or ""),
                        message.get("words"),
                        _language_probability(message.get("language_probability")),
                    )
                elif kind == "committed_transcript_with_timestamps" and self._language is None:
                    self._take_timed(
                        str(message.get("text") or "").strip(),
                        normalize_language(message.get("language_code")),
                        message.get("words"),
                        _language_probability(message.get("language_probability")),
                    )
        except Exception as exc:  # noqa: BLE001 - reported to the next send or result
            self._failure = _failure(exc)
        finally:
            self._flush()
            self._ended.set()
            self._notify()

    def _notify(self) -> None:
        progress, self._progress = self._progress, asyncio.Event()
        progress.set()

    def _complete(self, segment: ScribeTranscript) -> None:
        self._segments.append(segment)
        if self._answered < self._commits:
            self._answered += 1
        self._notify()

    def _take_plain(
        self, text: str, words: object = None, language_probability: float | None = None,
    ) -> None:
        stripped = text.strip()
        if self._language is not None:
            self._complete(ScribeTranscript(
                stripped, normalize_language(self._language), _transcript_quality(stripped, words),
            ))
        elif self._timed:
            timed_text, language, timed_words, timed_probability = self._timed.popleft()
            final = stripped or timed_text
            probability = timed_probability if timed_probability is not None else language_probability
            self._complete(ScribeTranscript(
                final, language, _transcript_quality(final, timed_words), probability,
            ))
        else:
            self._plain.append((text, words, language_probability))

    def _take_timed(
        self,
        timed_text: str,
        language: str | None,
        words: object,
        language_probability: float | None = None,
    ) -> None:
        if self._plain:
            plain_text, _, plain_probability = self._plain.popleft()
            final = plain_text.strip() or timed_text
            probability = language_probability if language_probability is not None else plain_probability
            self._complete(ScribeTranscript(
                final, language, _transcript_quality(final, words), probability,
            ))
        else:
            self._timed.append((timed_text, language, words, language_probability))

    def _flush(self) -> None:
        """A segment's message whose other half never came is a segment on its own."""
        while self._plain:
            plain_text, words, language_probability = self._plain.popleft()
            stripped = plain_text.strip()
            self._complete(ScribeTranscript(
                stripped, None, _transcript_quality(stripped, words), language_probability,
            ))
        while self._timed:
            timed_text, language, words, language_probability = self._timed.popleft()
            self._complete(ScribeTranscript(
                timed_text, language, _transcript_quality(timed_text, words), language_probability,
            ))

    def _nothing_to_commit(self) -> bool:
        """Scribe had nothing (more) to commit: once it has transcribed something, that answers a commit of ours.

        `commit_throttled` follows a commit Scribe made on its own just before
        ours; `insufficient_audio_activity` a window of noise after speech.
        With nothing transcribed yet either is a failure.
        """
        self._flush()
        if not self._commits or not self._segments:
            return False
        self._answered = min(self._commits, self._answered + 1)
        self._notify()
        return True

    def _raise_failure(self) -> None:
        if self._failure is not None:
            raise self._failure

    async def close(self) -> None:
        self._reader.cancel()
        # Consume the reader's cancellation but propagate cancellation of the caller.
        await asyncio.gather(self._reader, return_exceptions=True)
        if not self._reader.cancelled():
            self._reader.result()

    async def send(self, pcm: bytes, *, commit: bool = False) -> None:
        self._raise_failure()
        if self._authorize_send is not None:
            await self._authorize_send(commit)
            self._raise_failure()
        if commit:
            self._commits += 1
        self._uncommitted = 0 if commit else self._uncommitted + len(pcm)
        self.attempt.attempted_pcm_bytes += len(pcm)
        async with asyncio.timeout(self._result_timeout_s):
            await self._socket.send(json.dumps({
                "message_type": "input_audio_chunk",
                "audio_base_64": base64.b64encode(pcm).decode("ascii"),
                "commit": commit,
                "sample_rate": RATE,
            }))
        self.attempt.sent_pcm_bytes += len(pcm)

    async def stream(self, pcm: bytes, *, commit: bool = False) -> None:
        """`pcm` in 100 ms chunks, the last committing when `commit`."""
        chunks = [pcm[at : at + CHUNK_BYTES] for at in range(0, len(pcm), CHUNK_BYTES)]
        for index, chunk in enumerate(chunks):
            if index:
                # A writable socket can send an entire window without yielding to the denial/commit reader.
                await asyncio.sleep(0)
            await self.send(chunk, commit=commit and index == len(chunks) - 1)

    async def hear(self, pcm: bytes) -> None:
        """Live audio, sent as it comes until 18 s of a window and committed at its quietest 100 ms by 22 s.

        The audio past 18 s is held until the window reaches 25 s, then sent up
        to the cut with a commit; the rest opens the next window.
        """
        self._raise_failure()
        if not self._held:
            now = pcm[: max(0, _SPLIT_FROM_BYTES - self._uncommitted)]
            await self.stream(now)
            pcm = pcm[len(now) :]
        self._held += pcm
        if self._uncommitted + len(self._held) < _WINDOW_BYTES:
            return
        held = bytes(self._held)
        self._held.clear()
        cut = _quietest(held, 0, _WINDOW_BYTES - _TAIL_BYTES - self._uncommitted)
        await self.stream(held[:cut], commit=True)
        await self.hear(held[cut:])

    async def finish(self) -> ScribeTranscript:
        """Sends what `hear` holds, commits the rest and returns the whole transcript."""
        held = bytes(self._held)
        self._held.clear()
        await self.stream(held)
        await self.send(b"", commit=True)
        return await self.result()

    async def settled(self) -> None:
        """Waits, for at most the result timeout, until Scribe has answered every commit sent."""
        async with asyncio.timeout(self._result_timeout_s):
            while self._answered < self._commits and not self._ended.is_set():
                await self._progress.wait()
        if self._answered < self._commits:
            self._raise_failure()
            raise ScribeError("ws_closed")

    async def _quiet(self) -> None:
        """Waits until Scribe has committed nothing for `_QUIET_S`, for at most the result timeout."""
        with suppress(TimeoutError):
            async with asyncio.timeout(self._result_timeout_s):
                while not self._ended.is_set():
                    async with asyncio.timeout(_QUIET_S):
                        await self._progress.wait()

    async def result(self) -> ScribeTranscript:
        """Every committed segment joined, in the forced language or the one most of the words are in."""
        await self.settled()
        if len(self._segments) > self._commits:
            await self._quiet()
        if self._failure is not None and self._failure.credential_denied:
            raise self._failure
        if not self._segments:
            self._raise_failure()
            raise ScribeError("ws_closed")
        return _joined(self._segments)


def _batch_ms(start: float, end: float, total: float | None = 0.0) -> float | None:
    elapsed = timing.measure_between(start, end)
    if elapsed is None:
        timing.record_clock_refusal()
        return None
    return total + elapsed * 1000 if total is not None else None


class ScribeSTT:
    """Scribe behind a 60 s circuit breaker; every failure raises `ScribeError`."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = SCRIBE_MODEL,
        url: str = SCRIBE_URL,
        connect: Connect = _websockets_connect,
        connect_timeout_s: float = CONNECT_TIMEOUT_S,
        result_timeout_s: float = RESULT_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        zero_retention_params: Mapping[str, str | bool] | None = None,
        credential_ref: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._url = url
        self._connect = connect
        self._connect_timeout_s = connect_timeout_s
        self._result_timeout_s = result_timeout_s
        self._clock = clock
        self._zero_retention_params = dict(zero_retention_params or {})
        self._credential_ref = credential_ref
        self._resting_until = float("-inf")

    def __repr__(self) -> str:
        return f"ScribeSTT(model={self._model!r})"

    @property
    def name(self) -> str:
        return "elevenlabs"

    @property
    def model(self) -> str:
        return self._model

    def identity(self, slot: SpeechSlot, route: STTRoute | None) -> SpeechProviderIdentity:
        return SpeechProviderIdentity(
            slot, self._url, self._model, route.retention_policy if route else None,
            route.credential_ref if route else default_credential_ref("stt"),
            route.credential_generation if route else "",
            zero_retention_enforced=providers.disables_retention(self._zero_retention_params),
        )

    @property
    def available(self) -> bool:
        return self._clock() >= self._resting_until

    @property
    def uses_network(self) -> bool:
        return self._connect is _websockets_connect

    def with_route(self, route: STTRoute) -> ScribeSTT:
        if not route.api_key:
            raise InferenceRouteUnavailable("credential_unavailable")
        return ScribeSTT(
            route.api_key,
            model=route.model or SCRIBE_MODEL,
            url=self._url,
            connect=self._connect,
            zero_retention_params=route.zero_retention_params,
            credential_ref=route.credential_ref,
        )

    def trip(self) -> None:
        self._resting_until = self._clock() + COOLDOWN_S

    def _session_url(self, language: str | None) -> str:
        query: dict[str, str] = {
            **{key: str(value).lower() if isinstance(value, bool) else value
               for key, value in self._zero_retention_params.items()},
            "model_id": self._model,
            "audio_format": f"pcm_{RATE}",
            "commit_strategy": "manual",
        }
        if language:
            query["language_code"] = _language_code(language)
        else:
            query["include_language_detection"] = "true"
            query["include_timestamps"] = "true"
        return f"{self._url}?{urlencode(query)}"

    @asynccontextmanager
    async def session(
        self, language: str | None = None, *,
        authorize_send: Callable[[bool], Awaitable[None]] | None = None,
        detach_close: bool = False,
        attempt_id: str | None = None,
        route: STTRoute | None = None,
        on_attempt: Callable[[ScribeAttempt], None] | None = None,
    ) -> AsyncGenerator[ScribeSession]:
        """A started session; raises `ScribeError` (and rests Scribe) on any failure."""
        if route is not None:
            credential_ref = route.credential_ref or ""
        else:
            credential_ref = self._credential_ref or default_credential_ref("stt") or ""
        attempt = ScribeAttempt(
            attempt_id=attempt_id or uuid4().hex,
            provider=self.name,
            model=self._model,
            credential_ref=credential_ref,
            route_id=route.route_id if route is not None else "",
            route_stamp=route.route_stamp if route is not None else "",
        )
        if on_attempt is not None:
            on_attempt(attempt)
        failure: ScribeError | None = None
        socket_close: AsyncExitStack | None = None
        try:
            async with AsyncExitStack() as stack:
                async with asyncio.timeout(self._connect_timeout_s):
                    socket = await stack.enter_async_context(
                        self._connect(self._session_url(language), {"xi-api-key": self._api_key})
                    )
                    started = _message(await socket.recv())
                if started.get("message_type") != "session_started":
                    raise ScribeError("no_session")
                session = ScribeSession(
                    socket, self._result_timeout_s, language=_language_code(language) if language else None,
                    authorize_send=authorize_send,
                    attempt=attempt,
                )
                try:
                    yield session
                finally:
                    await session.close()
                if detach_close:
                    socket_close = stack.pop_all()
        except InferenceRouteUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - every failure falls back
            failure = _failure(exc)
        if failure is not None:
            if failure.reason not in _NOT_RESTING and not (
                failure.credential_denied
                and self._credential_ref is not None
                and extension_manages_cooldowns()
            ):
                self.trip()
            raise failure from None
        if socket_close is not None:
            await _detach_socket_close(socket_close)

    async def transcribe(
        self,
        pcm: bytes,
        language: str | None = None,
        *,
        authorize_send: Callable[[bool], Awaitable[None]] | None = None,
        turn_id: str | None = None,
        attempt_id: str | None = None,
        route: STTRoute | None = None,
        on_attempt: Callable[[ScribeAttempt], None] | None = None,
    ) -> ScribeTranscript:
        """A whole recording in windows of at most 25 s, each sent in 100 ms chunks and committed on its last.

        Each window's commit is answered before the next is sent. A silent
        recording is heard as nothing without opening a connection, and a
        silent window is not sent.
        """
        if silent(pcm):
            return ScribeTranscript("", None, "empty")
        attempt_id = attempt_id or uuid4().hex
        pieces = 0
        session = None
        auth_checks = 0
        auth_ms: float | None = 0.0
        wait_ms: float | None = 0.0

        async def authorize(commit: bool) -> None:
            nonlocal auth_checks, auth_ms
            assert authorize_send is not None
            auth_checks += 1
            started = self._clock()
            try:
                await authorize_send(commit)
            finally:
                auth_ms = _batch_ms(started, self._clock(), auth_ms)

        async def wait_for_commit(session: ScribeSession) -> None:
            nonlocal wait_ms
            sent = self._clock()
            try:
                await session.settled()
            finally:
                wait_ms = _batch_ms(sent, self._clock(), wait_ms)

        # A connection is usable only after session_started. Exit also joins the reader.
        opened = closing = None
        started = self._clock()
        outcome = "failed"
        try:
            async with self.session(
                language, authorize_send=authorize if authorize_send is not None else None,
                detach_close=True,
                attempt_id=attempt_id,
                route=route,
                on_attempt=on_attempt,
            ) as session:
                opened = self._clock()
                try:
                    for window in _windows(pcm):
                        if not silent(window):
                            await session.stream(window, commit=True)
                            pieces += 1
                            await wait_for_commit(session)
                    result = await session.result()
                finally:
                    closing = self._clock()
            outcome = "success"
            return result
        finally:
            ended = self._clock()
            emit_event(
                "voice.scribe_timing", component="voice", operation="batch_stt", outcome=outcome,
                turn_id=turn_id, duration_ms=_batch_ms(started, ended),
                attempt_id=attempt_id, piece_count=pieces,
                pcm_bytes=session.attempt.sent_pcm_bytes if session is not None else 0,
                ws_connect_ms=_batch_ms(started, opened if opened is not None else ended),
                auth_checks_ms=auth_ms, auth_checks_count=auth_checks, commit_wait_ms=wait_ms,
                ws_close_ms=_batch_ms(closing, ended) if closing is not None else None,
            )


def _language_code(language: str) -> str:
    return language.split("-", 1)[0].lower()


def _key_file(path: str, variable: str) -> str:
    try:
        key = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        raise ValueError(f"{variable} cannot be read") from None
    if not key:
        raise ValueError(f"{variable} is empty")
    return key


def _scribe_key(environ: Mapping[str, str]) -> str:
    for variable in ("THERAPY_ELEVENLABS_STT_API_KEY_FILE", "THERAPY_ELEVENLABS_API_KEY_FILE"):
        if path := environ.get(variable, "").strip():
            return _key_file(path, variable)
    if Path(_DEFAULT_KEY_FILE).is_file():
        return _key_file(_DEFAULT_KEY_FILE, _DEFAULT_KEY_FILE)
    key = environ.get("ELEVENLABS_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "THERAPY_STT=elevenlabs needs THERAPY_ELEVENLABS_STT_API_KEY_FILE, "
            f"THERAPY_ELEVENLABS_API_KEY_FILE, {_DEFAULT_KEY_FILE} or ELEVENLABS_API_KEY"
        )
    return key


_BACKENDS: Final = ("local", "elevenlabs")


def stt_from_environment(environ: Mapping[str, str] | None = None) -> ScribeSTT | None:
    """Scribe when `THERAPY_STT=elevenlabs`, None for the local recogniser alone.

    Raises ValueError on a bad configuration.
    """
    environ = os.environ if environ is None else environ
    name = environ.get("THERAPY_STT", "").strip().lower() or "local"
    if name == "local":
        return None
    if name == "elevenlabs":
        return ScribeSTT(
            _scribe_key(environ),
            model=environ.get("THERAPY_ELEVENLABS_STT_MODEL", "").strip() or SCRIBE_MODEL,
            credential_ref=environ.get("THERAPY_ELEVENLABS_STT_CREDENTIAL_REF") or None,
        )
    raise ValueError(f"THERAPY_STT must be one of {', '.join(_BACKENDS)}, not {name!r}")


_configured: ScribeSTT | None = None
_resolved = False


def configured() -> ScribeSTT | None:
    """This process's Scribe, built once from the environment."""
    global _configured, _resolved
    if not _resolved:
        _configured = stt_from_environment()
        _resolved = True
    return _configured


_ROUTE_CACHE_SALT = os.urandom(32)
_routed_stt: OrderedDict[tuple[str, str, str, str, tuple[tuple[str, str | bool], ...]], ScribeSTT] = OrderedDict()
_routed_stt_lock = Lock()


def for_route(route: STTRoute | None, default: ScribeSTT | None = None) -> ScribeSTT | None:
    if route is None:
        try:
            return default if default is not None else configured()
        except ValueError as error:
            raise InferenceRouteUnavailable("credential_unavailable") from error
    if route.provider == "local":
        return None
    if not route.api_key:
        raise InferenceRouteUnavailable("credential_unavailable")
    model = route.model or SCRIBE_MODEL
    if default is not None and not default.uses_network:
        return default.with_route(route)
    if not route.credential_ref and not route.route_id:
        return ScribeSTT(
            route.api_key, model=model, zero_retention_params=route.zero_retention_params,
            credential_ref=route.credential_ref,
        )
    key_tag = (
        route.credential_generation
        or hmac.digest(_ROUTE_CACHE_SALT, route.api_key.encode("utf-8"), "sha256").hex()
    )
    key = (
        route.credential_ref or "", key_tag, route.route_id, model,
        tuple(sorted((route.zero_retention_params or {}).items())),
    )
    with _routed_stt_lock:
        stt = _routed_stt.pop(key, None)
        if stt is None:
            stt = ScribeSTT(
                route.api_key, model=model, zero_retention_params=route.zero_retention_params,
                credential_ref=route.credential_ref,
            )
        _routed_stt[key] = stt
        if len(_routed_stt) > 16:
            _routed_stt.popitem(last=False)
        return stt


def check_route_current(account_id: str, slot: SpeechSlot, route: STTRoute | None, stt: ScribeSTT) -> None:
    identity = stt.identity(slot, route)
    require_credential("stt", identity.credential_ref, identity.credential_generation)
    require_speech_admission(account_id, identity)
    require_route_current(account_id, slot, route.route_stamp if route is not None else "")


def admit_route(account_id: str, slot: SpeechSlot, route: STTRoute | None, stt: ScribeSTT) -> None:
    check_route_current(account_id, slot, route, stt)


def report_route_failure(route: STTRoute | None, failure: ScribeError) -> None:
    report_speech_status(
        "stt", route.credential_ref if route else default_credential_ref("stt"),
        route.credential_generation if route else "", failure.status,
    )


def retry_route(
    account: str | None, slot: Literal["live_stt", "batch_stt"], route: STTRoute | None,
    failure: ScribeError | InferenceRouteUnavailable, tried: set[str],
) -> STTRoute | None:
    """Record a denial before consulting the pool. Never retry a revoked route."""
    if isinstance(failure, ScribeError):
        report_route_failure(route, failure)
        if not failure.credential_denied:
            return None
    elif failure.reason != "credential_unavailable":
        return None
    if account is None or route is None or not route.credential_pool or not route.credential_ref:
        return None
    from therapy.inference_routing import alternate_stt_route

    tried.add(route.credential_ref)
    alternate = alternate_stt_route(account, route, slot)
    if alternate is None or not alternate.credential_ref or alternate.credential_ref in tried:
        return None
    return alternate
