"""Asynchronous client for the local speech inference service."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine
from pathlib import Path
from typing import Final, Literal, cast

import numpy as np
from numpy.typing import NDArray

from therapy.inference.decode_progress import decode_request_budget_s
from therapy.inference.protocol import (
    DECODE_ADMISSION_EXPIRED,
    MAX_SCHEDULE_MS,
    Frame,
    JobState,
    ProtocolError,
    read_frame,
    write_frame,
)
from therapy.inference.types import DecodedUtterance
from therapy.perception.stt import TranscriptQuality
from therapy.voice.fence import session_owner

type SynthesisBatch = tuple[NDArray[np.float32], int]
type _StreamItem = SynthesisBatch | InferenceUnavailable | None
type _StreamState = Literal["idle", "streaming", "cancelling", "released"]

#: Failures of the service as a whole, not of the request: it hung (`wedged`),
#: its socket was lost or never reached, or its models are not loaded. What
#: failed this way is asked again once a `hello` answers warm (D6).
OUTAGE_KINDS: Final = frozenset({"wedged", "socket", "connect", "unavailable"})
#: Only positive evidence that the request never entered a model refunds a claim.
UNDISPATCHED_KINDS: Final = frozenset({"connect", "unavailable", DECODE_ADMISSION_EXPIRED})
#: How often a caller waiting out an outage asks the service whether it is back.
_WARM_POLL_S: Final = 0.25
_TRANSCRIPT_CONTROL_TIMEOUT_S: Final = 0.5


def configured_deadline_s() -> float:
    """The deadline each request to the inference service is given, as this process is
    configured (`THERAPY_INFERENCE_DEADLINE_S`, 120 s unless set)."""
    return float(os.environ.get("THERAPY_INFERENCE_DEADLINE_S", "120"))


def warm_timeout_s() -> float:
    """How long the service is given to answer warm, as this process is configured
    (`THERAPY_INFERENCE_WARM_TIMEOUT_S`, 180 s unless set): a worker's start waits
    that long for it, and so does work an outage of it deferred."""
    return float(os.environ.get("THERAPY_INFERENCE_WARM_TIMEOUT_S", "180"))


def _schedule_ms(seconds: float) -> float:
    """An age or runway, as the protocol carries it: milliseconds within its bound."""
    return min(max(0.0, seconds * 1000.0), float(MAX_SCHEDULE_MS))


def owner_fields() -> dict[str, object]:
    """Whose conversation a request serves, as the calling task names it."""
    owner = session_owner()
    if owner.session_id is None:
        return {"account_id": owner.account_id}
    return {"account_id": owner.account_id, "session_id": owner.session_id}


class InferenceUnavailable(RuntimeError):
    """The inference service could not complete a request safely."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        super().__init__(kind)

    @property
    def outage(self) -> bool:
        """Whether the service failed, rather than this request (`OUTAGE_KINDS`)."""
        return self.kind in OUTAGE_KINDS

    @property
    def recoverable_decode(self) -> bool:
        """Whether durable audio can be retried under its existing recovery limits."""
        return self.outage or self.kind in {DECODE_ADMISSION_EXPIRED, "deadline", "decode"}

    @property
    def decode_failure_evidence(self) -> Literal["not_dispatched", "result_unknown"] | None:
        """Distinguish refusal before entry from execution without a usable result."""
        if self.kind == DECODE_ADMISSION_EXPIRED:
            return "not_dispatched"
        if self.kind in {"deadline", "decode"}:
            return "result_unknown"
        return None


class SynthesisStream:
    """One synthesis request, iterated batch by batch as the service makes them.

    The request is sent on the first ``__anext__``. Giving up on it — caller
    cancellation, an exceeded deadline, or ``aclose`` before the end — sends
    ``cancel``. ``released`` says whether the service may still be executing a
    batch for it: false from the request until its terminal frame, or until the
    service confirms a cancelled request held nothing. A cancel the service never
    answers is given up after the deadline (``abandoned``); its batch may still be
    executing there, so it stays unreleased and no ``let_go`` ever completes.
    While it streams, ``phase`` is what the service last said of it — queued,
    held by a scheduling rule, or running — and every report, the service's
    heartbeat repeats included, reaches each phase callback; a report is
    progress, never a batch.
    ``due_in`` says, before the request is sent, when its first audio is due.
    Once ``expedite`` says the reply's words are on screen, the service is told
    so (``expedite`` sends it for a request already sent; one not yet sent says
    it in its request, as ``shown_ms_ago``), and serves the rest of it first.
    Not safe to close from another task while one is iterating.
    """

    def __init__(
        self,
        *,
        deadline_s: float,
        start: Callable[[], Awaitable[None]],
        cancel: Callable[[], None],
        expedite: Callable[[float], None] | None = None,
    ) -> None:
        self._deadline_s = deadline_s
        self._start = start
        self._cancel = cancel
        self._expedite = expedite
        #: Since when the reply's words show (monotonic), the earliest said.
        self._shown_at: float | None = None
        #: When the request's first audio is due after it is sent, if said.
        self._due_in_ms: float | None = None
        self._state: _StreamState = "idle"
        self._items: asyncio.Queue[_StreamItem] = asyncio.Queue()
        self._exhausted = False
        self._next_sequence = 0
        self._deadline_at = 0.0
        self._settled = asyncio.Event()
        self._expiry: asyncio.TimerHandle | None = None
        self._release_callbacks: list[Callable[[], None]] = []
        self._abandoned = False
        self._let_go_waiters: list[asyncio.Future[None]] = []
        self._phase: JobState | None = None
        self._phase_callbacks: list[Callable[[JobState], None]] = []

    @property
    def released(self) -> bool:
        """Whether no batch of this request can still be executing remotely."""
        return self._state in ("idle", "released") and not self._abandoned

    @property
    def abandoned(self) -> bool:
        """Whether this client gave up on a cancel the service never answered."""
        return self._abandoned

    @property
    def phase(self) -> JobState | None:
        """What the service last said of this request; None before it says."""
        return self._phase

    @property
    def due_in_ms(self) -> float | None:
        """When the request's first audio is due after it is sent, if ``due_in`` said."""
        return self._due_in_ms

    def due_in(self, milliseconds: float) -> None:
        """Say when the reply's first audio is due, before the request is sent (D2).

        Zero for a reply's first request; the audio already playing ahead of it
        for a later one.
        """
        if self._state != "idle":
            raise RuntimeError("a request's due time is said before it is sent")
        self._due_in_ms = _schedule_ms(milliseconds / 1000.0)

    @property
    def shown_ms_ago(self) -> float | None:
        """How long the reply's words have shown, if ``expedite`` said they do."""
        if self._shown_at is None:
            return None
        return _schedule_ms(time.monotonic() - self._shown_at)

    def expedite(self, *, shown_at: float) -> None:
        """The reply's words are on screen since ``shown_at`` (monotonic).

        A request already sent and not finished is expedited now, once; one not
        yet sent carries it in its request.
        """
        if self._shown_at is not None:
            return
        self._shown_at = shown_at
        if self._state == "streaming" and self._expedite is not None:
            shown_ms_ago = self.shown_ms_ago
            if shown_ms_ago is not None:
                self._expedite(shown_ms_ago)

    def add_phase_callback(self, callback: Callable[[JobState], None]) -> None:
        """Call ``callback`` with each phase the service reports while streaming."""
        self._phase_callbacks.append(callback)

    def add_release_callback(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` once, when the request stops holding remote work."""
        self._release_callbacks.append(callback)

    def let_go(self) -> asyncio.Future[None]:
        """A future of the caller's own, done once the service has let this request go.

        Its terminal frame, a released acknowledgement, or the connection's loss
        say so; this client giving up on an unanswered cancel does not, so the
        future then never completes. Cancelling it concerns only its caller.
        """
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        if self._state == "released":
            if not self._abandoned:
                waiter.set_result(None)
        else:
            self._let_go_waiters.append(waiter)
        return waiter

    def __aiter__(self) -> SynthesisStream:
        return self

    async def __anext__(self) -> SynthesisBatch:
        if self._exhausted:
            raise StopAsyncIteration
        if self._state == "idle":
            self._state = "streaming"
            self._deadline_at = time.monotonic() + self._deadline_s
            try:
                await self._start()
            except InferenceUnavailable:
                self._exhausted = True
                self._release()
                raise
            except asyncio.CancelledError:
                self._give_up()
                raise
        try:
            remaining = self._deadline_at - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError
            item = await asyncio.wait_for(self._items.get(), remaining)
        except TimeoutError as exc:
            self._give_up()
            raise InferenceUnavailable("deadline") from exc
        except asyncio.CancelledError:
            # The caller gave up: tell the service, or batches nobody listens to
            # keep the one synthesis lane from the next reply.
            self._give_up()
            raise
        if isinstance(item, tuple):
            return item
        self._exhausted = True
        if item is None:
            raise StopAsyncIteration
        raise item

    async def aclose(self) -> None:
        """Stop iterating; cancels the request when it has not finished."""
        if self._state == "idle":
            self._exhausted = True
            self._release()
            return
        self._give_up()

    async def settle(self, timeout_s: float) -> bool:
        """Wait for a cancelled request's acknowledgement; return ``released``."""
        if self._state == "cancelling":
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._settled.wait(), timeout_s)
        return self.released

    def deliver(self, message: Frame | InferenceUnavailable) -> None:
        """Apply one response, or the connection's loss, to this request."""
        if self._state in ("idle", "released"):
            return
        if isinstance(message, InferenceUnavailable):
            self._end(message)
            return
        message_type = message.header["type"]
        if message_type == "audio":
            if self._state != "streaming":
                return
            if message.header["seq"] != self._next_sequence:
                self._items.put_nowait(InferenceUnavailable("sequence"))
                self._request_cancel()
                return
            self._next_sequence += 1
            samples = np.frombuffer(message.payload, dtype="<f4").astype(np.float32)
            self._items.put_nowait((samples, cast(int, message.header["sample_rate"])))
        elif message_type == "state":
            if self._state == "streaming":
                self._note_phase(cast(JobState, message.header["state"]))
        elif message_type == "done":
            self._end(None)
        elif message_type == "error":
            kind = message.header["kind"]
            self._end(InferenceUnavailable(str(kind)))
        elif message_type == "cancelled" and self._state == "cancelling":
            if message.header["released"] is True:
                self._release()
            else:
                self._settled.set()

    def _note_phase(self, phase: JobState) -> None:
        self._phase = phase
        for callback in tuple(self._phase_callbacks):
            callback(phase)

    def _give_up(self) -> None:
        self._exhausted = True
        self._request_cancel()

    def _request_cancel(self) -> None:
        if self._state != "streaming":
            return
        self._state = "cancelling"
        # Bounded: a service that never answers must not pin this request.
        self._expiry = asyncio.get_running_loop().call_later(
            self._deadline_s, self._abandon
        )
        self._cancel()

    def _abandon(self) -> None:
        """Stop waiting on an unanswered cancel; its batch may still be running."""
        self._abandoned = True
        self._release()

    def _end(self, outcome: InferenceUnavailable | None) -> None:
        if self._state == "streaming":
            self._items.put_nowait(outcome)
        self._release()

    def _release(self) -> None:
        if self._state == "released":
            return
        self._state = "released"
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        self._settled.set()
        waiters, self._let_go_waiters = self._let_go_waiters, []
        if not self._abandoned:
            for waiter in waiters:
                if not waiter.done():
                    waiter.set_result(None)
        callbacks, self._release_callbacks = self._release_callbacks, []
        for callback in callbacks:
            callback()


class InferenceClient:
    """Multiplex requests over one lazily connected Unix-domain socket."""

    def __init__(self, socket_path: str | Path, *, deadline_s: float = 120.0) -> None:
        if deadline_s <= 0.0 or deadline_s > 300.0:
            raise ValueError("deadline_s must be positive and at most 300 seconds")
        self._socket_path = str(socket_path)
        self._deadline_s = deadline_s
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._connect_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._hello_lock = asyncio.Lock()
        #: The one `hello` awaiting its answer, by the id it asked under.
        self._hello_waiter: tuple[str, asyncio.Future[Frame]] | None = None
        self._hellos_asked = 0
        self._pending: dict[str, asyncio.Future[Frame]] = {}
        self._streams: dict[str, SynthesisStream] = {}
        self._cancels: set[asyncio.Task[None]] = set()

    async def _ensure_connected(self) -> None:
        if self._writer is not None and not self._writer.is_closing():
            return
        async with self._connect_lock:
            if self._writer is not None and not self._writer.is_closing():
                return
            try:
                reader, writer = await asyncio.open_unix_connection(self._socket_path)
            except OSError as exc:
                raise InferenceUnavailable("connect") from exc
            self._reader = reader
            self._writer = writer
            self._reader_task = asyncio.create_task(
                self._read_responses(reader, writer), name="inference-client-reader"
            )

    async def _read_responses(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        failure: InferenceUnavailable | None = None
        try:
            while True:
                frame = await read_frame(reader)
                if frame.header["type"] == "hello":
                    # Only the answer to the question still waiting: one given up
                    # on (deadline, cancellation) may be answered late, with the
                    # state the service was in then.
                    asked = self._hello_waiter
                    if (
                        asked is not None
                        and frame.header.get("id") == asked[0]
                        and not asked[1].done()
                    ):
                        asked[1].set_result(frame)
                    continue
                request_id = frame.header.get("id")
                if not isinstance(request_id, str):
                    continue
                stream = self._streams.get(request_id)
                if stream is not None:
                    stream.deliver(frame)
                    continue
                if frame.header["type"] == "state":
                    # Progress, never an answer: a pending request resolves on
                    # its result, and a report for nobody's request is dropped.
                    continue
                pending = self._pending.pop(request_id, None)
                if pending is not None and not pending.done():
                    pending.set_result(frame)
        except (OSError, ProtocolError, asyncio.IncompleteReadError) as exc:
            failure = InferenceUnavailable("socket")
            failure.__cause__ = exc
        except asyncio.CancelledError:
            failure = InferenceUnavailable("closed")
        finally:
            if self._writer is writer:
                self._reader = None
                self._writer = None
                unavailable = failure or InferenceUnavailable("socket")
                asked, self._hello_waiter = self._hello_waiter, None
                if asked is not None and not asked[1].done():
                    asked[1].set_exception(unavailable)
                pending_requests, self._pending = self._pending, {}
                for pending in pending_requests.values():
                    if not pending.done():
                        pending.set_exception(unavailable)
                for stream in tuple(self._streams.values()):
                    stream.deliver(unavailable)
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    async def _send(self, header: dict[str, object], payload: bytes = b"") -> None:
        await self._ensure_connected()
        async with self._write_lock:
            writer = self._writer
            if writer is None:
                raise InferenceUnavailable("socket")
            try:
                await write_frame(writer, header, payload)
            except ProtocolError as exc:
                raise InferenceUnavailable("invalid_request") from exc
            except OSError as exc:
                raise InferenceUnavailable("socket") from exc

    def _spawn(self, work: Coroutine[object, object, None]) -> None:
        task = asyncio.get_running_loop().create_task(work)
        self._cancels.add(task)
        task.add_done_callback(self._cancels.discard)

    async def hello(self, *, deadline_s: float = 2.0) -> dict[str, object]:
        """Return the service's current warm state."""
        async with self._hello_lock:
            loop = asyncio.get_running_loop()
            waiter: asyncio.Future[Frame] = loop.create_future()
            self._hellos_asked += 1
            asked = (f"hello-{self._hellos_asked}", waiter)
            self._hello_waiter = asked
            try:
                await self._send({"type": "hello", "id": asked[0]})
                frame = await asyncio.wait_for(waiter, deadline_s)
            except TimeoutError as exc:
                raise InferenceUnavailable("deadline") from exc
            finally:
                if self._hello_waiter is asked:
                    self._hello_waiter = None
            return {key: value for key, value in frame.header.items() if key != "id"}

    async def wait_warm(self, *, within_s: float) -> bool:
        """Ask `hello` until the service answers warm; False once `within_s` passes.

        Unreachable and cold answers alike are asked again: a service being
        replaced is each of those in turn. A question once sent is waited on:
        its answer is nobody else's, so giving up on it and asking again would
        never hear a service that is only slow to answer, and a connection whose
        service is gone fails the question at once.

        `within_s` bounds the whole wait: a `hello` also waits its turn behind
        every other one on this client and for its frame to be written. Whatever
        the wait is in at `within_s` is ended there, and an answer after it is
        not one.
        """
        try:
            async with asyncio.timeout(within_s):
                while True:
                    try:
                        hello = await self.hello(deadline_s=within_s)
                    except InferenceUnavailable:
                        pass
                    else:
                        if hello.get("warm") is True:
                            return True
                    await asyncio.sleep(_WARM_POLL_S)
        except TimeoutError:
            return False

    async def _send_cancel(self, request_id: str) -> None:
        with contextlib.suppress(InferenceUnavailable):
            await self._send({"type": "cancel", "id": request_id})

    async def forget_turn(self, turn_id: str) -> None:
        """Have the service drop everything it decoded of a live turn of the caller's conversation."""
        await self._send({"type": "forget_turn", **owner_fields(), "turn_id": turn_id})

    async def _transcript_request(
        self, header: dict[str, object], response: str, *, timeout: float, payload: bytes = b"",
    ) -> Frame:
        request_id = uuid.uuid4().hex
        future: asyncio.Future[Frame] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            async with asyncio.timeout(timeout):
                await self._send({**header, "id": request_id}, payload)
                frame = await future
        except (TimeoutError, asyncio.CancelledError) as exc:
            if response == "recalled_transcript":
                self._spawn(self._send_cancel(request_id))
            if isinstance(exc, TimeoutError):
                raise InferenceUnavailable("deadline") from exc
            raise
        finally:
            self._pending.pop(request_id, None)
            future.cancel()
        if frame.header["type"] != response:
            raise InferenceUnavailable(str(frame.header.get("kind") or frame.header["type"]))
        return frame

    async def expect_transcript(
        self, turn_id: str, *, attempt_id: str, route_stamp: str | None = None,
    ) -> bool:
        frame = await self._transcript_request({
            "type": "expect_transcript", **owner_fields(), "turn_id": turn_id, "attempt_id": attempt_id,
            **({"route_stamp": route_stamp} if route_stamp is not None else {}),
        }, "expect_transcript_ack", timeout=min(self._deadline_s, _TRANSCRIPT_CONTROL_TIMEOUT_S))
        return frame.header["accepted"] is True

    async def abandon_transcript(self, turn_id: str, *, attempt_id: str) -> None:
        await self._transcript_request({
            "type": "abandon_transcript", **owner_fields(), "turn_id": turn_id, "attempt_id": attempt_id,
        }, "done", timeout=min(self._deadline_s, _TRANSCRIPT_CONTROL_TIMEOUT_S))

    async def clear_pending_transcript(
        self, turn_id: str, *, account_id: str, session_id: str, sha256: str | None = None,
    ) -> None:
        await self._transcript_request({
            "type": "clear_pending_transcript", "account_id": account_id, "session_id": session_id,
            "turn_id": turn_id, **({"sha256": sha256} if sha256 is not None else {}),
        }, "done", timeout=min(self._deadline_s, _TRANSCRIPT_CONTROL_TIMEOUT_S))

    async def remember_transcript(
        self, turn_id: str, *, sha256: str, samples: int, first_loud: int, text: str, language: str | None,
        quality: TranscriptQuality = "unknown", language_probability: float | None = None,
        route_stamp: str | None = None, attempt_id: str | None = None,
    ) -> None:
        """Keep a live turn's Scribe transcript for the caller's conversation (`live_scribe`)."""
        await self._send({
            "type": "remember_transcript", **owner_fields(), "turn_id": turn_id,
            "sha256": sha256, "samples": samples, "first_loud": first_loud, "text": text, "language": language,
            "quality": quality,
            **({"language_probability": language_probability} if language_probability is not None else {}),
            **({"route_stamp": route_stamp} if route_stamp is not None else {}),
            **({"attempt_id": attempt_id} if attempt_id is not None else {}),
        })

    async def recall_transcript(
        self, audio_int16: bytes, *, turn_id: str, route_stamp: str | None = None, wait_s: float = 0.0,
    ) -> tuple[str, str | None, TranscriptQuality, float | None] | None:
        """The Scribe transcript kept for this turn if `audio_int16` is the audio it was made of."""
        frame = await self._transcript_request({
            "type": "recall_transcript", **owner_fields(), "turn_id": turn_id,
            **({"route_stamp": route_stamp} if route_stamp is not None else {}),
            **({"wait_s": wait_s} if wait_s else {}),
        }, "recalled_transcript", timeout=self._deadline_s, payload=audio_int16)
        text = frame.header["text"]
        if text is None:
            return None
        raw_prob = frame.header.get("language_probability")
        return (
            cast(str, text),
            cast(str | None, frame.header["language"]),
            cast(TranscriptQuality, frame.header.get("quality", "unknown")),
            None if raw_prob is None else float(cast(int | float, raw_prob)),
        )

    async def _send_expedite(self, request_id: str, shown_ms_ago: float) -> None:
        with contextlib.suppress(InferenceUnavailable):
            await self._send(
                {"type": "expedite", "id": request_id, "shown_ms_ago": shown_ms_ago}
            )

    async def transcribe(
        self,
        audio_int16: bytes,
        *,
        no_speech: float,
        priority: str,
        language: str | None = None,
        ended_ms_ago: float | None = None,
        turn_id: str | None = None,
        turn_piece: tuple[int, int] | None = None,
        route_stamp: str | None = None,
    ) -> DecodedUtterance:
        """Transcribe mono 16 kHz int16 PCM within admission and decode budgets.

        The request names the caller's conversation (`session_owner`) and, given
        ``ended_ms_ago``, how long ago its speaker stopped: when it is due (D2).
        With ``turn_id`` the service reuses what it already decoded of that turn
        while it was spoken; with ``turn_piece`` too, this is one of those pieces,
        at that [first, end) span of the turn's samples.
        """
        request_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Frame] = loop.create_future()
        self._pending[request_id] = future
        try:
            async with asyncio.timeout(decode_request_budget_s(self._deadline_s)):
                await self._send(
                    {
                        "type": "transcribe",
                        "id": request_id,
                        **owner_fields(),
                        "priority": priority,
                        "no_speech": no_speech,
                        "sample_rate": 16_000,
                        "deadline_s": self._deadline_s,
                        "report_decode_progress": True,
                        **({"language": language} if language is not None else {}),
                        **({"turn_id": turn_id} if turn_id is not None else {}),
                        **({"route_stamp": route_stamp} if route_stamp is not None else {}),
                        **(
                            {
                                "turn_piece": list(turn_piece),
                                "sha256": hashlib.sha256(audio_int16).hexdigest(),
                            }
                            if turn_piece is not None
                            else {}
                        ),
                        **(
                            {"ended_ms_ago": _schedule_ms(ended_ms_ago / 1000.0)}
                            if ended_ms_ago is not None
                            else {}
                        ),
                    },
                    audio_int16,
                )
                frame = await future
        except TimeoutError as exc:
            self._pending.pop(request_id, None)
            future.cancel()
            self._spawn(self._send_cancel(request_id))
            raise InferenceUnavailable("deadline") from exc
        except asyncio.CancelledError:
            self._pending.pop(request_id, None)
            future.cancel()
            # The caller gave up: tell the service, or a decode nobody waits for
            # still holds the one decoding slot ahead of the next live turn.
            self._spawn(self._send_cancel(request_id))
            raise
        except InferenceUnavailable:
            self._pending.pop(request_id, None)
            future.cancel()
            raise
        message_type = frame.header["type"]
        if message_type != "transcript":
            kind = frame.header.get("kind")
            raise InferenceUnavailable(
                str(kind) if isinstance(kind, str) else str(message_type)
            )

        rejected_by = cast(list[str], frame.header["rejected_by"])
        return DecodedUtterance(
            text=cast(str, frame.header["text"]),
            language=cast(str | None, frame.header["language"]),
            language_probability=float(
                cast(int | float, frame.header["language_probability"])
            ),
            segments=cast(int, frame.header["segments"]),
            implausible=cast(int, frame.header["implausible"]),
            rejected=cast(bool, frame.header["rejected"]),
            rejected_by=tuple(rejected_by),
            peak_no_speech_prob=float(
                cast(int | float, frame.header["peak_no_speech_prob"])
            ),
            lowest_avg_logprob=float(
                cast(int | float, frame.header["lowest_avg_logprob"])
            ),
            peak_compression_ratio=float(
                cast(int | float, frame.header["peak_compression_ratio"])
            ),
            no_speech_threshold=float(
                cast(int | float, frame.header["no_speech_threshold"])
            ),
            quality=cast(TranscriptQuality, frame.header.get("quality", "unknown")),
            recognizer=cast(str | None, frame.header.get("recognizer")),
        )

    def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str,
        priority: str,
        speed: float = 1.0,
    ) -> SynthesisStream:
        """Stream float32 synthesis batches, each as the service finishes it.

        The request names the conversation of the task that calls this, read
        now rather than when the stream starts, and asks for its job state,
        which reaches the stream as its phase. When it is due, and whether its
        words already show, go on the stream before it starts (D2).
        """
        request_id = uuid.uuid4().hex
        header: dict[str, object] = {
            "type": "synthesize",
            "id": request_id,
            **owner_fields(),
            "priority": priority,
            "text": text,
            "language": language,
            "voice": voice,
            **({"speed": speed} if speed != 1.0 else {}),
            "deadline_s": self._deadline_s,
            "report_state": True,
        }

        def forget() -> None:
            self._streams.pop(request_id, None)

        async def start() -> None:
            self._streams[request_id] = stream
            stream.add_release_callback(forget)
            due_in_ms, shown_ms_ago = stream.due_in_ms, stream.shown_ms_ago
            await self._send(
                {
                    **header,
                    **({} if due_in_ms is None else {"due_in_ms": due_in_ms}),
                    **({} if shown_ms_ago is None else {"shown_ms_ago": shown_ms_ago}),
                }
            )

        def cancel() -> None:
            self._spawn(self._send_cancel(request_id))

        def expedite(shown_ms_ago: float) -> None:
            self._spawn(self._send_expedite(request_id, shown_ms_ago))

        stream = SynthesisStream(
            deadline_s=self._deadline_s, start=start, cancel=cancel, expedite=expedite
        )
        return stream

    async def close(self) -> None:
        """Close the current connection and fail outstanding requests."""
        if self._cancels:
            await asyncio.gather(*tuple(self._cancels), return_exceptions=True)
        task, self._reader_task = self._reader_task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


_shared_client: InferenceClient | None = None
_shared_socket: str | None = None


def inference_client() -> InferenceClient:
    """Return the process-wide client for the configured service socket."""
    global _shared_client, _shared_socket
    socket_path = os.environ.get("THERAPY_INFERENCE_SOCKET")
    if not socket_path:
        raise InferenceUnavailable("not_configured")
    if _shared_client is None or _shared_socket != socket_path:
        _shared_client = InferenceClient(
            socket_path, deadline_s=configured_deadline_s()
        )
        _shared_socket = socket_path
    return _shared_client


async def fence_fallback_transcript(turn_id: str, *, account_id: str, session_id: str, sha256: str) -> None:
    with contextlib.suppress(InferenceUnavailable):
        clear = getattr(inference_client(), "clear_pending_transcript", None)
        if callable(clear):
            await cast("Callable[..., Awaitable[None]]", clear)(
                turn_id, account_id=account_id, session_id=session_id, sha256=sha256,
            )
