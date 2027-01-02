"""Voice stream v2 server ingest: the upstream WebSocket's turns, spools and live streams.

The contract is docs/voice-stream-v2.md. `TurnTable` and `TurnSpool` (stream_wire) decide
what each begin, resume, frame, mark and end means; this module owns the sockets,
progress, abandonment, durable acceptance and the live `TurnAudioStream` each turn feeds.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from therapy.inference.client import fence_fallback_transcript
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.stream_wire import (
    CAPABILITY,
    CLOSE_PROTOCOL_ERROR,
    CLOSE_UNSUPPORTED_VERSION,
    MAX_OPEN_TURNS_PER_SOCKET,
    MAX_SPOOLED_BYTES,
    META_CAPABILITY,
    PAUSE_CHECK_CAPABILITY,
    RATE,
    WIRE_VERSION,
    CaptureChange,
    JsonValue,
    Message,
    PcmFrame,
    Result,
    SpanMark,
    SpoolEnd,
    StreamEvent,
    TurnEnded,
    TurnKey,
    TurnSpool,
    TurnTable,
    WireError,
    decode_binary,
    decode_text,
    encode_text,
)

if TYPE_CHECKING:
    from therapy.memory import MemoryStore

logger = logging.getLogger(__name__)

ENABLED_ENV = "THERAPY_VOICE_STREAM_V2"
ABANDON_AFTER_S = 60.0
PROGRESS_INTERVAL_S = 0.5
IDLE_AFTER_S = 60.0
HELLO_TIMEOUT_S = 10.0
SEND_TIMEOUT_S = 10.0
MAX_SOCKETS_PER_SIGN_IN = 8
WS_MAX_SIZE = 64 * 1024
HASH_ON_LOOP_BYTES = 1024 * 1024
_ACKS_KEPT = 256
CLOSE_POLICY_VIOLATION = 1008
#: What a page without sign-in names as its account, as in `X-Therapy-Account`.
LOCAL_CALLER = "local"


def enabled() -> bool:
    """Whether the server offers voice_stream_v2; turning it off is the rollback."""
    return os.getenv(ENABLED_ENV, "1").strip().lower() not in {"0", "false", "off", "no"}


def advertised() -> list[str]:
    """The data channel's `session.capabilities` entries for this transport."""
    return [CAPABILITY, META_CAPABILITY] if enabled() else []


class Socket(Protocol):
    async def receive(self) -> str | bytes | None:
        """The next frame, or None once the peer is gone."""
        ...

    async def send_text(self, text: str) -> None: ...

    async def close(self, code: int) -> None: ...


@dataclass(slots=True)
class LiveRegistration:
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    expecting: bool = False
    invalidated: bool = False


class LiveTurnStream:
    """One turn's `TurnAudioStream`: every reader gets the turn from sample 0.

    Events sit in slots so a `cancelled` mark can erase samples in place: a reader
    that has not reached them never sees them, and gets the mark where they were.
    """

    def __init__(
        self, session_id: str, turn_id: str, *, account_id: str = DEFAULT_ACCOUNT_ID
    ) -> None:
        self.session_id = session_id
        self.turn_id = turn_id
        self.account_id = account_id
        self.rate = RATE
        self._slots: list[list[StreamEvent]] = []
        self._signal = asyncio.Event()
        self._ended: TurnEnded | None = None
        self._continuous = True
        self._live_audio_changed = False
        self._live_registration: LiveRegistration | None = None
        self._live_registration_closed = False
        self._final: tuple[int, int] | None = None
        self._done = asyncio.Event()

    def __aiter__(self) -> AsyncIterator[PcmFrame]:
        return self._frames()

    async def _frames(self) -> AsyncIterator[PcmFrame]:
        async for event in self.events():
            if isinstance(event, PcmFrame):
                yield event

    async def events(self, *, require_continuity: bool = False) -> AsyncIterator[StreamEvent]:
        index = 0
        seen: set[SpanMark] = set()
        while True:
            if require_continuity and not self._continuous:
                yield TurnEnded("rejected", "discontinuity", None, None, 0, None)
                return
            if index == len(self._slots):
                await self._signal.wait()
                continue
            for event in tuple(self._slots[index]):
                if isinstance(event, SpanMark):
                    if event in seen:
                        continue
                    seen.add(event)
                yield event
                if isinstance(event, TurnEnded):
                    return
            index += 1

    async def final_span(self) -> tuple[int, int] | None:
        await self._done.wait()
        return self._final

    def begin_live_registration(self) -> LiveRegistration | None:
        if (
            self._live_registration is not None or self._live_registration_closed
            or not self._continuous or self._live_audio_changed or self._ended is not None
        ):
            return None
        self._live_registration = LiveRegistration()
        return self._live_registration

    async def sync_live_registration(self, *, timeout: float, sha256: str) -> None:
        self._live_registration_closed = True
        registration = self._live_registration
        if registration is None:
            return
        if self._continuous and not self._live_audio_changed:
            try:
                async with asyncio.timeout(timeout):
                    await registration.ready.wait()
                return
            except TimeoutError:
                pass
        registration.invalidated = True
        if registration.expecting:
            await fence_fallback_transcript(
                self.turn_id, account_id=self.account_id, session_id=self.session_id, sha256=sha256,
            )

    @property
    def ended(self) -> TurnEnded | None:
        return self._ended

    @property
    def live_audio_valid(self) -> bool:
        return (
            self._continuous
            and not self._live_audio_changed
            and (self._ended is None or self._ended.status == "accepted")
        )

    def publish(self, event: StreamEvent) -> None:
        if self._ended is not None:
            return
        if isinstance(event, SpanMark) and event.kind in ("cancelled", "trimmed"):
            self._live_audio_changed = True
            if self._live_registration is not None:
                self._live_registration.invalidated = True
        self._slots.append([event])
        if isinstance(event, TurnEnded):
            self._ended = event
            if event.status == "accepted" and event.first_sample is not None and event.end_sample is not None:
                self._final = (event.first_sample, event.end_sample)
            else:
                if self._live_registration is not None:
                    self._live_registration.invalidated = True
                # Nothing derived from a turn that was not stored may outlive it.
                for slot in self._slots:
                    slot[:] = [e for e in slot if not isinstance(e, PcmFrame)]
            self._done.set()
        self._wake()

    def erase(self, mark: SpanMark) -> None:
        """Remove the samples a `cancelled` mark covers and place the mark where they were."""
        placed = False
        for slot in self._slots:
            kept: list[StreamEvent] = []
            for event in slot:
                if not isinstance(event, PcmFrame):
                    kept.append(event)
                    continue
                start = event.first_sample
                stop = start + len(event.pcm) // 2
                if stop <= mark.first_sample or start >= mark.end_sample:
                    kept.append(event)
                    continue
                if start < mark.first_sample:
                    kept.append(PcmFrame(start, event.pcm[: 2 * (mark.first_sample - start)]))
                if not placed:
                    kept.append(mark)
                    placed = True
                if stop > mark.end_sample:
                    kept.append(PcmFrame(mark.end_sample, event.pcm[2 * (mark.end_sample - start) :]))
            slot[:] = kept
        self.publish(mark)

    def invalidate_continuity(self) -> None:
        self._continuous = False
        if self._live_registration is not None:
            self._live_registration.invalidated = True
        self._wake()

    def _wake(self) -> None:
        self._signal.set()
        self._signal = asyncio.Event()


@dataclass(frozen=True)
class StoredTurn:
    session_id: str
    sha256: str


class Acceptor(Protocol):
    async def accept(self, session_id: str, turn_id: str, pcm: bytes, record: Message) -> Message:
        """Store a finished turn as the POST route does; the `audio_turn_ack` to send."""
        ...

    async def stored(self, turn_id: str) -> StoredTurn | None: ...


def audio_turn_ack(
    turn_id: str,
    status: str = "accepted",
    reason: str | None = None,
    session_id: str | None = None,
    acceptance: str | None = None,
) -> Message:
    message: Message = {"type": "audio_turn_ack", "turn_id": turn_id, "status": status}
    if reason is not None:
        message["reason"] = reason
    if session_id is not None:
        message["session_id"] = session_id
    if acceptance is not None:
        message["acceptance"] = acceptance
    return message


def durable_ack(turn_id: str, session_id: str) -> Message:
    return audio_turn_ack(turn_id, session_id=session_id, acceptance="durable_audio")


class StoreAcceptor:
    """`accept_voice_intake`, the turn's provenance on its row, then the owner's wake.

    The provenance (capture records and timeline marks) lives on the intake row, so it
    is deleted, erased, exported and restored with the turn.
    """

    def __init__(
        self,
        store: Callable[[], MemoryStore],
        wake: Callable[[str], None],
        frozen: Callable[[], bool] = lambda: False,
        *,
        writer: Callable[[], AbstractContextManager[bool]] | None = None,
        first_turn: Callable[[str], tuple[str | None, int] | None] | None = None,
    ) -> None:
        self._store = store
        self._wake = wake
        self._first_turn = first_turn
        self._writer = writer or (lambda: contextlib.nullcontext(not frozen()))

    def admit_onset(
        self, session_id: str, turn_id: str, epoch: str, onset_mono_ms: float,
    ) -> str | None:
        from therapy.presentation import record_capture_onset

        with self._writer() as admitted:
            if not admitted:
                raise BlockingIOError("Data write freeze")
            return record_capture_onset(self._store(), session_id, turn_id, epoch, onset_mono_ms)

    def _accept(
        self, session_id: str, turn_id: str, pcm: bytes, record: Message,
        binding: tuple[str | None, int] | None,
    ) -> Message:
        from therapy.memory.store import SessionDeletedError, VoiceIntakeCapacityError

        try:
            with self._writer() as admitted:
                if not admitted:
                    return audio_turn_ack(turn_id, "retryable", "warming")
                store = self._store()
                generation = record.pop("capture_onset_generation", None)
                owner_generation = record.pop("owner_generation", None)
                existing = record.pop("existing", False)
                capture_mode = record.pop("capture_mode", None)
                for expected in (generation, owner_generation):
                    if expected is not None and expected != store.transcript_generation():
                        return audio_turn_ack(turn_id, "rejected", "stale")
                if store.session_deleted(session_id):
                    return audio_turn_ack(turn_id, "rejected", "conversation_deleted")
                if existing and binding is None and not store.has_session(session_id):
                    return audio_turn_ack(turn_id, "rejected", "session_not_stored")
                provenance = json.dumps(record, separators=(",", ":"))
                intake = store.accept_voice_intake(
                    session_id, turn_id, pcm, RATE,
                    persona=binding[0] if binding else None, lease_g=binding[1] if binding else 0,
                    capture_mode=capture_mode if isinstance(capture_mode, str) else None,
                )
                if intake.session_id == session_id:
                    store.record_stream_provenance(session_id, turn_id, intake.sha256, provenance)
        except SessionDeletedError:
            return audio_turn_ack(turn_id, "rejected", "conversation_deleted")
        except VoiceIntakeCapacityError:
            return audio_turn_ack(turn_id, "retryable", "storage_full")
        except ValueError as exc:
            return audio_turn_ack(turn_id, "rejected", "conflict" if "conflicts" in str(exc) else "invalid")
        if intake.session_id != session_id:
            return audio_turn_ack(turn_id, "rejected", "conflict")
        return durable_ack(turn_id, intake.session_id)

    async def accept(self, session_id: str, turn_id: str, pcm: bytes, record: Message) -> Message:
        # Dispatcher bindings belong to the event loop. The store checks generation and deletion at commit.
        binding = self._first_turn(session_id) if self._first_turn and record.get("existing") else None
        ack = await asyncio.to_thread(self._accept, session_id, turn_id, pcm, record, binding)
        if ack["status"] == "accepted":
            self._wake(session_id)
        return ack

    async def stored(self, turn_id: str) -> StoredTurn | None:
        store = self._store()
        intake = await asyncio.to_thread(store.voice_intake, turn_id, include_pcm=False)
        return None if intake is None else StoredTurn(intake.session_id, intake.sha256)


def _provenance(turn: _Turn, end: SpoolEnd, first_sample: int, end_sample: int, sha256: str) -> Message:
    return {
        "version": 1,
        "turn_id": turn.turn_id,
        "session_id": turn.session_id,
        "rate": RATE,
        "first_sample": first_sample,
        "end_sample": end_sample,
        "samples": end.samples,
        "sha256": sha256,
        "live": turn.live,
        "captures": [
            {"first_sample": c.first_sample, "cause": c.cause, "capture": c.capture}
            for c in end.captures
        ],
        "marks": [
            {"kind": m.kind, "first_sample": m.first_sample, "end_sample": m.end_sample}
            for m in end.marks
        ],
    }


@dataclass(eq=False)
class _Turn:
    key: TurnKey
    live: bool
    stream: LiveTurnStream
    unbound_since: float | None = None
    last_seen: float = field(default_factory=time.monotonic)
    closing: asyncio.Event | None = None
    ending: asyncio.Task[Message] | None = None
    told_refusal: bool = False
    account_id: str = DEFAULT_ACCOUNT_ID
    capture_onset_generation: str | None = None
    meta: Message = field(default_factory=lambda: {})

    @property
    def session_id(self) -> str:
        return self.key[0]

    @property
    def turn_id(self) -> str:
        return self.key[1]


class _Spool(TurnSpool):
    """A spool that ignores frames, marks and records while its end is computed off the loop."""

    frozen = False

    def append(self, first_sample: int, pcm: bytes) -> Result:
        return "duplicate" if self.frozen else super().append(first_sample, pcm)

    def mark(self, kind: str, first_sample: int, end_sample: int) -> Result:
        return "duplicate" if self.frozen else super().mark(kind, first_sample, end_sample)

    def capture(self, first_sample: int, capture: Message, cause: str | None = None) -> Result:
        return "duplicate" if self.frozen else super().capture(first_sample, capture, cause)


def ingest_table(max_bytes: int = MAX_SPOOLED_BYTES) -> TurnTable:
    """The contract's TurnTable, charging each byte twice: the spool's copy and the live stream's.

    Charges are serialized because a large span's end runs in a worker thread.
    """
    lock = threading.Lock()

    def spool(capture: Message | None, charge: Callable[[int], bool]) -> TurnSpool:
        def doubled(size: int) -> bool:
            with lock:
                return charge(2 * size)

        return _Spool(capture, charge=doubled)

    return TurnTable(max_bytes=max_bytes, spool=spool)


class IngestHub:
    """Every open turn on this server, whichever socket carries it now.

    Consumers run in this (main) process; nothing relays frames to worker processes.
    Lifecycle for a consumer:

    - `subscribe(callback)` calls `callback(stream)` at once for every open turn, then
      for each turn as it begins. It returns a function that unsubscribes.
    - `stream(session_id, turn_id)` returns an open turn's stream, or None.
    - A stream replays from sample 0 to any reader, so attaching mid-turn loses nothing.
      Its `events()` ends with exactly one `TurnEnded`: `accepted` (stored),
      `rejected`, `retryable`, or `abandoned` (unbound past `abandon_after`, refused and
      left by its socket, reason `idle` after `idle_after` of silence, or reason
      `posted` when the same turn was stored by POST).
    - A `cancelled` mark erases its samples from the stream before later readers see
      them, and a turn that ends other than `accepted` takes its samples out of the
      stream. Consumers must drop those samples, and anything derived from them, too.
    """

    def __init__(
        self,
        acceptor: Acceptor,
        *,
        abandon_after: float = ABANDON_AFTER_S,
        progress_interval: float = PROGRESS_INTERVAL_S,
        idle_after: float = IDLE_AFTER_S,
        hello_timeout: float = HELLO_TIMEOUT_S,
        send_timeout: float = SEND_TIMEOUT_S,
        max_sockets_per_sign_in: int = MAX_SOCKETS_PER_SIGN_IN,
        table: TurnTable | None = None,
        admit_onset: Callable[[str, str, str, float], str | None] | None = None,
        check_pause: Callable[[bytes], Awaitable[tuple[bool, float]]] | None = None,
    ) -> None:
        self.acceptor = acceptor
        self.admit_onset = admit_onset
        self.check_pause = check_pause
        self.abandon_after = abandon_after
        self.progress_interval = progress_interval
        self.idle_after = idle_after
        self.hello_timeout = hello_timeout
        self.send_timeout = send_timeout
        self.max_sockets_per_sign_in = max_sockets_per_sign_in
        self.table = ingest_table() if table is None else table
        self._turns: dict[TurnKey, _Turn] = {}
        self._admitting: dict[TurnKey, asyncio.Event] = {}
        self._acks: OrderedDict[TurnKey, tuple[str, Message]] = OrderedDict()
        self._subscribers: list[Callable[[LiveTurnStream], None]] = []
        self._tasks: set[asyncio.Task[object]] = set()
        self._finishing: dict[asyncio.Task[object], str] = {}
        self._sockets: dict[str | None, int] = {}
        self._connections: set[_Connection] = set()
        self._accepting_new_turns = True

    def fence_new_turns(self, accepting: bool = False) -> None:
        """Stop or resume accepting fresh `turn_begin` requests on open sockets."""
        self._accepting_new_turns = accepting

    @property
    def accepting_new_turns(self) -> bool:
        return self._accepting_new_turns

    def track_finish(self, task: asyncio.Task[object], account_id: str) -> None:
        """Track a turn-finish task until its ACK send completes."""
        self._finishing[task] = account_id
        task.add_done_callback(lambda done: self._finishing.pop(done, None))

    @property
    def resident_turns(self) -> frozenset[tuple[str, str, str]]:
        """`(account_id, session_id, turn_id)` for every open or unbound spool."""
        return frozenset(
            (turn.account_id, turn.session_id, turn.turn_id)
            for turn in self._turns.values()
        )

    @property
    def active_count(self) -> int:
        """All open/resumable turns, in-flight admissions/finishes, and background hub tasks."""
        return len(self._turns) + len(self._admitting) + len(self._finishing) + len(self._tasks)

    @property
    def is_quiescent(self) -> bool:
        return self.active_count == 0

    async def close_idle_connections(self, *, code: int = 1001) -> int:
        """Close open sockets that own no active or ending turn (safe after fencing new turns)."""
        closed = 0
        for connection in tuple(self._connections):
            if not connection.has_active_turns():
                await connection.close_gracefully(code)
                closed += 1
        return closed

    def stream(self, session_id: str, turn_id: str) -> LiveTurnStream | None:
        """The open turn's stream; None once it has ended (its readers keep theirs)."""
        turn = self._turns.get((session_id, turn_id))
        return None if turn is None else turn.stream

    def subscribe(self, callback: Callable[[LiveTurnStream], None]) -> Callable[[], None]:
        """Call `callback` with every open turn's stream, now and as each turn begins."""
        self._subscribers.append(callback)
        for turn in tuple(self._turns.values()):
            if turn.stream.ended is None:
                callback(turn.stream)
        return lambda: self._subscribers.remove(callback)

    def hold_socket(self, sign_in: str | None) -> bool:
        """Count a socket against its sign-in's cap; False when the cap is reached."""
        held = self._sockets.get(sign_in, 0)
        if held >= self.max_sockets_per_sign_in:
            return False
        self._sockets[sign_in] = held + 1
        return True

    def release_socket(self, sign_in: str | None) -> None:
        held = self._sockets.get(sign_in, 0) - 1
        if held > 0:
            self._sockets[sign_in] = held
        else:
            self._sockets.pop(sign_in, None)

    def discard(
        self, session_id: str, turn_id: str, *, account_id: str = DEFAULT_ACCOUNT_ID
    ) -> None:
        """Discard an open spool when a POST is about to store its audio."""
        turn = self._turns.get((session_id, turn_id))
        if turn is None or turn.account_id != account_id or turn.ending is not None or turn.closing is not None:
            return
        self.table.abandon(turn.key)
        del self._turns[turn.key]
        turn.stream.publish(TurnEnded("abandoned", "posted", None, None, 0, None))

    async def wait_for_settlement(
        self, session_id: str, turn_id: str, *, account_id: str = DEFAULT_ACCOUNT_ID
    ) -> bool:
        """Say whether a WS end already in progress accepts the turn."""
        while (turn := self._turns.get((session_id, turn_id))) is not None and turn.account_id == account_id:
            if turn.closing is not None:
                await turn.closing.wait()
                continue
            if turn.ending is not None:
                return await turn.stream.final_span() is not None
            break
        return False

    def turn(self, key: TurnKey) -> _Turn | None:
        return self._turns.get(key)

    async def wait_admission(self, key: TurnKey) -> None:
        while (in_flight := self._admitting.get(key)) is not None:
            await in_flight.wait()

    def start_admission(self, key: TurnKey) -> asyncio.Event:
        done = asyncio.Event()
        self._admitting[key] = done
        return done

    def finish_admission(self, key: TurnKey, done: asyncio.Event) -> None:
        if self._admitting.get(key) is done:
            del self._admitting[key]
        done.set()

    def spawn(self, work: Coroutine[object, object, object]) -> None:
        """Run `work` in the background, holding it until it is done."""
        task = asyncio.get_running_loop().create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def spool(self, turn: _Turn) -> TurnSpool | None:
        return self.table.spools.get(turn.key)

    def recent_ack(self, key: TurnKey, account_id: str) -> Message | None:
        held = self._acks.get(key)
        return None if held is None or held[0] != account_id else held[1]

    async def serve(
        self,
        socket: Socket,
        *,
        admits: Callable[[], bool] = lambda: True,
        account_id: str = DEFAULT_ACCOUNT_ID,
        caller_account: str = LOCAL_CALLER,
    ) -> None:
        """Serve one socket; it reaches only `account_id`'s turns.

        `caller_account` is what a `turn_begin.account_id` must name: the signed-in
        account's own id, which for the owner is not the gateway's `account_id`.
        """
        connection = _Connection(self, socket, admits, account_id, caller_account)
        self._connections.add(connection)
        try:
            await connection.run()
        finally:
            self._connections.discard(connection)
            connection.release()

    async def close_account(self, account_id: str) -> None:
        """An account switched off: close its sockets, drop open turns, and await settlements."""
        for connection in tuple(self._connections):
            if connection.account_id == account_id:
                await connection.evict()
        settling: list[asyncio.Task[object]] = []
        for turn in tuple(self._turns.values()):
            if turn.account_id != account_id:
                continue
            if turn.ending is not None:
                settling.append(turn.ending)
                continue
            if turn.closing:
                continue
            self.table.abandon(turn.key)
            del self._turns[turn.key]
            turn.stream.publish(TurnEnded("abandoned", None, None, None, 0, None))
        for task, owner in tuple(self._finishing.items()):
            if owner == account_id and not task.done():
                settling.append(task)
        if settling:
            await asyncio.gather(*settling, return_exceptions=True)
        # Re-check any turn that was mid-`closing` while we evicted sockets.
        for turn in tuple(self._turns.values()):
            if turn.account_id != account_id:
                continue
            if turn.ending is not None:
                await asyncio.gather(turn.ending, return_exceptions=True)
            elif not turn.closing:
                self.table.abandon(turn.key)
                del self._turns[turn.key]
                turn.stream.publish(TurnEnded("abandoned", None, None, None, 0, None))

    def opened(self, turn: _Turn) -> None:
        self._turns[turn.key] = turn
        for callback in tuple(self._subscribers):
            try:
                callback(turn.stream)
            except Exception:
                logger.exception("voice stream subscriber failed")

    def finished(self, turn: _Turn, ack: Message | None) -> None:
        if ack is not None:
            self._acks[turn.key] = (turn.account_id, ack)
            self._acks.move_to_end(turn.key)
            while len(self._acks) > _ACKS_KEPT:
                self._acks.popitem(last=False)
        self.table.close(turn.key)
        if self._turns.get(turn.key) is turn:
            del self._turns[turn.key]

    def unbound(self, turn: _Turn, refused: str | None) -> None:
        """Its socket went; the table already freed its slot."""
        if turn.ending is not None or turn.closing:
            return
        if self.spool(turn) is None:
            # The table drops a refused turn with its socket: nothing will resume it.
            self.finished(turn, None)
            turn.stream.publish(TurnEnded("abandoned", refused, None, None, 0, None))
            return
        turn.unbound_since = time.monotonic()
        asyncio.get_running_loop().call_later(self.abandon_after, self._maybe_abandon, turn)

    def _maybe_abandon(self, turn: _Turn) -> None:
        if (
            self._turns.get(turn.key) is not turn
            or self.table.bound(turn.key) is not None
            or turn.ending is not None
            or turn.closing
            or turn.unbound_since is None
            or time.monotonic() - turn.unbound_since < self.abandon_after - 0.01
        ):
            return
        self.table.abandon(turn.key)
        del self._turns[turn.key]
        turn.stream.publish(TurnEnded("abandoned", None, None, None, 0, None))


def turn_refusal(spool: TurnSpool | None) -> str | None:
    return None if spool is None else spool.refused


class _ProtocolError(Exception):
    def __init__(self, code: int = CLOSE_PROTOCOL_ERROR) -> None:
        super().__init__(code)
        self.code = code


@dataclass(eq=False)
class _Connection:
    hub: IngestHub
    socket: Socket
    admits: Callable[[], bool]
    account_id: str = DEFAULT_ACCOUNT_ID
    caller_account: str = LOCAL_CALLER
    _send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _open: bool = True
    _admitting_count: int = 0
    _refused_turns: OrderedDict[str, str] = field(default_factory=lambda: OrderedDict())
    _pause_checks: dict[str, asyncio.Task[None]] = field(default_factory=dict[str, asyncio.Task[None]])
    _pause_tasks: set[asyncio.Task[None]] = field(default_factory=set[asyncio.Task[None]])

    async def run(self) -> None:
        try:
            try:
                first = await asyncio.wait_for(self.socket.receive(), self.hub.hello_timeout)
            except TimeoutError:
                raise _ProtocolError from None
            if first is None:
                return
            hello = self._decode(first)
            if hello.get("type") != "hello":
                raise _ProtocolError
            if hello["version"] != WIRE_VERSION:
                raise _ProtocolError(CLOSE_UNSUPPORTED_VERSION)
            capabilities: list[JsonValue] = [CAPABILITY, META_CAPABILITY]
            if self.hub.check_pause is not None:
                capabilities.append(PAUSE_CHECK_CAPABILITY)
            await self._send({"type": "hello", "version": WIRE_VERSION, "capabilities": capabilities})
            ticker = asyncio.create_task(self._tick())
            try:
                while (data := await self.socket.receive()) is not None:
                    if isinstance(data, bytes):
                        await self._on_binary(data)
                    else:
                        message = decode_text(data)
                        if message is not None:
                            await self._on_text(message)
            finally:
                self._open = False
                ticker.cancel()
                checks = tuple(self._pause_tasks)
                for check in checks:
                    check.cancel()
                await asyncio.gather(*checks, return_exceptions=True)
                with contextlib.suppress(asyncio.CancelledError):
                    await ticker
        except (WireError, _ProtocolError) as exc:
            await self._close(exc.code if isinstance(exc, _ProtocolError) else CLOSE_PROTOCOL_ERROR)
        except Exception:
            logger.exception("voice stream connection failed")
            await self._close(1011)

    def _mine(self) -> list[_Turn]:
        return [t for t in tuple(self.hub._turns.values()) if self.hub.table.bound(t.key) is self]  # pyright: ignore[reportPrivateUsage]

    def release(self) -> None:
        self._open = False
        mine = [(turn, turn_refusal(self.hub.spool(turn))) for turn in self._mine()]
        self.hub.table.drop_socket(self)
        for turn, refused in mine:
            self.hub.unbound(turn, refused)

    def _decode(self, data: str | bytes) -> Message:
        if isinstance(data, bytes):
            raise _ProtocolError
        message = decode_text(data)
        if message is None:
            raise _ProtocolError
        return message

    async def _close(self, code: int) -> None:
        with contextlib.suppress(Exception):
            await self.socket.close(code)

    def has_active_turns(self) -> bool:
        return self._admitting_count > 0 or any(
            turn.ending is not None or turn.closing or self.hub.spool(turn) is not None
            for turn in self._mine()
        )

    async def close_gracefully(self, code: int = 1001) -> None:
        self._open = False
        await self._close(code)

    async def evict(self) -> None:
        self._open = False
        await self._close(CLOSE_POLICY_VIOLATION)

    async def _send(self, message: Message) -> None:
        if not self._open:
            return
        async with self._send_lock:
            try:
                await asyncio.wait_for(self.socket.send_text(encode_text(message)), self.hub.send_timeout)
            except Exception:
                self._open = False
                self.hub.spawn(self._close(1011))

    def _answer_when(self, ending: asyncio.Task[Message]) -> None:
        async def answer() -> None:
            await self._send(await asyncio.shield(ending))

        self.hub.spawn(answer())

    async def _progress(self, turn: _Turn, refused: str | None = None) -> None:
        spool = self.hub.spool(turn)
        message: Message = {
            "type": "turn_progress",
            "turn_id": turn.turn_id,
            "acked_samples": 0 if spool is None or spool.closed else spool.acked_samples,
        }
        reason = refused or turn_refusal(spool)
        if reason is not None:
            message["refused"] = reason
        await self._send(message)

    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(self.hub.progress_interval)
            now = time.monotonic()
            for turn in self._mine():
                spool = self.hub.spool(turn)
                if turn.ending is not None or turn.closing or spool is None or spool.closed:
                    continue
                if now - turn.last_seen >= self.hub.idle_after and self.hub.table.idle(turn.key):
                    turn.told_refusal = True
                    turn.stream.publish(TurnEnded("abandoned", "idle", None, None, 0, None))
                await self._progress(turn)

    async def _after(self, turn: _Turn, result: str) -> None:
        if result in ("gap", "overlap", "refused"):
            turn.stream.invalidate_continuity()
        if result in ("gap", "overlap"):
            await self._progress(turn, result)
        elif result == "refused" and not turn.told_refusal:
            turn.told_refusal = True
            await self._progress(turn)

    async def _on_binary(self, data: bytes) -> None:
        frame = decode_binary(data)
        key, result = self.hub.table.frame(self, frame.slot, frame.first_sample, frame.pcm)
        turn = None if key is None else self.hub.turn(key)
        if turn is None:
            return
        turn.last_seen = time.monotonic()
        if result == "appended":
            turn.stream.publish(PcmFrame(frame.first_sample, frame.pcm))
        await self._after(turn, result)

    def _bound(self, turn_id: str) -> _Turn | None:
        key = self.hub.table.lookup(self, turn_id)
        return None if key is None else self.hub.turn(key)

    async def _on_text(self, message: Message) -> None:
        kind = message["type"]
        if kind == "turn_begin":
            await self._begin(message)
        elif kind == "turn_resume":
            await self._resume(
                str(message["turn_id"]), str(message["session_id"]), int(str(message["slot"]))
            )
        elif kind == "turn_end":
            await self._end(message)
        elif kind == "turn_pause_check":
            await self._pause_check(message)
        elif kind in ("turn_mark", "turn_capture"):
            turn_id = str(message["turn_id"])
            turn = self._bound(turn_id)
            if turn is None:
                if not self.hub.table.superseded(self, turn_id):
                    await self._unknown(turn_id)
                return
            turn.last_seen = time.monotonic()
            spool = self.hub.spool(turn)
            if turn.ending is not None or spool is None or spool.closed or spool.refused is not None:
                return
            if kind == "turn_mark":
                await self._mark(turn, spool, message)
            else:
                await self._capture(turn, spool, message)

    async def _pause_check(self, message: Message) -> None:
        turn_id = str(message["turn_id"])
        result: Message = {"type": "turn_pause_result", "turn_id": turn_id, "check_id": message["check_id"],
                           "status": "unavailable"}
        turn = self._bound(turn_id)
        if turn is None:
            if not self.hub.table.superseded(self, turn_id):
                await self._send(result)
            return
        turn.last_seen = time.monotonic()
        spool = self.hub.spool(turn)
        check_pause = self.hub.check_pause
        if (check_pause is None or spool is None or spool.closed or spool.refused is not None
                or turn.closing or turn.ending is not None):
            await self._send(result)
            return
        pcm = spool.slice_pcm(int(str(message["first_sample"])), int(str(message["end_sample"])))
        if pcm is None:
            result["status"] = "incomplete"
        if not pcm:
            await self._send(result)
            return
        previous = self._pause_checks.get(turn_id)
        if previous is not None:
            previous.cancel()
        if len(self._pause_tasks) >= MAX_OPEN_TURNS_PER_SOCKET:
            await self._send(result)
            return

        async def answer() -> None:
            try:
                complete, raw_probability = await check_pause(pcm)
                if (
                    not isinstance(raw_probability, bool)
                    and math.isfinite(raw_probability)
                    and 0.0 <= raw_probability <= 1.0
                ):
                    result.update(
                        status="ok",
                        decision="commit" if complete else "extend",
                        probability=float(raw_probability),
                    )
            except Exception:
                logger.debug("voice stream pause check unavailable", exc_info=True)
            if self._bound(turn_id) is turn and not turn.closing and turn.ending is None:
                await self._send(result)

        def forget(done: asyncio.Task[None]) -> None:
            self._pause_tasks.discard(done)
            if self._pause_checks.get(turn_id) is done:
                del self._pause_checks[turn_id]

        task = asyncio.create_task(answer())
        self._pause_checks[turn_id] = task
        self._pause_tasks.add(task)
        task.add_done_callback(forget)

    async def _unknown(self, turn_id: str) -> None:
        await self._send(
            {"type": "turn_progress", "turn_id": turn_id, "acked_samples": 0, "refused": "unknown_turn"}
        )

    async def _mark(self, turn: _Turn, spool: TurnSpool, message: Message) -> None:
        mark = SpanMark(
            message["kind"],  # type: ignore[arg-type]
            int(str(message["first_sample"])),
            int(str(message["end_sample"])),
        )
        result = spool.mark(mark.kind, mark.first_sample, mark.end_sample)
        if result == "recorded":
            if mark.kind == "cancelled":
                turn.stream.erase(mark)
            else:
                turn.stream.publish(mark)
        await self._after(turn, result)

    async def _capture(self, turn: _Turn, spool: TurnSpool, message: Message) -> None:
        first_sample = int(str(message["first_sample"]))
        capture = message["capture"]
        assert isinstance(capture, dict)
        cause = message.get("cause")
        cause = cause if isinstance(cause, str) else None
        result = spool.capture(first_sample, capture, cause)
        if result == "recorded":
            turn.stream.publish(CaptureChange(first_sample, capture, cause))
        await self._after(turn, result)

    async def _begin(self, message: Message) -> None:
        turn_id = str(message["turn_id"])
        session_id = str(message["session_id"])
        slot = int(str(message["slot"]))
        capture = message["capture"]
        assert isinstance(capture, dict)
        key = (session_id, turn_id)
        await self.hub.wait_admission(key)
        if not self._open:
            return
        existing = self.hub.turn(key)
        if existing is not None and existing.account_id != self.account_id:
            await self._send(
                {"type": "turn_progress", "turn_id": turn_id, "acked_samples": 0, "refused": "busy"}
            )
            return
        mismatch = message.get("account_id", self.caller_account) != self.caller_account
        if mismatch:
            if existing is None:
                self.hub.table.mark_slot_stale(self, slot, key)
                self._remember_refused(turn_id, "account_mismatch")
            await self._send(
                {"type": "turn_progress", "turn_id": turn_id, "acked_samples": 0, "refused": "account_mismatch"}
            )
            return
        self._refused_turns.pop(turn_id, None)
        if existing is not None and existing.ending is not None:
            self._answer_when(existing.ending)
            return
        if existing is None and not self.hub.accepting_new_turns:
            self.hub.table.mark_slot_stale(self, slot, key)
            await self._warming(turn_id)
            return
        if existing is not None:
            outcome = self.hub.table.begin(self, session_id, turn_id, slot, capture)
            if outcome == "rebound":
                existing.unbound_since = None
                existing.last_seen = time.monotonic()
                await self._progress(existing)
            else:
                await self._progress(existing, "busy")
            return
        done = self.hub.start_admission(key)
        self._admitting_count += 1
        opened = False
        try:
            outcome = self.hub.table.begin(self, session_id, turn_id, slot, capture)
            turn = _Turn(
                key,
                bool(message["live"]),
                LiveTurnStream(session_id, turn_id, account_id=self.account_id),
                account_id=self.account_id,
                meta={k: message[k] for k in ("capture_mode", "owner_generation", "existing") if k in message},
            )
            spool = self.hub.table.spools[key]
            if outcome == "opened":
                if not await asyncio.to_thread(self.admits):
                    spool.refuse("locked")
                elif (admit := self.hub.admit_onset) is not None:
                    epoch = message.get("client_session_epoch_id")
                    onset = message.get("onset_mono_ms")
                    if isinstance(epoch, str) and isinstance(onset, (int, float)):
                        try:
                            turn.capture_onset_generation = await asyncio.to_thread(
                                admit, session_id, turn_id, epoch, onset,
                            )
                        except Exception as exc:
                            logger.warning("Voice capture onset unavailable (%s)", type(exc).__name__)
                            # Not opened, as when new turns are fenced: the slot stays free.
                            self.hub.table.abandon(key)
                            await self._warming(turn_id)
                            return
            if not self._open or key not in self.hub.table.spools:
                return
            if spool.refused is not None:
                turn.stream.invalidate_continuity()
            turn.stream.publish(CaptureChange(0, capture))
            self.hub.opened(turn)
            opened = True
            turn.told_refusal = spool.refused is not None
        finally:
            self._admitting_count -= 1
            if not opened and self.hub.turn(key) is None and key in self.hub.table.spools:
                self.hub.table.abandon(key)
            self.hub.finish_admission(key, done)
        await self._progress(turn)

    def _remember_refused(self, turn_id: str, reason: str) -> None:
        self._refused_turns[turn_id] = reason
        self._refused_turns.move_to_end(turn_id)
        while len(self._refused_turns) > _ACKS_KEPT:
            self._refused_turns.popitem(last=False)

    async def _warming(self, turn_id: str) -> None:
        await self._send(
            {"type": "turn_progress", "turn_id": turn_id, "acked_samples": 0, "refused": "warming"}
        )

    async def _resume(self, turn_id: str, session_id: str, slot: int) -> None:
        key = (session_id, turn_id)
        await self.hub.wait_admission(key)
        if not self._open:
            return
        turn = self.hub.turn(key)
        if turn is not None and turn.account_id != self.account_id:
            await self._unknown(turn_id)
            return
        if turn is not None:
            if turn.ending is not None:
                self._answer_when(turn.ending)
                return
            status, _ = self.hub.table.resume(self, session_id, turn_id, slot)
            if status == "rebound":
                turn.unbound_since = None
                turn.last_seen = time.monotonic()
                await self._progress(turn)
                return
            if status == "busy":
                await self._progress(turn, "busy")
                return
        ack = self.hub.recent_ack(key, self.account_id)
        if ack is None:
            stored = await self.hub.acceptor.stored(turn_id)
            if stored is not None and stored.session_id == session_id:
                ack = durable_ack(turn_id, stored.session_id)
        if ack is not None:
            await self._send(ack)
            return
        await self._unknown(turn_id)

    async def _end(self, message: Message) -> None:
        turn_id = str(message["turn_id"])
        first_sample = int(str(message["first_sample"]))
        end_sample = int(str(message["end_sample"]))
        sha256 = str(message["sha256"])
        turn = self._bound(turn_id)
        if turn is None:
            if (refused := self._refused_turns.pop(turn_id, None)) is not None:
                await self._send(audio_turn_ack(turn_id, "rejected", refused))
                return
            if self.hub.table.superseded(self, turn_id):
                return
            if first_sample == end_sample:
                await self._send(audio_turn_ack(turn_id, "rejected", "empty"))
            else:
                await self._unknown(turn_id)
            return
        turn.last_seen = time.monotonic()
        if turn.ending is not None:
            self._answer_when(turn.ending)
            return
        if turn.closing:
            return
        spool = self.hub.spool(turn)
        assert isinstance(spool, _Spool)
        closing = turn.closing = asyncio.Event()
        try:
            if spool.refused is None and not await asyncio.to_thread(self.admits):
                spool.refuse("locked")
            if spool.spooled_bytes > HASH_ON_LOOP_BYTES:
                spool.frozen = True
                try:
                    end = await asyncio.to_thread(spool.end, first_sample, end_sample, sha256)
                finally:
                    spool.frozen = False
            else:
                end = spool.end(first_sample, end_sample, sha256)
        finally:
            turn.closing = None
            closing.set()
        if end.outcome == "incomplete":
            await self._progress(turn, "incomplete")
            return
        turn.ending = asyncio.create_task(self._finish(turn, end, first_sample, end_sample, sha256))
        self.hub.track_finish(turn.ending, turn.account_id)

    async def _finish(
        self, turn: _Turn, end: SpoolEnd, first_sample: int, end_sample: int, sha256: str
    ) -> Message:
        try:
            ack = await self._settle(turn, end, first_sample, end_sample, sha256)
        except asyncio.CancelledError:
            self.hub.finished(turn, None)
            turn.stream.publish(TurnEnded("abandoned", "cancelled", None, None, 0, None))
            raise
        except Exception:
            logger.exception("voice stream turn end failed")
            ack = audio_turn_ack(turn.turn_id, "retryable", "storage_unavailable")
            turn.stream.publish(TurnEnded("retryable", "storage_unavailable", None, None, 0, None))
        self.hub.finished(turn, ack)
        await self._send(ack)
        return ack

    async def _settle(
        self, turn: _Turn, end: SpoolEnd, first_sample: int, end_sample: int, sha256: str
    ) -> Message:
        if end.outcome != "accepted":
            status = "retryable" if end.outcome == "retryable" else "rejected"
            turn.stream.publish(TurnEnded(status, end.reason, None, None, 0, None))
            return audio_turn_ack(turn.turn_id, status, end.reason)
        for mark in end.marks:
            if mark.kind == "trimmed":
                turn.stream.publish(mark)
        record = _provenance(turn, end, first_sample, end_sample, sha256) | turn.meta
        if turn.capture_onset_generation is not None:
            record["capture_onset_generation"] = turn.capture_onset_generation
        try:
            await turn.stream.sync_live_registration(timeout=0.5, sha256=sha256)
            ack = await self.hub.acceptor.accept(turn.session_id, turn.turn_id, end.pcm, record)
        except Exception:
            logger.exception("voice stream acceptance failed")
            ack = audio_turn_ack(turn.turn_id, "retryable", "storage_unavailable")
        if ack["status"] == "accepted":
            turn.stream.publish(TurnEnded("accepted", None, first_sample, end_sample, end.samples, sha256))
        else:
            reason = ack.get("reason")
            turn.stream.publish(
                TurnEnded(
                    "retryable" if ack["status"] == "retryable" else "rejected",
                    reason if isinstance(reason, str) else None,
                    None, None, 0, None,
                )
            )
        return ack
