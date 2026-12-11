"""The server's connections to one conversation worker.

Two of them, on one socket. `WorkerClient` asks the liveness `hello`, on a
connection nothing else uses, so a busy control stream can never read as a dead
worker (LD10). `WorkerControl` carries the control protocol (C2 §3).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

from therapy.inference.protocol import Frame, ProtocolError
from therapy.observability.logging import emit_event
from therapy.voice.workers.protocol import (
    CATALOGUE,
    MAX_EVENT_IDS,
    ControlEnvelope,
    WorkerVersionError,
    encode_frame,
    read_frame,
    write_frame,
)

#: How long an ack waits for the rest of its burst.
ACK_WINDOW_S: Final = 0.05
#: How a report shows each state-changing command over, whatever became of its
#: reply (R13); one row per gated command. A set names the states its body works in:
#: a slot past them, at a version past the command's, is past it. An empty set is a
#: command its prefix answers, or whose answer moves nothing in main: over once the
#: prefix has bumped `v`. None is a command whose answer main must read, an obligation
#: the resync replays or a reply carrying what main applies: only a terminal state
#: ends it.
_BODY_STATES: Final[Mapping[str, frozenset[str] | None]] = {
    "negotiate": frozenset({"RESERVED"}),
    "commit": frozenset({"COMMITTING"}),
    "retire": frozenset({"LIVE", "SOFT_LEFT"}),
    "promote_grant": frozenset(),
    "reset_delivery": frozenset(),
    "cancel": None,
    "owner_left": None,
    "close_peer": None,
}
_TERMINAL_STATE: Final = "RETIRED"


class WorkerUnavailable(RuntimeError):
    """A worker could not answer a control request; `kind` says how it failed."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        super().__init__(kind)


class WorkerClient:
    """One reused Unix-domain connection, one `hello` in flight at a time.

    A lost connection fails the question in flight at once (`socket`) rather
    than leaving it to its deadline, and the next question reconnects.
    """

    def __init__(self, socket_path: str | Path, *, worker_count: int) -> None:
        self._socket_path = str(socket_path)
        self._worker_count = worker_count
        self._writer: asyncio.StreamWriter | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._hello_lock = asyncio.Lock()
        #: The one `hello` awaiting its answer, by the id it asked under.
        self._hello_waiter: tuple[str, asyncio.Future[Frame]] | None = None
        self._hellos_asked = 0
        self._version_reported = False

    async def _ensure_connected(self) -> asyncio.StreamWriter:
        writer = self._writer
        if writer is not None and not writer.is_closing():
            return writer
        try:
            reader, writer = await asyncio.open_unix_connection(self._socket_path)
        except OSError as exc:
            raise WorkerUnavailable("connect") from exc
        self._writer = writer
        self._reader_task = asyncio.create_task(
            self._read_answers(reader, writer), name="worker-client-reader"
        )
        return writer

    async def _read_answers(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        failure = WorkerUnavailable("socket")
        try:
            while True:
                frame = await read_frame(reader, worker_count=self._worker_count)
                # Only the answer to the question still waiting: one given up on
                # may be answered late, with the state the worker was in then.
                asked = self._hello_waiter
                if (
                    asked is not None
                    and frame.header.get("id") == asked[0]
                    and not asked[1].done()
                ):
                    asked[1].set_result(frame)
        except (OSError, ProtocolError) as exc:
            if isinstance(exc, WorkerVersionError):
                failure = WorkerUnavailable("version")
                if not self._version_reported:
                    self._version_reported = True
                    emit_event(
                        "worker.protocol_version_mismatch",
                        severity=logging.ERROR,
                        component="worker",
                        operation="hello",
                        outcome="refused",
                        expected_version=exc.expected_version,
                        received_version=exc.received_version,
                    )
            failure.__cause__ = exc
        except asyncio.CancelledError:
            failure = WorkerUnavailable("closed")
        finally:
            if self._writer is writer:
                self._writer = None
                asked, self._hello_waiter = self._hello_waiter, None
                if asked is not None and not asked[1].done():
                    asked[1].set_exception(failure)
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def hello(self, *, deadline_s: float = 2.0) -> dict[str, object]:
        """The worker's identity, warmth and warm-up checks, within `deadline_s`."""
        if deadline_s <= 0.0:
            raise ValueError("deadline_s must be positive")
        async with self._hello_lock:
            writer = await self._ensure_connected()
            waiter: asyncio.Future[Frame] = asyncio.get_running_loop().create_future()
            self._hellos_asked += 1
            asked = (f"hello-{self._hellos_asked}", waiter)
            self._hello_waiter = asked
            try:
                await write_frame(
                    writer,
                    {"type": "hello", "id": asked[0]},
                    worker_count=self._worker_count,
                )
                frame = await asyncio.wait_for(waiter, deadline_s)
            except TimeoutError as exc:
                raise WorkerUnavailable("deadline") from exc
            except (OSError, ProtocolError) as exc:
                raise WorkerUnavailable("socket") from exc
            finally:
                if self._hello_waiter is asked:
                    self._hello_waiter = None
            return {key: value for key, value in frame.header.items() if key != "id"}

    async def close(self) -> None:
        """Close the connection, failing any question still in flight."""
        task, self._reader_task = self._reader_task, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


@dataclass(frozen=True, slots=True)
class Intent:
    """One command main wants a worker to run; held until its slot is free."""

    type: str
    account_id: str | None
    body: Mapping[str, object]
    trace: str | None = None


def _coalesced(held: Intent, later: Intent) -> Intent:
    """The one intent that stands for both: the later, owing all that either owed."""
    body = dict(later.body)
    if "named_turn_ids" in body:
        named = cast(list[str], held.body["named_turn_ids"])
        body["named_turn_ids"] = sorted(
            {*named, *cast(list[str], body["named_turn_ids"])}
        )
    if "route_unseen" in body:
        body["route_unseen"] = bool(held.body["route_unseen"] or body["route_unseen"])
    if "awaits_all" in body or "awaits_all" in held.body:
        body["awaits_all"] = bool(held.body.get("awaits_all") or body.get("awaits_all"))
    return Intent(later.type, later.account_id, body, later.trace)


def _moved_past(intent: Intent, version: int, state: str) -> bool:
    """Whether a reported slot shows `intent` is over, whatever became of its reply.

    State decides: a prefix bumps `v` before its body runs, so a version only says
    the body began. A version short of that is a report from before this command.
    """
    if state == _TERMINAL_STATE:
        return True
    body_states = _BODY_STATES[intent.type]
    if body_states is None or state in body_states:
        return False
    expected = intent.body.get("expect_v")
    return expected is None or version > cast(int, expected)


def _unchanged(intent: Intent, _reply: Frame) -> Intent | None:
    return intent


def _ignore(*_details: object) -> None:
    return None


def _take_exception(future: asyncio.Future[Frame]) -> None:
    """A command may be fired and forgotten; its failure is not a stray exception."""
    if not future.cancelled():
        future.exception()


@dataclass(slots=True, eq=False)
class _Request:
    intent: Intent
    request_id: str
    reply: asyncio.Future[Frame]
    expiry: asyncio.TimerHandle | None = None


@dataclass(slots=True)
class _SlotLine:
    """One slot's outstanding command, and what waits behind it, in wire order."""

    outstanding: _Request | None = None
    held: deque[_Request] = field(default_factory=deque[_Request])


class _Applied:
    """The obligations of one incarnation main has applied, by `event_id`'s number.

    Every one up to `floor`, and these above it: a number is missing only while a
    gap holds it back, and the replay that follows the gap fills it in (LD21).
    """

    def __init__(self) -> None:
        self._floor = 0
        self._above: set[int] = set()

    def first(self, n: int) -> bool:
        """Whether `n` is applied for the first time now; from here it has been."""
        if n <= self._floor or n in self._above:
            return False
        self._above.add(n)
        while self._floor + 1 in self._above:
            self._floor += 1
            self._above.remove(self._floor)
        return True


class WorkerControl:
    """Main's command stream to one incarnation of one worker.

    `submit` never awaits: a critical section can enqueue under its lock (I8).
    It sends a gated command at once if its slot is free, and otherwise holds it
    until the reply that frees the slot; `reevaluate` then decides what, if
    anything, still goes (`None` withdraws it). Held intents keep their wire order:
    only the newest can absorb a later one of its type (R14), and a repeat joins the
    outstanding command only with nothing held between them.

    A slot is freed by its command's reply, by a `slot_state` showing the slot has
    moved past that command (R13), or by the stream's end; while a resync is pending,
    what it held still waits for the snapshot. `on_deadline` says a
    command is late and changes nothing, because it may still be running (G4): it
    is the cue to probe `slot_status`, and a report showing no progress leaves the
    slot as it is.

    Events are applied by `on_event`, which must not await, in `seq` order. A
    gap reaches `on_seq_gap` once, and nothing past it is applied or acked, nor
    any state-changing command sent, until a `snapshot` arrives: the caller asks
    for one (`resync`). A rejected frame also answers no command. The snapshot sets
    `seq` back in step, ends each outstanding command it shows is over, and lets
    the held ones go, each re-evaluated (C2 §3, Resync). An obligation is applied
    once by its `event_id` however often the worker sends it (LD21), and acked
    each time, in batches; `on_duplicate` hears of one applied already.

    `on_reply` hears every reply the same way, as it is read, a late one too: a
    future's callback runs a turn later, behind any event already read, and a
    worker's events follow from the replies before them.

    The stream lives as long as the incarnation does: when it ends, whatever is
    outstanding or held fails at once, and a new incarnation gets a new instance.
    Main ends it the moment it knows the process is gone (`end`, T14): a frame read
    after that, however long ago it was sent, is about a process that no longer
    exists, so it is applied nowhere and only reported (`on_after_end`).
    """

    def __init__(
        self,
        socket_path: str | Path,
        *,
        envelope: ControlEnvelope,
        worker_count: int,
        on_event: Callable[[Frame], None] = _ignore,
        on_reply: Callable[[Frame], None] = _ignore,
        on_seq_gap: Callable[[int, int], None] = _ignore,
        on_deadline: Callable[[Intent], None] = _ignore,
        on_duplicate: Callable[[Frame], None] = _ignore,
        on_after_end: Callable[[Frame], None] = _ignore,
        reevaluate: Callable[[Intent, Frame], Intent | None] = _unchanged,
        deadlines: Mapping[str, float] | None = None,
        ack_window_s: float = ACK_WINDOW_S,
    ) -> None:
        self._socket_path = str(socket_path)
        self._envelope = envelope
        self._worker_count = worker_count
        self._on_event = on_event
        self._on_reply = on_reply
        self._on_seq_gap = on_seq_gap
        self._on_deadline = on_deadline
        self._on_duplicate = on_duplicate
        self._on_after_end = on_after_end
        self._reevaluate = reevaluate
        self._deadlines = deadlines or {}
        self._ack_window_s = ack_window_s
        self._writer: asyncio.StreamWriter | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._failure: WorkerUnavailable | None = None
        self._requests: dict[str, _Request] = {}
        self._lines: dict[str, _SlotLine] = {}
        self._next_seq = 1
        self._resync_owed = False
        self._applied = _Applied()
        self._unacked: list[object] = []
        self._ack_timer: asyncio.TimerHandle | None = None

    @property
    def resync_pending(self) -> bool:
        """From a gap until a `snapshot` is read: nothing past it is applied."""
        return self._resync_owed

    async def connect(self) -> None:
        """Open the stream; raises `WorkerUnavailable("connect")` if nobody answers."""
        try:
            reader, writer = await asyncio.open_unix_connection(self._socket_path)
        except OSError as exc:
            raise WorkerUnavailable("connect") from exc
        self._writer = writer
        self._reader_task = asyncio.create_task(
            self._read_stream(reader, writer), name="worker-control-reader"
        )

    def submit(self, intent: Intent) -> asyncio.Future[Frame]:
        """The future of `intent`'s reply, however late it comes.

        It resolves with the `slot_state` that reconciled the command, if a report
        ended it first; a caller tells the two apart by the frame's type. It fails
        with `WorkerUnavailable`: `invalid_request` for an intent outside the
        contract, `withdrawn` for one re-evaluation dropped, and otherwise the way
        the stream ended. Coalesced intents share one future.
        """
        contract = CATALOGUE.get(intent.type)
        if contract is None or contract.kind != "command":
            raise ValueError(f"{intent.type} is not a command")
        request = self._new_request(intent)
        try:
            encoded = self._encoded(request)
        except WorkerUnavailable as exc:
            self._fail(request, exc)
            return request.reply
        if self._writer is None or self._writer.is_closing():
            self._fail(request, self._failure or WorkerUnavailable("socket"))
            return request.reply
        if not contract.gated:
            self._send(request, encoded)
            return request.reply
        slot = cast(str, intent.body["slot"])
        line = self._lines.setdefault(slot, _SlotLine())
        outstanding = line.outstanding
        # While a resync is pending it waits, to go against the snapshot (§3).
        if outstanding is None and not self._resync_owed:
            line.outstanding = request
            self._send(request, encoded)
            return request.reply
        if (
            outstanding is not None
            and contract.joins
            and not line.held
            and outstanding.intent.type == intent.type
        ):
            return outstanding.reply
        newest = line.held[-1] if line.held else None
        if newest is None or newest.intent.type != intent.type:
            line.held.append(request)
            return request.reply
        newest.intent = _coalesced(newest.intent, intent)
        return newest.reply

    def notify(
        self,
        message_type: str,
        *,
        account_id: str | None,
        body: Mapping[str, object],
    ) -> None:
        """Send a message nothing answers; raises `WorkerUnavailable` if it cannot."""
        if CATALOGUE[message_type].kind != "notice":
            raise ValueError(f"{message_type} is not a notice")
        writer = self._writer
        if writer is None or writer.is_closing():
            raise WorkerUnavailable("socket")
        header = self._envelope.stamped(message_type, account_id=account_id, body=body)
        writer.write(encode_frame(header, worker_count=self._worker_count))

    def is_outstanding(self, intent: Intent) -> bool:
        """Whether `intent` was sent and has not been answered or reconciled."""
        line = self._lines.get(cast(str, intent.body["slot"]))
        return (
            line is not None
            and line.outstanding is not None
            and line.outstanding.intent is intent
        )

    def _new_request(self, intent: Intent) -> _Request:
        reply = asyncio.get_running_loop().create_future()
        reply.add_done_callback(_take_exception)
        return _Request(intent, uuid.uuid4().hex, reply)

    def _deadline_of(self, intent: Intent) -> float:
        return self._deadlines.get(intent.type, CATALOGUE[intent.type].deadline_s)

    def _encoded(self, request: _Request) -> bytes:
        intent = request.intent
        try:
            return encode_frame(
                self._envelope.stamped(
                    intent.type,
                    account_id=intent.account_id,
                    body=intent.body,
                    request_id=request.request_id,
                    deadline_ms=round(self._deadline_of(intent) * 1000),
                    trace=intent.trace,
                ),
                worker_count=self._worker_count,
            )
        except ProtocolError as exc:
            raise WorkerUnavailable("invalid_request") from exc

    def _send(self, request: _Request, encoded: bytes) -> None:
        writer = self._writer
        if writer is None or writer.is_closing():
            raise WorkerUnavailable("socket")
        writer.write(encoded)
        self._requests[request.request_id] = request
        request.expiry = asyncio.get_running_loop().call_later(
            self._deadline_of(request.intent), self._on_deadline, request.intent
        )

    def _fail(self, request: _Request, failure: WorkerUnavailable) -> None:
        if request.expiry is not None:
            request.expiry.cancel()
        if not request.reply.done():
            request.reply.set_exception(failure)

    async def _read_stream(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        failure = WorkerUnavailable("socket")
        try:
            while True:
                self._receive(await read_frame(reader, worker_count=self._worker_count))
        except (OSError, ProtocolError) as exc:
            failure.__cause__ = exc
        finally:
            self._end_stream(failure)
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    def _end_stream(self, failure: WorkerUnavailable) -> None:
        if self._failure is not None:
            return
        self._failure = failure
        self._writer = None
        if self._ack_timer is not None:
            self._ack_timer.cancel()
            self._ack_timer = None
        requests, self._requests = self._requests, {}
        lines, self._lines = self._lines, {}
        for request in requests.values():
            self._fail(request, failure)
        for line in lines.values():
            for request in line.held:
                self._fail(request, failure)

    def _receive(self, frame: Frame) -> None:
        if self._failure is not None:
            # Buffered before the end and read only now: nothing waits on it here.
            self._on_after_end(frame)
            return
        header = frame.header
        contract = CATALOGUE.get(cast(str, header["type"]))
        if contract is None or contract.kind in ("command", "notice"):
            raise ProtocolError("invalid_message", "main takes replies and events only")
        if "seq" in header:
            if not self._in_sequence(cast(int, header["seq"])):
                return
            event_id = header.get("event_id")
            if event_id is not None and not self._applied.first(
                cast(list[int], event_id)[1]
            ):
                # Applied when it first came: the worker missed the ack, so ack again.
                self._owe_ack(event_id)
                self._on_duplicate(frame)
                return
            self._on_event(frame)
            if event_id is not None:
                self._owe_ack(event_id)
        self._settle(frame)

    def _in_sequence(self, seq: int) -> bool:
        if seq < self._next_seq:
            return False
        if seq > self._next_seq or self._resync_owed:
            if not self._resync_owed:
                self._resync_owed = True
                self._on_seq_gap(self._next_seq, seq)
            return False
        self._next_seq += 1
        return True

    def _settle(self, frame: Frame) -> None:
        if frame.header["type"] == "snapshot":
            self._resynced(frame)
            return
        self._on_reply(frame)
        request_id = frame.header.get("request_id")
        request = self._requests.pop(cast(str, request_id), None)
        if request is None:
            return
        self._complete(request, frame)
        if frame.header["type"] == "slot_state":
            self._reconcile(frame)

    def _resynced(self, snapshot: Frame) -> None:
        """§3: back in step from the snapshot on; what it shows over ends, then the rest.

        Every event up to `as_of_seq` came before it on this stream, and what was
        ignored of them is either in the snapshot or replayed behind it. `on_reply`
        adopts it first, so what is let go afterwards goes against what is true now.
        """
        body = cast(Mapping[str, object], snapshot.header["body"])
        self._next_seq = cast(int, body["as_of_seq"]) + 1
        self._resync_owed = False
        outstanding = [
            line.outstanding
            for line in self._lines.values()
            if line.outstanding is not None
        ]
        self._on_reply(snapshot)
        request = self._requests.pop(cast(str, snapshot.header["request_id"]), None)
        if request is not None:
            self._complete(request, snapshot)
        # Every ask before this one is answered by it, a missed one's future included.
        for asked in [
            asked for asked in self._requests.values() if asked.intent.type == "resync"
        ]:
            del self._requests[asked.request_id]
            self._complete(asked, snapshot)
        reported = {
            cast(str, entry["slot"]): (cast(int, entry["v"]), cast(str, entry["state"]))
            for entry in cast(list[Mapping[str, object]], body["slots"])
        }
        for request in outstanding:
            slot = cast(str, request.intent.body["slot"])
            line = self._lines.get(slot)
            if line is None or line.outstanding is not request:
                continue
            version, state = reported.get(slot, (0, _TERMINAL_STATE))
            if _moved_past(request.intent, version, state):
                del self._requests[request.request_id]
                self._complete(request, snapshot)
        for slot, line in tuple(self._lines.items()):
            if line.outstanding is None and line.held:
                self._free_slot(slot, snapshot)

    def _complete(self, request: _Request, frame: Frame) -> None:
        if request.expiry is not None:
            request.expiry.cancel()
        if not request.reply.done():
            request.reply.set_result(frame)
        if CATALOGUE[request.intent.type].gated:
            self._free_slot(cast(str, request.intent.body["slot"]), frame)

    def _reconcile(self, report: Frame) -> None:
        """Main adopts what a probe reports, so it ends a command it shows is over."""
        body = cast(Mapping[str, object], report.header["body"])
        line = self._lines.get(cast(str, body["slot"]))
        request = None if line is None else line.outstanding
        if request is not None and _moved_past(
            request.intent, cast(int, body["v"]), cast(str, body["state"])
        ):
            del self._requests[request.request_id]
            self._complete(request, report)

    def _free_slot(self, slot: str, reply: Frame) -> None:
        line = self._lines[slot]
        line.outstanding = None
        if self._resync_owed and line.held:
            # What is held goes against the snapshot, never a reply read past a gap.
            return
        while line.held:
            request = line.held.popleft()
            intent = self._reevaluate(request.intent, reply)
            if intent is None:
                self._fail(request, WorkerUnavailable("withdrawn"))
                continue
            request.intent = intent
            try:
                self._send(request, self._encoded(request))
            except WorkerUnavailable as exc:
                self._fail(request, exc)
                continue
            line.outstanding = request
            return
        del self._lines[slot]

    def _owe_ack(self, event_id: object) -> None:
        self._unacked.append(event_id)
        if len(self._unacked) >= MAX_EVENT_IDS:
            self._flush_acks()
        elif self._ack_timer is None:
            self._ack_timer = asyncio.get_running_loop().call_later(
                self._ack_window_s, self._flush_acks
            )

    def _flush_acks(self) -> None:
        if self._ack_timer is not None:
            self._ack_timer.cancel()
            self._ack_timer = None
        event_ids, self._unacked = self._unacked, []
        # A lost ack is safe: the outbox keeps the event, and the resync replays it.
        with suppress(WorkerUnavailable):
            self.notify("ack", account_id=None, body={"event_ids": event_ids})

    def end(self) -> None:
        """End the stream now, from main's side, with no await (T14, LD10).

        Whatever is outstanding or held fails with `closed`, and no frame read from
        here on is applied. `close` still lets go of the socket and the reader.
        """
        self._end_stream(WorkerUnavailable("closed"))

    async def close(self) -> None:
        """End the stream, failing whatever is outstanding or held with `closed`."""
        writer = self._writer
        # Here, not in the reader: one cancelled before its first step runs nothing.
        self.end()
        task, self._reader_task = self._reader_task, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        if writer is not None:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()
