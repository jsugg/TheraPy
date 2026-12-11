"""A worker's copy of main's arbitration, and its reports to main (C2 §6.6, LD22).

Main broadcasts `arbitration_state` on every change, and this keeps the last one:
`floor` reads its holds, `attention` its `owner_waiting`, so a closing here gives
way to an owner waiting in any process. What this process's conversations do goes
the other way, as events of the slot each belongs to, and a model call of
housekeeping runs only once main answers its `admission_request` (I14).

A report names its slot, so the work carries one: each slot's commands run under
`for_slot`, and whatever its peer and pipeline start inherits it (`foreground`).
Work naming none still reads main's word, but reports nothing and is admitted to
nothing: a call that cannot be keyed must not pass for one main has seen. Once the
host closes, main is stopping too, and a report of such work is expected (R19).
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Protocol, cast

from therapy.inference.protocol import ProtocolError
from therapy.observability.logging import emit_event
from therapy.voice.foreground import Activity, Arbiter

if TYPE_CHECKING:
    from therapy.voice.workers.service import CommandExecutor

#: Something this process's arbitration could not say or do.
ARBITRATION_EVENT: Final = "worker.arbitration"
_HOLD_KIND: Final = "floor"
#: What a slot reports of its foreground; a snapshot carries what they left (§3).
_FOREGROUND_REPORTS: Final = frozenset({"activity", "hold_acquire", "hold_release"})


class ReportingSlot(Protocol):
    """The slot a report is made for, at its version now."""

    @property
    def id(self) -> str: ...

    @property
    def account(self) -> str: ...

    @property
    def v(self) -> int: ...


@dataclass(frozen=True, slots=True)
class SlotRef:
    """A slot this worker no longer holds, such as one `finalize_start` names (R16)."""

    id: str
    account: str
    v: int = 0


class UnattributedHousekeeping(RuntimeError):
    """A model call of housekeeping named no slot, so main cannot be asked for it."""


@dataclass(frozen=True, slots=True)
class _Hold:
    slot: ReportingSlot
    hold_id: str


@dataclass(slots=True)
class _Reported:
    """One slot's foreground as this worker has put it on the stream: what a snapshot
    gives main back after a gap (§3), since `activity` and holds are not replayed."""

    owed: set[str] = field(default_factory=set[str])
    #: Each hold's kind, and when its TTL runs out here.
    holds: dict[str, tuple[str, float]] = field(
        default_factory=dict[str, tuple[str, float]]
    )


def _body(header: Mapping[str, object]) -> Mapping[str, object]:
    return cast(Mapping[str, object], header["body"])


class ArbitrationMirror:
    """Main's last word, and the way to it, for one worker process."""

    def __init__(self, executor: CommandExecutor) -> None:
        self._executor = executor
        self._owner_waiting = False
        self._holds: tuple[str, ...] = ()
        self._generation = -1
        self._taken: dict[object, _Hold] = {}
        self._grants: dict[str, asyncio.Future[None]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closing = False
        self._reported: dict[str, _Reported] = {}

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        """The loop the stream is written from; a report from elsewhere goes there."""
        self._loop = loop

    def closing(self) -> None:
        """The host is closing because main is: a report naming no slot is expected."""
        self._closing = True

    def for_slot(self, slot: ReportingSlot) -> Arbiter:
        return _SlotArbiter(self, slot)

    @property
    def unattributed(self) -> Arbiter:
        """For the process: main's word for anyone, reports from no one."""
        return _SlotArbiter(self, None)

    @property
    def owner_waiting(self) -> bool:
        return self._owner_waiting

    @property
    def floor_held(self) -> bool:
        return bool(self._holds)

    # Notices from main, as the stream reads them.

    def state_heard(self, header: Mapping[str, object]) -> None:
        body = _body(header)
        generation = cast(int, body["generation"])
        if generation <= self._generation:
            return
        self._generation = generation
        self._owner_waiting = cast(bool, body["owner_waiting"])
        self._holds = tuple(cast("list[str]", body["foreground_holds"]))

    def foreground_of(self, slot_id: str) -> dict[str, object]:
        """`snapshot`'s word on this slot's foreground, as of the last event sent."""
        reported = self._reported.get(slot_id, _Reported())
        now = time.monotonic()
        holds = [
            {"hold_id": hold_id, "kind": kind, "ttl_ms": round((expires - now) * 1000)}
            for hold_id, (kind, expires) in reported.holds.items()
            if expires > now
        ]
        return {"owed": sorted(reported.owed), "holds": holds}

    def slot_over(self, slot_id: str) -> None:
        """The slot is let go of; main drops its foreground as it hears so (§6.6)."""
        self._reported.pop(slot_id, None)

    def grant_heard(self, header: Mapping[str, object]) -> None:
        """One no longer waited on has been released already, and main drops it."""
        waiter = self._grants.get(cast(str, _body(header)["job_id"]))
        if waiter is not None and not waiter.done():
            waiter.set_result(None)

    # What `_SlotArbiter` sends.

    def report(
        self, slot: ReportingSlot, activity: Activity, turn_id: str | None
    ) -> None:
        extra: dict[str, object] = {} if turn_id is None else {"turn_id": turn_id}
        self._send("activity", slot, kind=activity, **extra)

    def hold_taken(self, slot: ReportingSlot, hold: object, ttl_s: float) -> None:
        taken = _Hold(slot, uuid.uuid4().hex)
        self._taken[hold] = taken
        self._send(
            "hold_acquire",
            slot,
            hold_id=taken.hold_id,
            kind=_HOLD_KIND,
            ttl_ms=round(ttl_s * 1000),
        )

    def hold_given_back(self, hold: object) -> None:
        """Back for the slot that took it, whatever work gives it back."""
        taken = self._taken.pop(hold, None)
        if taken is not None:
            self._send("hold_release", taken.slot, hold_id=taken.hold_id)

    @asynccontextmanager
    async def admitted(self, slot: ReportingSlot, kind: str) -> AsyncGenerator[None]:
        """Asked for this one call, and given back however it ends."""
        job = uuid.uuid4().hex
        granted = asyncio.get_running_loop().create_future()
        self._grants[job] = granted
        try:
            self._executor.emit(
                "admission_request",
                account_id=slot.account,
                body={"slot": slot.id, "v": slot.v, "job_id": job, "kind": kind},
            )
            await granted
            yield
        finally:
            del self._grants[job]
            self._send("admission_release", slot, job_id=job)

    def unattributed_report(self, what: str) -> None:
        """Main never hears it: a defect, unless the host is closing (R19)."""
        if self._closing:
            self._unattributed(what, logging.INFO, "after_shutdown")
        else:
            self._unattributed(what, logging.ERROR, "unattributed")

    def unattributed_housekeeping(self, kind: str) -> UnattributedHousekeeping:
        """Refused whenever asked: no call is admitted without a slot (I14)."""
        self._unattributed("admission_request", logging.ERROR, "unattributed")
        return UnattributedHousekeeping(kind)

    @staticmethod
    def _unattributed(what: str, severity: int, outcome: str) -> None:
        emit_event(
            ARBITRATION_EVENT,
            severity=severity,
            component="worker",
            operation=what,
            outcome=outcome,
        )

    def _send(self, message_type: str, slot: ReportingSlot, **fields: object) -> None:
        """On the stream's loop, which keeps `seq` in one order, from wherever asked."""
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        loop = self._loop
        if loop is not None and running is not loop and not loop.is_closed():
            loop.call_soon_threadsafe(self._emit, message_type, slot, fields)
            return
        self._emit(message_type, slot, fields)

    def _emit(
        self, message_type: str, slot: ReportingSlot, fields: Mapping[str, object]
    ) -> None:
        try:
            self._executor.emit(
                message_type,
                account_id=slot.account,
                body={"slot": slot.id, "v": slot.v, **fields},
            )
            self._note(message_type, slot.id, fields)
        except ProtocolError as exc:
            emit_event(
                ARBITRATION_EVENT,
                severity=logging.ERROR,
                component="worker",
                operation=message_type,
                outcome="error",
                error_type=type(exc).__name__,
            )

    def _note(
        self, message_type: str, slot_id: str, fields: Mapping[str, object]
    ) -> None:
        """Kept as sent, on the stream's loop, so it is what a snapshot is as of."""
        if message_type not in _FOREGROUND_REPORTS:
            return
        reported = self._reported.setdefault(slot_id, _Reported())
        turn_id = cast("str | None", fields.get("turn_id"))
        if message_type == "activity" and fields["kind"] == "spoke" and turn_id:
            reported.owed.add(turn_id)
        elif message_type == "activity" and fields["kind"] == "answered":
            if turn_id is None:
                reported.owed.clear()
            else:
                reported.owed.discard(turn_id)
        elif message_type == "hold_acquire":
            ttl_s = cast(int, fields["ttl_ms"]) / 1000
            reported.holds[cast(str, fields["hold_id"])] = (
                cast(str, fields["kind"]),
                time.monotonic() + ttl_s,
            )
        elif message_type == "hold_release":
            reported.holds.pop(cast(str, fields["hold_id"]), None)


class _SlotArbiter:
    """`foreground.Arbiter` for the work of one slot, or of none."""

    def __init__(self, mirror: ArbitrationMirror, slot: ReportingSlot | None) -> None:
        self._mirror = mirror
        self._slot = slot

    def report(self, activity: Activity, turn_id: str | None) -> None:
        if self._slot is None:
            self._mirror.unattributed_report(activity)
        else:
            self._mirror.report(self._slot, activity, turn_id)

    def hold_taken(self, hold: object, ttl_s: float) -> None:
        if self._slot is None:
            self._mirror.unattributed_report("hold_acquire")
        else:
            self._mirror.hold_taken(self._slot, hold, ttl_s)

    def hold_given_back(self, hold: object) -> None:
        self._mirror.hold_given_back(hold)

    @property
    def owner_waiting(self) -> bool:
        return self._mirror.owner_waiting

    @property
    def floor_held(self) -> bool:
        return self._mirror.floor_held

    def turn_at_the_machine(self, kind: str) -> AbstractAsyncContextManager[None]:
        if self._slot is None:
            raise self._mirror.unattributed_housekeeping(kind)
        return self._mirror.admitted(self._slot, kind)
