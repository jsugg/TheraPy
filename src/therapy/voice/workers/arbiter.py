"""Main's side of the arbitration: the table, its clock, and who hears what (C2 §6.6).

`ArbitrationTable` decides and this carries it out, as `SessionClosings` does the
closings. A worker's report goes in as one call on main's loop (R11), and what comes
back goes out at once: a new state to every worker and to main's own readers, a
grant to whoever asked. Time alone changes the table too, so one timer is armed at
its `next_wake`, past the same reading the table decided at.

Main runs housekeeping as well: catch-up, manual finalize, a closing no worker can
take (preflight list 2, row 8). As this process's `foreground.Arbiter` it reads the
table directly and asks it as `MAIN`, through the one queue every process shares.

The 30 s settle after a conversation ends lives in the table too, as one of its lulls:
counted from the ending as main hears of it, its `finalize_request` included, because
a closing can start in a worker that never saw that conversation end.

What goes wrong around the table must not wedge it. A grant no worker can hear is
given back at once, or the one queue would wait `queue_s` for nobody; a timer whose
work raised is armed again; a dead incarnation leaves nothing behind; and closing
ends main's own waits, so its housekeeping stops at shutdown and stays owed.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
import zlib
from collections import deque
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Final, Protocol

from therapy.observability.logging import emit_event
from therapy.voice.foreground import Activity
from therapy.voice.workers.arbitration import (
    MAIN,
    AdmissionGrant,
    ArbitrationBounds,
    ArbitrationEffect,
    ArbitrationKey,
    ArbitrationState,
    ArbitrationTable,
    HoldId,
    JobId,
    RestoredForeground,
)
from therapy.voice.workers.dispatch_state import AccountId, Incarnation, SlotId

#: What the machine is doing for whom, as main decides it.
ARBITRATION_EVENT: Final = "voice.arbitration"


class ArbitrationWorkers(Protocol):
    """What the arbiter asks of the dispatcher, which has the streams."""

    def broadcast(self, state: ArbitrationState) -> None: ...

    def grant(self, to: ArbitrationKey, job: JobId) -> bool:
        """Whether it reached the incarnation that asked."""
        ...


@dataclass(frozen=True, slots=True)
class _Asked:
    kind: str
    at: float
    incarnation: Incarnation | None


class MainArbiter:
    """The one queue for the machine, and every slot's foreground, for one boot."""

    def __init__(
        self,
        *,
        bounds: ArbitrationBounds,
        workers: ArbitrationWorkers,
        clock: Callable[[], float],
        on_foreground_change: Callable[[bool], None] | None = None,
    ) -> None:
        self._table = ArbitrationTable(bounds)
        self._workers = workers
        self._clock = clock
        self._on_foreground_change = on_foreground_change
        self._last_local_foreground = False
        #: Slots the table holds a foreground of, so one `DispatchState` lost goes too.
        self._reporting: set[SlotId] = set()
        self._asked: dict[tuple[SlotId | None, JobId], _Asked] = {}
        self._mine: dict[JobId, asyncio.Future[None]] = {}
        self._timer: asyncio.TimerHandle | None = None
        self._armed_for: float | None = None
        self._closed = False

    def set_on_foreground_change(self, callback: Callable[[bool], None] | None) -> None:
        self._on_foreground_change = callback

    @property
    def local_foreground_active(self) -> bool:
        """Whether THIS boot (excluding relayed external holds) holds speech foreground."""
        state = self._table.state
        return state.owner_waiting or any(
            not str(hold).startswith("external:") for hold in state.foreground_holds
        )

    @staticmethod
    def _external_key(source_boot_id: str) -> ArbitrationKey:
        tag = f"__external__:{source_boot_id}"
        # Negative integer sentinel so external holds never collide with positive worker SlotIds.
        external_slot = SlotId(-1 - (zlib.crc32(source_boot_id.encode("utf-8")) & 0x3FFFFFFF))
        return ArbitrationKey(
            account=AccountId("__external__"),
            session=None,
            slot=external_slot,
            generation=None,
            incarnation=Incarnation(tag),
        )

    def set_external_foreground(
        self,
        source_boot_id: str,
        active: bool,
        *,
        ttl_s: float = 5.0,
    ) -> None:
        """Apply or clear a relayed foreground hold from another overlapping boot."""
        now = self._clock()
        key = self._external_key(source_boot_id)
        if active:
            ttl_ms = max(1, int(ttl_s * 1000))
            effects = self._table.hold_acquired(
                key,
                HoldId(f"external:{source_boot_id}"),
                kind="external_foreground",
                ttl_ms=ttl_ms,
                now=now,
            )
        else:
            effects = self._table.slot_ended(key.slot, now=now)
        self._carry_out(effects, now)

    def clear_external_foreground(self, source_boot_id: str) -> None:
        """Immediately release any external foreground hold from a dead/exited boot."""
        self.set_external_foreground(source_boot_id, False)

    @property
    def state(self) -> ArbitrationState:
        """The last broadcast, for a worker that has just attached."""
        return self._table.state

    # What workers report, each already keyed by the dispatcher.

    def activity(self, key: ArbitrationKey, activity: str, turn_id: str | None) -> None:
        now = self._clock()
        self._reporting.add(key.slot)
        if activity == "connecting":
            effects = self._table.connecting(key, now=now)
        elif activity == "connected":
            effects = self._table.connected(key, now=now)
        elif activity == "spoke" and turn_id is not None:
            effects = self._table.spoke(key, turn_id, now=now)
        elif activity == "answered":
            effects = self._table.answered(key, turn_id, now=now)
        elif activity == "conversation_ended":
            effects = self._table.conversation_ended(key, now=now)
        else:
            raise ValueError(f"no such activity: {activity!r}")
        self._carry_out(effects, now)

    def conversation_ended(self, key: ArbitrationKey) -> None:
        """A conversation asked for its closing: the settle counts from here."""
        now = self._clock()
        self._carry_out(self._table.conversation_ended(key, now=now), now)

    def hold_acquired(
        self, key: ArbitrationKey, hold: HoldId, *, kind: str, ttl_ms: int
    ) -> None:
        now = self._clock()
        self._reporting.add(key.slot)
        self._carry_out(
            self._table.hold_acquired(key, hold, kind=kind, ttl_ms=ttl_ms, now=now),
            now,
        )

    def hold_released(self, key: ArbitrationKey, hold: HoldId) -> None:
        now = self._clock()
        self._carry_out(self._table.hold_released(key, hold, now=now), now)

    def snapshot_restored(self, foregrounds: tuple[RestoredForeground, ...]) -> None:
        """What a snapshot says its slots' foreground is now (§3 resync, §6.6), all at
        once: settled, broadcast and granted from once every slot is in."""
        for foreground in foregrounds:
            if foreground.owed or foreground.holds:
                self._reporting.add(foreground.key.slot)
        now = self._clock()
        self._carry_out(self._table.restored(foregrounds, now=now), now)

    def admission_requested(
        self, job: JobId, kind: str, *, by: ArbitrationKey | None
    ) -> None:
        now = self._clock()
        self._asked.setdefault(
            (None if by is None else by.slot, job),
            _Asked(kind, now, None if by is None else by.incarnation),
        )
        emit_event(
            ARBITRATION_EVENT,
            component="voice",
            operation="admission",
            outcome="asked",
            artifact=kind,
            incarnation=None if by is None else by.incarnation,
        )
        self._carry_out(self._table.admission_requested(job, kind, by=by, now=now), now)

    def admission_released(self, job: JobId, *, by: ArbitrationKey | None) -> None:
        now = self._clock()
        self._asked.pop((None if by is None else by.slot, job), None)
        self._carry_out(self._table.admission_released(job, by=by, now=now), now)

    # What main itself learns.

    def slots_lost(self, alive: Callable[[SlotId], bool]) -> None:
        """RETIRED or DEAD: whatever path took it, its foreground goes (§6.6)."""
        for slot in tuple(self._reporting):
            if not alive(slot):
                self._reporting.discard(slot)
                now = self._clock()
                self._carry_out(self._table.slot_ended(slot, now=now), now)

    def incarnation_dead(self, incarnation: Incarnation) -> None:
        self._asked = {
            ref: asked
            for ref, asked in self._asked.items()
            if asked.incarnation != incarnation
        }
        now = self._clock()
        self._carry_out(self._table.incarnation_dead(incarnation, now=now), now)

    def close(self) -> None:
        """Shutdown: main's own waits end as cancelled, so what they were for stays owed."""
        self._closed = True
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        for waiter in self._mine.values():
            waiter.cancel()

    # `foreground.Arbiter`, for main's own process.

    def report(self, activity: Activity, turn_id: str | None) -> None:
        """Main hosts no conversation (S7f), so it has no foreground of its own."""
        del activity, turn_id

    def hold_taken(self, hold: object, ttl_s: float) -> None:
        del hold, ttl_s

    def hold_given_back(self, hold: object) -> None:
        del hold

    @property
    def owner_waiting(self) -> bool:
        return self._table.state.owner_waiting

    @property
    def floor_held(self) -> bool:
        return bool(self._table.state.foreground_holds)

    def turn_at_the_machine(self, kind: str) -> AbstractAsyncContextManager[None]:
        return self._mains_turn(kind)

    @asynccontextmanager
    async def _mains_turn(self, kind: str) -> AsyncGenerator[None]:
        job = JobId(uuid.uuid4().hex)
        granted = asyncio.get_running_loop().create_future()
        self._mine[job] = granted
        try:
            if self._closed:
                granted.cancel()
            else:
                self.admission_requested(job, kind, by=MAIN)
            await granted
            yield
        finally:
            del self._mine[job]
            self.admission_released(job, by=MAIN)

    # Carrying out what the table decided.

    def _carry_out(self, effects: tuple[ArbitrationEffect, ...], now: float) -> None:
        """In order; what giving back an undelivered grant decides joins the end.

        `now` is the reading the table decided at, and the one it is re-armed from: a
        later reading could pass a moment the table still keeps, which `next_wake`
        would then leave unarmed.
        """
        pending = deque(effects)
        while pending:
            effect = pending.popleft()
            if isinstance(effect, ArbitrationState):
                self._note_state(effect)
                self._workers.broadcast(effect)
                local_active = self.local_foreground_active
                if local_active != self._last_local_foreground:
                    self._last_local_foreground = local_active
                    if self._on_foreground_change is not None:
                        self._on_foreground_change(local_active)
                continue
            self._note_grant(effect)
            if effect.to is None:
                waiter = self._mine.get(effect.job_id)
                if waiter is not None and not waiter.done():
                    waiter.set_result(None)
            elif not self._workers.grant(effect.to, effect.job_id):
                pending.extend(self._undelivered(effect.to, effect.job_id, now))
        self._rearm(now)

    def _undelivered(
        self, to: ArbitrationKey, job: JobId, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        """Its incarnation cannot hear it: the machine is not left running for nobody.

        Given back as part of the decision that granted it, so at the same reading.
        """
        asked = self._asked.pop((to.slot, job), None)
        emit_event(
            ARBITRATION_EVENT,
            severity=logging.WARNING,
            component="voice",
            operation="admission",
            outcome="undelivered",
            artifact=None if asked is None else asked.kind,
            incarnation=to.incarnation,
        )
        return self._table.admission_released(job, by=to, now=now)

    def _rearm(self, now: float) -> None:
        """Arm for the first moment past `now`, the reading the table settled at.

        Every moment up to `now` was settled, so none is lost; the delay counts from
        the clock as it reads by the time the timer is armed.
        """
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._closed:
            return
        wake = self._table.next_wake(now)
        self._armed_for = wake
        if wake is not None:
            self._timer = asyncio.get_running_loop().call_later(
                max(0.0, wake - self._clock()), self._time_passed
            )

    def _time_passed(self) -> None:
        self._timer = None
        armed_for, reading = self._armed_for, self._clock()
        # The loop judged the moment come. Its clock and this one are both monotonic
        # but can disagree (`clock.now` across CPUs, the loop's ms timers), so a
        # reading short of the moment settles at it rather than firing again.
        now = reading if armed_for is None else max(reading, armed_for)
        try:
            self._carry_out(self._table.time_passed(now), now)
        except Exception as exc:
            # A timer's callback has nobody above it: say so, keep the loop, and
            # wake again, or nothing but the next report would move the queue.
            emit_event(
                ARBITRATION_EVENT,
                severity=logging.ERROR,
                component="voice",
                operation="time_passed",
                outcome="error",
                error_type=type(exc).__name__,
                exc=exc,
            )
            self._rearm(now)
        if armed_for is not None and reading < armed_for:
            # Read as early. Dropped is a moment neither settled nor armed again, so
            # what it was for would never pass; settling at the moment rules it out.
            dropped = now < armed_for and (
                self._armed_for is None or self._armed_for > armed_for
            )
            emit_event(
                ARBITRATION_EVENT,
                severity=logging.WARNING if dropped else logging.INFO,
                component="voice",
                operation="time_passed",
                outcome="early_dropped" if dropped else "early",
                duration_ms=round((armed_for - reading) * 1000, 3),
            )

    @staticmethod
    def _note_state(state: ArbitrationState) -> None:
        emit_event(
            ARBITRATION_EVENT,
            component="voice",
            operation="state",
            outcome="owner_waiting" if state.owner_waiting else "owner_not_waiting",
            count=len(state.foreground_holds),
        )

    def _note_grant(self, grant: AdmissionGrant) -> None:
        by = grant.to
        asked = self._asked.get((None if by is None else by.slot, grant.job_id))
        emit_event(
            ARBITRATION_EVENT,
            component="voice",
            operation="grant",
            outcome="main" if by is None else "worker",
            artifact=None if asked is None else asked.kind,
            waited_total_ms=None
            if asked is None
            else round((self._clock() - asked.at) * 1000, 3),
            incarnation=None if by is None else by.incarnation,
        )
