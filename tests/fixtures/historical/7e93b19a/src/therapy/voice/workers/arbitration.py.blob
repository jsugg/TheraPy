"""Who the one machine is working for, across every process, as pure code (C2 §6.6).

`attention` and `floor` answer this inside one process, so split across workers a
finalizer in one, or in main, would not see the owner waiting on another. Main is
the arbiter (LD22): it keeps the foreground of every slot, and housekeeping in any
process, its own included, runs only on main's grant (I14). The machine is shared,
so nothing here is per account or per worker: a slot only owns what it reported.

As in `dispatch_state`, a report goes in as a method call, with the time passed in,
and what to send comes back as data, in order. Every method is one critical section
confined to main's event loop (R11), so nothing here takes a lock. Time alone also
changes things, so the dispatcher arms one timer for `next_wake` and calls
`time_passed`, and an event from a slot `DispatchState` has lost is its to drop.

This `generation` is the broadcast's own counter; a key's is the slot's `g`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, NewType

from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    SessionId,
    SlotId,
)

HoldId = NewType("HoldId", str)
JobId = NewType("JobId", str)

#: Who asks when the housekeeping is main's own; its grant comes back the same way.
MAIN: Final = None

_NEVER: Final = float("-inf")


@dataclass(frozen=True, slots=True, kw_only=True)
class ArbitrationKey:
    """Who reported something: LD22's key, and the incarnation that sent it.

    An entry is found by `slot` alone, which main never reuses, because the rest
    arrives during a slot's life: `session` at `session_bound`, `generation` at T4.
    """

    account: AccountId
    session: SessionId | None
    slot: SlotId
    generation: int | None
    incarnation: Incarnation


@dataclass(frozen=True, slots=True, kw_only=True)
class ArbitrationBounds:
    """How long each of `attention`'s waits may last, now applied for every process."""

    connecting_s: float
    settle_s: float
    quiet_s: float
    wait_s: float
    queue_s: float


@dataclass(frozen=True, slots=True, kw_only=True)
class ArbitrationState:
    """`arbitration_state`: `attention`'s question and `floor`'s, for the mirrors."""

    owner_waiting: bool
    foreground_holds: tuple[HoldId, ...]
    generation: int


@dataclass(frozen=True, slots=True)
class AdmissionGrant:
    """`admission_grant`; `to` says who to send it to, and is no part of the message."""

    job_id: JobId
    to: ArbitrationKey | None


@dataclass(frozen=True, slots=True)
class RestoredForeground:
    """One slot's turns owed and floor holds, with each hold's TTL left, as a snapshot
    reports them."""

    key: ArbitrationKey
    owed: tuple[str, ...]
    holds: dict[HoldId, tuple[str, int]]


type ArbitrationEffect = ArbitrationState | AdmissionGrant
type _JobRef = tuple[SlotId | None, JobId]


@dataclass(frozen=True, slots=True)
class _Hold:
    kind: str
    expires_at: float


@dataclass(slots=True)
class _Foreground:
    """What one slot has reported; going terminal drops all of it (§6.6)."""

    incarnation: Incarnation
    owed: set[str] = field(default_factory=set[str])
    connecting_until: float | None = None
    open_since: float | None = None
    holds: dict[HoldId, _Hold] = field(default_factory=dict[HoldId, _Hold])


@dataclass(slots=True, kw_only=True)
class _Job:
    id: JobId
    kind: str
    by: ArbitrationKey | None
    asked_at: float
    at_front_since: float | None = None


def _ref(job: JobId, by: ArbitrationKey | None) -> _JobRef:
    return (None if by is None else by.slot, job)


def _without(
    jobs: dict[_JobRef, _Job], incarnation: Incarnation
) -> dict[_JobRef, _Job]:
    return {
        ref: job
        for ref, job in jobs.items()
        if job.by is None or job.by.incarnation != incarnation
    }


class ArbitrationTable:
    """Every slot's foreground, and the one queue for the machine, for one boot.

    Jobs outlive their slot: `finalize_start` names a retired slot (§6.3), and
    `admission_release` waits in that slot's outbox (LD21). Only the death of the
    incarnation gives a job up.
    """

    def __init__(self, bounds: ArbitrationBounds) -> None:
        self._bounds = bounds
        self._slots: dict[SlotId, _Foreground] = {}
        self._queued: dict[_JobRef, _Job] = {}
        self._running: dict[_JobRef, _Job] = {}
        self._dead: set[Incarnation] = set()
        # The machine's, not a slot's: the settling is counted after a slot has gone.
        self._last_turn_at = _NEVER
        self._last_ended_at = _NEVER
        self._state = ArbitrationState(
            owner_waiting=False, foreground_holds=(), generation=0
        )

    # Queries.

    @property
    def state(self) -> ArbitrationState:
        """The last broadcast, for a worker that has just come up."""
        return self._state

    def next_wake(self, now: float) -> float | None:
        """When time alone can next change something, or None if it cannot."""
        moments = [
            *(
                hold.expires_at
                for slot in self._slots.values()
                for hold in slot.holds.values()
            ),
            *(
                slot.connecting_until
                for slot in self._slots.values()
                if slot.connecting_until is not None
            ),
            *self._job_moments(),
        ]
        return min((moment for moment in moments if moment > now), default=None)

    # Activity.

    def connecting(
        self, key: ArbitrationKey, *, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        slot = self._reporting(key)
        if slot is not None:
            slot.connecting_until = now + self._bounds.connecting_s
        return self._settled(now)

    def connected(
        self, key: ArbitrationKey, *, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        slot = self._reporting(key)
        if slot is not None:
            slot.connecting_until = None
            slot.open_since = now
        return self._settled(now)

    def spoke(
        self, key: ArbitrationKey, turn_id: str, *, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        """A turn is owed an answer; words are the proof this slot's peer came up."""
        slot = self._reporting(key)
        if slot is not None:
            slot.owed.add(turn_id)
            slot.connecting_until = None
            self._last_turn_at = now
        return self._settled(now)

    def answered(
        self, key: ArbitrationKey, turn_id: str | None, *, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        """With no id, every turn of this slot alone: `attention`'s clear-all."""
        slot = self._slots.get(key.slot)
        if slot is not None:
            if turn_id is None:
                slot.owed.clear()
            else:
                slot.owed.discard(turn_id)
            self._last_turn_at = now
        return self._settled(now)

    def conversation_ended(
        self, key: ArbitrationKey, *, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        self._last_ended_at = now
        slot = self._slots.get(key.slot)
        if slot is not None:
            slot.open_since = None
        return self._settled(now)

    # Holds.

    def hold_acquired(
        self, key: ArbitrationKey, hold: HoldId, *, kind: str, ttl_ms: int, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        """A repeat renews the TTL. `kind` decides nothing: its release names none."""
        slot = self._reporting(key)
        if slot is not None:
            slot.holds[hold] = _Hold(kind, expires_at=now + ttl_ms / 1000)
        return self._settled(now)

    def hold_released(
        self, key: ArbitrationKey, hold: HoldId, *, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        slot = self._slots.get(key.slot)
        if slot is not None:
            slot.holds.pop(hold, None)
        return self._settled(now)

    def restored(
        self, foregrounds: tuple[RestoredForeground, ...], *, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        """A snapshot's word on its slots' turns and holds, past a gap (§3).

        `activity` and holds are not replayed, so what a gap lost of them only this
        restores: a turn answered unseen stops holding the machine, and one spoken
        or a hold taken unseen starts to. Each hold keeps the TTL it has left. The
        whole snapshot goes in before anything is settled, so no grant goes out on
        the word of a slot restored before another's blocker is back. A turn found
        answered was answered at some moment the gap hid, so the quiet `answered`
        would have begun counts from now: late, never early.
        """
        for foreground in foregrounds:
            key = foreground.key
            slot = self._slots.get(key.slot)
            if slot is None and (foreground.owed or foreground.holds):
                slot = self._reporting(key)
            if slot is not None:
                if slot.owed - set(foreground.owed):
                    self._last_turn_at = now
                slot.owed = set(foreground.owed)
                slot.holds = {
                    hold: _Hold(kind, expires_at=now + ttl_ms / 1000)
                    for hold, (kind, ttl_ms) in foreground.holds.items()
                }
        return self._settled(now)

    # Admission.

    def admission_requested(
        self, job: JobId, kind: str, *, by: ArbitrationKey | None, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        ref = _ref(job, by)
        dead = by is not None and by.incarnation in self._dead
        if not dead and ref not in self._queued and ref not in self._running:
            self._queued[ref] = _Job(id=job, kind=kind, by=by, asked_at=now)
        return self._settled(now)

    def admission_released(
        self, job: JobId, *, by: ArbitrationKey | None, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        """A job finished, or gave up in the queue; a replay finds nothing (LD21)."""
        ref = _ref(job, by)
        self._queued.pop(ref, None)
        self._running.pop(ref, None)
        return self._settled(now)

    # Death and time.

    def slot_ended(self, slot: SlotId, *, now: float) -> tuple[ArbitrationEffect, ...]:
        """RETIRED or DEAD: its holds and activity go, and its jobs do not."""
        self._slots.pop(slot, None)
        return self._settled(now)

    def incarnation_dead(
        self, incarnation: Incarnation, *, now: float
    ) -> tuple[ArbitrationEffect, ...]:
        """T14: everything it reported goes, and nothing it still sends comes back."""
        self._dead.add(incarnation)
        self._slots = {
            slot_id: slot
            for slot_id, slot in self._slots.items()
            if slot.incarnation != incarnation
        }
        self._queued = _without(self._queued, incarnation)
        self._running = _without(self._running, incarnation)
        return self._settled(now)

    def time_passed(self, now: float) -> tuple[ArbitrationEffect, ...]:
        return self._settled(now)

    # Internals.

    def _reporting(self, key: ArbitrationKey) -> _Foreground | None:
        if key.incarnation in self._dead:
            return None
        return self._slots.setdefault(key.slot, _Foreground(key.incarnation))

    def _settled(self, now: float) -> tuple[ArbitrationEffect, ...]:
        """After any change. A mirror hears first: a grant never outruns its reason."""
        self._expire(now)
        broadcast = self._broadcast()
        return (*broadcast, *self._grant(now))

    def _expire(self, now: float) -> None:
        for slot in self._slots.values():
            slot.holds = {
                hold_id: hold
                for hold_id, hold in slot.holds.items()
                if now < hold.expires_at
            }
            if slot.connecting_until is not None and now >= slot.connecting_until:
                slot.connecting_until = None

    def _broadcast(self) -> tuple[ArbitrationState, ...]:
        slots = self._slots.values()
        owner_waiting = any(
            slot.owed or slot.connecting_until is not None for slot in slots
        )
        holds = tuple(sorted(hold for slot in slots for hold in slot.holds))
        current = self._state
        if (owner_waiting, holds) == (current.owner_waiting, current.foreground_holds):
            return ()
        self._state = ArbitrationState(
            owner_waiting=owner_waiting,
            foreground_holds=holds,
            generation=current.generation + 1,
        )
        return (self._state,)

    def _grant(self, now: float) -> list[AdmissionGrant]:
        """One job at a time, in order; both waits are a courtesy, so bounded."""
        grants: list[AdmissionGrant] = []
        while self._queued:
            ref, job = next(iter(self._queued.items()))
            if self._running and now < job.asked_at + self._bounds.queue_s:
                break
            if job.at_front_since is None:
                job.at_front_since = now
            if (
                self._machine_is_spoken_for(now)
                and now < job.at_front_since + self._bounds.wait_s
            ):
                break
            del self._queued[ref]
            self._running[ref] = job
            grants.append(AdmissionGrant(job.id, to=job.by))
        return grants

    def _machine_is_spoken_for(self, now: float) -> bool:
        return (
            self._state.owner_waiting
            or bool(self._state.foreground_holds)
            or any(now < lull for lull in self._lulls())
        )

    def _lulls(self) -> tuple[float, ...]:
        """When each quiet the machine is owed runs out."""
        settled_at = self._last_ended_at + self._bounds.settle_s
        opened = [
            slot.open_since
            for slot in self._slots.values()
            if slot.open_since is not None
        ]
        if not opened:
            return (settled_at,)
        return (settled_at, max(*opened, self._last_turn_at) + self._bounds.quiet_s)

    def _job_moments(self) -> tuple[float, ...]:
        """When the job at the front of the queue could next get further."""
        job = next(iter(self._queued.values()), None)
        if job is None:
            return ()
        if job.at_front_since is None:
            return (job.asked_at + self._bounds.queue_s,)
        return (job.at_front_since + self._bounds.wait_s, *self._lulls())
