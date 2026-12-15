"""Main's answer-push ledger: each answer that lands gets at most one push attempt.

A conversation reports what main decides a push on through a `LandingSink`: each
answer that lands, each departure (the owner leaving, a replacement retiring it, or
its peer closing), and each landing its page proved it showed. In one process the
sink is this ledger; once conversations live in workers, a worker's sink forwards
the same reports to main, which feeds the same ledger (C2 §5.4, LD17).

**At landing** (LD3, LD4), who attends the answer's session decides (`Attendance`):
nobody, and it is pushed now; a page that never declared it acks (`answer_shown`)
infers it shown and nothing is pushed; a page that did is sent `show`, and the answer
is pushed unless that page acks within `T_SHOW_S`. In one process a conversation is
its own page, of the first kind, attending until it departs.

**The recent-landing backstop** (LD6): when the owner leaves a slot, or its peer
ends, each landing of that slot from the last `RECENT_LANDING_PUSH_S` that is neither
pushed nor acked is owed a push, `inferred_shown` or not. While an answer is still
in flight there, or before the slot has said whether one is, those are held, never
dropped (R30 A): the in-flight answer's own attempt covers them, or the slot going
quiet pushes them, or `HELD_PUSH_DEADLINE_S` after landing does, whichever is first.
An id-free parked note lands provisionally at presentation. Its stored id later
attaches to that record, preserving its age, attendance and any departure debt.
Until then it cannot be shown, acknowledged or pushed.
A publication scan is decided at landing, just like an ordinary report. A scan
landing with nobody attending is owed and pushed even if its parked note was
watched and binds later: nobody is watching when the answer becomes final.
Every show window ends by the stored reply's durable time +25 s, reserving AC-8b's
last 5 s for delivery. Binding starts a new show window, not a new durable budget.

**One attempt per landing** (LD8, LD18): a landing is marked before its send is
awaited, so triggers racing over it make one attempt, and an attempt that fails is
final. One attempt covers every landing of its session owed a push at that moment,
each marked (R30 B): the push names the conversation, not the answer. A landing owed
one later gets its own. An ack that comes after the attempt is counted `late_shown`.

**One canonical answer, however main hears of it** (C3 R4 §1): main learns of an answer
from its conversation's report and from its own scan of the store, in either order and
again on a replay. Both are keyed by the stored assistant turns a landing writes: a
landing whose every turn is covered already lands nothing (nor renews anything), its
wire id kept as the covering landing's for the page's ack; one partly covered lands the
rest. A scan's landing keeps the age the store gave it (`age_s`), never its discovery's.
A worker's death neither cancels an attempt taken (main owns it) nor re-arms one.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Final, Literal, Protocol

from therapy.observability.logging import emit_event
from therapy.observability.model import WorkloadClass
from therapy.observability.telemetry import run_in_thread
from therapy.voice.fence import DEFAULT_ACCOUNT_ID

#: An answer that landed this recently (seconds) is still "the owner left while
#: it landed": the client hide signal that would normally drive the
#: detach->push is not reliable on every renderer (headless emulator sometimes
#: never delivers `pagehide` to the page, measured run12), but the peer-close
#: DOES arrive within budget. Bounded so a user who watched a long answer and
#: only closed long after finishing is never pushed.
RECENT_LANDING_PUSH_S = 30.0

#: How long a page sent `show` has to ack it (§5.4): AC-4's 2 s render budget plus
#: 1 s for the round trip, leaving AC-8b's 30 s at most 27 s for the send and FCM.
T_SHOW_S: Final = 3.0

#: A landing held behind an answer in flight is pushed this long after it landed at
#: the latest (R30 A): AC-8b's 30 s from the reply to the device, less 5 s for the
#: send and FCM. A landing is the reply made durable, as AC-8's carrier reads it.
HELD_PUSH_DEADLINE_S: Final = 25.0

#: Keep unresolved presentations past recency for one held-push binding window.
PROVISIONAL_BIND_DEADLINE_S: Final = RECENT_LANDING_PUSH_S + HELD_PUSH_DEADLINE_S

#: The longest landing id: two instance ids, a slot id and a number (R4); also the
#: bound on an id a page acks.
MAX_LANDING_ID_CHARS: Final = 256

#: Main's decision at landing, as `voice.answer_landed` reports it.
LANDED_EVENT: Final = "voice.answer_landed"
#: A page's ack of a landing, as `voice.answer_shown` reports it.
SHOWN_EVENT: Final = "voice.answer_shown"

#: How many slots' push state is kept. A slot is one conversation pipeline and
#: holds a few fields; one live and a couple of departing slots exist at a time.
_SLOTS_KEPT = 256
#: How many landings are remembered, for their dedup and a late ack.
_LANDINGS_KEPT = 1024
#: How many stored assistant turns' coverage, and wire ids of covered repeats, are
#: kept: four times the landings, as a landing can write several turns.
_CANONICAL_TURNS_KEPT = 4096

#: An attempt's mark, as `voice.answer_push_attempt` reports it, before its send.
ATTEMPT_EVENT: Final = "voice.answer_push_attempt"

#: Sends the answer push for a conversation; returns how many devices took it.
type AnswerNotifier = Callable[[str], int]
#: The push for an invited account's answer, to that account's own devices.
type MemberNotifier = Callable[[str, str], int]
#: Awaited once an attempt is marked, before its send: the latest landing it covers.
type BeforeSend = Callable[[Landing], Awaitable[None]]
#: Show an unseen landing to the current owner, returning the recipient's slot if sent.
type ShowReturningOwner = Callable[[Landing, frozenset[str]], str | None]


class Timer(Protocol):
    """A callback scheduled to run later, which can still be called off."""

    def cancel(self) -> None: ...


#: Runs a callback on main's loop after a delay (seconds), as `call_later` does.
type Schedule = Callable[[float, Callable[[], None]], Timer]


def _call_later(delay_s: float, callback: Callable[[], None]) -> Timer:
    return asyncio.get_running_loop().call_later(delay_s, callback)


@dataclass(frozen=True, slots=True)
class Landing:
    """One answer made durable on one slot: what main pushes and deduplicates.

    `sequence` counts the slot's landings from 1. `turn_ids` are the client
    turns the answer is for and `assistant_turn_ids` the stored turns it wrote;
    one landing can cover several of each. A worker's landing carries the identity
    it minted across every process of the boot (`minted_id`, R4).
    A provisional parked note first reports presentation; its stored id uses the
    same sequence. Empty stored turn IDs alone do not make a landing provisional.
    """

    slot: str
    sequence: int
    session_id: str
    assistant_turn_ids: tuple[int, ...] = ()
    turn_ids: tuple[str, ...] = ()
    minted_id: str | None = None
    provisional: bool = False
    account_id: str = DEFAULT_ACCOUNT_ID

    @property
    def landing_id(self) -> str:
        """The landing's identity, which nothing here parses: `sequence` orders it."""
        return self.minted_id or f"{self.slot}:{self.sequence}"


@dataclass(frozen=True, slots=True)
class Attendance:
    """Who watches a landing's session as the answer arrives (§5.4), by slot.

    `legacy` names those that never declared they ack (LD4); `showing` those that
    did, each to be sent `show`. Nobody at all is the default. Each is named, since
    one of them leaving is what the backstop answers to (LD6).
    """

    legacy: tuple[str, ...] = ()
    showing: tuple[str, ...] = ()

    @property
    def attended(self) -> bool:
        return bool(self.legacy) or bool(self.showing)


#: Nobody watches: the answer is pushed as it lands.
NOBODY: Final = Attendance()


@dataclass(frozen=True, slots=True)
class LandingStanding:
    """Where one landing stands; these hold together, as pushed-then-acked does."""

    landing: Landing
    pushed: bool
    acked: bool
    inferred_shown: bool
    #: A `show` still waits for its ack, within `T_SHOW_S`.
    showing: bool
    #: Owed a push, held behind an answer in flight (R30 A).
    held: bool


class LandingSink(Protocol):
    """Where a conversation reports what main's push decisions depend on."""

    def landed(self, landing: Landing) -> None:
        """An answer landed, or a parked note was presented pending its stored id."""

    def departing(self, slot: str, *, quiet: bool) -> None:
        """`slot` began a departure; `quiet` when no answer was in flight."""

    def departed(self, slot: str) -> None:
        """`slot` stopped waiting for its answer; later landings are watched."""

    def shown(self, landing_id: str) -> None:
        """The page proved it showed this landing, with the page in view (§7)."""

    async def settled(self, slot: str) -> None:
        """Wait for the push attempts `slot`'s landings started."""


class ConversationReports(LandingSink, Protocol):
    """All a conversation tells whoever hosts it, a process away or not."""

    def session_bound(
        self, session_id: str, *, persisted: bool, persona: str | None
    ) -> None:
        """This conversation holds `session_id`, stored yet or not (G3)."""

    def session_persisted(self) -> None:
        """Its row now exists; any thread. Nothing can create that row again."""

    def intake_foreign(self, owner_session_id: str, turn_id: str) -> None:
        """A turn of another session was admitted here, for its owner to answer."""

    def intake_dispatched(self, session_id: str, turn_ids: tuple[str, ...]) -> None:
        """Its scheduler claimed these turns of its session to answer (C2 §5.5)."""

    def finalize_request(self, session_id: str) -> None:
        """This conversation is over, and its session is owed a closing (C2 §6.3)."""


class NoAnswerNotifierError(RuntimeError):
    """No process component installed a notifier for this ledger."""


def _no_notifier(session_id: str) -> int:
    del session_id
    raise NoAnswerNotifierError("no answer notifier is installed in this process")


@dataclass(slots=True, eq=False)
class _Record:
    """One landing's state (R30 B). Every flag but `owed` only ever goes up."""

    landing: Landing
    landed_at: float
    #: Stored landing time, distinct from the provisional presentation's recency.
    durable_at: float | None = None
    acked: bool = False
    inferred_shown: bool = False
    #: The slots sent `show`, the only ones whose ack counts.
    show_to: frozenset[str] = frozenset()
    #: Every slot that watched it land: its own and any other of its session.
    attended_by: frozenset[str] = frozenset()
    #: Owed a push: nobody attended, its `show` went unanswered, or the backstop.
    owed: bool = False
    pushed: bool = False
    show_timer: Timer | None = None
    held_timer: Timer | None = None
    show_returning_owner: ShowReturningOwner | None = None
    send_ack: asyncio.Event | None = None

    @property
    def landing_id(self) -> str:
        return self.landing.landing_id

    @property
    def awaited(self) -> bool:
        """Show/held timers need active state."""
        return self.show_timer is not None or self.held_timer is not None

    def actionable(self, now: float) -> bool:
        """Keep pending attempts, timers and landings still inside the backstop."""
        if self.landing.provisional:
            return now - self.landed_at < PROVISIONAL_BIND_DEADLINE_S
        return self.send_ack is not None or self.awaited or (
            not self.pushed
            and not self.acked
            and (self.owed or now - self.landed_at < RECENT_LANDING_PUSH_S)
        )

    def stop_waiting(self) -> None:
        for timer in (self.show_timer, self.held_timer):
            if timer is not None:
                timer.cancel()
        self.show_timer = None
        self.held_timer = None

    def standing(self) -> LandingStanding:
        return LandingStanding(
            landing=self.landing,
            pushed=self.pushed,
            acked=self.acked,
            inferred_shown=self.inferred_shown,
            showing=self.show_timer is not None,
            held=self.held_timer is not None,
        )


@dataclass(slots=True)
class _Slot:
    departures: int = 0
    #: Main's owner-left reached it, and it has not said yet whether an answer is in
    #: flight: whatever is owed meanwhile waits for that word.
    unreported: bool = False
    #: Its last word: an answer is in flight, so what the backstop owes waits for it.
    in_flight: bool = False
    #: Its landings, and those it watched land, in the order main heard them.
    landings: list[str] = field(default_factory=list[str])
    attempts: set[asyncio.Task[None]] = field(default_factory=set[asyncio.Task[None]])

    @property
    def quiet(self) -> bool:
        return (
            self.departures == 0
            and not self.attempts
            and not self.unreported
            and not self.in_flight
        )


class PushLedger:
    """Main's record of which landings have had their one push attempt (LD18).

    Every method runs on main's event loop. The send itself is a blocking HTTPS
    round trip to a third party, so it goes to the BACKGROUND pool: the owner
    is gone and nothing about it is realtime. A failure is logged and kept: the
    answer is already durable, and no push is worth a retry storm.
    """

    def __init__(
        self,
        notify: AnswerNotifier = _no_notifier,
        *,
        clock: Callable[[], float] = time.monotonic,
        schedule: Schedule = _call_later,
        show_within_s: float = T_SHOW_S,
        before_send: BeforeSend | None = None,
        notify_member: MemberNotifier | None = None,
    ) -> None:
        """`before_send` is the lifecycle carriers' barrier (C3 R4 §2); None outside.
        `notify` reaches the owner's devices alone; an invited account's answer goes
        to `notify_member`, and without it is not pushed."""
        self._notify = notify
        self._notify_member = notify_member
        self._clock = clock
        self._schedule = schedule
        self._show_within_s = show_within_s
        self._before_send = before_send
        self._slots: OrderedDict[str, _Slot] = OrderedDict()
        self._records: OrderedDict[str, _Record] = OrderedDict()
        #: Bounded coverage keeps terminal decisions even after slot pruning.
        #: Keyed by account too: stored turn ids are each account's database's own.
        self._canonical: OrderedDict[tuple[str, int], _Record] = OrderedDict()
        #: The wire id of each repeat that landed nothing, by the landing covering it.
        self._covered_by: OrderedDict[str, str] = OrderedDict()

    @property
    def pending_count(self) -> int:
        """Count active push timers, in-flight sends, and non-quiet departure slots."""
        records = sum(
            1
            for record in self._records.values()
            if record.awaited or record.send_ack is not None
        )
        slots = sum(1 for state in self._slots.values() if not state.quiet)
        return records + slots

    # What a conversation reports (`LandingSink`).

    def landed(self, landing: Landing) -> None:
        """In one process: the conversation itself watches, unless it departs (LD4)."""
        slot = self._slots.get(landing.slot)
        departing = slot is not None and slot.departures > 0
        self.land(landing, NOBODY if departing else Attendance(legacy=(landing.slot,)))

    def departing(self, slot: str, *, quiet: bool) -> None:
        state = self._slot(slot)
        state.departures += 1
        state.unreported = False
        state.in_flight = not quiet
        # One attempt: a quiet backstop covers whatever the slot's silence held.
        self._backstop(state)
        if quiet:
            self._release(state)

    def departed(self, slot: str) -> None:
        state = self._slots.get(slot)
        if state is None:
            return
        if state.departures:
            state.departures -= 1
        if not state.departures:
            self._quiet(state)

    def shown(self, landing_id: str, *, by: str | None = None) -> None:
        """A page's ack; `by` names the slot it came from, which must have been shown.

        Before the attempt it spares the landing every push, the backstop's
        included; after it, it is counted as late and can still spare an unsent push.
        """
        record = self._records.get(self._covered_by.get(landing_id, landing_id))
        if (
            record is None
            or record.landing.provisional
            or (by is not None and by not in record.show_to)
        ):
            self._report_shown("unexpected", landing_id, record)
            return
        if record.acked:
            return
        record.acked = True
        if record.send_ack is not None:
            record.send_ack.set()
        if record.pushed:
            self._report_shown("late_shown", landing_id, record)
            return
        record.owed = False
        record.stop_waiting()
        self._report_shown("shown", landing_id, record)

    async def settled(self, slot: str) -> None:
        # Same-loop landings coalesce before their per-session attempt is marked.
        await asyncio.sleep(0)
        state = self._slots.get(slot)
        if state is not None and state.attempts:
            # Not shielded: a departure cancelled while it waits takes its push
            # await with it, as the departure's own send did before the ledger.
            await asyncio.gather(*state.attempts, return_exceptions=True)

    # What main decides and hears for a worker's conversation.

    def land(
        self,
        landing: Landing,
        attendance: Attendance,
        *,
        age_s: float = 0.0,
        show_returning_owner: ShowReturningOwner | None = None,
    ) -> bool:
        """Land an answer; return whether main may show its canonical identity.

        False for repeats, provisional presentations, or a binding already owed a push
        or no longer attended. `age_s` is its presentation or stored age at receipt.

        A repeat renews nothing: neither its recency nor its `show` (LD8).
        A provisional presentation reserves a real record; binding never re-lands it.
        """
        record = self._records.get(landing.landing_id)
        if landing.landing_id in self._covered_by or (
            record is not None
            and (not record.landing.provisional or landing.provisional)
        ):
            return False
        account = landing.account_id
        unseen = tuple(
            turn
            for turn in landing.assistant_turn_ids
            if (account, turn) not in self._canonical
        )
        if landing.assistant_turn_ids and not unseen:
            show = False
            if record is not None:
                self._forget(record)
                for canonical in dict.fromkeys(
                    self._canonical[account, turn] for turn in landing.assistant_turn_ids
                ):
                    show |= self._bind_scanned(canonical, record, landing, attendance)
            self._cover(
                landing.landing_id,
                self._canonical[account, landing.assistant_turn_ids[0]].landing_id,
            )
            return show
        if unseen != landing.assistant_turn_ids:
            landing = replace(landing, assistant_turn_ids=unseen)
        if record is None:
            landed_at = self._clock() - max(0.0, age_s)
            record = _Record(
                landing, landed_at=landed_at,
                durable_at=None if landing.provisional else landed_at,
                show_returning_owner=show_returning_owner,
            )
        for turn in unseen:
            self._canonical[account, turn] = record
            self._canonical.move_to_end((account, turn))
        while len(self._canonical) > _CANONICAL_TURNS_KEPT:
            self._canonical.popitem(last=False)
        if record.landing.provisional and not landing.provisional:
            record.durable_at = self._clock()
            record.landing = landing
            return self._bind_parked(record, attendance)
        return self._land_stored(record, attendance)

    def _land_stored(self, record: _Record, attendance: Attendance) -> bool:
        """Decide a landing from its attendance and stored age."""
        landing = record.landing
        state = self._slot(landing.slot)
        record.attended_by = frozenset((*attendance.legacy, *attendance.showing))
        record.inferred_shown = bool(attendance.legacy)
        if landing.provisional:
            record.owed = not attendance.attended
            self._remember(state, record)
            self._report_landed(record)
            return False
        record.show_to = frozenset(attendance.showing)
        if attendance.showing:
            self._wait_for_show(record, started_at=record.landed_at)
        if not attendance.attended:
            self._owe(state, (record,), fresh=True)
        self._report_landed(record)
        # Pruning must see the new record's pending attempt or timer too.
        self._remember(state, record)
        return True

    def _show_deadline(self, record: _Record, started_at: float) -> float:
        assert record.durable_at is not None, "only a durable answer can be shown"
        return min(
            started_at + self._show_within_s,
            record.durable_at + HELD_PUSH_DEADLINE_S,
        )

    def _wait_for_show(self, record: _Record, *, started_at: float) -> None:
        """Allow rendering only within the canonical reply's AC-8b send budget."""
        delay = self._show_deadline(record, started_at) - self._clock()
        if delay <= 0.0:
            if not (record.acked or record.pushed or record.inferred_shown):
                self._owe(self._slot(record.landing.slot), (record,), fresh=True)
        else:
            record.show_timer = self._schedule(
                delay, lambda: self._show_expired(record.landing_id)
            )

    def _bind_scanned(
        self, canonical: _Record, parked: _Record, landing: Landing, attendance: Attendance
    ) -> bool:
        """Use the presentation's binding policy even when coverage was scanned first.

        Coverage retains the bounded decision object after active-slot pruning,
        including terminal verdicts. Only an unfinished decision may be resumed.
        """
        if canonical.pushed or canonical.acked:
            return False
        canonical.stop_waiting()
        if canonical.landing_id in self._records:
            self._forget(canonical)
        canonical.landed_at = min(canonical.landed_at, parked.landed_at)
        canonical.inferred_shown |= parked.inferred_shown
        canonical.owed |= parked.owed
        canonical.attended_by |= parked.attended_by | {parked.landing.slot}
        canonical.landing = replace(
            landing,
            minted_id=canonical.landing_id,
            assistant_turn_ids=canonical.landing.assistant_turn_ids,
        )
        show = self._bind_parked(canonical, attendance)
        self._remember(self._slot(landing.slot), canonical)
        return show

    def _bind_parked(self, record: _Record, attendance: Attendance) -> bool:
        """Attach a parked note's stored id without renewing age or forgiving debt."""
        state = self._slot(record.landing.slot)
        age_s = max(0.0, self._clock() - record.landed_at)
        record.stop_waiting()
        if record.owed:
            self._owe(state, (record,), fresh=True)
        elif attendance.attended:
            watchers = frozenset((*attendance.legacy, *attendance.showing))
            for watcher in watchers - record.attended_by - {record.landing.slot}:
                self._slot(watcher).landings.append(record.landing_id)
            record.attended_by |= watchers
            record.inferred_shown |= bool(attendance.legacy)
            record.show_to |= frozenset(attendance.showing)
            if attendance.showing:
                self._wait_for_show(record, started_at=self._clock())
        elif age_s < RECENT_LANDING_PUSH_S:
            self._owe(state, (record,), fresh=True)
        self._report_landed(record)
        return attendance.attended and not record.owed

    def owner_left(self, slot: str) -> None:
        """Main's own owner-left resolution reached `slot` (§5.2, R30 A).

        The backstop runs now, without waiting for the worker's word, and what it
        owes waits only until that word says whether an answer is in flight.
        """
        state = self._slot(slot)
        state.unreported = True
        self._backstop(state)

    def reported(self, slot: str, *, quiet: bool) -> None:
        """The worker's word on `slot` with no departure in it: soft-left or deferred."""
        state = self._slot(slot)
        state.unreported = False
        state.in_flight = not quiet
        if quiet:
            self._release(state)

    def ended(self, slot: str) -> None:
        """Main's slot is over: nothing it was holding back for can land any more."""
        state = self._slots.get(slot)
        if state is not None:
            self._quiet(state)

    def peer_terminal(self, slot: str) -> None:
        """`slot`'s peer ended with nobody left to report it: its worker died (T14).

        LD6's backstop for the slot, then it is over: every departure of it ended
        with the worker, so what it owes and what it held go in one attempt per
        session, and nothing already pushed goes again (LD18).
        """
        state = self._slots.get(slot)
        if state is None:
            return
        state.departures = 0
        state.unreported = False
        state.in_flight = False
        # The backstop first: its attempt covers whatever was held too.
        self._backstop(state)
        self._release(state)

    async def close(self, within_s: float) -> None:
        """Main is stopping: what still waits on a deadline is pushed now, and every
        attempt is waited for, within `within_s`, so none dies queued (LD18)."""
        waiting = [
            record
            for record in self._records.values()
            if record.awaited and not record.pushed and not record.acked
        ]
        for record in waiting:
            record.owed = True
        for account, session_id in dict.fromkeys(
            (record.landing.account_id, record.landing.session_id) for record in waiting
        ):
            self._attempt(account, session_id)
        # Let same-tick `call_soon` attempts register before collecting their tasks.
        await asyncio.sleep(0)
        attempts = {task for state in self._slots.values() for task in state.attempts}
        if attempts:
            await asyncio.wait(attempts, timeout=within_s)

    def landings(self, slot: str) -> tuple[LandingStanding, ...]:
        """Every landing of `slot`, and each it watched land, still remembered."""
        state = self._slots.get(slot)
        if state is None:
            return ()
        return tuple(
            record.standing()
            for landing_id in state.landings
            if (record := self._records.get(landing_id)) is not None
        )

    # Internals.

    def _quiet(self, state: _Slot) -> None:
        state.unreported = False
        state.in_flight = False
        self._release(state)

    def _backstop(self, state: _Slot) -> None:
        """LD6: every recent landing of the slot neither pushed nor acked is owed."""
        now = self._clock()
        recent = [
            record
            for record in self._records_of(state)
            if not record.pushed
            and not record.acked
            and now - record.landed_at < RECENT_LANDING_PUSH_S
        ]
        self._owe(state, recent, fresh=False)

    def _owe(self, state: _Slot, records: Iterable[_Record], *, fresh: bool) -> None:
        """Owed now, or held while the slot has an answer in flight (R30 A).

        A fresh landing is that answer itself, so only the slot's silence holds it.
        """
        owed = [record for record in records if not record.pushed and not record.acked]
        for record in owed:
            record.owed = True
        if state.unreported or (not fresh and state.in_flight):
            for record in owed:
                self._hold(record)
            return
        loop = asyncio.get_running_loop()
        for account, session_id in dict.fromkeys(
            (record.landing.account_id, record.landing.session_id)
            for record in owed
            if not record.landing.provisional
        ):
            loop.call_soon(self._attempt, account, session_id)

    def _hold(self, record: _Record) -> None:
        if (
            record.pushed
            or record.held_timer is not None
            or record.landing.provisional
        ):
            return
        delay = record.landed_at + HELD_PUSH_DEADLINE_S - self._clock()
        if delay <= 0:
            asyncio.get_running_loop().call_soon(
                self._attempt, record.landing.account_id, record.landing.session_id
            )
            return
        landing_id = record.landing_id
        record.held_timer = self._schedule(
            delay, lambda: self._held_expired(landing_id)
        )

    def _release(self, state: _Slot) -> None:
        """The slot went quiet: whatever it held back is pushed now."""
        held = [
            record
            for record in self._records_of(state)
            if record.held_timer is not None
        ]
        for account, session_id in dict.fromkeys(
            (record.landing.account_id, record.landing.session_id) for record in held
        ):
            self._attempt(account, session_id)

    def _show_expired(self, landing_id: str) -> None:
        record = self._records.get(landing_id)
        if record is None:
            return
        record.show_timer = None
        if record.acked or record.pushed or record.inferred_shown:
            return
        self._owe(self._slot(record.landing.slot), (record,), fresh=True)

    def _held_expired(self, landing_id: str) -> None:
        record = self._records.get(landing_id)
        if record is None:
            return
        record.held_timer = None
        if record.owed and not record.pushed and not record.acked:
            self._attempt(record.landing.account_id, record.landing.session_id)

    def _attempt(self, account_id: str, session_id: str) -> None:
        """One attempt for every landing of the session owed one now (R30 B)."""
        covered = [
            record
            for record in self._records.values()
            if record.landing.account_id == account_id
            and record.landing.session_id == session_id
            and not record.landing.provisional
            and record.owed
            and not record.pushed
            and not record.acked
        ]
        if not covered:
            return
        # Before the send is awaited: a racing trigger finds them taken (LD18).
        ack_changed = asyncio.Event()
        for record in covered:
            record.pushed = True
            record.send_ack = ack_changed
            record.stop_waiting()
        latest = _newest(covered)
        emit_event(
            ATTEMPT_EVENT,
            component="voice",
            operation="attendance",
            outcome="marked",
            monotonic_ns=time.monotonic_ns(),
            count=len(covered),
            session_id=session_id,
            landing_id=latest.landing_id,
            assistant_turn_ids=tuple(
                dict.fromkeys(
                    turn
                    for record in covered
                    for turn in record.landing.assistant_turn_ids
                )
            ),
        )
        task = asyncio.get_running_loop().create_task(
            self._send(latest.landing, tuple(covered), ack_changed),
            name=f"voice-answer-push-{latest.landing_id}",
        )

        def finish(_task: asyncio.Task[None]) -> None:
            for record in covered:
                record.send_ack = None

        task.add_done_callback(finish)
        # Settled by each slot it covers a landing of, or watched one land.
        holders = (
            slot
            for record in covered
            for slot in (record.landing.slot, *sorted(record.attended_by))
        )
        for slot in dict.fromkeys(holders):
            attempts = self._slot(slot).attempts
            attempts.add(task)
            task.add_done_callback(attempts.discard)

    def _cover(self, landing_id: str, by: str) -> None:
        """A repeat's wire id answers for the landing that covered it, for its ack."""
        self._covered_by[landing_id] = by
        self._covered_by.move_to_end(landing_id)
        while len(self._covered_by) > _CANONICAL_TURNS_KEPT:
            self._covered_by.popitem(last=False)

    def _records_of(self, state: _Slot) -> list[_Record]:
        return [
            record
            for landing_id in state.landings
            if (record := self._records.get(landing_id)) is not None
        ]

    def _remember(self, state: _Slot, record: _Record) -> None:
        """Kept with its slot and each that watched it; only what nothing can still
        push is forgotten. Unresolved notes have a bounded binding horizon."""
        landing_id = record.landing_id
        self._records[landing_id] = record
        if landing_id not in state.landings:
            state.landings.append(landing_id)
        for watcher in record.attended_by - {record.landing.slot}:
            watching = self._slot(watcher)
            if landing_id not in watching.landings:
                watching.landings.append(landing_id)
        excess = len(self._records) - _LANDINGS_KEPT
        if excess <= 0:
            return
        now = self._clock()
        forgotten = [
            kept_id
            for kept_id, kept in self._records.items()
            if not kept.actionable(now)
        ][:excess]
        for kept_id in forgotten:
            self._forget(self._records[kept_id])

    def _forget(self, record: _Record) -> None:
        """Remove a covered or expired record from each slot that remembers it."""
        record.stop_waiting()
        del self._records[record.landing_id]
        for holder in {record.landing.slot, *record.attended_by}:
            state = self._slots.get(holder)
            if state is not None and record.landing_id in state.landings:
                state.landings.remove(record.landing_id)

    def _slot(self, slot: str) -> _Slot:
        state = self._slots.get(slot)
        if state is None:
            state = self._slots[slot] = _Slot()
            excess = len(self._slots) - _SLOTS_KEPT
            if excess > 0:
                now = self._clock()
                idle = [
                    key
                    for key, kept in self._slots.items()
                    if key != slot
                    and kept.quiet
                    and not any(
                        record.actionable(now) for record in self._records_of(kept)
                    )
                ]
                for stale in idle[:excess]:
                    del self._slots[stale]
        self._slots.move_to_end(slot)
        return state

    @staticmethod
    def _report_landed(record: _Record) -> None:
        landing = record.landing
        outcome = (
            "provisional"
            if landing.provisional
            else "push"
            if record.owed
            else "show"
            if record.show_to
            else "inferred_shown"
            if record.inferred_shown
            else "not_owed"
        )
        emit_event(
            LANDED_EVENT,
            component="voice",
            operation="attendance",
            outcome=outcome,
            count=len(record.show_to) if outcome == "show" else 0,
            session_id=landing.session_id,
            turn_id=landing.turn_ids[0] if len(landing.turn_ids) == 1 else None,
            landing_id=landing.landing_id,
            assistant_turn_ids=landing.assistant_turn_ids,
            turn_ids=landing.turn_ids,
        )

    @staticmethod
    def _report_shown(
        outcome: Literal["shown", "late_shown", "unexpected"],
        landing_id: str,
        record: _Record | None,
    ) -> None:
        landing = None if record is None else record.landing
        emit_event(
            SHOWN_EVENT,
            component="voice",
            operation="attendance",
            outcome=outcome,
            session_id=None if landing is None else landing.session_id,
            landing_id=landing_id,
        )

    async def _notify_when_unseen(
        self,
        account_id: str,
        session_id: str,
        covered: tuple[_Record, ...],
        ack_changed: asyncio.Event,
    ) -> int | None:
        loop = asyncio.get_running_loop()
        show_until: float | None = None

        def can_send() -> bool:
            nonlocal show_until
            unseen = [record for record in covered if not record.acked]
            if not unseen:
                return False
            if show_until is not None:
                return True
            now = self._clock()
            deadline = min(self._show_deadline(record, now) for record in unseen)
            if deadline <= now:
                return True
            for record in unseen:
                show = record.show_returning_owner
                slot = None if show is None else show(record.landing, record.show_to)
                if slot is not None:
                    record.show_to |= {slot}
                    show_until = deadline
            return show_until is None

        async def send_in_background() -> int | None:
            decision: concurrent.futures.Future[bool] = concurrent.futures.Future()

            def decide() -> None:
                if decision.set_running_or_notify_cancel():
                    try:
                        decision.set_result(can_send())
                    except Exception as error:
                        decision.set_exception(error)

            def notify_if_unseen(session_id: str) -> int | None:
                # The executor has admitted the send. Ownership and acks live on main.
                loop.call_soon_threadsafe(decide)
                try:
                    can_notify = decision.result()
                except concurrent.futures.CancelledError:
                    return None
                return self._deliver(account_id, session_id) if can_notify else None

            try:
                return await run_in_thread(
                    WorkloadClass.BACKGROUND, notify_if_unseen, session_id
                )
            finally:
                decision.cancel()

        sent = await send_in_background()
        if show_until is None:
            return sent
        # Leave the executor free while the returning page renders. The same marked
        # attempt may send once after this window, within the original durable budget.
        try:
            async with asyncio.timeout(show_until - self._clock()):
                while not all(record.acked for record in covered):
                    await ack_changed.wait()
                    ack_changed.clear()
        except TimeoutError:
            return await send_in_background()
        return None

    def _deliver(self, account_id: str, session_id: str) -> int | None:
        """The owner's answer to his devices, an invited account's to its own."""
        if account_id == DEFAULT_ACCOUNT_ID:
            return self._notify(session_id)
        if self._notify_member is None:
            return None
        return self._notify_member(account_id, session_id)

    async def _send(
        self, latest: Landing, covered: tuple[_Record, ...], ack_changed: asyncio.Event
    ) -> None:
        assistant_turn_ids = tuple(
            dict.fromkeys(
                turn for record in covered for turn in record.landing.assistant_turn_ids
            )
        )
        turn_ids = tuple(
            dict.fromkeys(turn for record in covered for turn in record.landing.turn_ids)
        )
        turn_id = turn_ids[0] if len(turn_ids) == 1 else None
        if self._before_send is not None:
            try:
                await self._before_send(latest)
            except Exception as exc:
                emit_event(
                    ATTEMPT_EVENT,
                    severity=logging.ERROR,
                    component="voice",
                    operation="attendance",
                    outcome="error",
                    error_type=type(exc).__name__,
                    session_id=latest.session_id,
                    landing_id=latest.landing_id,
                )

        started_at = time.monotonic()
        try:
            sent = await self._notify_when_unseen(
                latest.account_id, latest.session_id, covered, ack_changed
            )
        except Exception as exc:
            emit_event(
                "voice.answer_push",
                component="voice",
                operation="disconnect",
                outcome="error",
                error_type=type(exc).__name__,
                session_id=latest.session_id,
                turn_id=turn_id,
                landing_id=latest.landing_id,
                assistant_turn_ids=assistant_turn_ids,
                turn_ids=turn_ids,
                duration_ms=(time.monotonic() - started_at) * 1000,
            )
            return
        if sent is None:
            return
        emit_event(
            "voice.answer_push",
            component="voice",
            operation="disconnect",
            outcome="success" if sent else "no_subscription",
            count=sent,
            session_id=latest.session_id,
            turn_id=turn_id,
            landing_id=latest.landing_id,
            assistant_turn_ids=assistant_turn_ids,
            turn_ids=turn_ids,
            duration_ms=(time.monotonic() - started_at) * 1000,
        )


def _newest(records: list[_Record]) -> _Record:
    """What an attempt is named for: its slots' latest landings by sequence (R4), and
    of those, the one main heard last."""
    latest: dict[str, _Record] = {}
    for record in records:
        kept = latest.get(record.landing.slot)
        if kept is None or record.landing.sequence > kept.landing.sequence:
            latest[record.landing.slot] = record
    heard = list(latest.values())
    return max(enumerate(heard), key=lambda item: (item[1].landed_at, item[0]))[1]


_ledger: PushLedger | None = None


def answer_ledger() -> PushLedger:
    """This process's ledger: main's once the server installs it, else unbound."""
    global _ledger
    if _ledger is None:
        _ledger = PushLedger()
    return _ledger


def install_answer_ledger(ledger: PushLedger) -> None:
    """Make `ledger` the one this process's conversations report to."""
    global _ledger
    _ledger = ledger
