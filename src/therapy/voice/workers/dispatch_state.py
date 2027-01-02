"""What main knows about every conversation, as pure code (C2 §2, §4).

Main owns metadata and each worker owns objects, so nothing here touches a
socket, a task or a clock. A worker's event goes in as a method call, and the
commands it causes come back as data, in order, for the dispatcher to send.

Every method is one critical section (I8): it runs to completion with no await,
which is what keeps a lane, shared by whichever accounts want it, reserved once.
So this is confined to main's event loop (R11): a thread reaches it through the
loop, and this module creates no lock of its own (`WorkerDispatcher` supplies a
reentrant `hosting_lock` to serialize off-loop hosting checks with slot updates).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Final, Literal, NewType, Protocol

from therapy.voice.contracts import OfferOrderingToken, PageRef

AccountId = NewType("AccountId", str)
SessionId = NewType("SessionId", str)
PcId = NewType("PcId", str)
Incarnation = NewType("Incarnation", str)
SlotId = NewType("SlotId", int)
WorkerIndex = NewType("WorkerIndex", int)

#: As the runtime's page order LRU; the page table (§5.1) lives as long.
_RECENT_CAPACITY: Final = 64

type RetireCause = Literal[
    "preempted", "same_session", "disconnect", "owner_left", "soft_timeout"
]


class SlotState(StrEnum):
    """One conversation's place in the state machine (§2)."""

    RESERVED = "reserved"
    PENDING = "pending"
    PROMOTING = "promoting"
    COMMITTING = "committing"
    LIVE = "live"
    SOFT_LEFT = "soft_left"
    RETIRING = "retiring"
    CANCELLING = "cancelling"
    DEPARTING = "departing"
    RETIRED = "retired"
    DEAD = "dead"


class CancelProgress(StrEnum):
    """How far a CANCELLING slot's cancel has got toward its worker (§2 lanes)."""

    HELD = "held"
    QUEUED = "queued"
    ON_WIRE = "on_wire"


class AssignmentRule(StrEnum):
    """Which rule of §4 placed an attempt; rule 1 mints nothing, rule 5 refuses."""

    SESSION = "2"
    ATTEMPT = "2b"
    FREE_LANE = "3"
    SAME_ACCOUNT_LANE = "4"


class Refusal(StrEnum):
    """Why T1 turned an offer away."""

    SHUTTING_DOWN = "shutting_down"
    PEER_CLOSED = "peer_closed"
    STALE_ATTEMPT = "stale_attempt"
    WARMING = "warming"
    #: Rule 5 with workers serving: each has a conversation of another account.
    FULL = "full"


class PageStanding(StrEnum):
    """What main knows of the page an owner-left names (§5.2)."""

    #: No page id: a page from before S9 (LD2).
    ABSENT = "absent"
    KNOWN = "known"
    #: An id no offer of this account carried, or one the page table forgot.
    UNKNOWN = "unknown"


class TurnStanding(StrEnum):
    """Whose an accepted, unanswered turn is (§5.5, I3)."""

    #: Its slot's scheduler dispatched it (`intake_dispatched`): the slot answers it.
    OWNED = "owned"


_ATTEMPT: Final = frozenset(
    {
        SlotState.RESERVED,
        SlotState.PENDING,
        SlotState.PROMOTING,
        SlotState.COMMITTING,
    }
)
_COMMITTED: Final = frozenset({SlotState.LIVE, SlotState.SOFT_LEFT})
#: A cancel waits for the reply to these slots' outstanding command (I9).
_CANCEL_WAITS_FOR_REPLY: Final = frozenset({SlotState.RESERVED, SlotState.COMMITTING})
#: Rule 2's "PENDING through SOFT_LEFT".
_SERVING: Final = (_ATTEMPT - {SlotState.RESERVED}) | _COMMITTED
#: Every slot but a departure keeps its lane its account's (§2, I5).
_HOLDS_LANE: Final = frozenset(SlotState) - {
    SlotState.DEPARTING,
    SlotState.RETIRED,
    SlotState.DEAD,
}
#: A page's attempt with no peer to tell yet: owner-left cancels it (T3).
_UNCONNECTED: Final = frozenset({SlotState.RESERVED, SlotState.PENDING})
#: Being promoted: an owner-left here is deferred to the commit (T5d).
_PROMOTED: Final = frozenset({SlotState.PROMOTING, SlotState.COMMITTING})
#: An offer naming one of these conflicts, like one naming a peer already gone.
_CLOSING: Final = frozenset(
    {SlotState.RETIRING, SlotState.CANCELLING, SlotState.DEPARTING}
)
_DEPARTS_FROM: Final = (_ATTEMPT - {SlotState.RESERVED, SlotState.PENDING}) | (
    _COMMITTED | {SlotState.RETIRING, SlotState.CANCELLING}
)
_TERMINAL: Final = frozenset({SlotState.RETIRED, SlotState.DEAD})


@dataclass(frozen=True, slots=True)
class SlotAddress:
    """Whom a command names (I9), and the envelope that takes it there."""

    account: AccountId
    worker: WorkerIndex
    incarnation: Incarnation
    slot: SlotId


@dataclass(frozen=True, slots=True, kw_only=True)
class Slot:
    """One conversation, RESERVED to terminal; `v` is the last version main heard."""

    id: SlotId
    account: AccountId
    #: Absent until the worker binds a new conversation's id (`session_bound`).
    session: SessionId | None
    worker: WorkerIndex
    incarnation: Incarnation
    state: SlotState = SlotState.RESERVED
    v: int = 0
    pc_id: PcId | None = None
    ordering: OfferOrderingToken | None = None
    shows_ack: bool = False
    g: int | None = None
    #: Set while a `commit` is outstanding: a finalizer's lease is the store's (R17).
    pending_lease_g: int | None = None
    committed_lease_g: int | None = None
    cancel: CancelProgress | None = None
    #: RESERVED behind another slot's outstanding `commit`: the worker has no trace.
    negotiate_held: bool = False
    #: T5d: its owner left while it was being promoted, so it commits only to depart.
    deferred_owner_left: bool = False
    #: An owner-left reached it (§5.2), so its page no longer attends what lands (§5.4).
    page_left: bool = False

    @property
    def address(self) -> SlotAddress:
        return SlotAddress(self.account, self.worker, self.incarnation, self.id)


@dataclass(frozen=True, slots=True)
class Route:
    """Where a peer lives: `pc_id → (worker, incarnation, slot)`."""

    worker: WorkerIndex
    incarnation: Incarnation
    slot: SlotId


@dataclass(frozen=True, slots=True)
class Lane:
    """One worker's capacity (§2), derived from its slots.

    `attempts` counts the live attempts only: `unsent_cancels` hold their
    capacity until the next `negotiate` for this lane lists them, which is the
    negotiate that would use it. RETIRING and on-the-wire CANCELLING slots are
    in no count, yet keep `account` set: readiness cannot call a lane quiescent
    from these counts alone.
    """

    worker: WorkerIndex
    account: AccountId | None
    committed: int
    attempts: int
    unsent_cancels: int
    departures: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Offer:
    """What T1 needs of `POST /api/offer`; the SDP stays with the dispatcher."""

    account: AccountId
    #: None for a new conversation, whose id the worker binds later.
    session: SessionId | None
    pc_id: PcId | None
    ordering: OfferOrderingToken | None
    shows_ack: bool
    now: float


@dataclass(frozen=True, slots=True)
class Negotiate:
    to: SlotAddress
    supersedes: tuple[SlotId, ...]
    ordering: OfferOrderingToken | None
    shows_ack: bool


@dataclass(frozen=True, slots=True)
class PromoteGrant:
    to: SlotAddress
    g: int
    expect_v: int


@dataclass(frozen=True, slots=True)
class Commit:
    to: SlotAddress
    g: int
    lease_g: int
    expect_v: int


@dataclass(frozen=True, slots=True)
class Cancel:
    to: SlotAddress


@dataclass(frozen=True, slots=True)
class Retire:
    to: SlotAddress
    cause: RetireCause
    replaced_by_pc_id: PcId | None
    named_turn_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClosePeer:
    to: SlotAddress


@dataclass(frozen=True, slots=True)
class OwnerLeft:
    """§5.2: one of the page's conversations is told; its worker decides (LD7).

    `route_unseen` only for the slot of the peer the page named, so a turn no
    pipeline has seen is awaited by that one alone. `awaits_all` for LD2's one
    conversation, which awaits every named turn, whoever has seen it (R29).
    `deferred` when main took it for an attempt being promoted, so neither end ever
    lets it go live (T5d).
    """

    to: SlotAddress
    page_seq: int | None
    named_turn_ids: tuple[str, ...]
    route_unseen: bool
    deferred: bool
    awaits_all: bool = False


@dataclass(frozen=True, slots=True)
class WakeIntake:
    """§5.5 move-on: `to`, the session's live conversation, claims what an ended
    holder still OWNED, once that holder's store claims are back (`release_first`)."""

    to: SlotAddress
    turn_ids: tuple[str, ...]
    release_first: PcId | None


@dataclass(frozen=True, slots=True)
class TurnOwner:
    """One accepted, unanswered turn's place in I3, as main knows it."""

    standing: TurnStanding
    slot: SlotId


type Effect = (
    Negotiate
    | PromoteGrant
    | Commit
    | Cancel
    | Retire
    | ClosePeer
    | OwnerLeft
    | WakeIntake
)


@dataclass(frozen=True, slots=True)
class WorkerDied:
    """T14: the incarnation's slots, as DEAD, and the wakes what they owned causes."""

    slots: tuple[Slot, ...]
    effects: tuple[Effect, ...]


@dataclass(frozen=True, slots=True)
class Reserved:
    """T1 reserved an attempt; run `effects` in order.

    With no `Negotiate` among them, that command is held behind an outstanding
    `commit` and a later event returns it (R12). `replaced_held` is the attempt
    this one replaced before its `negotiate` ever left: its offer still waits.
    """

    slot: SlotId
    worker: WorkerIndex
    rule: AssignmentRule
    effects: tuple[Effect, ...]
    replaced_held: SlotId | None = None


@dataclass(frozen=True, slots=True)
class NamedPeer:
    """Rule 1: the offer names this serving slot, and nothing was minted.

    Same-peer renegotiation is server-only and has no command yet (§2 T11, U4).
    """

    slot: SlotId
    worker: WorkerIndex


@dataclass(frozen=True, slots=True)
class Refused:
    reason: Refusal


@dataclass(frozen=True, slots=True)
class PageLeft:
    """Whom an owner-left reaches (§5.2): run `effects` in order.

    `targets` are the page's slots it reached, each now unattended (§5.4).
    """

    standing: PageStanding
    effects: tuple[Effect, ...]
    targets: tuple[SlotId, ...] = ()


type OfferOutcome = Reserved | NamedPeer | Refused


class _Recent[K, V]:
    """A bounded map that forgets whatever was written longest ago."""

    def __init__(self, capacity: int = _RECENT_CAPACITY) -> None:
        self._capacity = capacity
        self._entries: OrderedDict[K, V] = OrderedDict()

    def __contains__(self, key: K) -> bool:
        return key in self._entries

    def get(self, key: K) -> V | None:
        return self._entries.get(key)

    def put(self, key: K, value: V) -> None:
        self._entries[key] = value
        self._entries.move_to_end(key)
        if len(self._entries) > self._capacity:
            self._entries.popitem(last=False)

    def items(self) -> tuple[tuple[K, V], ...]:
        return tuple(self._entries.items())


@dataclass(frozen=True, slots=True)
class _Retired:
    worker: WorkerIndex
    incarnation: Incarnation
    at: float


@dataclass(slots=True)
class _Ledger:
    """Everything one account owns; no entry here is shared with another (spec:439)."""

    current_attempt: SlotId | None = None
    gen: int = 0
    routes: dict[PcId, Route] = field(default_factory=dict[PcId, Route])
    sequences: _Recent[str, int] = field(default_factory=_Recent[str, int])
    owners: dict[SessionId, SlotId] = field(default_factory=dict[SessionId, SlotId])
    retired: _Recent[SessionId, _Retired] = field(
        default_factory=_Recent[SessionId, _Retired]
    )
    #: §5.5, I3: each accepted, unanswered turn main has heard of, by client turn id,
    #: OWNED by one non-terminal slot. A turn not here is its slot's own (`owes()`,
    #: still being admitted), or the store's once its owner ended (C3 recovers it).
    turns: dict[str, TurnOwner] = field(default_factory=dict[str, TurnOwner])


class HostingLock(Protocol):
    """Reentrant mutual-exclusion guard injected by `WorkerDispatcher`."""

    def __enter__(self) -> object: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
        /,
    ) -> bool | None: ...


class _NoLock:
    """Single-threaded no-op guard keeping standalone `DispatchState` lock-free."""

    def __enter__(self) -> None:
        return None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
        /,
    ) -> None:
        return None


_NO_LOCK: Final[HostingLock] = _NoLock()


class DispatchState:
    """Slots, lanes, routes and per-account attempts, for `worker_count` workers.

    Slot ids are never reused within a main process, so an event from a dead
    incarnation finds no slot, which is T5a's "incarnation alive". Events about
    a slot that has gone, or that has moved past them, change nothing.
    """

    def __init__(
        self,
        *,
        worker_count: int,
        resume_grace_s: float,
        hosting_lock: HostingLock | None = None,
    ) -> None:
        self._worker_count = worker_count
        self._resume_grace_s = resume_grace_s
        self._hosting_lock: HostingLock = (
            _NO_LOCK if hosting_lock is None else hosting_lock
        )
        self._has_hosting_lock = hosting_lock is not None
        self._warm: dict[WorkerIndex, Incarnation] = {}
        #: Each worker's incarnation that takes no new slot; what it hosts goes on.
        self._retiring: dict[WorkerIndex, Incarnation] = {}
        self._slots: dict[SlotId, Slot] = {}
        self._ledgers: dict[AccountId, _Ledger] = {}
        self._minted = 0
        self._closed = False

    def hosting_lock(self) -> HostingLock:
        """Return the reentrant guard serializing slot hosting transitions.

        `WorkerDispatcher` supplies a `threading.RLock`. Standalone pure
        instances omit it and raise here rather than silently skipping
        mutual exclusion.
        """
        if not self._has_hosting_lock:
            raise RuntimeError(
                "DispatchState requires a hosting_lock for cross-thread guards"
            )
        return self._hosting_lock

    # Queries.

    def slot(self, slot_id: SlotId) -> Slot | None:
        """A non-terminal slot; I1 ends at RETIRED."""
        with self._hosting_lock:
            return self._slots.get(slot_id)

    def lane(self, worker: WorkerIndex) -> Lane:
        with self._hosting_lock:
            slots = [slot for slot in self._slots.values() if slot.worker == worker]
            holders = {slot.account for slot in slots if slot.state in _HOLDS_LANE}
            return Lane(
                worker=worker,
                account=next(iter(holders), None),
                committed=sum(slot.state in _COMMITTED for slot in slots),
                attempts=sum(slot.state in _ATTEMPT for slot in slots),
                unsent_cancels=sum(_cancel_is_unsent(slot) for slot in slots),
                departures=sum(slot.state is SlotState.DEPARTING for slot in slots),
            )

    def lanes(self) -> tuple[Lane, ...]:
        """Every warm worker's lane, by index."""
        with self._hosting_lock:
            return tuple(self.lane(worker) for worker in sorted(self._warm))

    def route(self, account: AccountId, pc_id: PcId) -> Route | None:
        """A live peer's route; a RETIRED or DEAD one resolves to nothing."""
        with self._hosting_lock:
            return self._ledger(account).routes.get(pc_id)

    def current_attempt(self, account: AccountId) -> SlotId | None:
        with self._hosting_lock:
            return self._ledger(account).current_attempt

    def session_owner(self, account: AccountId, session: SessionId) -> SlotId | None:
        with self._hosting_lock:
            return self._ledger(account).owners.get(session)

    def session_slots(self, account: AccountId, session: SessionId) -> tuple[Slot, ...]:
        """Every non-terminal slot of a session, oldest first."""
        with self._hosting_lock:
            return tuple(
                slot
                for slot in self._slots.copy().values()
                if slot.account == account and slot.session == session
            )

    def account_slots(self, account: AccountId) -> tuple[Slot, ...]:
        """Every non-terminal slot of an account, oldest first."""
        with self._hosting_lock:
            return tuple(
                slot for slot in self._slots.values() if slot.account == account
            )

    def slots_on(
        self, worker: WorkerIndex, incarnation: Incarnation
    ) -> tuple[Slot, ...]:
        """Every non-terminal slot this incarnation hosts, oldest first."""
        with self._hosting_lock:
            return tuple(
                slot
                for slot in self._slots.values()
                if slot.worker == worker and slot.incarnation == incarnation
            )

    def cancelling(self) -> tuple[Slot, ...]:
        """Every slot being cancelled, whichever path put it there (R21)."""
        with self._hosting_lock:
            return tuple(
                slot for slot in self._slots.values() if slot.state is SlotState.CANCELLING
            )

    def attending(self, account: AccountId, session: SessionId) -> tuple[Slot, ...]:
        """§5.4's attended slots: the session's LIVE ones whose page has not left since.

        LIVE only: a SOFT_LEFT slot's owner has gone (R30 B). A page returns with a new
        attempt, whose slot no earlier owner-left reached.
        """
        with self._hosting_lock:
            return tuple(
                slot
                for slot in self.session_slots(account, session)
                if slot.state is SlotState.LIVE and not slot.page_left
            )

    def turn_owner(self, account: AccountId, turn_id: str) -> TurnOwner | None:
        """I3: whose this accepted, unanswered turn is, if main has heard of it."""
        with self._hosting_lock:
            return self._ledger(account).turns.get(turn_id)

    def live_slot(self, account: AccountId, session: SessionId) -> Slot | None:
        """The session's committed conversation, in an incarnation still warm."""
        with self._hosting_lock:
            return self._live_slot(account, session)

    def recovery_worker(self) -> WorkerIndex | None:
        """Where a recovery job goes: a warm worker taking new work, fewest departures
        first. It takes no lane, so any such worker will do (C3 Part 5)."""
        with self._hosting_lock:
            lanes = [lane for lane in self.lanes() if not self._is_retiring(lane.worker)]
            return self._least_loaded(lanes) if lanes else None

    def committed_slot(self, account: AccountId) -> Slot | None:
        """The account's conversation (LD2): the committed one, else the one retiring."""
        with self._hosting_lock:
            slots = [slot for slot in self._slots.values() if slot.account == account]
            for states in (_COMMITTED, frozenset({SlotState.RETIRING})):
                for slot in slots:
                    if slot.state in states:
                        return slot
            return None

    # Workers.

    def worker_warm(self, worker: WorkerIndex, incarnation: Incarnation) -> None:
        """A hello matched this incarnation; a repeat is harmless."""
        with self._hosting_lock:
            if not 1 <= worker <= self._worker_count:
                raise ValueError(f"worker {worker} is outside the pool")
            if self._warm.get(worker, incarnation) != incarnation:
                raise ValueError(f"worker {worker} is warm under another incarnation")
            self._warm[worker] = incarnation

    def worker_retiring(self, worker: WorkerIndex, incarnation: Incarnation) -> None:
        """LD14, R22: out of assignment now, even one whose attach is still to come."""
        with self._hosting_lock:
            self._retiring[worker] = incarnation

    def worker_dead(self, worker: WorkerIndex, incarnation: Incarnation) -> WorkerDied:
        """T14, for the metadata: the slots that died, as DEAD, and §5.5's wakes."""
        with self._hosting_lock:
            if self._warm.get(worker) != incarnation:
                return WorkerDied((), ())
            del self._warm[worker]
            dead = [slot for slot in self._slots.values() if slot.worker == worker]
            effects = [effect for slot in dead for effect in self._drop(slot)]
            return WorkerDied(
                tuple(replace(slot, state=SlotState.DEAD) for slot in dead),
                tuple(effects),
            )

    def shut_down(self) -> None:
        with self._hosting_lock:
            self._closed = True

    # T1.

    def offer(self, offer: Offer) -> OfferOutcome:
        """T1, steps 1-9 of §4, in order."""
        with self._hosting_lock:
            if self._closed:
                return Refused(Refusal.SHUTTING_DOWN)
            ledger = self._ledger(offer.account)
            named = self._named_slot(ledger, offer.pc_id)
            # Unresolved covers a retired peer for good: rule 1 never falls through (R15).
            if offer.pc_id is not None and (named is None or named.state in _CLOSING):
                return Refused(Refusal.PEER_CLOSED)
            if not _admit_sequence(ledger, offer.ordering):
                return Refused(Refusal.STALE_ATTEMPT)
            if named is not None:
                return NamedPeer(slot=named.id, worker=named.worker)
            placement = self._assign(ledger, offer)
            if placement is None:
                serving = any(not self._is_retiring(lane.worker) for lane in self.lanes())
                return Refused(Refusal.FULL if serving else Refusal.WARMING)
            worker, rule = placement
            slot = self._mint(offer, worker)
            replaced_held = self._replace_held_attempt(ledger)
            effects = self._supersede(ledger, slot)
            if self._commit_outstanding(worker):
                self._slots[slot.id] = replace(slot, negotiate_held=True)
            else:
                effects.append(self._negotiate(slot))
            return Reserved(
                slot=slot.id,
                worker=worker,
                rule=rule,
                effects=tuple(effects),
                replaced_held=replaced_held,
            )

    def recovery_started(
        self,
        account: AccountId,
        session: SessionId,
        worker: WorkerIndex,
        claimant: PcId,
        *,
        v: int,
    ) -> Slot | None:
        """C3 Part 5: a recovery job's slot. No page, no peer and no lane: DEPARTING
        from its first moment, a conversation finishing accepted work with nobody
        attending it, whose claims are `claimant`'s, released at its end like a peer's.
        `v` is the version its worker gives it, so main's commands to it are current.
        """
        with self._hosting_lock:
            incarnation = self._warm.get(worker)
            if self._closed or incarnation is None or self._is_retiring(worker):
                return None
            self._minted += 1
            slot = Slot(
                id=SlotId(self._minted),
                account=account,
                session=session,
                worker=worker,
                incarnation=incarnation,
                state=SlotState.DEPARTING,
                v=v,
                pc_id=claimant,
            )
            self._slots[slot.id] = slot
            return slot

    # T2-T5b.

    def answered(self, slot_id: SlotId, pc_id: PcId, v: int) -> tuple[Effect, ...]:
        """T2: the route is in before the answer returns, whatever else happens.

        The answer always returns; run these effects after it. A superseded
        slot gets the cancel held for this moment (§5.3) or, if that cancel
        already went out in a `supersedes`, `close_peer` for the peer it raced.
        """
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None or slot.pc_id is not None:
                return ()
            self._ledger(slot.account).routes[pc_id] = Route(
                slot.worker, slot.incarnation, slot.id
            )
            answered = replace(slot, pc_id=pc_id, v=max(slot.v, v))
            if slot.state is SlotState.RESERVED:
                self._slots[slot_id] = replace(answered, state=SlotState.PENDING)
                return ()
            self._slots[slot_id] = answered
            return self._send_held_cancel(answered) or (ClosePeer(slot.address),)

    def peer_connected(self, slot_id: SlotId, v: int) -> tuple[Effect, ...]:
        """T4: the grant, for the current attempt; the old slot is left alone."""
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None or slot.state is not SlotState.PENDING:
                return ()
            ledger = self._ledger(slot.account)
            if ledger.current_attempt != slot_id:
                return ()
            ledger.gen += 1
            version = max(slot.v, v)
            self._slots[slot_id] = replace(
                slot, state=SlotState.PROMOTING, g=ledger.gen, v=version
            )
            return (PromoteGrant(slot.address, g=ledger.gen, expect_v=version),)

    def built(
        self, slot_id: SlotId, *, g: int, v: int, lease_g: int
    ) -> tuple[Effect, ...]:
        """T5a, or T6 for a stale `built`; `lease_g` is spent only on a commit.

        A superseded slot is already CANCELLING with its cancel out, so a second
        one would break I9.
        """
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None or slot.state is not SlotState.PROMOTING:
                return ()
            if g != slot.g or self._ledger(slot.account).current_attempt != slot_id:
                return self.cancel_attempt(slot_id)
            version = max(slot.v, v)
            self._slots[slot_id] = replace(
                slot, state=SlotState.COMMITTING, v=version, pending_lease_g=lease_g
            )
            return (Commit(slot.address, g=g, lease_g=lease_g, expect_v=version),)

    def committed(self, slot_id: SlotId, v: int) -> tuple[Effect, ...]:
        """T5b, one critical section.

        A slot cancelled while its `commit` was outstanding gets no T5b, so its
        predecessor keeps the session (R2), and only now can what it held back go.
        The conversation it replaces keeps its accepted work, even of the same
        session: it finishes and lands it (R34).
        """
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None or slot.pending_lease_g is None:
                return ()
            state = slot.state
            lease_g = slot.pending_lease_g
            slot = replace(slot, pending_lease_g=None)
            self._slots[slot_id] = slot
            if state is not SlotState.COMMITTING:
                return self._commit_answered(slot)
            ledger = self._ledger(slot.account)
            if slot.deferred_owner_left:
                # T5d: its owner left before this commit, so it departs. Nobody is
                # preempted and nothing is handed off: the session keeps its owner.
                if ledger.current_attempt == slot_id:
                    ledger.current_attempt = None
                self._slots[slot_id] = replace(
                    slot, state=SlotState.DEPARTING, v=max(slot.v, v)
                )
                return self._release_held_negotiate(slot.worker)
            replaced = next(
                (
                    other
                    for other in self._slots.values()
                    if other.account == slot.account and other.state in _COMMITTED
                ),
                None,
            )
            self._slots[slot_id] = replace(
                slot, state=SlotState.LIVE, v=max(slot.v, v), committed_lease_g=lease_g
            )
            ledger.current_attempt = None
            if slot.session is not None:
                ledger.owners[slot.session] = slot_id
            if replaced is None:
                return ()
            self._slots[replaced.id] = replace(replaced, state=SlotState.RETIRING)
            return (
                Retire(
                    replaced.address,
                    cause=_retire_cause(replaced, slot),
                    replaced_by_pc_id=slot.pc_id,
                ),
            )

    def session_bound(self, slot_id: SlotId, session: SessionId) -> None:
        """The worker named a new conversation's session, possibly after T5b."""
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None:
                return
            self._slots[slot_id] = replace(slot, session=session)
            if slot.state in _COMMITTED:
                self._ledger(slot.account).owners[session] = slot_id

    def adopt(self, slot_id: SlotId, *, v: int, session: SessionId | None) -> None:
        """§3, Resync: the version its worker reports, and its session if main had none.

        State is not adopted here: only a departure frees capacity, and that is
        `departure_started`'s; a slot the worker no longer holds is `retired`.
        """
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None:
                return
            self._slots[slot_id] = replace(slot, v=max(slot.v, v))
            if session is not None and slot.session is None:
                self.session_bound(slot_id, session)

    # T3, T6-T9, T13.

    def cancel_attempt(self, slot_id: SlotId) -> tuple[Effect, ...]:
        """T3/T6: free the attempt; a cancel may have to wait for a reply (I9)."""
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None or slot.state not in _ATTEMPT:
                return ()
            if slot.negotiate_held:
                return self._drop(slot)
            ledger = self._ledger(slot.account)
            if ledger.current_attempt == slot_id:
                ledger.current_attempt = None
            cancelled = self._begin_cancel(slot)
            if cancelled.cancel is CancelProgress.HELD:
                return ()
            return (Cancel(cancelled.address),)

    def promote_failed(self, slot_id: SlotId, *, g: int) -> tuple[Effect, ...]:
        """T6. It may answer an outstanding `commit`, so no cancel waits any more."""
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None or slot.g != g:
                return ()
            cancel = self.cancel_attempt(slot_id)
            answered = replace(self._slots[slot_id], pending_lease_g=None)
            self._slots[slot_id] = answered
            return cancel or self._commit_answered(answered)

    def cancel_sent(self, slot_id: SlotId) -> None:
        """The dispatcher put this `Cancel` on the wire; capacity frees now (§2)."""
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is not None and slot.cancel is CancelProgress.QUEUED:
                self._slots[slot_id] = replace(slot, cancel=CancelProgress.ON_WIRE)

    def owner_left_softly(self, slot_id: SlotId, v: int) -> None:
        """T9; the dispatcher arms the soft timer."""
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is not None and slot.state is SlotState.LIVE:
                self._slots[slot_id] = replace(
                    slot, state=SlotState.SOFT_LEFT, v=max(slot.v, v)
                )

    def retire(
        self,
        slot_id: SlotId,
        cause: RetireCause,
        *,
        named_turn_ids: tuple[str, ...] = (),
    ) -> tuple[Effect, ...]:
        """T8, T10: main ends a committed slot; one already RETIRING coalesces (I9)."""
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None or slot.state not in _COMMITTED:
                return ()
            self._slots[slot_id] = replace(slot, state=SlotState.RETIRING)
            return (
                Retire(
                    slot.address,
                    cause=cause,
                    replaced_by_pc_id=None,
                    named_turn_ids=named_turn_ids,
                ),
            )

    def owner_left(
        self,
        account: AccountId,
        *,
        page: PageRef | None,
        pc_id: PcId | None,
        named_turn_ids: tuple[str, ...],
    ) -> PageLeft:
        """§5.2, with no IPC: the conversations of the page that left, each told once.

        A page is its offers' `client_id`; its conversations are its slots offered at
        or before the sequence it had reached (`page.sequence`), so an offer it made
        later is untouched, and one it made before is still admitted (LD5): nothing
        here records a sequence. No page id is LD2's account-wide answer.
        """
        with self._hosting_lock:
            named = tuple(sorted(set(named_turn_ids)))
            if page is None:
                committed = self.committed_slot(account)
                standing = PageStanding.ABSENT
                targets = () if committed is None else (committed,)
            elif page.client_id not in self._ledger(account).sequences:
                return PageLeft(PageStanding.UNKNOWN, ())
            else:
                standing = PageStanding.KNOWN
                targets = self._page_slots(account, page)
            effects: list[Effect] = []
            for target in targets:
                slot = replace(target, page_left=True)
                self._slots[slot.id] = slot
                if slot.state in _UNCONNECTED:
                    effects.extend(self.cancel_attempt(slot.id))
                    continue
                deferred = slot.state in _PROMOTED
                if deferred:
                    self._slots[slot.id] = replace(slot, deferred_owner_left=True)
                effects.append(
                    OwnerLeft(
                        slot.address,
                        page_seq=None if page is None else page.sequence,
                        named_turn_ids=named,
                        # LD2 reaches one conversation, which awaits them all, as today.
                        route_unseen=page is None
                        or (pc_id is not None and slot.pc_id == pc_id),
                        deferred=deferred,
                        awaits_all=page is None,
                    )
                )
            return PageLeft(
                standing, tuple(effects), tuple(target.id for target in targets)
            )

    def turns_answered(self, slot_id: SlotId, turn_ids: tuple[str, ...]) -> None:
        """A landing of this slot answered these: they leave I3, whoever held them."""
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None:
                return
            turns = self._ledger(slot.account).turns
            for turn in turn_ids:
                turns.pop(turn, None)

    def intake_dispatched(self, slot_id: SlotId, turn_ids: tuple[str, ...]) -> None:
        """§5.5: the slot's scheduler dispatched these, so they are OWNED by it, until a
        landing of it answers them or it ends."""
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None:
                return
            turns = self._ledger(slot.account).turns
            for turn in turn_ids:
                turns[turn] = TurnOwner(TurnStanding.OWNED, slot_id)

    def departure_started(self, slot_id: SlotId, v: int) -> None:
        """T5d, T6, T8, T10: from here the slot holds no capacity."""
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None or slot.state not in _DEPARTS_FROM:
                return
            ledger = self._ledger(slot.account)
            if ledger.current_attempt == slot_id:
                ledger.current_attempt = None
            self._slots[slot_id] = replace(
                slot, state=SlotState.DEPARTING, v=max(slot.v, v), cancel=None
            )

    def retired(self, slot_id: SlotId, *, now: float) -> tuple[Effect, ...]:
        """T3, T6, T7, T13: absorbing; its session may return here within grace."""
        with self._hosting_lock:
            slot = self._slots.get(slot_id)
            if slot is None:
                return ()
            moved_on = self._drop(slot)
            if slot.session is not None:
                self._ledger(slot.account).retired.put(
                    slot.session, _Retired(slot.worker, slot.incarnation, now)
                )
            return (*moved_on, *self._release_held_negotiate(slot.worker))

    # Internals.

    def _ledger(self, account: AccountId) -> _Ledger:
        return self._ledgers.setdefault(account, _Ledger())

    def _page_slots(self, account: AccountId, page: PageRef) -> tuple[Slot, ...]:
        """§5.1: the page's non-terminal slots, at or before its sequence, oldest first."""
        return tuple(
            slot
            for slot in self._slots.values()
            if slot.account == account
            and slot.ordering is not None
            and slot.ordering.client_id == page.client_id
            and (page.sequence is None or slot.ordering.sequence <= page.sequence)
        )

    def _named_slot(self, ledger: _Ledger, pc_id: PcId | None) -> Slot | None:
        route = None if pc_id is None else ledger.routes.get(pc_id)
        return None if route is None else self._slots[route.slot]

    def _assign(
        self, ledger: _Ledger, offer: Offer
    ) -> tuple[WorkerIndex, AssignmentRule] | None:
        """Rules 2-4; None is rule 5. Rule 1 was settled by the caller."""
        resumed = self._session_worker(ledger, offer)
        if resumed is not None and not self._is_retiring(resumed):
            return resumed, AssignmentRule.SESSION
        attempt = ledger.current_attempt
        if attempt is not None and not self._is_retiring(self._slots[attempt].worker):
            return self._slots[attempt].worker, AssignmentRule.ATTEMPT
        lanes = [lane for lane in self.lanes() if not self._is_retiring(lane.worker)]
        free = [lane for lane in lanes if lane.account is None]
        if free:
            return self._least_loaded(free), AssignmentRule.FREE_LANE
        own = [
            lane
            for lane in lanes
            if lane.account == offer.account and lane.attempts == 0
        ]
        if own:
            return self._least_loaded(own), AssignmentRule.SAME_ACCOUNT_LANE
        return None

    def _is_retiring(self, worker: WorkerIndex) -> bool:
        return self._retiring.get(worker) == self._warm.get(worker)

    def _session_worker(self, ledger: _Ledger, offer: Offer) -> WorkerIndex | None:
        """Rule 2. Its second clause alone can meet a lane of another account."""
        session = offer.session
        if session is None:
            return None
        slots = [
            slot
            for slot in self._slots.values()
            if slot.account == offer.account and slot.session == session
        ]
        serving = [slot for slot in slots if slot.state in _SERVING]
        if serving:
            return max(serving, key=lambda slot: slot.id).worker
        worker = self._ended_slot_worker(ledger, session, slots, offer.now)
        if worker is None or self.lane(worker).account not in (None, offer.account):
            return None
        return worker

    def _ended_slot_worker(
        self, ledger: _Ledger, session: SessionId, slots: list[Slot], now: float
    ) -> WorkerIndex | None:
        """A departure still running outranks any retired slot of its session."""
        if len(slots) > 1:
            return None
        if slots:
            return slots[0].worker if slots[0].state is SlotState.DEPARTING else None
        retired = ledger.retired.get(session)
        if (
            retired is None
            or now - retired.at > self._resume_grace_s
            or self._warm.get(retired.worker) != retired.incarnation
        ):
            return None
        return retired.worker

    @staticmethod
    def _least_loaded(lanes: list[Lane]) -> WorkerIndex:
        """The tie-break of §4 (R9); departures only ever steer, never refuse."""
        return min(lanes, key=lambda lane: (lane.departures, lane.worker)).worker

    def _mint(self, offer: Offer, worker: WorkerIndex) -> Slot:
        self._minted += 1
        slot = Slot(
            id=SlotId(self._minted),
            account=offer.account,
            session=offer.session,
            worker=worker,
            incarnation=self._warm[worker],
            ordering=offer.ordering,
            shows_ack=offer.shows_ack,
        )
        self._slots[slot.id] = slot
        return slot

    def _replace_held_attempt(self, ledger: _Ledger) -> SlotId | None:
        """A `negotiate` never sent needs no cancel: the newest just takes over (I6)."""
        attempt = ledger.current_attempt
        if attempt is None or not self._slots[attempt].negotiate_held:
            return None
        self._drop(self._slots[attempt])
        return attempt

    def _supersede(self, ledger: _Ledger, slot: Slot) -> list[Effect]:
        """Steps 7-8: the newest attempt wins; the same lane's `negotiate` lists X."""
        previous = ledger.current_attempt
        ledger.current_attempt = slot.id
        if previous is None:
            return []
        cancelled = self._begin_cancel(self._slots[previous])
        if cancelled.worker == slot.worker or cancelled.cancel is CancelProgress.HELD:
            return []
        return [Cancel(cancelled.address)]

    def _commit_outstanding(self, worker: WorkerIndex) -> bool:
        """That slot takes no second command, not even in a `supersedes` (I9)."""
        return any(
            slot.worker == worker and slot.pending_lease_g is not None
            for slot in self._slots.values()
        )

    def _commit_answered(self, slot: Slot) -> tuple[Effect, ...]:
        """What the `commit` held back; a released `negotiate` carries the cancel."""
        return self._release_held_negotiate(slot.worker) or (
            self._send_held_cancel(self._slots[slot.id])
        )

    def _release_held_negotiate(self, worker: WorkerIndex) -> tuple[Effect, ...]:
        held = next(
            (
                slot
                for slot in self._slots.values()
                if slot.worker == worker and slot.negotiate_held
            ),
            None,
        )
        if held is None or self._commit_outstanding(worker):
            return ()
        released = replace(held, negotiate_held=False)
        self._slots[held.id] = released
        return (self._negotiate(released),)

    def _negotiate(self, slot: Slot) -> Negotiate:
        return Negotiate(
            to=slot.address,
            supersedes=self._list_unsent_cancels(slot.worker),
            ordering=slot.ordering,
            shows_ack=slot.shows_ack,
        )

    def _send_held_cancel(self, slot: Slot) -> tuple[Effect, ...]:
        if slot.cancel is not CancelProgress.HELD:
            return ()
        self._slots[slot.id] = replace(slot, cancel=CancelProgress.QUEUED)
        return (Cancel(slot.address),)

    def _begin_cancel(self, slot: Slot) -> Slot:
        progress = (
            CancelProgress.HELD
            if slot.state in _CANCEL_WAITS_FOR_REPLY
            else CancelProgress.QUEUED
        )
        cancelled = replace(slot, state=SlotState.CANCELLING, cancel=progress)
        self._slots[slot.id] = cancelled
        return cancelled

    def _list_unsent_cancels(self, worker: WorkerIndex) -> tuple[SlotId, ...]:
        """Listed means on the wire: the worker's FIFO prefix sees them first (§3)."""
        listed = tuple(
            slot.id
            for slot in self._slots.values()
            if slot.worker == worker and _cancel_is_unsent(slot)
        )
        for slot_id in listed:
            self._slots[slot_id] = replace(
                self._slots[slot_id], cancel=CancelProgress.ON_WIRE
            )
        return listed

    def _drop(self, slot: Slot) -> tuple[Effect, ...]:
        """The terminal half of RETIRED and DEAD: the peer's id never comes back."""
        del self._slots[slot.id]
        ledger = self._ledger(slot.account)
        if ledger.current_attempt == slot.id:
            ledger.current_attempt = None
        if slot.session is not None and ledger.owners.get(slot.session) == slot.id:
            del ledger.owners[slot.session]
        if slot.pc_id is not None:
            ledger.routes.pop(slot.pc_id, None)
        return self._move_on(slot)

    def _move_on(self, ended: Slot) -> tuple[Effect, ...]:
        """§5.5: what a slot going terminal still OWNED moves on. Those turns are the
        store's once its claims are back there, which main sees to before it wakes the
        session's live conversation to claim them now; with none, they stay durable
        for C3. Ownership moves only from a holder that ended, never a live one."""
        turns = self._ledger(ended.account).turns
        owned = tuple(
            sorted(turn for turn, owner in turns.items() if owner.slot == ended.id)
        )
        for turn in owned:
            del turns[turn]
        claimer = (
            None
            if not owned or ended.session is None
            else self._live_slot(ended.account, ended.session)
        )
        if claimer is None:
            return ()
        return (WakeIntake(claimer.address, turn_ids=owned, release_first=ended.pc_id),)

    def _live_slot(self, account: AccountId, session: SessionId) -> Slot | None:
        """The session's committed conversation, in an incarnation still warm."""
        owner = self._ledger(account).owners.get(session)
        slot = None if owner is None else self._slots.get(owner)
        if (
            slot is None
            or slot.state not in _COMMITTED
            or self._warm.get(slot.worker) != slot.incarnation
        ):
            return None
        return slot

    def page_high_water(self) -> dict[tuple[str, str], int]:
        """Export per-(account, client_id) offer sequence high-water marks."""
        with self._hosting_lock:
            marks: dict[tuple[str, str], int] = {}
            for account, ledger in self._ledgers.items():
                for client_id, seq in ledger.sequences.items():
                    marks[(str(account), str(client_id))] = seq
            return marks

    def seed_page_high_water(self, marks: dict[tuple[str, str], int]) -> None:
        """Raise per-(account, client_id) sequence high-water marks without lowering existing ones."""
        with self._hosting_lock:
            for (account_str, client_id), seq in marks.items():
                ledger = self._ledger(AccountId(account_str))
                existing = ledger.sequences.get(client_id)
                if existing is None or seq > existing:
                    ledger.sequences.put(client_id, seq)

    def residency_parts(
        self,
    ) -> tuple[
        frozenset[str],
        frozenset[str],
        frozenset[tuple[str, str]],
        frozenset[tuple[str, str]],
    ]:
        """Return `(accounts, peers, pages, sessions)` for every non-terminal slot."""
        with self._hosting_lock:
            accounts: set[str] = set()
            peers: set[str] = set()
            pages: set[tuple[str, str]] = set()
            sessions: set[tuple[str, str]] = set()
            for slot in self._slots.values():
                if slot.state in _TERMINAL:
                    continue
                acc = str(slot.account)
                accounts.add(acc)
                if slot.pc_id is not None:
                    peers.add(str(slot.pc_id))
                if slot.ordering is not None:
                    pages.add((acc, slot.ordering.client_id))
                if slot.session is not None:
                    sessions.add((acc, str(slot.session)))
            for account, ledger in self._ledgers.items():
                acc = str(account)
                for pc_id in ledger.routes:
                    accounts.add(acc)
                    peers.add(str(pc_id))
            return (
                frozenset(accounts),
                frozenset(peers),
                frozenset(pages),
                frozenset(sessions),
            )

    def strictly_idle_workers(self) -> tuple[int, ...]:
        """Worker indices that are warm and hold zero non-terminal slots."""
        with self._hosting_lock:
            busy = {
                int(slot.worker)
                for slot in self._slots.values()
                if slot.state not in _TERMINAL
            }
            return tuple(
                sorted(
                    int(worker) for worker in self._warm if int(worker) not in busy
                )
            )


def _cancel_is_unsent(slot: Slot) -> bool:
    return slot.state is SlotState.CANCELLING and (
        slot.cancel is not CancelProgress.ON_WIRE
    )


def _admit_sequence(ledger: _Ledger, ordering: OfferOrderingToken | None) -> bool:
    """Step 3: a page's older attempt is stale, and only here is a sequence kept."""
    if ordering is None:
        return True
    highest = ledger.sequences.get(ordering.client_id)
    if highest is not None and ordering.sequence < highest:
        return False
    ledger.sequences.put(ordering.client_id, ordering.sequence)
    return True


def _retire_cause(replaced: Slot, replacement: Slot) -> RetireCause:
    same_session = (
        replacement.session is not None and replaced.session == replacement.session
    )
    return "same_session" if same_session else "preempted"
