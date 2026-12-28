"""The conversations of one worker, addressed by main's slots (C2 §2, §3).

Main decides and this process does what it was told: each command's prefix is its
guard and its version bump, and its body runs on the slot's queue. The gateway
is the one main's own process uses. What differs is who answers it when a peer
connects, is built, and commits (`PromotionAuthority`): here, main, over IPC.

A conversation's end is this process's to report, since only it sees the peer and
the work: each one ends in `retired`, `departure_complete` or `pipeline_ended`. What
main's push decisions need comes from the conversation itself, through the
`ConversationReports` its promotion carries, as they happen (R3, R4).

A conversation's closing is main's to time (§6.3): it asks, ahead of its last report,
and runs the finalizer only on `finalize_start`, for a slot long over by then.

Whether the machine is the owner's is main's to say too (LD22): each slot's work
reports to it and reads its word through this worker's `ArbitrationMirror`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from functools import partial
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

from therapy import write_fence
from therapy.accounts.catalog import catalog_for
from therapy.accounts.scope import auth_required, voice_data_dir
from therapy.inference.protocol import ProtocolError
from therapy.memory.store import place_fenced_voice_work
from therapy.observability.logging import emit_event
from therapy.voice import (
    attention,
    floor,
    foreground,
    lifecycle_seams,
    live,
    peer_admission,
)
from therapy.voice.contracts import (
    ConnectionConflict,
    InvalidCandidate,
    InvalidOffer,
    OfferOrderingToken,
    SessionTarget,
    VoiceUnavailable,
    WebRTCIceCandidate,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.lifecycle_seams import (
    SEAM_DEADLINES_S,
    Attempt,
    HoldName,
    SeamAlreadyArmed,
    SeamDisabled,
    SeamKey,
    SeamName,
)
from therapy.voice.promotion import Promotion, PromotionAuthority, RetireLive
from therapy.voice.push import Landing
from therapy.voice.workers.mirror import ArbitrationMirror, SlotRef
from therapy.voice.workers.protocol import (
    RECOVERY_SLOT_V,
    landing_id,
    materialization_grant,
)
from therapy.voice.workers.service import (
    COMMAND_EVENT,
    Admission,
    CommandBody,
    CommandExecutor,
    Reply,
)

if TYPE_CHECKING:
    from therapy.integrations.pipecat.runtime import (
        PipecatVoiceGateway,
        RetirementCause,
    )
    from therapy.knowledge.user_model import UserModel
    from therapy.memory.finalizer import FinalizerStores
    from therapy.memory.store import MemoryStore

#: A refill that failed; the next answer's, or the idle timer, tries again.
REFILL_EVENT: Final = "worker.certificate_refill"
_COMMITTED: Final = frozenset({"LIVE", "SOFT_LEFT"})
#: A build or a commit under way reports its own end (`_build`, `_run_commit`).
#: Being promoted, too: an owner-left there is decided before the commit (T5d).
_REPORTS_ITS_OWN_END: Final = frozenset({"PROMOTING", "COMMITTING"})
_ENDED_SLOTS_KEPT: Final = 256
#: Past main's own limit on the POST, so a slow answer still closes the peer it raced.
_NEGOTIATE_WITHIN_S: Final = 15.0
#: How long a closing worker waits for the finalizers its conversations started.
_FINALIZER_DRAIN_S: Final = 5.0
#: Inside C2 §3's 2 s from main's end to the worker's: peers closed, nothing drained.
_ABANDON_WITHIN_S: Final = 1.0
#: Test-only seams that report a slot's foreground as its pipeline would (§6.6).
_FOREGROUND_SEAMS: Final = frozenset({"floor", "turn"})

type _Header = Mapping[str, object]
type GatewayFactory = Callable[[PromotionAuthority], Awaitable["PipecatVoiceGateway"]]
type AccountStores = Callable[[Path], Awaitable[tuple["MemoryStore", "UserModel"]]]


async def _pipecat_gateway(authority: PromotionAuthority) -> PipecatVoiceGateway:
    """The real gateway; the vendor's handler is built off the loop."""
    from therapy.integrations.pipecat.runtime import PipecatVoiceGateway, load_pipecat

    handler, request_factory = await asyncio.to_thread(load_pipecat)
    return PipecatVoiceGateway(
        handler=handler, request_factory=request_factory, authority=authority
    )


async def _pipeline_stores(
    data_dir: Path | None = None,
) -> tuple[MemoryStore, UserModel]:
    """What this process's pipelines write through: a `finalize_start` writes there too.

    Both open the database on first use, so off the loop.
    """
    from therapy.integrations.pipecat import pipeline

    return await asyncio.to_thread(pipeline.finalizer_stores, data_dir)


def _body(header: _Header) -> Mapping[str, object]:
    return cast(Mapping[str, object], header["body"])


@dataclass(eq=False, slots=True)
class _Slot:
    """One conversation as this worker holds it; `v` is what main's guards compare."""

    id: str
    account: str
    v: int
    state: str = "RESERVED"
    pc_id: str | None = None
    client_id: str | None = None
    session_id: str | None = None
    sign_in: str | None = None
    g: int | None = None
    #: This worker's commit order: a replacement waits only for those before it.
    committed_as: int = 0
    granted: asyncio.Event = field(default_factory=asyncio.Event)
    promotion: Promotion = field(default_factory=Promotion)
    #: What a `retire` left to answer, once a departure can say how it began.
    cause: str = "peer_closed"
    awaiting_reply: str | None = None
    departure_reported: bool = False
    superseded: bool = False
    over: bool = False
    closing_requested: bool = False
    #: The client turns this slot's landings answered: no longer owed (§5.3).
    answered: set[str] = field(default_factory=set[str])
    #: T5d: its owner left while it was promoted, so it commits only to depart.
    deferred_owner_left: bool = False
    #: What T6's prefix found it owes (§5.3): its end departs for these.
    owes_at_end: frozenset[str] = frozenset()


def _snapshot_of(slot: _Slot, foreground: dict[str, object]) -> dict[str, object]:
    """One slot as a `snapshot` reports it. The soft timer is main's, so it has none
    left here; a departure's named turns are the gateway's, so none are listed. Its
    foreground is what its work reported to main's arbitration (§6.6)."""
    return {
        "slot": slot.id,
        "account": slot.account,
        "v": slot.v,
        "state": slot.state,
        "pc_id": slot.pc_id,
        "session_id": slot.session_id,
        "g": slot.g,
        "departure": (
            {"turn_ids": [], "cause": slot.cause} if slot.state == "DEPARTING" else None
        ),
        "soft_remaining_ms": None,
        "foreground": foreground,
    }


class _Reports:
    """One conversation's `ConversationReports`, a socket away from main's ledger."""

    def __init__(self, host: WorkerHost, slot: _Slot) -> None:
        self._host = host
        self._slot = slot

    def landed(self, landing: Landing) -> None:
        self._host.landed(self._slot, landing)

    def departing(self, slot: str, *, quiet: bool) -> None:
        del slot
        self._host.departing(self._slot, quiet=quiet)

    def departed(self, slot: str) -> None:
        """Nothing yet: a departure's end is `departure_complete` (R3)."""
        del slot

    def shown(self, landing_id: str) -> None:
        self._host.shown(self._slot, landing_id)

    async def settled(self, slot: str) -> None:
        """At once: main outlives the departure and owns the attempt (R3)."""
        del slot

    def session_bound(
        self, session_id: str, *, persisted: bool, persona: str | None
    ) -> None:
        self._host.session_bound(self._slot, session_id, persisted, persona)

    def session_persisted(self) -> None:
        self._host.session_persisted(self._slot)

    def intake_foreign(self, owner_session_id: str, turn_id: str) -> None:
        self._host.intake_foreign(self._slot, owner_session_id, turn_id)

    def intake_dispatched(self, session_id: str, turn_ids: tuple[str, ...]) -> None:
        self._host.intake_dispatched(self._slot, session_id, turn_ids)

    def finalize_request(self, session_id: str) -> None:
        self._host.finalize_request(self._slot, session_id)


class WorkerHost:
    """What `WorkerService` hosts: one gateway, its slots, and their commands."""

    def __init__(
        self,
        executor: CommandExecutor,
        *,
        gateway: GatewayFactory = _pipecat_gateway,
        stores: FinalizerStores = _pipeline_stores,
        data_dir_of: Callable[[str], Path | None] = voice_data_dir,
        account_stores: AccountStores = _pipeline_stores,
    ) -> None:
        self._executor = executor
        self._gateway_factory = gateway
        self._stores = stores
        self._data_dir_of = data_dir_of
        self._account_stores_at = account_stores
        self._gateway: PipecatVoiceGateway | None = None
        self._gateway_built = asyncio.Lock()
        self._slots: dict[str, _Slot] = {}
        self._by_peer: dict[str, _Slot] = {}
        #: Slots already over: a repeated `negotiate` for one is stale, not new.
        self._ended: deque[str] = deque(maxlen=_ENDED_SLOTS_KEPT)
        self._background: set[asyncio.Task[None]] = set()
        self._commits = count(1)
        self._slots_moved = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._mirror = ArbitrationMirror(executor)
        #: Floor holds the `floor` seam took, by slot, until it gives them back.
        self._seam_holds: dict[str, list[object]] = {}
        self._stopped = False

    @property
    def stopped(self) -> bool:
        """Main's `shutdown` ran to its end: every conversation here is closed."""
        return self._stopped

    @property
    def arbiter(self) -> foreground.Arbiter:
        """Main's word for this process's work that names no slot (LD22)."""
        return self._mirror.unattributed

    def install(self) -> None:
        """Take this worker's commands, and main's arbitration, from now on."""
        self._loop = asyncio.get_running_loop()
        self._mirror.bind(self._loop)
        lifecycle_seams.SEAMS.serve_as(self._executor.envelope.incarnation)
        if auth_required():
            peer_admission.install(self._admits)
            peer_admission.install_use(self._uses)
        self._executor.register_notice("arbitration_state", self._mirror.state_heard)
        self._executor.register_notice("admission_grant", self._mirror.grant_heard)
        for message_type, prefix in (
            ("negotiate", self._negotiate),
            ("candidate", self._candidate),
            ("promote_grant", self._promote_grant),
            ("commit", self._commit),
            ("retire", self._retire),
            ("cancel", self._cancel),
            ("close_peer", self._close_peer),
            ("owner_left", self._owner_left),
            ("wake_intake", self._wake_intake),
            ("recover", self._recover),
            ("show", self._show),
            ("slot_status", self._slot_status),
            ("finalize_start", self._finalize_start),
            ("finalize_revoke", self._finalize_revoke),
            ("reset_delivery", self._reset_delivery),
            ("resync", self._resync),
            ("test_seam", self._test_seam),
            ("shutdown", self._shutdown),
        ):
            self._executor.register(message_type, prefix)

    def _admits(self, pc_id: str) -> bool:
        """Whether the sign-in main named for this call is still signed in and unlocked."""
        slot = self._by_peer.get(pc_id)
        return (
            slot is not None
            and slot.sign_in is not None
            and not catalog_for().session_locked(slot.sign_in)
        )

    def _uses(self, pc_id: str) -> None:
        slot = self._by_peer.get(pc_id)
        if slot is not None and slot.sign_in is not None:
            catalog_for().note_use(slot.sign_in)

    def fence_off(self) -> None:
        """Main is gone (C2 §3, Restart): nothing begun here lands anywhere from now on.

        This process writes nothing durable again, accepted work and a write already
        in the store included (`write_fence`). Every pipeline's fence goes off, and
        every closing main granted stops, since its session stays owed to main's next
        boot. No await: this runs as the end of main's stream is read, before anything
        else can.
        """
        from therapy.memory import finalizer

        write_fence.WRITES.revoke()
        self._mirror.closing()
        lifecycle_seams.SEAMS.close()
        if self._gateway is not None:
            self._gateway.fence_off()
        finalizer.cancel_every_session_finalizer()

    async def abandon(self) -> None:
        """After `fence_off`: the peers closed, within a bound, and nothing drained."""
        self.fence_off()
        if self._gateway is not None:
            try:
                await asyncio.wait_for(self._gateway.close(), _ABANDON_WITHIN_S)
            except (VoiceUnavailable, TimeoutError) as exc:
                emit_event(
                    "worker.conversations_closed",
                    severity=logging.WARNING,
                    component="worker",
                    operation="abandon",
                    outcome="error",
                    error_type=type(exc).__name__,
                )

    async def close(self) -> None:
        """Let go of every seam, then of every conversation, then of their finalizers."""
        self._mirror.closing()
        lifecycle_seams.SEAMS.close()
        if self._gateway is not None:
            try:
                await self._gateway.close()
                # A finalizer cut short stays owed: the next boot's catch-up finds it.
                await self._gateway.drain_finalizers(_FINALIZER_DRAIN_S)
            except (VoiceUnavailable, TimeoutError) as exc:
                emit_event(
                    "worker.conversations_closed",
                    severity=logging.ERROR,
                    component="worker",
                    operation="shutdown",
                    outcome="error",
                    error_type=type(exc).__name__,
                )
        await asyncio.gather(*self._background, return_exceptions=True)

    # PromotionAuthority: what the gateway asks, main answers.

    def promotion_for(self, pc_id: str) -> Promotion:
        return self._by_peer[pc_id].promotion

    async def granted(self, pc_id: str) -> None:
        """T4: main hears of the connection, and answers with `promote_grant`."""
        slot = self._by_peer[pc_id]
        await self._seam_hold("hold_before_peer_connected", slot)
        self._executor.emit(
            "peer_connected",
            account_id=slot.account,
            body={"slot": slot.id, "v": slot.v, "pc_id": pc_id},
        )
        await slot.granted.wait()

    @property
    def times_promotions(self) -> bool:
        """PROMOTING stays main's, at the budget (R7)."""
        return True

    @property
    def times_soft_left(self) -> bool:
        """The 12 s are main's: its `retire{soft_timeout}` ends a soft-left."""
        return True

    def decide(self, promotion: Promotion) -> None:
        """Nothing to do: main's `commit` is the decision."""
        del promotion

    async def vacate(self, pc_id: str, retire: RetireLive) -> None:
        """Whoever committed before this peer goes on main's `retire` (T5b), not here."""
        del retire
        mine = self._by_peer[pc_id].committed_as
        while any(
            slot.state in _COMMITTED and 0 < slot.committed_as < mine
            for slot in self._slots.values()
        ):
            self._slots_moved.clear()
            await self._slots_moved.wait()

    def peer_over(self, pc_id: str) -> None:
        """The gateway let go of this peer: a build or a commit says so itself."""
        slot = self._by_peer.get(pc_id)
        if slot is not None and slot.state not in _REPORTS_ITS_OWN_END:
            self._conversation_over(slot)

    # Prefixes: the guard and the version bump, and no await.

    def _reported(self, slot_id: str) -> dict[str, object]:
        """A slot as main may read it; one this worker never held is over."""
        slot = self._slots.get(slot_id)
        version, state = (0, "RETIRED") if slot is None else (slot.v, slot.state)
        return {"slot": slot_id, "v": version, "state": state}

    def _stale(self, slot_id: str) -> Admission:
        return Admission(reply=Reply("stale", self._reported(slot_id)))

    def _negotiate(self, header: _Header) -> Admission:
        body = _body(header)
        slot_id = cast(str, body["slot"])
        if slot_id in self._slots or slot_id in self._ended or body["expect_v"] != 0:
            return self._stale(slot_id)
        slot = _Slot(slot_id, cast(str, header["account_id"]), v=1)
        slot.promotion = Promotion(_Reports(self, slot))
        self._slots[slot_id] = slot
        replaced: list[_Slot] = []
        for superseded in cast("list[str]", body["supersedes"]):
            attempt = self._slots.get(superseded)
            if attempt is None:
                # Main is cancelling it by this line and nothing else will answer (R21).
                self._executor.emit(
                    "pipeline_ended",
                    account_id=slot.account,
                    body={"slot": superseded, "v": 0},
                )
            else:
                attempt.superseded = True
                # As `cancel`: what it owes decides whether its end departs (§5.3).
                attempt.owes_at_end = self._owes(attempt, (), route_unseen=False)[1]
                replaced.append(attempt)
        return Admission(
            body=self._as_work_of(
                slot, partial(self._answer_offer, slot, body, replaced)
            )
        )

    def _candidate(self, header: _Header) -> Admission:
        body = _body(header)
        slot_id = cast(str, body["slot"])
        slot = self._slots.get(slot_id)
        if slot is None or slot.pc_id is None or slot.v != body["expect_v"]:
            return self._stale(slot_id)
        return Admission(
            body=self._as_work_of(
                slot,
                partial(
                    self._attach_candidate,
                    slot,
                    cast(Mapping[str, object], body["candidate"]),
                ),
            )
        )

    def _promote_grant(self, header: _Header) -> Admission:
        body = _body(header)
        slot_id = cast(str, body["slot"])
        slot = self._slots.get(slot_id)
        if slot is None or slot.state != "PENDING" or slot.v != body["expect_v"]:
            return self._stale(slot_id)
        slot.v += 1
        slot.state = "PROMOTING"
        slot.g = cast(int, body["g"])
        return Admission(
            reply=Reply("accepted", {"slot": slot_id, "v": slot.v}),
            body=self._as_work_of(slot, partial(self._build, slot)),
        )

    def _commit(self, header: _Header) -> Admission:
        body = _body(header)
        slot_id = cast(str, body["slot"])
        slot = self._slots.get(slot_id)
        if (
            slot is None
            or slot.state != "PROMOTING"
            or slot.v != body["expect_v"]
            or slot.g != body["g"]
        ):
            return self._stale(slot_id)
        slot.v += 1
        slot.state = "COMMITTING"
        return Admission(
            body=self._as_work_of(
                slot, partial(self._run_commit, slot, cast(int, body["lease_g"]))
            )
        )

    def _retire(self, header: _Header) -> Admission:
        body = _body(header)
        slot_id = cast(str, body["slot"])
        slot = self._slots.get(slot_id)
        if slot is None or slot.state not in _COMMITTED:
            return self._stale(slot_id)
        slot.v += 1
        slot.cause = cast(str, body["cause"])
        slot.awaiting_reply = cast(str, header["request_id"])
        return Admission(
            body=self._as_work_of(slot, partial(self._run_retire, slot, body))
        )

    def _cancel(self, header: _Header) -> Admission:
        """T6: what the attempt owes (§5.3 `owes()`) decides whether it departs."""
        slot_id = cast(str, _body(header)["slot"])
        slot = self._slots.get(slot_id)
        if slot is None:
            return self._stale(slot_id)
        slot.v += 1
        return self._end_attempt_now(
            slot, header, self._owes(slot, (), route_unseen=False)[1]
        )

    def _end_attempt_now(
        self, slot: _Slot, header: _Header, owes: frozenset[str]
    ) -> Admission:
        """T6's prefix: no build or commit goes on, and the body ends the attempt."""
        slot.awaiting_reply = cast(str, header["request_id"])
        slot.owes_at_end = owes
        slot.promotion.cancel()
        # The body below queues behind the build, which may never return (R21).
        gateway = self._gateway
        if slot.state == "PROMOTING" and gateway is not None and slot.pc_id is not None:
            gateway.cancel_build(slot.pc_id)
        return Admission(body=self._as_work_of(slot, partial(self._end_attempt, slot)))

    def _close_peer(self, header: _Header) -> Admission:
        body = _body(header)
        slot_id = cast(str, body["slot"])
        slot = self._slots.get(slot_id)
        if slot is None or slot.v != body["expect_v"]:
            return self._stale(slot_id)
        slot.v += 1
        slot.awaiting_reply = cast(str, header["request_id"])
        return Admission(body=self._as_work_of(slot, partial(self._end_attempt, slot)))

    def _owner_left(self, header: _Header) -> Admission:
        """§5.3 (LD7): what this slot owes decides, as the slot stands here and now.

        Being promoted, it is decided at once, before the commit can settle: owing
        anything it departs at its commit (T5d), and owing nothing it stops as a
        cancelled attempt does (T6). Otherwise the body decides, on the slot's
        queue, from wherever the commands ahead of it leave the slot.
        """
        body = _body(header)
        slot_id = cast(str, body["slot"])
        slot = self._slots.get(slot_id)
        if slot is None:
            return self._stale(slot_id)
        slot.v += 1
        slot.cause = "owner_left"
        deferred = slot.state in _REPORTS_ITS_OWN_END or cast(
            bool, body.get("deferred", False)
        )
        routed, owes = self._owes(
            slot,
            tuple(cast(list[str], body["named_turn_ids"])),
            route_unseen=cast(bool, body["route_unseen"]),
            awaits_all=cast(bool, body.get("awaits_all", False)),
        )
        if slot.state in _REPORTS_ITS_OWN_END:
            gateway = self._gateway
            if not owes or gateway is None or slot.pc_id is None:
                return self._end_attempt_now(slot, header, frozenset())
            slot.deferred_owner_left = True
            gateway.depart_at_commit(slot.pc_id, owes)
            return Admission(
                reply=self._owner_left_applied(slot, "deferred", quiet=False)
            )
        return Admission(
            body=self._as_work_of(
                slot,
                partial(
                    self._run_owner_left, slot, owes if deferred else routed, deferred
                ),
            )
        )

    def _owes(
        self,
        slot: _Slot,
        named: tuple[str, ...],
        *,
        route_unseen: bool,
        awaits_all: bool = False,
    ) -> tuple[frozenset[str], frozenset[str]]:
        """§5.3: `routed`, the named turns that are this slot's, and `owes(slot)`.

        `routed` is what this pipeline has seen of the named turns and, for the
        peer the page named, those no pipeline here has seen; for LD2's legacy
        owner-left (`awaits_all`, R29), every named turn. `owes` adds whatever
        the pipeline still owes, and each turn it saw that none of its landings
        answered. That errs towards owing: a slot owing nothing extra departs
        quietly, and one owing something it was told it did not loses an answer.
        """
        gateway = self._gateway
        if gateway is None or slot.pc_id is None:
            return frozenset(), frozenset()
        named_set = frozenset(named)
        seen_here = gateway.seen_turns(slot.pc_id)
        routed = named_set & seen_here
        if awaits_all:
            routed = named_set
        elif route_unseen:
            routed |= named_set - gateway.seen_turns()
        owed = gateway.owed_turns(slot.pc_id)
        owes = owed.admitting | owed.answering | (seen_here - slot.answered) | routed
        return routed, owes

    def _wake_intake(self, header: _Header) -> Admission:
        body = _body(header)
        slot_id = cast(str, body["slot"])
        slot = self._slots.get(slot_id)
        if slot is None or slot.pc_id is None or slot.v != body["expect_v"]:
            return self._stale(slot_id)
        if self._gateway is not None:
            self._gateway.wake_intake(slot.pc_id)
        return Admission(reply=Reply("accepted", {"slot": slot_id, "v": slot.v}))

    def _recover(self, header: _Header) -> Admission:
        """C3 Part 5: a recovery job, a conversation with no page and no peer that takes
        up its session's accepted work and lands it, as a departure does; its end is a
        departure's (`departure_complete`). Its claimant is main's, so main can release
        what it claimed should this process die."""
        body = _body(header)
        slot_id = cast(str, body["slot"])
        if slot_id in self._slots or slot_id in self._ended or body["expect_v"] != 0:
            return self._stale(slot_id)
        claimant = cast(str, body["claimant"])
        slot = _Slot(
            slot_id,
            cast(str, header["account_id"]),
            v=RECOVERY_SLOT_V,
            state="DEPARTING",
            pc_id=claimant,
            session_id=cast(str, body["session_id"]),
            departure_reported=True,
        )
        slot.promotion = Promotion(_Reports(self, slot))
        self._slots[slot_id] = slot
        self._by_peer[claimant] = slot
        named = cast(list[str] | None, body.get("fenced_epochs"))
        epochs = None if named is None else tuple(named)
        return Admission(
            reply=Reply("accepted", {"slot": slot_id, "v": slot.v}),
            body=self._as_work_of(slot, partial(self._run_recovery, slot, epochs)),
        )

    async def _run_recovery(self, slot: _Slot, epochs: tuple[str, ...] | None) -> None:
        """Started as the slot's work, so all it does reports as that slot's (LD22)."""
        try:
            gateway = await self._the_gateway()
            session_id = cast(str, slot.session_id)
            data_dir = await self._data_dir(slot.account)
            recover = (
                gateway.recover
                if data_dir is None
                else partial(gateway.recover, data_dir=data_dir)
            )
            with place_fenced_voice_work(session_id, epochs):
                await recover(cast(str, slot.pc_id), session_id, slot.account)
        except Exception as exc:
            self._report_failure("recover", exc)
            self._conversation_over(slot)

    def _show(self, header: _Header) -> Admission:
        """§5.4: main asks this slot's page to show a landing, which it acks if it does."""
        body = _body(header)
        slot_id = cast(str, body["slot"])
        slot = self._slots.get(slot_id)
        if slot is None or slot.pc_id is None or slot.v != body["expect_v"]:
            return self._stale(slot_id)
        if self._gateway is not None:
            message: dict[str, object] = {
                "type": "answer_landed",
                "landing_id": body["landing_id"],
                "session_id": body["session_id"],
                "client_turn_ids": body["client_turn_ids"],
                "assistant_turn_ids": body["assistant_turn_ids"],
            }
            # Absent, the page streamed it itself: the page's contract from before R34.
            if body["cross_slot"] is True:
                message["cross_slot"] = True
            self._gateway.show_landing(slot.pc_id, message)
        return Admission(reply=Reply("accepted", {"slot": slot_id, "v": slot.v}))

    def _slot_status(self, header: _Header) -> Admission:
        slot_id = cast(str, _body(header)["slot"])
        return Admission(reply=Reply("slot_state", self._reported(slot_id)))

    def _resync(self, header: _Header) -> Admission:
        """§3: every slot held here, as of the last event sent; the executor replays
        what main has not acked behind it (LD21). A slot let go of is absent."""
        del header
        return Admission(
            reply=Reply(
                "snapshot",
                {
                    "as_of_seq": self._executor.seq,
                    "slots": [
                        _snapshot_of(slot, self._mirror.foreground_of(slot.id))
                        for slot in self._slots.values()
                    ],
                },
            )
        )

    def _reset_delivery(self, header: _Header) -> Admission:
        """T11: a command from before the owner left finds its version moved on."""
        body = _body(header)
        slot_id = cast(str, body["slot"])
        slot = self._slots.get(slot_id)
        if slot is None or slot.state != "SOFT_LEFT" or slot.v != body["expect_v"]:
            return self._stale(slot_id)
        slot.v += 1
        slot.state = "LIVE"
        return Admission(body=self._as_work_of(slot, partial(self._run_reset, slot)))

    def _finalize_start(self, header: _Header) -> Admission:
        """Main's word, for a slot long over (R16), under the lease it just read.

        In the prefix, so a revoke behind it on the wire finds it. No version guard:
        the slot has ended by construction (LD20), and the lease is the guard.
        """
        from therapy.memory import finalizer

        body = _body(header)
        session_id = cast(str, body["session_id"])
        account, slot_id = cast(str, header["account_id"]), cast(str, body["slot"])
        stores = self._stores
        if account != DEFAULT_ACCOUNT_ID:
            stores = partial(self._account_stores, account)
        # Its model calls are asked for as that slot's, which main keeps them under.
        with foreground.arbitrating(self._mirror.for_slot(SlotRef(slot_id, account))):
            finalizer.finalize_on_mains_word(
                session_id,
                lease_g=cast(int, body["lease_g"]),
                stores=stores,
                test_mode=os.environ.get("THERAPY_TEST_MODE") == "1",
                done=partial(self._finalize_done, account, slot_id, session_id),
                account_id=account,
            )
        return Admission(reply=Reply("accepted", {"slot": slot_id}))

    async def _account_stores(self, account: str) -> tuple[MemoryStore, UserModel]:
        """An invited account's stores, never the owner's."""
        return await self._account_stores_at(await self._member_root(account))

    async def _data_dir(self, account: str) -> Path | None:
        """The account's own data root; None is the owner's."""
        if account == DEFAULT_ACCOUNT_ID:
            return None
        return await self._member_root(account)

    async def _member_root(self, account: str) -> Path:
        """An invited account's root; one this process cannot place is refused."""
        try:
            root = await asyncio.to_thread(self._data_dir_of, account)
        except KeyError:
            root = None
        if root is None:
            raise VoiceUnavailable("the slot's account has no data root here")
        return root

    def _finalize_revoke(self, header: _Header) -> Admission:
        """R6: a commit took the session; whoever else ran it stops here."""
        from therapy.memory import finalizer

        body = _body(header)
        finalizer.cancel_session_finalizer(cast(str, body["session_id"]))
        return Admission(reply=Reply("accepted", {"slot": cast(str, body["slot"])}))

    def _test_seam(self, header: _Header) -> Admission:
        """Drive this process's seams, where the hooks run; its own switch decides."""
        body = _body(header)
        name, op = cast(str, body["name"]), body["op"]
        params = cast(Mapping[str, object], body["params"])
        seams = lifecycle_seams.SEAMS
        try:
            if op == "modules":
                if not lifecycle_seams.switched_on():
                    raise SeamDisabled(name)
                return Admission(
                    reply=Reply("accepted", {"loaded": name in sys.modules})
                )
            if op == "digest":
                if not lifecycle_seams.switched_on():
                    raise SeamDisabled(name)
                return Admission(body=partial(self._digest_of, name))
            if name in _FOREGROUND_SEAMS:
                self._foreground_seam(name, cast(str, op), params)
                return Admission(reply=Reply("accepted"))
            if name not in SEAM_DEADLINES_S or op not in ("arm", "release"):
                raise ValueError("no such seam or operation")
            seam = cast(SeamName, name)
            key = SeamKey(
                client_id=cast("str | None", params.get("client_id")),
                session_id=cast("str | None", params.get("session")),
                frame_type=cast("str | None", params.get("type")),
            )
            if op == "arm":
                deadline = params.get("deadline")
                seams.arm(
                    seam, key, None if deadline is None else float(cast(int, deadline))
                )
                return Admission(reply=Reply("accepted"))
            held = seams.release(seam, key)
        except SeamDisabled:
            return Admission(reply=Reply("error", {"kind": "seam_disabled"}))
        except SeamAlreadyArmed:
            return Admission(reply=Reply("error", {"kind": "conflict"}))
        except ValueError:
            return Admission(reply=Reply("error", {"kind": "invalid"}))
        return Admission(reply=Reply("accepted", {"held": list(held or ())}))

    def _foreground_seam(
        self, name: str, op: str, params: Mapping[str, object]
    ) -> None:
        """Test-only (C2 §8 H6): the floor or a turn of the slot `client_id` opened.

        Reported as that slot's pipeline reports it. A hold's TTL is the seam's
        deadline, and main is what ends it then (§6.6); `give_back` returns the
        oldest still held.
        """
        if not lifecycle_seams.switched_on():
            raise SeamDisabled(name)
        client_id = params.get("client_id")
        slot = next(
            (slot for slot in self._slots.values() if slot.client_id == client_id),
            None,
        )
        if client_id is None or slot is None:
            raise ValueError("no slot of that page here")
        arbiter = self._mirror.for_slot(slot)
        with foreground.arbitrating(arbiter):
            if (name, op) == ("floor", "take") and "deadline" in params:
                hold = object()
                arbiter.hold_taken(hold, float(cast(int, params["deadline"])))
                self._seam_holds.setdefault(slot.id, []).append(hold)
            elif (name, op) == ("floor", "give_back") and self._seam_holds.get(slot.id):
                floor.give_back(self._seam_holds[slot.id].pop(0))
            elif (name, op) == ("turn", "spoke"):
                attention.the_owner_spoke(f"seam-{slot.id}")
            elif (name, op) == ("turn", "answered"):
                attention.the_owner_was_answered(f"seam-{slot.id}")
            else:
                raise ValueError("no such operation")

    async def _digest_of(self, value: str) -> Reply:
        """LD14: `value` under the key this process's pipelines write with, now."""
        _store, model = await self._stores()
        return Reply("accepted", {"digest": model.digest(value)})

    def _shutdown(self, header: _Header) -> Admission:
        del header
        return Admission(body=self._run_shutdown)

    def _as_work_of(self, slot: _Slot, body: CommandBody) -> CommandBody:
        """A slot's command body: whatever it starts reports to main as that slot's."""
        arbiter = self._mirror.for_slot(slot)

        async def run() -> Reply | None:
            with foreground.arbitrating(arbiter):
                return await body()

        return run

    # What a conversation reports, as a worker's events (`_Reports`).

    def _emit(self, message_type: str, slot: _Slot, **body: object) -> None:
        """An event a conversation's own work raised: one it must outlive if refused."""
        try:
            self._executor.emit(
                message_type,
                account_id=slot.account,
                body={"slot": slot.id, "v": slot.v, **body},
            )
        except ProtocolError as exc:
            emit_event(
                COMMAND_EVENT,
                severity=logging.ERROR,
                component="worker",
                operation=message_type,
                outcome="error",
                error_type=type(exc).__name__,
            )

    def finalize_request(self, slot: _Slot, session_id: str) -> None:
        """The conversation ended owing a closing. Asked once, ahead of its end's report.

        A commit not yet answered would have main cancel the timer this armed
        (T5b), so it waits: the end of a slot that committed asks by itself.
        """
        if not slot.closing_requested and slot.state not in _REPORTS_ITS_OWN_END:
            slot.closing_requested = True
            self._emit("finalize_request", slot, session_id=session_id)

    def _ask_for_closing(self, slot: _Slot) -> None:
        """Ahead of a committed slot's last report: a pipeline's own ask may come many
        seconds later, and main must not meet a session with no slot and no record."""
        if slot.committed_as > 0 and slot.session_id is not None:
            self.finalize_request(slot, slot.session_id)

    def _finalize_done(
        self, account: str, slot_id: str, session_id: str, outcome: str
    ) -> None:
        """Its task ended, whichever way; main's record of it ends with this."""
        try:
            self._executor.emit(
                "finalize_done",
                account_id=account,
                body={
                    "slot": slot_id,
                    "v": 0,
                    "session_id": session_id,
                    "outcome": outcome,
                },
            )
        except ProtocolError as exc:
            self._report_failure("finalize_done", exc)

    def landed(self, slot: _Slot, landing: Landing) -> None:
        """R4: the identity is minted here, and carries main's slot, not the pipeline's."""
        slot.answered.update(landing.turn_ids)
        envelope = self._executor.envelope
        self._emit(
            "answer_landed",
            slot,
            session_id=landing.session_id,
            landing_id=landing_id(
                envelope.boot_id, envelope.incarnation, slot.id, landing.sequence
            ),
            sequence=landing.sequence,
            assistant_turn_ids=list(landing.assistant_turn_ids),
            client_turn_ids=list(landing.turn_ids),
            **({"provisional": True} if landing.provisional else {}),
        )

    def shown(self, slot: _Slot, landing_id: str) -> None:
        """The page proved it showed this landing; main's ledger decides what it spares."""
        self._emit("answer_shown", slot, landing_id=landing_id)

    def departing(self, slot: _Slot, *, quiet: bool) -> None:
        """R3: only the conversation knows what is in flight, so it starts the report.

        With no departure in the gateway the peer closed under a live pipeline: a
        quiet one is only `peer_terminal`, and one with an answer in flight waits
        for it, which is a departure in all but its name.
        """
        if slot.departure_reported:
            return
        gateway = self._gateway
        held = (
            gateway is not None
            and slot.pc_id is not None
            and gateway.holds_departure(slot.pc_id)
        )
        if not held and quiet:
            self._emit("peer_terminal", slot, state="closed", quiet=True)
            return
        slot.departure_reported = True
        slot.state = "DEPARTING"
        self._slots_moved.set()
        request_id, slot.awaiting_reply = slot.awaiting_reply, None
        try:
            self._executor.emit(
                "departure_started",
                account_id=slot.account,
                body={
                    "slot": slot.id,
                    "v": slot.v,
                    "cause": slot.cause,
                    "quiet": quiet,
                },
                request_id=request_id,
            )
        except ProtocolError as exc:
            self._report_failure("departure_started", exc)

    def session_bound(
        self, slot: _Slot, session_id: str, persisted: bool, persona: str | None
    ) -> None:
        slot.session_id = session_id
        self._emit(
            "session_bound",
            slot,
            session_id=session_id,
            persisted=persisted,
            persona=persona,
        )

    def session_persisted(self, slot: _Slot) -> None:
        """From a store thread: the loop keeps the stream's `seq` in one order."""
        session_id = slot.session_id
        loop = self._loop
        if session_id is None or loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(
            partial(
                self._emit,
                "session_bound",
                slot,
                session_id=session_id,
                persisted=True,
                persona=None,
            )
        )

    def intake_foreign(self, slot: _Slot, owner_session_id: str, turn_id: str) -> None:
        self._emit(
            "intake_foreign",
            slot,
            owner_session_id=owner_session_id,
            turn_id=turn_id,
        )

    def intake_dispatched(
        self, slot: _Slot, session_id: str, turn_ids: tuple[str, ...]
    ) -> None:
        """§5.5: main's OWNED(slot), an obligation like every report main acts on."""
        self._emit(
            "intake_dispatched", slot, session_id=session_id, turn_ids=list(turn_ids)
        )

    # Bodies, each on its slot's queue.

    async def _the_gateway(self) -> PipecatVoiceGateway:
        async with self._gateway_built:
            if self._gateway is None:
                self._gateway = await self._gateway_factory(self)
            return self._gateway

    async def _answer_offer(
        self, slot: _Slot, body: Mapping[str, object], replaced: list[_Slot]
    ) -> Reply:
        """T2. However it ends, an offer that got no answer retires its slot.

        What this offer replaces goes first (§4 step 8): a `supersedes` that named
        it is that slot's cancel, on the wire ahead of this. Bounded, because main's
        clock can end a slot only on a report, and this one's is this reply (R21).
        The bound is this offer's: each of those ends is that slot's only report, so
        it outlives the deadline.
        """
        ending = [
            self._end_in_background(attempt, "worker-replaced-attempt")
            for attempt in replaced
            if attempt.pc_id is not None
        ]
        try:
            async with asyncio.timeout(_NEGOTIATE_WITHIN_S):
                for end in ending:
                    await asyncio.shield(end)
                return await self._negotiated(slot, body)
        except ConnectionConflict:
            return self._refuse_offer(slot, "conflict")
        except InvalidOffer:
            return self._refuse_offer(slot, "invalid")
        except VoiceUnavailable:
            return self._refuse_offer(slot, "unavailable")
        except Exception as exc:
            self._report_failure("negotiate", exc)
            return self._refuse_offer(slot, "unavailable")

    def _report_failure(self, operation: str, exc: Exception) -> None:
        emit_event(
            COMMAND_EVENT,
            severity=logging.ERROR,
            component="worker",
            operation=operation,
            outcome="error",
            error_type=type(exc).__name__,
            exc=exc,
        )

    def _materialization_authority(
        self, session_id: object, grant: object
    ) -> object | None:
        """The capability a grant stands for here; a grant this boot's main never made
        is no grant, and refused rather than dropped: that would resume nothing and
        say nothing (preflight table 3, row 1)."""
        if grant is None:
            return None
        boot_id = self._executor.envelope.boot_id
        if grant != materialization_grant(boot_id, cast(str, session_id)):
            raise VoiceUnavailable("materialization grant was not this boot's")
        return live.materialization_authority(cast(str, session_id))

    async def _negotiated(self, slot: _Slot, body: Mapping[str, object]) -> Reply:
        """The gateway is `start_pipeline` to here: it holds the peer pending."""
        target = cast(Mapping[str, object], body["target"])
        capability = self._materialization_authority(
            target["session_id"], target["materialization_grant"]
        )
        offer = cast(Mapping[str, object], body["offer"])
        page = cast(Mapping[str, object], body["page"])
        client_id, sequence = page["client_id"], page["seq"]
        slot.client_id = cast("str | None", client_id)
        slot.sign_in = cast("str | None", target.get("sign_in"))
        data_dir = await self._data_dir(slot.account)
        gateway = await self._the_gateway()
        answer = await gateway.negotiate(
            WebRTCOffer(sdp=cast(str, offer["sdp"]), type="offer"),
            SessionTarget(
                session_id=cast("str | None", target["session_id"]),
                new_session=cast(bool, target["new_session"]),
                persona=cast("str | None", target["persona"]),
                materialization_capability=capability,
                session_personas=cast(
                    "Mapping[str, str | None]", target["session_personas"]
                ),
                account_id=slot.account,
                sign_in=slot.sign_in,
                crisis_country=cast("str | None", target.get("crisis_country")),
                data_dir=data_dir,
            ),
            None
            if client_id is None or sequence is None
            else OfferOrderingToken(cast(str, client_id), cast(int, sequence)),
        )
        # Nothing has run since the gateway returned: a connecting peer finds this.
        slot.pc_id = answer.pc_id
        slot.state = "PENDING"
        self._by_peer[answer.pc_id] = slot
        self._refill_certificates()
        if slot.superseded:
            self._end_in_background(slot, "worker-superseded-attempt")
        await self._seam_hold("hold_before_answer", slot)
        return Reply(
            "answer",
            {
                "slot": slot.id,
                "v": slot.v,
                "pc_id": answer.pc_id,
                "sdp": answer.sdp,
                "type": answer.type,
            },
        )

    def _refuse_offer(self, slot: _Slot, kind: str) -> Reply:
        slot.over = True
        self._forget(slot)
        return Reply("error", {"kind": kind, "slot": slot.id})

    async def _attach_candidate(
        self, slot: _Slot, candidate: Mapping[str, object]
    ) -> Reply:
        gateway = self._gateway
        if gateway is None or slot.pc_id is None:
            return Reply("attached", {"slot": slot.id, "v": slot.v, "attached": False})
        try:
            attached = await gateway.add_ice_candidate(
                slot.pc_id,
                WebRTCIceCandidate(
                    candidate=cast(str, candidate["candidate"]),
                    sdp_mid=cast("str | None", candidate["sdp_mid"]),
                    sdp_mline_index=cast("int | None", candidate["sdp_mline_index"]),
                ),
            )
        except InvalidCandidate:
            return Reply("error", {"kind": "invalid", "slot": slot.id})
        return Reply("attached", {"slot": slot.id, "v": slot.v, "attached": attached})

    def _in_background(
        self, work: Coroutine[object, object, object], name: str
    ) -> asyncio.Task[None]:
        async def run() -> None:
            await work

        task = asyncio.create_task(run(), name=name)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    def _end_in_background(self, attempt: _Slot, name: str) -> asyncio.Task[None]:
        """An attempt's end, which may outlive whoever started it, still reports as that
        attempt's (R25): the task takes its context, and so its arbiter, from here."""
        with foreground.arbitrating(self._mirror.for_slot(attempt)):
            return self._in_background(self._end_attempt(attempt), name)

    def _refill_certificates(self) -> None:
        """R8: the answer just spent one; refilled off the loop, after it is out."""
        self._in_background(self._refill(), "worker-certificate-refill")

    @staticmethod
    async def _refill() -> None:
        from therapy.integrations.pipecat import dtls_certificates

        try:
            await asyncio.to_thread(dtls_certificates.fill)
        except Exception as exc:
            emit_event(
                REFILL_EVENT,
                severity=logging.WARNING,
                component="worker",
                operation="refill",
                outcome="error",
                error_type=type(exc).__name__,
            )

    async def _build(self, slot: _Slot) -> None:
        """T4. Events, not replies: the grant's prefix ack already answered it."""
        slot.granted.set()
        failure = await slot.promotion.until_built()
        if failure is None:
            self._executor.emit(
                "built",
                account_id=slot.account,
                body={"slot": slot.id, "v": slot.v, "g": slot.g},
            )
            return
        self._executor.emit(
            "promote_failed",
            account_id=slot.account,
            body=self._failed(slot, failure),
        )

    async def _run_commit(self, slot: _Slot, lease_g: int) -> Reply:
        """R1: the pipeline runs the transaction and takes the session; then reply."""
        from therapy.memory.lease import GrantedLease

        await self._seam_hold("barrier", slot)
        slot.promotion.commit(GrantedLease(lease_g))
        failure = await slot.promotion.until_settled()
        if failure is not None:
            return Reply("promote_failed", self._failed(slot, failure))
        # Committed here, not yet in what this worker reports: a report while held
        # must not tell main the commit landed (R13), or the hold would be no hold.
        await self._seam_hold("hold_before_committed", slot)
        slot.committed_as = next(self._commits)
        if slot.deferred_owner_left:
            # T5d: the gateway made it a departure at the commit, never live.
            slot.state = "DEPARTING"
            self._slots_moved.set()
        else:
            slot.state = "LIVE"
        return Reply("committed", {"slot": slot.id, "v": slot.v})

    @staticmethod
    def _peer_attempt(slot: _Slot) -> Attempt:
        return Attempt(
            pc_id=cast(str, slot.pc_id),
            client_id=slot.client_id,
            session_id=slot.session_id,
        )

    async def _seam_hold(self, name: HoldName, slot: _Slot) -> None:
        """Test-only (C2 §8 H6, C3): this slot's step parks here while a seam holds it.

        `barrier` holds a commit where main's word lands; the rest are the boundaries a
        worker-death carrier kills this process at.
        """
        seams = lifecycle_seams.SEAMS
        if not seams.idle():
            await seams.hold(name, self._peer_attempt(slot))

    def _failed(self, slot: _Slot, error_type: str) -> dict[str, object]:
        """T6: the attempt is over and A has not noticed; main's `cancel` closes it."""
        report: dict[str, object] = {
            "slot": slot.id,
            "v": slot.v,
            "g": slot.g,
            "error_type": error_type,
        }
        slot.over = True
        self._forget(slot)
        return report

    async def _run_retire(
        self, slot: _Slot, body: Mapping[str, object]
    ) -> Reply | None:
        """T7, T8, T10. A departure is answered when it can say whether it is quiet."""
        gateway = self._gateway
        pc_id = slot.pc_id
        if gateway is not None and pc_id is not None:
            await gateway.retire_peer(
                pc_id,
                cause=cast("RetirementCause", body["cause"]),
                named_turn_ids=frozenset(cast(list[str], body["named_turn_ids"])),
                replaced_by_pc_id=cast("str | None", body["replaced_by_pc_id"]),
            )
            if gateway.holds_departure(pc_id):
                slot.state = "DEPARTING"
                self._slots_moved.set()
                return None
        return self._retired(slot)

    def _retired(self, slot: _Slot) -> Reply:
        """T7: gone, with nothing left to report past this reply."""
        self._ask_for_closing(slot)
        slot.awaiting_reply = None
        slot.over = True
        self._forget(slot)
        return Reply("retired", {"slot": slot.id, "v": slot.v})

    async def _end_attempt(self, slot: _Slot) -> Reply | None:
        """T3, T6: `owes()` departs, else the peer just goes.

        Only a commit that crossed its cancel can owe anything (R2): an attempt's
        pipeline has not run, and the vendor holds what reached its peer until it
        does. A slot named in a `supersedes` is answered by nothing else, so its end
        is reported as one with no command behind it.
        """
        gateway = self._gateway
        owes = slot.owes_at_end
        if (
            owes
            and gateway is not None
            and slot.pc_id is not None
            and gateway.took_session(slot.pc_id)
        ):
            if await gateway.depart_committed(slot.pc_id, owes) == "departing":
                slot.state = "DEPARTING"
                self._slots_moved.set()
                return None
            return self._retired(slot)
        if gateway is not None and slot.pc_id is not None:
            await gateway.stop_peer(slot.pc_id)
            if gateway.holds_departure(slot.pc_id):
                slot.state = "DEPARTING"
                self._slots_moved.set()
                return None
        if slot.superseded:
            self._emit("pipeline_ended", slot)
        return self._retired(slot)

    async def _run_reset(self, slot: _Slot) -> Reply:
        """T11: the owner stayed, so what their leaving armed is taken back."""
        if self._gateway is not None and slot.pc_id is not None:
            self._gateway.reset_delivery(slot.pc_id)
        return Reply("accepted", {"slot": slot.id, "v": slot.v})

    async def _run_owner_left(
        self, slot: _Slot, turn_ids: frozenset[str], deferred: bool
    ) -> Reply:
        """T8, T9, §5.3's merge, or T5d once committed, for this slot's own peer.

        `turn_ids` is what it awaits: its `routed` turns, or for T5d all it owes.
        """
        gateway = self._gateway
        pc_id = slot.pc_id
        if gateway is None or pc_id is None or slot.over:
            return self._owner_left_applied(slot, "stopped", quiet=True)
        if deferred:
            outcome = await gateway.depart_committed(pc_id, turn_ids)
        else:
            outcome = await gateway.owner_left(pc_id, turn_ids)
        if outcome == "soft":
            slot.state = "SOFT_LEFT"
        elif outcome in ("departing", "merged"):
            slot.state = "DEPARTING"
            self._slots_moved.set()
        return self._owner_left_applied(slot, outcome, quiet=outcome == "stopped")

    @staticmethod
    def _owner_left_applied(slot: _Slot, outcome: str, *, quiet: bool) -> Reply:
        return Reply(
            "owner_left_applied",
            {"slot": slot.id, "v": slot.v, "outcome": outcome, "quiet": quiet},
        )

    async def _run_shutdown(self) -> Reply:
        """Before the pool stops, so nothing a conversation owes is cut (R19)."""
        from therapy.speech import scribe

        await self.close()
        await scribe.drain_detached_closes()
        self._stopped = True
        return Reply("accepted")

    def _conversation_over(self, slot: _Slot) -> None:
        """T7, T13: the one report of a conversation's end, however it ended."""
        if slot.over:
            return
        self._ask_for_closing(slot)
        request_id, slot.awaiting_reply = slot.awaiting_reply, None
        if slot.departure_reported:
            self._emit("departure_complete", slot, outcome="completed")
        elif request_id is not None:
            self._executor.answer_later(
                Reply("retired", {"slot": slot.id, "v": slot.v}),
                request_id=request_id,
                account_id=slot.account,
            )
        else:
            self._emit("pipeline_ended", slot)
        slot.over = True
        self._forget(slot)

    def _forget(self, slot: _Slot) -> None:
        """RETIRED: a slot this worker no longer holds reads as over (`_reported`)."""
        slot.state = "RETIRED"
        self._slots.pop(slot.id, None)
        self._mirror.slot_over(slot.id)
        self._ended.append(slot.id)
        if slot.pc_id is not None:
            self._by_peer.pop(slot.pc_id, None)
        self._slots_moved.set()
