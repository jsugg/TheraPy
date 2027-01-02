"""Main's voice gateway: every conversation, in a worker (C2 §3, §4).

`DispatchState` decides and this carries it out. A request or a worker's message
goes in as one method call, which runs to its end with no await (I8), and the
commands it decided go out on `WorkerControl`, which never blocks. So everything
here is confined to main's event loop (R11): what a thread reads is a copy the loop
published (`host_lanes`, `lane_counts`).

Workers attach as they warm (`IncarnationObserver`), so this exists from the moment
the server starts, and an offer finding none warm is told so (rule 5, R19). An attach
that fails while its incarnation lives is tried again, within a bound; past it the
worker is reported unreachable, and readiness stops calling it ready (R24).

Main keeps the clocks a worker cannot be trusted to keep once it stops answering
(R7, §4), each session's closing (`SessionClosings`, §6.3), and the push: what a worker reports of its landings and departures feeds
the ledger (R3, R4), and no worker ever sends one (LD17). A frame lost on a worker's
stream shows as a `seq` gap, and a `resync` brings main back in step: it adopts the
snapshot and applies the obligations replayed behind it, each once (§3, LD21). A
snapshot that never comes is asked for again, later each time, and is never a
reason to call the worker dead (LD10). It also arbitrates the one
machine for every process (`MainArbiter`, LD22): a slot's foreground goes into the
table while `DispatchState` still holds the slot, and a worker's request for it is
answered whatever became of its slot.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import uuid
from collections import OrderedDict
from collections.abc import (
    Awaitable,
    Callable,
    Coroutine,
    Generator,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

if TYPE_CHECKING:
    from therapy.server.supervision import ResidencySnapshot

from therapy.inference.protocol import MAX_HEADER_BYTES, Frame
from therapy.memory.finalizer import FINALIZE_FAILED
from therapy.memory.lease import LeaseClock
from therapy.memory.store import PushEligibleReply, RecoveryPlacement
from therapy.observability import clock as app_clock
from therapy.observability.logging import emit_event
from therapy.observability.model import WorkloadClass
from therapy.observability.telemetry import run_in_thread
from therapy.supervision import LivenessSettings
from therapy.voice import attention
from therapy.voice.contracts import (
    ConnectionConflict,
    EphemeralSession,
    HostLanes,
    InvalidCandidate,
    InvalidOffer,
    LaneCounts,
    OfferOrderingToken,
    PageRef,
    SessionTarget,
    VoiceFull,
    VoiceUnavailable,
    VoiceWarming,
    WebRTCAnswer,
    WebRTCIceCandidate,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.lifecycle_seams import SeamDisabled
from therapy.voice.offer_timing import offer_trace
from therapy.voice.promotion import PENDING_PEER_BUDGET_S, SOFT_OWNER_LEFT_S
from therapy.voice.push import Attendance, Landing, PushLedger
from therapy.voice.workers.arbiter import MainArbiter
from therapy.voice.workers.arbitration import (
    ArbitrationBounds,
    ArbitrationKey,
    ArbitrationState,
    HoldId,
    JobId,
    RestoredForeground,
)
from therapy.voice.workers.client import Intent, WorkerControl, WorkerUnavailable
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Cancel,
    Commit,
    DispatchState,
    Effect,
    Incarnation,
    Lane,
    NamedPeer,
    Negotiate,
    Offer,
    OwnerLeft,
    PageStanding,
    PcId,
    PromoteGrant,
    Refusal,
    Refused,
    Reserved,
    Retire,
    SessionId,
    Slot,
    SlotAddress,
    SlotId,
    SlotState,
    WakeIntake,
    WorkerIndex,
)
from therapy.voice.workers.finalization import (
    FinalizerHome,
    MemberFinalizer,
    SessionClosings,
)
from therapy.voice.workers.protocol import (
    CATALOGUE,
    MAX_RECOVERY_EPOCHS,
    RECOVERY_SLOT_V,
    ControlEnvelope,
    materialization_grant,
)
from therapy.voice.workers.recovery import (
    SWEEP_EVERY_S,
    EligiblePublications,
    MemberOwesWork,
    MemberReleaseClaims,
    ObserveWork,
    OwedWorkSweep,
    OwesWork,
    OwingSessions,
    PublicationSweep,
    RecoveryJob,
    ReleaseClaims,
    SessionRecoveries,
)
from therapy.voice.workers.settings import worker_liveness

#: Something a worker said or did that main could not act on.
DISPATCH_EVENT: Final = "voice.dispatch"
#: The ledger slot main's own finds of a published answer land on (C3 R4 §1): no
#: conversation's, so none of its departures holds them back.
PUBLICATION_SCAN_SLOT: Final = "publication-scan"
#: Main's PENDING backstop, past the worker's own reaper so that one wins a tie (R7).
_PENDING_BACKSTOP_S: Final = PENDING_PEER_BUDGET_S + 2.0
#: A build's bound: PROMOTING is main's to end (R7, §3).
_PROMOTING_BUDGET_S: Final = PENDING_PEER_BUDGET_S
#: How often a command past its deadline is looked into (§3, LD10).
_PROBE_EVERY_S: Final = 2.0
#: How long a slot main is cancelling waits to be heard of before it is asked about.
_CANCELLING_CLOCK_S: Final = _PROBE_EVERY_S
#: The browser's own limit on the POST this answers; a worker gets no longer.
_ANSWER_WITHIN_S: Final = 10.0
#: A candidate a peer's version moved past is sent again against the version reported.
_CANDIDATE_TRIES: Final = 3
_REPLY_WITHIN_S: Final = 2.0
#: What a worker may spend closing its conversations, inside `close`'s share of
#: `CLOSE_WITHIN_S` before the drain.
_SHUTDOWN_WITHIN_S: Final = 8.0
#: R24: a warm incarnation main cannot reach is tried again this soon, then twice as
#: late each time, up to `_ATTACH_RETRY_MAX_S` apart.
_ATTACH_RETRY_FIRST_S: Final = 0.05
_ATTACH_RETRY_MAX_S: Final = 1.0
#: For a kill to end the process and its `worker_gone` to reach main's loop.
_ATTACH_MARGIN_S: Final = 1.0
#: §3: how long after a missed snapshot main asks again, the last pause repeating.
_RESYNC_BACKOFF_S: Final = (2.0, 4.0, 8.0, 15.0)
#: Room in one control frame for what surrounds an SDP.
_ENVELOPE_ROOM_BYTES: Final = 2048
#: As many sessions as a `negotiate` can name (protocol `_MAX_SESSION_PERSONAS`).
_BOUND_SESSIONS_KEPT: Final = 64
#: A slot's foreground, dropped once `DispatchState` has lost the slot (§6.6).
_FOREGROUND: Final = frozenset({"activity", "hold_acquire", "hold_release"})
#: What a worker reports of a slot only once its `commit` has landed: COMMITTING ends
#: in one of these or in RETIRED, since a commit that fails lets its slot go.
_COMMIT_LANDED: Final = frozenset({"LIVE", "SOFT_LEFT", "DEPARTING"})
#: All `close` may take: the server's shutdown waits this long for it, and no longer.
CLOSE_WITHIN_S: Final = 15.0
#: How long a closing main waits for the answer pushes it still owes or has begun.
_PUSHES_DRAIN_S: Final = 5.0
#: Kept back from `CLOSE_WITHIN_S` for the loop to start the drain in, however late
#: what precedes it ends.
_DRAIN_MARGIN_S: Final = 0.5
#: How long into `close` whatever precedes the drain may run: what leaves the drain
#: its whole bound inside `CLOSE_WITHIN_S`.
_BEFORE_THE_DRAIN_S: Final = CLOSE_WITHIN_S - _PUSHES_DRAIN_S - _DRAIN_MARGIN_S
#: C3 Part 4b: how long a conversation whose last slot died stays resumable by the id
#: its page holds, where a page-ended one keeps the reconnect grace. Counted from
#: main's detection of the death (`ended_at`). Measured over 20 kills (the 4b and
#: worker-kill carriers, 2026-11-10): the page's first reconnect offer is resolved
#: 9.03-10.95 s after it. Answered, that offer restarts the page's 12 s reconnect
#: budget (`Reconnect.progress`, ui/reconnect.js), so a reconnect that binds and then
#: fails is retried until 10.95 + 12 s, plus <= 0.03 s for the last attempt's request
#: and resolution: 22.98 s. A 2 s margin, past the measured offers' whole spread
#: (1.92 s), makes 25 s: inside AC-5's 30 s, past which an unstored conversation's
#: recording is Part 5's.
_DEATH_RESUME_WINDOW_S: Final = 25.0
#: `owner_left_applied` outcomes saying the slot still owes answers, with no departure
#: report to say so: soft-left (T9), deferred to its commit (T5d), turns merged in.
_AWAITS_AN_ANSWER: Final = frozenset({"soft", "deferred", "merged"})

_ATTEMPTS: Final = frozenset(
    {
        SlotState.RESERVED,
        SlotState.PENDING,
        SlotState.PROMOTING,
        SlotState.COMMITTING,
    }
)
_COMMITTED: Final = frozenset({SlotState.LIVE, SlotState.SOFT_LEFT})
#: A slot ending from one of these never took its session, whatever it reopened.
_ENDS_AN_ATTEMPT: Final = _ATTEMPTS | {SlotState.CANCELLING}

#: T14: closes the journal attempts one dead incarnation left open (G2); blocking.
type CloseAttempts = Callable[[str], object]


@dataclass(eq=False, slots=True)
class _Worker:
    """One attached incarnation: who it is, the stream to it, and its resync."""

    index: WorkerIndex
    incarnation: Incarnation
    envelope: ControlEnvelope
    control: WorkerControl
    #: Snapshots missed in a row; the next ask waits the backoff this many steps on.
    resyncs_missed: int = 0
    resync_timer: asyncio.TimerHandle | None = None


@dataclass(eq=False, slots=True)
class _OfferInFlight:
    """An offer waiting on its answer: T1 has the slot, this keeps the rest."""

    offer: WebRTCOffer
    target: SessionTarget
    answered: asyncio.Future[Frame]
    trace: str | None


@dataclass(slots=True)
class _BoundSession:
    """G3: a session as the worker that holds it said, for the next offer naming it."""

    persona: str | None
    persisted: bool
    #: When its last slot ended: a resume may still come within the grace.
    ended_at: float | None = None
    #: Its last slot died (T14), and no reconnect has committed since: its page
    #: needs the recovery window, not the grace.
    ended_by_death: bool = False


def _body(frame: Frame) -> Mapping[str, object]:
    return cast(Mapping[str, object], frame.header["body"])


def _slot_of(body: Mapping[str, object]) -> SlotId:
    """Slot ids are numbers in main and strings on the wire."""
    return SlotId(int(cast(str, body["slot"])))


def _attach_within_s() -> float:
    """How long main keeps trying a warm incarnation before it says nobody can reach it.

    Past the pool's supervisor's horizon for a worker nobody can reach (`killed_within_s`:
    each `hello` waits out its deadline, or the exit grace, not just the interval), by
    the longest pause between tries, since main gives up once the next try would land
    past the bound, and by `_ATTACH_MARGIN_S` for the kill to reach main as
    `worker_gone`: 22 s at the defaults. So a worker unreachable for everyone is replaced
    first, and what is left past the bound, the supervisor reaches and main does not
    (R24, R26).
    """
    try:
        liveness = worker_liveness()
    except ValueError:
        # The pool refuses to start on it and says so: nothing will attach.
        liveness = LivenessSettings()
    return liveness.killed_within_s + _ATTACH_RETRY_MAX_S + _ATTACH_MARGIN_S


def _lane_counts(lane: Lane) -> LaneCounts:
    """A lane as readiness counts it: a retiring slot still keeps it `held` (§2)."""
    return LaneCounts(
        held=lane.account is not None or lane.committed > 0,
        attempts=lane.attempts + lane.unsent_cancels,
        departures=lane.departures,
    )


class WorkerDispatcher:
    """`VoiceGateway` and `ReportsHosts`, over the pool's warm incarnations."""

    def __init__(
        self,
        *,
        worker_count: int,
        leases: LeaseClock,
        ledger: PushLedger,
        resume_grace_s: float,
        release_claims: ReleaseClaims,
        owes_work: OwesWork,
        owing_sessions: OwingSessions,
        close_attempts: CloseAttempts,
        finalizer: FinalizerHome,
        clock: Callable[[], float] = app_clock.now,
        deadlines: Mapping[str, float] | None = None,
        arbitration: ArbitrationBounds | None = None,
        attach_within_s: float | None = None,
        sweep_every_s: float | None = None,
        eligible_publications: EligiblePublications | None = None,
        observe_work: ObserveWork | None = None,
        member_release_claims: MemberReleaseClaims | None = None,
        member_owes_work: MemberOwesWork | None = None,
        member_finalizer: MemberFinalizer | None = None,
        standby: bool = False,
        on_foreground_change: Callable[[bool], None] | None = None,
    ) -> None:
        """`attach_within_s` bounds R24's retries; past the pool's supervisor if None.
        `sweep_every_s` is the recovery sweep's cadence; `SWEEP_EVERY_S` if None, and
        the bound of the publication sweep's, which reads `eligible_publications`
        (C3 R4 §1); main finds no answer itself without it. The `member_*` callbacks
        reach an invited account's own store; without them its work stays there for
        that account's next boot catch-up, and the owner's store is never asked."""
        self._worker_count = worker_count
        self._leases = leases
        self._ledger = ledger
        self._resume_grace_s = resume_grace_s
        self._close_attempts = close_attempts
        self._clock = clock
        self._deadlines = deadlines
        self._attach_within_s = (
            _attach_within_s() if attach_within_s is None else attach_within_s
        )
        self._hosting_lock = threading.RLock()
        self._state = DispatchState(
            worker_count=worker_count,
            resume_grace_s=resume_grace_s,
            hosting_lock=self._hosting_lock,
        )
        self._closings = SessionClosings(
            grace_s=resume_grace_s,
            home=finalizer,
            workers=self,
            report=self._report,
            member_home=member_finalizer,
        )
        self._arbiter = MainArbiter(
            bounds=attention.arbitration_bounds()
            if arbitration is None
            else arbitration,
            workers=self,
            clock=clock,
            on_foreground_change=on_foreground_change,
        )
        self._standby = standby
        self._external_resident_sessions: frozenset[tuple[str, str]] = frozenset()
        self._register_route_sync: Callable[[ResidencySnapshot], Awaitable[bool]] | None = None
        self._on_residency_change: Callable[[ResidencySnapshot], None] | None = None
        self._recoveries = SessionRecoveries(
            release_claims=release_claims,
            owes_work=owes_work,
            workers=self,
            changed=self._publish,
            report=self._report,
            member_release_claims=member_release_claims,
            member_owes_work=member_owes_work,
        )
        # Main owns unfinished work from this boot and its predecessors.
        self._sweep = OwedWorkSweep(
            owing_sessions=owing_sessions,
            accepted_since=datetime.now(UTC),
            every_s=SWEEP_EVERY_S if sweep_every_s is None else sweep_every_s,
            found=self._swept,
            report=self._report,
            observe_work=observe_work,
        )
        # Published from now on is this main's to find too (C3 R4 §1).
        self._publications = (
            None
            if eligible_publications is None
            else PublicationSweep(
                publications=eligible_publications,
                every_s=min(
                    1.0, SWEEP_EVERY_S if sweep_every_s is None else sweep_every_s
                ),
                found=self._published_found,
                report=self._report,
                after=(datetime.now(UTC).isoformat(timespec="microseconds"), 0),
            )
        )
        self._workers: dict[WorkerIndex, _Worker] = {}
        self._offers: dict[SlotId, _OfferInFlight] = {}
        self._timers: dict[SlotId, asyncio.TimerHandle] = {}
        #: Each CANCELLING slot's clock, kept until its probe is answered (R21).
        self._cancel_clocks: dict[SlotId, asyncio.TimerHandle] = {}
        self._departing: set[SlotId] = set()
        self._built_at: dict[SlotId, float] = {}
        self._bound: OrderedDict[tuple[AccountId, SessionId], _BoundSession] = OrderedDict()
        self._background: set[asyncio.Task[None]] = set()
        #: An incarnation gone before its stream opened must not attach after.
        self._gone: dict[WorkerIndex, Incarnation] = {}
        #: The incarnation each index was last announced warm under: the one to attach.
        self._announced: dict[WorkerIndex, Incarnation] = {}
        #: That incarnation's own word on its warm-up, which T1's witness reports.
        self._said_warm: dict[WorkerIndex, tuple[Incarnation, bool]] = {}
        #: Warm incarnations main gave up reaching (R24), until they go or are replaced.
        self._unreachable: dict[WorkerIndex, Incarnation] = {}
        self._unreached: tuple[int, ...] = ()
        #: Set by `close`, so a pause between attach attempts never outlives it.
        self._stopped = asyncio.Event()
        self._published: tuple[HostLanes, ...] = ()
        self._closed = False

    # IncarnationObserver.

    def worker_warm(
        self,
        index: int,
        incarnation: str,
        socket_path: Path,
        boot_id: str,
        *,
        said_warm: bool,
    ) -> None:
        """Attach to a warm incarnation; assignable once its stream is open."""
        if not self._closed:
            self._announced[WorkerIndex(index)] = Incarnation(incarnation)
            self._said_warm[WorkerIndex(index)] = (Incarnation(incarnation), said_warm)
            if self._unreachable.pop(WorkerIndex(index), None) is not None:
                self._publish()
            self._in_background(
                self._attach(
                    WorkerIndex(index),
                    Incarnation(incarnation),
                    ControlEnvelope(boot_id, index, incarnation),
                    socket_path,
                ),
                f"attach-{index}",
            )

    async def _attach(
        self,
        index: WorkerIndex,
        incarnation: Incarnation,
        envelope: ControlEnvelope,
        socket_path: Path,
    ) -> None:
        holder: list[_Worker] = []

        def attached() -> _Worker:
            return holder[0]

        control = WorkerControl(
            socket_path,
            envelope=envelope,
            worker_count=self._worker_count,
            on_event=lambda frame: self._guarded(
                "event", self._event, attached(), frame
            ),
            on_reply=lambda frame: self._guarded(
                "reply", self._reply, attached(), frame
            ),
            on_seq_gap=lambda expected, received: self._guarded(
                "seq_gap", self._seq_gap, attached(), expected, received
            ),
            on_deadline=lambda intent: self._guarded(
                "deadline", self._late, attached(), intent
            ),
            on_duplicate=self._replayed_again,
            on_after_end=lambda frame: self._read_after_its_death(attached(), frame),
            reevaluate=self._reevaluated,
            deadlines=self._deadlines,
        )
        worker = _Worker(index, incarnation, envelope, control)
        holder.append(worker)
        if not await self._reached(worker) or not self._to_attach(index, incarnation):
            await control.close()
            return
        self._workers[index] = worker
        self._state.worker_warm(index, incarnation)
        # Before anything it hosts can ask: it starts from main's word, not its own.
        self._tell(worker, self._arbiter.state)
        self._publish()
        self._start_the_sweeps()
        # A job waiting for a worker can start in this one.
        self._recoveries.serve()

    def _start_the_sweeps(self) -> None:
        """Main's own reads of the store start with its first worker, on its loop:
        owed work (C3 R2 follow-through) and published answers (C3 R4 §1)."""
        if self._standby:
            return
        self.start_recovery_sweep()
        if self._publications is not None:
            self._publications.start()

    def start_recovery_sweep(self) -> None:
        """Reconcile durable work even before the first worker can take an assignment."""
        if self._standby:
            return
        self._sweep.start()

    def activate_supervision(
        self,
        *,
        leases: LeaseClock | None = None,
        external_sessions: frozenset[tuple[str, str]] = frozenset(),
        page_high_water: Mapping[tuple[str, str], int] | None = None,
        publication_cursor: tuple[str, int] | None = None,
    ) -> None:
        """Transition from read-only standby into active sweep/dispatch ownership."""
        if leases is not None:
            self._leases = leases
        if page_high_water:
            self._state.seed_page_high_water(dict(page_high_water))
        if publication_cursor is not None and self._publications is not None:
            self._publications.set_cursor(publication_cursor)
        self.set_external_resident_sessions(external_sessions)
        self._standby = False
        self._sweep.resume()
        if self._publications is not None:
            self._publications.resume()

    def pause_sweeps(self) -> None:
        """Pause background sweeps during drain preparation without closing slots."""
        self._sweep.pause()
        if self._publications is not None:
            self._publications.pause()

    def resume_sweeps(self) -> None:
        """Resume background sweeps on rollback (`RESUME_ACTIVE`)."""
        self._standby = False
        self._sweep.resume()
        if self._publications is not None:
            self._publications.resume()

    def set_leases(self, leases: LeaseClock) -> None:
        """Install a fresh main `LeaseClock` epoch (e.g., on `RESUME_ACTIVE`)."""
        self._leases = leases

    def set_external_resident_sessions(
        self, sessions: frozenset[tuple[str, str]]
    ) -> None:
        """Update the live set of `(account_id, session_id)` owned by a draining boot."""
        self._external_resident_sessions = sessions
        if self._publications is not None:
            self._publications.set_defer_predicate(
                None
                if not sessions
                else lambda pub: (DEFAULT_ACCOUNT_ID, pub.session_id)
                in self._external_resident_sessions
            )

    def set_route_register_sync(
        self, callback: Callable[[ResidencySnapshot], Awaitable[bool]] | None
    ) -> None:
        """Register synchronous T2 route publication callback before SDP answers."""
        self._register_route_sync = callback

    def set_on_residency_change(
        self, callback: Callable[[ResidencySnapshot], None] | None
    ) -> None:
        self._on_residency_change = callback

    def export_page_high_water(self) -> dict[tuple[str, str], int]:
        return self._state.page_high_water()

    def seed_page_high_water(self, marks: Mapping[tuple[str, str], int]) -> None:
        self._state.seed_page_high_water(dict(marks))

    def publication_cursor(self) -> tuple[str, int] | None:
        return None if self._publications is None else self._publications.cursor

    def residency_snapshot(
        self,
        *,
        extra_turns: frozenset[tuple[str, str, str]] = frozenset(),
    ) -> ResidencySnapshot:
        """Build an authoritative snapshot of live peers, pages, sessions, and debt."""
        from therapy.server.supervision import ResidencySnapshot as _ResidencySnapshot

        accounts, peers, pages, sessions = self._state.residency_parts()
        rec_sessions = self._recoveries.pending_sessions
        close_sessions = self._closings.pending_sessions
        all_sessions = sessions | rec_sessions | close_sessions | frozenset(
            (acc, sid) for acc, sid, _ in extra_turns
        )
        all_accounts = accounts | frozenset(acc for acc, _ in all_sessions)
        return _ResidencySnapshot(
            accounts=all_accounts,
            peers=peers,
            pages=pages,
            sessions=all_sessions,
            turns=extra_turns,
            page_high_water=self._state.page_high_water(),
        )

    def strictly_idle_workers(self) -> tuple[int, ...]:
        """Warm worker indices holding zero peers, attempts, departures, or jobs."""
        return self._state.strictly_idle_workers()

    def quiescence_counts(self) -> dict[str, int]:
        """Exact dispatcher-side quiescence counters for drain exit."""
        accounts, peers, _, _ = self._state.residency_parts()
        del accounts
        return {
            "active_peers": len(peers) + len(self._offers),
            "pending_recoveries": self._recoveries.pending_count,
            "pending_closings": self._closings.pending_count,
            "pending_pushes": self._ledger.pending_count,
        }

    def _to_attach(self, index: WorkerIndex, incarnation: Incarnation) -> bool:
        """Still the incarnation to attach: alive, not replaced, and main still open."""
        return (
            not self._closed
            and self._gone.get(index) != incarnation
            and self._announced.get(index) == incarnation
        )

    async def _reached(self, worker: _Worker) -> bool:
        """R24: connect, again while the incarnation lives, until `_attach_within_s`.

        A warm worker nobody can reach must not pass for ready: past the bound it is
        reported, and kept out of readiness until it goes or is replaced. It is not
        dead for it (LD10): only its process ending says that.
        """
        loop = asyncio.get_running_loop()
        started = loop.time()
        pause = _ATTACH_RETRY_FIRST_S
        tries = 0
        while True:
            tries += 1
            try:
                await worker.control.connect()
            except WorkerUnavailable as exc:
                if tries == 1:
                    self._report("attach", exc)
            else:
                if tries > 1:
                    self._attach_outcome(
                        worker, "recovered", tries, loop.time() - started
                    )
                return True
            if loop.time() - started + pause > self._attach_within_s:
                break
            with suppress(TimeoutError):
                await asyncio.wait_for(self._stopped.wait(), pause)
            if not self._to_attach(worker.index, worker.incarnation):
                return False
            pause = min(pause * 2, _ATTACH_RETRY_MAX_S)
        # The last connect waited too: what went or closed during it is not unreachable.
        if not self._to_attach(worker.index, worker.incarnation):
            return False
        self._unreachable[worker.index] = worker.incarnation
        self._publish()
        self._attach_outcome(worker, "unreachable", tries, loop.time() - started)
        return False

    def _attach_outcome(
        self, worker: _Worker, outcome: str, tries: int, elapsed_s: float
    ) -> None:
        emit_event(
            DISPATCH_EVENT,
            severity=logging.ERROR if outcome == "unreachable" else logging.INFO,
            component="voice",
            operation="attach",
            outcome=outcome,
            count=tries,
            duration_ms=round(elapsed_s * 1000, 3),
            index=worker.index,
            incarnation=worker.incarnation,
        )

    def worker_retiring(self, index: int, incarnation: str) -> None:
        """LD14, R22: in the tick the supervisor retires it, so no offer can land."""
        self._state.worker_retiring(WorkerIndex(index), Incarnation(incarnation))

    def worker_gone(self, index: int, incarnation: str) -> None:
        """T14: its process ended, the only way a worker is ever dead (LD10)."""
        self._gone[WorkerIndex(index)] = Incarnation(incarnation)
        if self._unreachable.get(WorkerIndex(index)) == incarnation:
            del self._unreachable[WorkerIndex(index)]
            self._publish()
        worker = self._workers.get(WorkerIndex(index))
        if worker is None or worker.incarnation != incarnation:
            return
        del self._workers[worker.index]
        # Before anything else: what it wrote before it died may still be in main's
        # buffer, and none of it is about a process that exists any more.
        worker.control.end()
        self._stop_resyncing(worker)
        self._closings.incarnation_gone(worker.index, worker.incarnation)
        self._arbiter.incarnation_dead(worker.incarnation)
        died = self._state.worker_dead(worker.index, worker.incarnation)
        for slot in died.slots:
            self._disarm(slot.id)
            self._departing.discard(slot.id)
            # Its peer ended with the worker: `peer_terminal`, as main's own word (LD6).
            self._ledger.peer_terminal(str(slot.id))
            # Claimants are `{pc_id}:{uuid}`, so a peer's id names all of its claims;
            # main owes them back, then its session's work a claimer (C3 Part 4).
            # Ahead of the slot's end, so the session's read waits for the release.
            if self._recoveries.is_job(slot.id):
                self._recoveries.job_ended(slot.id, died=True)
            else:
                self._recoveries.claimant_ended(
                    slot.account, slot.session, slot.pc_id, died=True
                )
            self._session_ended(slot)
        self._publish()
        self._in_background(worker.control.close(), f"detach-{index}")
        self._in_background(
            self._close_dead_attempts(worker.incarnation), f"attempts-{index}"
        )
        self._perform(died.effects)

    def _moved_on(self, wake: WakeIntake) -> None:
        """§5.5 move-on: the ended holder's claims are owed back to the store, and only
        once they are there is the session's live conversation woken to claim its
        turns (review-fe26980 #5): a release refused is tried again, never taken as
        done."""
        slot = self._state.slot(wake.to.slot)
        session = None if slot is None else slot.session
        self._recoveries.claimant_ended(wake.to.account, session, wake.release_first)

    async def _close_dead_attempts(self, incarnation: str) -> None:
        """T14: its journal attempts are nobody's now; main says so (G2, §6.7)."""
        try:
            await run_in_thread(
                WorkloadClass.BACKGROUND, self._close_attempts, incarnation
            )
        except Exception as exc:
            self._report("close_attempts", exc)

    # VoiceGateway.

    async def negotiate(
        self,
        offer: WebRTCOffer,
        target: SessionTarget,
        ordering: OfferOrderingToken | None = None,
    ) -> WebRTCAnswer:
        """T1 and T2: main reserves, a worker answers, and the route is in first."""
        # Refused here, before T1: a frame that cannot be sent has cancelled nothing.
        if len(offer.sdp.encode()) > MAX_HEADER_BYTES - _ENVELOPE_ROOM_BYTES:
            raise InvalidOffer("The offer is too large to host")
        outcome = self._state.offer(
            Offer(
                account=AccountId(target.account_id),
                session=None
                if target.session_id is None
                else SessionId(target.session_id),
                pc_id=None if offer.pc_id is None else PcId(offer.pc_id),
                ordering=ordering,
                shows_ack=ordering is not None and ordering.shows_ack,
                now=self._clock(),
            )
        )
        if isinstance(outcome, Refused):
            raise _refusal(outcome.reason)
        if isinstance(outcome, NamedPeer):
            # R10: same-peer renegotiation is server-only, and nothing ships it (U4).
            raise ConnectionConflict("This connection cannot be renegotiated")
        self._witness_reservation(outcome)
        return await self._answer(offer, target, outcome)

    def _witness_reservation(self, reserved: Reserved) -> None:
        """T1's choice as it was made: the slot, its worker, and that worker's word.

        `warm` only when the incarnation the slot was minted on said, in the hello
        that made it assignable, that its warm-up had finished (C2 S12). Main's own
        assignment state cannot tell: it holds whatever it was told was warm.
        """
        slot = self._state.slot(reserved.slot)
        incarnation = None if slot is None else slot.incarnation
        said = self._said_warm.get(reserved.worker)
        warm = incarnation is not None and said == (incarnation, True)
        emit_event(
            DISPATCH_EVENT,
            severity=logging.INFO if warm else logging.ERROR,
            component="voice",
            operation="reserve",
            outcome="warm" if warm else "cold",
            slot=int(reserved.slot),
            index=int(reserved.worker),
            incarnation=incarnation,
        )

    async def _answer(
        self, offer: WebRTCOffer, target: SessionTarget, reserved: Reserved
    ) -> WebRTCAnswer:
        in_flight = _OfferInFlight(
            offer, target, asyncio.get_running_loop().create_future(), offer_trace.get()
        )
        self._offers[reserved.slot] = in_flight
        if reserved.replaced_held is not None:
            self._refuse_offer(
                reserved.replaced_held,
                ConnectionConflict("A newer offer replaced this one"),
            )
        self._perform(reserved.effects)
        self._publish()
        try:
            async with asyncio.timeout(_ANSWER_WITHIN_S):
                frame = await asyncio.shield(in_flight.answered)
        except TimeoutError:
            # The late `answer` closes the peer it raced (T2).
            self._perform(self._state.cancel_attempt(reserved.slot))
            raise VoiceUnavailable("No worker answered the offer in time") from None
        finally:
            self._offers.pop(reserved.slot, None)
        if self._register_route_sync is not None:
            registered = await self._register_route_sync(self.residency_snapshot())
            if not registered:
                self._perform(self._state.cancel_attempt(reserved.slot))
                self._publish()
                raise VoiceWarming("Route registration temporarily unavailable")
        return _answer_from(frame)

    def _refuse_offer(self, slot: SlotId, failure: Exception) -> None:
        in_flight = self._offers.pop(slot, None)
        if in_flight is not None and not in_flight.answered.done():
            in_flight.answered.set_exception(failure)
            in_flight.answered.exception()

    async def add_ice_candidate(
        self,
        peer_id: str,
        candidate: WebRTCIceCandidate,
        *,
        account_id: str = DEFAULT_ACCOUNT_ID,
    ) -> bool:
        """One trickled candidate, to wherever its peer's route in the caller's
        account leads (§4)."""
        if not peer_id:
            raise ValueError("peer_id must not be empty")
        account = AccountId(account_id)
        route = self._state.route(account, PcId(peer_id))
        slot = None if route is None else self._state.slot(route.slot)
        worker = None if route is None else self._workers.get(route.worker)
        if slot is None or worker is None:
            return False
        version = slot.v
        for _ in range(_CANDIDATE_TRIES):
            frame = await self._asked(
                worker,
                Intent(
                    "candidate",
                    slot.account,
                    {
                        "slot": str(slot.id),
                        "expect_v": version,
                        "candidate": {
                            "candidate": candidate.candidate,
                            "sdp_mid": candidate.sdp_mid or None,
                            "sdp_mline_index": candidate.sdp_mline_index,
                        },
                    },
                ),
            )
            if frame is None:
                return False
            kind = frame.header["type"]
            if kind == "attached":
                return bool(_body(frame)["attached"])
            if kind == "error" and _body(frame)["kind"] == "invalid":
                raise InvalidCandidate("candidate is not a valid ICE candidate line")
            if kind != "stale" or _body(frame)["state"] == "RETIRED":
                return False
            version = cast(int, _body(frame)["v"])
        return False

    async def _asked(self, worker: _Worker, intent: Intent) -> Frame | None:
        """A reply, or None when the worker cannot give one in time."""
        reply = worker.control.submit(intent)
        try:
            async with asyncio.timeout(_REPLY_WITHIN_S):
                return await asyncio.shield(reply)
        except (TimeoutError, WorkerUnavailable):
            return None

    async def disconnect(
        self,
        peer_id: str | None,
        *,
        owner_left: bool = False,
        pending_turn_ids: tuple[str, ...] = (),
        wait_for_departure: bool = True,
        page: PageRef | None = None,
        account_id: str = DEFAULT_ACCOUNT_ID,
    ) -> bool:
        """End the caller's peer, or every conversation of the page that left (§5.2).

        A plain hang-up names its peer, and `page` is its cross-check: a page cannot
        end a peer another page offered. Only the caller's account's routes are
        read. A departure is never waited for: nobody who asks here can see one.
        """
        del wait_for_departure
        account = AccountId(account_id)
        if owner_left:
            return await self._owner_left(account, peer_id, pending_turn_ids, page)
        route = None if not peer_id else self._state.route(account, PcId(peer_id))
        slot = None if route is None else self._state.slot(route.slot)
        if slot is None:
            return False
        if (
            page is not None
            and slot.ordering is not None
            and slot.ordering.client_id != page.client_id
        ):
            emit_event(
                DISPATCH_EVENT,
                severity=logging.WARNING,
                component="voice",
                operation="disconnect",
                outcome="foreign_page",
                pc_id=slot.pc_id,
            )
            return False
        if slot.state in _COMMITTED:
            self._perform(
                self._state.retire(
                    slot.id, "disconnect", named_turn_ids=pending_turn_ids
                )
            )
        elif slot.state in _ATTEMPTS:
            self._perform(self._state.cancel_attempt(slot.id))
        else:
            return False
        self._publish()
        return True

    def disconnect_account(self, account_id: str) -> int:
        """End every conversation and attempt of an account switched off; how many."""
        self._closings.account_off(AccountId(account_id))
        ended = 0
        for slot in self._state.account_slots(AccountId(account_id)):
            if slot.state in _COMMITTED:
                self._perform(self._state.retire(slot.id, "disconnect"))
            elif slot.state in _ATTEMPTS:
                self._perform(self._state.cancel_attempt(slot.id))
            else:
                continue
            ended += 1
        self._publish()
        return ended

    def enable_account(self, account_id: str) -> None:
        """Resume session closing for an account switched back on."""
        self._closings.account_on(AccountId(account_id))

    async def _owner_left(
        self,
        account: AccountId,
        peer_id: str | None,
        pending_turn_ids: tuple[str, ...],
        page: PageRef | None,
    ) -> bool:
        """§5.2: the page's conversations are each told, and their workers decide.

        No page id is LD2's: the account's committed conversation. One main never
        saw offer reaches nothing. Each worker's answer is waited for, within the
        bound a reply gets, so the POST returns once the decisions are made.
        """
        left = self._state.owner_left(
            account,
            page=page,
            pc_id=PcId(peer_id) if peer_id else None,
            named_turn_ids=pending_turn_ids,
        )
        # LD6 on main's own word: no slot here waits for its worker to trigger it.
        for slot_id in left.targets:
            self._ledger.owner_left(str(slot_id))
        self._perform(
            tuple(
                effect for effect in left.effects if not isinstance(effect, OwnerLeft)
            )
        )
        replies = [
            reply
            for effect in left.effects
            if isinstance(effect, OwnerLeft)
            and (reply := self._tell_owner_left(effect)) is not None
        ]
        self._publish()
        emit_event(
            "voice.owner_left",
            component="voice",
            operation="disconnect",
            outcome=_owner_left_outcome(left.standing, reached=bool(left.effects)),
            count=len(left.effects),
        )
        if replies:
            await asyncio.wait(replies, timeout=_REPLY_WITHIN_S)
        return bool(left.effects)

    def _tell_owner_left(self, effect: OwnerLeft) -> asyncio.Future[Frame] | None:
        worker = self._attached(effect.to)
        if worker is None:
            return None
        return worker.control.submit(
            Intent(
                "owner_left",
                effect.to.account,
                {
                    "slot": str(effect.to.slot),
                    "expect_state": "non_terminal",
                    "page_seq": effect.page_seq,
                    "named_turn_ids": list(effect.named_turn_ids),
                    "route_unseen": effect.route_unseen,
                    "deferred": effect.deferred,
                    "awaits_all": effect.awaits_all,
                },
            )
        )

    async def close(self) -> None:
        """Refuse new work, have each worker close what it hosts (R19), then push.

        Within `CLOSE_WITHIN_S`: what precedes the drain ends by `_BEFORE_THE_DRAIN_S`,
        which leaves the drain its own bound, and the drain runs however that ends,
        cancelled included, so a push owed or decided is sent before main lets go of
        it (LD18).
        """
        if self._closed:
            return
        self._closed = True
        drain_by = asyncio.get_running_loop().time() + _BEFORE_THE_DRAIN_S
        try:
            self._stopped.set()
            self._state.shut_down()
            self._sweep.close()
            if self._publications is not None:
                self._publications.close()
            self._recoveries.close()
            self._closings.close()
            self._arbiter.close()
            for timer in (*self._timers.values(), *self._cancel_clocks.values()):
                timer.cancel()
            self._timers.clear()
            self._cancel_clocks.clear()
            for worker in self._workers.values():
                self._stop_resyncing(worker)
            for slot in tuple(self._offers):
                self._refuse_offer(slot, VoiceUnavailable("Voice is shutting down"))
            workers = tuple(self._workers.values())
            closing = [
                worker.control.submit(Intent("shutdown", None, {}))
                for worker in workers
            ]
            if closing:
                await asyncio.wait(closing, timeout=_SHUTDOWN_WITHIN_S)
            # Past the deadline, a stream still closing or a background op still
            # blocked (a store write behind a lock) is cancelled, not waited for.
            with suppress(TimeoutError):
                async with asyncio.timeout_at(drain_by):
                    await asyncio.gather(
                        *(worker.control.close() for worker in workers)
                    )
                    await asyncio.gather(*self._background, return_exceptions=True)
        finally:
            await self._ledger.close(_PUSHES_DRAIN_S)

    # ReportsHosts, ReportsLanes, ReportsReach, ReportsSessions.

    def host_lanes(self) -> Sequence[HostLanes]:
        """Each worker's lanes, as the loop last published them."""
        return self._published

    def unreachable_workers(self) -> Sequence[int]:
        """Each warm worker main gave up reaching (R24), as the loop last published."""
        return self._unreached

    def lane_counts(self) -> LaneCounts:
        """Every worker's lanes as one: quiescent only when each of them is."""
        lanes = [host.lanes for host in self._published]
        return LaneCounts(
            held=any(lane.held for lane in lanes),
            attempts=sum(lane.attempts for lane in lanes),
            departures=sum(lane.departures for lane in lanes),
        )

    def ephemeral_session(
        self, session_id: str, *, account_id: str = DEFAULT_ACCOUNT_ID
    ) -> EphemeralSession | None:
        """The session-bound table's answer, in place of `live.snapshot` (G3)."""
        bound = self._bound.get((AccountId(account_id), SessionId(session_id)))
        if bound is None or bound.persisted or self._past_grace(bound):
            return None
        return EphemeralSession(bound.persona)

    def first_turn_binding(self, session_id: str, *, account_id: str) -> tuple[str | None, int] | None:
        """Only a committed owner can supply the persona and lease for the first recording."""
        account, sid = AccountId(account_id), SessionId(session_id)
        with self.hosting_lock():
            slot = self._state.live_slot(account, sid)
            if slot is None or slot.committed_lease_g is None:
                return None
            if any(s.pending_lease_g is not None for s in self._state.session_slots(account, sid)):
                return None
            session = self.ephemeral_session(session_id, account_id=account_id)
            return (session.persona, slot.committed_lease_g) if session is not None else None

    def forget_sessions(
        self, session_ids: Iterable[str] | None = None, *, account_id: str = DEFAULT_ACCOUNT_ID,
    ) -> None:
        """Drop what the store no longer says: a deletion's ids, or all after a
        restore or an erase. On the loop (R11)."""
        if session_ids is None:
            self._bound.clear()
            return
        for session_id in session_ids:
            self._bound.pop((AccountId(account_id), SessionId(session_id)), None)

    def hosts_session(self, account_id: str, session_id: str) -> bool:
        """§6.5's "live": any slot of it, RESERVED through DEPARTING."""
        return bool(
            self._state.session_slots(AccountId(account_id), SessionId(session_id))
        )

    def session_of_peer(self, account_id: str, peer_id: str) -> str | None:
        route = self._state.route(AccountId(account_id), PcId(peer_id))
        slot = None if route is None else self._state.slot(route.slot)
        return None if slot is None else slot.session

    @contextmanager
    def hosting_lock(self) -> Generator[None]:
        """Serialize off-loop deferral decisions with slot hosting transitions."""
        with self._state.hosting_lock():
            yield

    def closes_session(self, account_id: str, session_id: str) -> bool:
        """§6.5's "finalizing": armed or granted, in main's schedule. On the loop."""
        return self._closings.holds(AccountId(account_id), SessionId(session_id))

    def closes_any_session(self) -> bool:
        return self._closings.holds_any()

    def _past_grace(self, bound: _BoundSession) -> bool:
        grace_s = (
            max(self._resume_grace_s, _DEATH_RESUME_WINDOW_S)
            if bound.ended_by_death
            else self._resume_grace_s
        )
        return bound.ended_at is not None and self._clock() - bound.ended_at > grace_s

    def _publish(self) -> None:
        self._published = tuple(
            HostLanes(lane.worker, _lane_counts(lane)) for lane in self._state.lanes()
        )
        self._unreached = tuple(sorted(self._unreachable))
        # Every change ends here, so a slot gone by any path takes its foreground,
        # and a session it stopped holding gets the closing it was owed (R26).
        self._arbiter.slots_lost(lambda slot: self._state.slot(slot) is not None)
        self._closings.serve_owed()
        if self._on_residency_change is not None:
            self._on_residency_change(self.residency_snapshot())

    # ArbitrationWorkers: what main's arbiter asks of this.

    @property
    def arbiter(self) -> MainArbiter:
        """Main's own housekeeping asks here too (LD22, I14)."""
        return self._arbiter

    def broadcast(self, state: ArbitrationState) -> None:
        for worker in self._workers.values():
            self._tell(worker, state)

    def grant(self, to: ArbitrationKey, job: JobId) -> bool:
        """To the incarnation that asked; False when it is gone or cannot be reached."""
        worker = next(
            (
                worker
                for worker in self._workers.values()
                if worker.incarnation == to.incarnation
            ),
            None,
        )
        if worker is None:
            return False
        try:
            worker.control.notify(
                "admission_grant", account_id=None, body={"job_id": job}
            )
        except WorkerUnavailable:
            return False
        return True

    @staticmethod
    def _tell(worker: _Worker, state: ArbitrationState) -> None:
        with suppress(WorkerUnavailable):
            worker.control.notify(
                "arbitration_state",
                account_id=None,
                body={
                    "owner_waiting": state.owner_waiting,
                    "foreground_holds": list(state.foreground_holds),
                    "generation": state.generation,
                },
            )

    # Test seams (H6, R19).

    async def drive_seam(
        self,
        name: str,
        op: str,
        *,
        client_id: str | None,
        session_id: str | None,
        deadline_s: float | None,
        frame_type: str | None = None,
    ) -> tuple[str, ...]:
        """Arm or release a seam in every warm worker: whom it hits is not known yet.

        Returns what a release let go across all of them: the attempts it held, or
        the frames `drop_frame` dropped.
        """
        params: dict[str, object] = {}
        if client_id is not None:
            params["client_id"] = client_id
        if session_id is not None:
            params["session"] = session_id
        if frame_type is not None:
            params["type"] = frame_type
        if deadline_s is not None:
            params["deadline"] = math.ceil(deadline_s)
        held: list[str] = []
        for frame in await self._asked_every_worker(name, op, params):
            body = _body(frame)
            if frame.header["type"] == "error" and body["kind"] == "seam_disabled":
                raise SeamDisabled(name)
            held.extend(cast("list[str]", body.get("held", [])))
        return tuple(held)

    async def module_report(self, module: str) -> list[dict[str, object]]:
        """LD17: whether each worker has imported `module`, by its own word."""
        frames = await self._asked_every_worker(module, "modules", {})
        return [
            {
                "index": frame.header["worker_index"],
                "loaded": _body(frame).get("loaded"),
            }
            for frame in frames
        ]

    async def digest_report(self, value: str) -> list[dict[str, object]]:
        """LD14: `value` under each worker's tombstone key, by its own word."""
        frames = await self._asked_every_worker(value, "digest", {})
        return [
            {
                "index": frame.header["worker_index"],
                "incarnation": frame.header["incarnation"],
                "digest": _body(frame).get("digest"),
            }
            for frame in frames
        ]

    async def _asked_every_worker(
        self, name: str, op: str, params: Mapping[str, object]
    ) -> list[Frame]:
        """Each worker's answer; one whose stream has ended holds nothing to answer for.

        A carrier lets go of its seam straight after it kills a worker, before main
        has heard of the death (T14): the living workers still let go.
        """
        replies = [
            worker.control.submit(
                Intent("test_seam", None, {"name": name, "op": op, "params": params})
            )
            for worker in self._workers.values()
        ]
        answers: list[Frame] = []
        for answer in await asyncio.gather(*replies, return_exceptions=True):
            if isinstance(answer, WorkerUnavailable):
                continue
            if isinstance(answer, BaseException):
                raise answer
            answers.append(answer)
        return answers

    # ClosingWorkers: what main's finalizer schedule asks of this.

    def session_slots(self, account: AccountId, session: SessionId) -> tuple[Slot, ...]:
        return self._state.session_slots(account, session)

    def finalize_start(self, to: SlotAddress, session: SessionId, lease_g: int) -> bool:
        """Whether the worker that asked can be told; gone, main does it itself.

        A slot of its own, RETIRED by now (R16), so no version of it can be compared:
        the lease is this command's guard.
        """
        worker = self._attached(to)
        if worker is None:
            return False
        worker.control.submit(
            Intent(
                "finalize_start",
                to.account,
                {
                    "slot": str(to.slot),
                    "expect_v": 0,
                    "session_id": session,
                    "lease_g": lease_g,
                },
            )
        ).add_done_callback(partial(self._finalize_start_answered, to, session))
        return True

    def _finalize_start_answered(
        self, to: SlotAddress, session: SessionId, reply: asyncio.Future[Frame]
    ) -> None:
        """Refused, no `finalize_done` will come. A stream that ended is T14's."""
        if reply.cancelled() or reply.exception() is not None:
            return
        if reply.result().header["type"] == "error":
            self._guarded(
                "finalize_start",
                self._closings.finished,
                to.account,
                session,
                FINALIZE_FAILED,
                to,
            )

    def recovering(self, account: AccountId, session: SessionId) -> bool:
        return self._recoveries.holds(account, session)

    # RecoveryWorkers: what main's recovery authority asks of this (C3).

    def live_conversation(
        self, account: AccountId, session: SessionId
    ) -> SlotAddress | None:
        slot = self._state.live_slot(account, session)
        if slot is None or self._attached(slot.address) is None:
            return None
        return slot.address

    def wake(self, to: SlotAddress) -> bool:
        """`wake_intake`, so the slot's scheduler claims what the store holds now."""
        slot = self._state.slot(to.slot)
        worker = self._attached(to)
        if slot is None or worker is None or slot.pc_id is None:
            return False
        worker.control.submit(
            Intent(
                "wake_intake", to.account, {"slot": str(slot.id), "expect_v": slot.v}
            )
        )
        emit_event(
            DISPATCH_EVENT,
            component="voice",
            operation="move_on",
            outcome="woken",
            slot=int(slot.id),
        )
        return True

    def start_recovery(
        self, account: AccountId, session: SessionId, *, fenced_epochs: tuple[str, ...] | None = None,
    ) -> RecoveryJob | None:
        """A recovery job in a warm worker: a slot with no lane and a claimant of its
        own (`recovery-{uuid}`), releasable at its death as a peer's claims are."""
        index = self._state.recovery_worker()
        worker = None if index is None else self._workers.get(index)
        if worker is None:
            return None
        claimant = PcId(f"recovery-{uuid.uuid4().hex}")
        slot = self._state.recovery_started(
            account, session, worker.index, claimant, v=RECOVERY_SLOT_V
        )
        if slot is None:
            return None
        worker.control.submit(
            Intent(
                "recover",
                account,
                {
                    "slot": str(slot.id),
                    "expect_v": 0,
                    "session_id": session,
                    "claimant": claimant,
                    **({} if fenced_epochs is None else {"fenced_epochs": list(fenced_epochs[:MAX_RECOVERY_EPOCHS])}),
                },
            )
        ).add_done_callback(partial(self._recover_answered, slot.id))
        self._publish()
        return RecoveryJob(slot.address, claimant)

    def _recover_answered(self, slot: SlotId, reply: asyncio.Future[Frame]) -> None:
        """A worker that refuses the job reports no end of it: main ends it here. A
        stream that ended is T14's."""
        if reply.cancelled() or reply.exception() is not None:
            return
        if reply.result().header["type"] != "accepted":
            self._guarded("recover", self._retired, slot)

    def finalize_revoke(self, to: SlotAddress, session: SessionId) -> None:
        worker = self._attached(to)
        if worker is not None:
            worker.control.submit(
                Intent(
                    "finalize_revoke",
                    to.account,
                    {"slot": str(to.slot), "expect_v": 0, "session_id": session},
                )
            )

    # Carrying out what the state decided.

    def _attached(self, address: SlotAddress) -> _Worker | None:
        """The worker a command is for; gone, T14 has the slot or is about to."""
        worker = self._workers.get(address.worker)
        if worker is None or worker.incarnation != address.incarnation:
            return None
        return worker

    def _perform(self, effects: tuple[Effect, ...]) -> None:
        """Every command `DispatchState` decided, in its order, on its slot's line."""
        for effect in effects:
            worker = self._attached(effect.to)
            if worker is None:
                continue
            account = effect.to.account
            slot = str(effect.to.slot)
            if isinstance(effect, Negotiate):
                self._send_negotiate(worker, effect)
            elif isinstance(effect, PromoteGrant):
                self._arm(effect.to.slot, _PROMOTING_BUDGET_S, self._reap_build)
                worker.control.submit(
                    Intent(
                        "promote_grant",
                        account,
                        {"slot": slot, "expect_v": effect.expect_v, "g": effect.g},
                    )
                )
            elif isinstance(effect, Commit):
                self._disarm(effect.to.slot)
                worker.control.submit(
                    Intent(
                        "commit",
                        account,
                        {
                            "slot": slot,
                            "expect_v": effect.expect_v,
                            "g": effect.g,
                            "lease_g": effect.lease_g,
                        },
                    )
                )
            elif isinstance(effect, Cancel):
                cancel = Intent(
                    "cancel", account, {"slot": slot, "expect_state": "non_terminal"}
                )
                worker.control.submit(cancel)
                # One held behind the slot's command frees nothing yet (§2 lanes).
                if worker.control.is_outstanding(cancel):
                    self._state.cancel_sent(effect.to.slot)
            elif isinstance(effect, OwnerLeft):
                self._tell_owner_left(effect)
            elif isinstance(effect, WakeIntake):
                self._moved_on(effect)
            elif isinstance(effect, Retire):
                self._disarm(effect.to.slot)
                worker.control.submit(
                    Intent(
                        "retire",
                        account,
                        {
                            "slot": slot,
                            "expect_state": "committed",
                            "cause": effect.cause,
                            "named_turn_ids": list(effect.named_turn_ids),
                            "replaced_by_pc_id": effect.replaced_by_pc_id,
                        },
                    )
                )
            else:
                state = self._state.slot(effect.to.slot)
                worker.control.submit(
                    Intent(
                        "close_peer",
                        account,
                        {"slot": slot, "expect_v": 0 if state is None else state.v},
                    )
                )
        self._watch_cancelling()

    def _send_negotiate(self, worker: _Worker, effect: Negotiate) -> None:
        in_flight = self._offers.get(effect.to.slot)
        if in_flight is None:
            # Held behind a commit, and its request gave up meanwhile.
            self._perform(self._state.retired(effect.to.slot, now=self._clock()))
            return
        target = in_flight.target
        grant = (
            None
            if target.materialization_capability is None or target.session_id is None
            else materialization_grant(worker.envelope.boot_id, target.session_id)
        )
        ordering = effect.ordering
        reply = worker.control.submit(
            Intent(
                "negotiate",
                effect.to.account,
                {
                    "slot": str(effect.to.slot),
                    "expect_v": 0,
                    "offer": {"sdp": in_flight.offer.sdp, "type": "offer"},
                    "target": {
                        "session_id": target.session_id,
                        "new_session": target.new_session,
                        "persona": target.persona,
                        "materialization_grant": grant,
                        "session_personas": self._ephemeral_personas(effect.to.account),
                        **(
                            {}
                            if target.sign_in is None
                            else {"sign_in": target.sign_in}
                        ),
                        **(
                            {"crisis_country": target.crisis_country}
                            if target.crisis_country is not None else {}
                        ),
                    },
                    "supersedes": [str(slot) for slot in effect.supersedes],
                    "page": {
                        "client_id": None if ordering is None else ordering.client_id,
                        "seq": None if ordering is None else ordering.sequence,
                        "shows_ack": effect.shows_ack,
                    },
                },
                trace=in_flight.trace,
            )
        )
        reply.add_done_callback(partial(self._negotiate_ended, effect.to.slot))

    def _negotiate_ended(self, slot: SlotId, _reply: asyncio.Future[Frame]) -> None:
        """Lost on the way or ended by a probe: `_reply` never heard of this offer."""
        if slot in self._offers:
            self._perform(self._state.retired(slot, now=self._clock()))
            self._refuse_offer(slot, VoiceUnavailable("No worker could take the offer"))
            self._publish()

    def _ephemeral_personas(self, account: AccountId) -> dict[str, str | None]:
        return {
            session: bound.persona
            for (owner, session), bound in self._bound.items()
            if owner == account and not bound.persisted and not self._past_grace(bound)
        }

    # Clocks.

    def _arm(
        self, slot: SlotId, delay_s: float, fire: Callable[[SlotId], None]
    ) -> None:
        self._disarm(slot)
        self._timers[slot] = self._after(delay_s, fire, slot)

    def _after(
        self, delay_s: float, fire: Callable[[SlotId], None], slot: SlotId
    ) -> asyncio.TimerHandle:
        return asyncio.get_running_loop().call_later(
            delay_s, lambda: self._guarded("timer", fire, slot)
        )

    def _disarm(self, slot: SlotId) -> None:
        timer = self._timers.pop(slot, None)
        if timer is not None:
            timer.cancel()

    def _reap_pending(self, slot_id: SlotId) -> None:
        """R7: the worker's own reaper should have spoken by now; it did not."""
        slot = self._state.slot(slot_id)
        if slot is not None and slot.state is SlotState.PENDING:
            self._perform(self._state.cancel_attempt(slot_id))
            self._publish()

    def _reap_build(self, slot_id: SlotId) -> None:
        """T6 at the budget: `built` is an event, and has no deadline of its own."""
        slot = self._state.slot(slot_id)
        if slot is not None and slot.state is SlotState.PROMOTING:
            self._perform(self._state.cancel_attempt(slot_id))
            self._publish()

    def _watch_cancelling(self) -> None:
        """R21: here, after every decision, so no path into CANCELLING has no clock."""
        for slot in self._state.cancelling():
            if slot.id not in self._cancel_clocks:
                self._cancel_clocks[slot.id] = self._after(
                    _CANCELLING_CLOCK_S, self._cancel_lapsed, slot.id
                )

    def _cancel_lapsed(self, slot_id: SlotId) -> None:
        """Nothing ended this slot: ask, and `_adopt` what comes back (R13, LD10)."""
        slot = self._state.slot(slot_id)
        worker = None if slot is None else self._attached(slot.address)
        if slot is None or slot.state is not SlotState.CANCELLING or worker is None:
            del self._cancel_clocks[slot_id]
            return
        worker.control.submit(
            Intent("slot_status", slot.account, {"slot": str(slot_id)})
        ).add_done_callback(partial(self._cancel_asked, slot_id))

    def _cancel_asked(self, slot_id: SlotId, _report: asyncio.Future[Frame]) -> None:
        """One question at a time; a report was adopted as it was read (`_reply`)."""
        if self._cancel_clocks.pop(slot_id, None) is not None:
            self._watch_cancelling()

    def _soft_timeout(self, slot_id: SlotId) -> None:
        """T10(b): the owner left and the turns they named never came."""
        slot = self._state.slot(slot_id)
        if slot is not None and slot.state is SlotState.SOFT_LEFT:
            self._perform(self._state.retire(slot_id, "soft_timeout"))
            self._publish()

    def _late(self, worker: _Worker, intent: Intent) -> None:
        """Past its deadline: a snapshot is asked for again, a command asked about."""
        if intent.type == "resync":
            self._snapshot_missed(worker)
        else:
            self._probe(worker, intent)

    def _probe(self, worker: _Worker, intent: Intent) -> None:
        """A late command may still be running, so it is asked about, never failed."""
        if not CATALOGUE[intent.type].gated:
            return
        probe = worker.control.submit(
            Intent("slot_status", intent.account_id, {"slot": intent.body["slot"]})
        )
        probe.add_done_callback(partial(self._probed, worker, intent))

    def _probed(
        self, worker: _Worker, intent: Intent, probe: asyncio.Future[Frame]
    ) -> None:
        if probe.cancelled() or probe.exception() is not None or self._closed:
            return
        if worker.control.is_outstanding(intent):
            asyncio.get_running_loop().call_later(
                _PROBE_EVERY_S,
                lambda: self._guarded("probe", self._probe, worker, intent),
            )

    def _reevaluated(self, intent: Intent, reply: Frame) -> Intent | None:
        """A held command goes against what is true now, or does not go (S7c)."""
        slot = self._state.slot(_slot_of(intent.body))
        if slot is None:
            return None
        if intent.type == "cancel":
            # The send `_perform` could not see: this is the reply that frees its line.
            self._state.cancel_sent(slot.id)
            self._publish()
        if "expect_v" not in intent.body:
            return intent
        reported = cast(int, _body(reply).get("v", 0))
        return replace(intent, body={**intent.body, "expect_v": max(slot.v, reported)})

    # What workers say.

    def _guarded[**P](
        self, what: str, handler: Callable[P, None], *args: P.args, **kwargs: P.kwargs
    ) -> None:
        """The stream's reader runs these, and an exception would end the stream.

        The publish too: it serves what is owed (R26). It runs after a handler that
        failed part way, which may have moved a slot before it did.
        """
        try:
            handler(*args, **kwargs)
        except Exception as exc:
            self._report(what, exc)
        try:
            self._publish()
        except Exception as exc:
            self._report(what, exc)

    def _report(self, operation: str, exc: Exception) -> None:
        emit_event(
            DISPATCH_EVENT,
            severity=logging.ERROR,
            component="voice",
            operation=operation,
            outcome="error",
            error_type=type(exc).__name__,
            exc=exc,
        )

    def _seq_gap(self, worker: _Worker, expected: int, received: int) -> None:
        """A frame was lost: nothing past it is applied until the snapshot (§3)."""
        emit_event(
            DISPATCH_EVENT,
            severity=logging.ERROR,
            component="voice",
            operation="seq_gap",
            outcome="error",
            index=int(worker.index),
            count=received - expected,
        )
        self._resync(worker)

    # Resync (§3, LD21).

    def _resync(self, worker: _Worker) -> None:
        """Ask for the worker's snapshot; its deadline is `_snapshot_missed`'s cue."""
        worker.resync_timer = None
        if self._closed or self._workers.get(worker.index) is not worker:
            return
        if not worker.control.resync_pending:
            return
        emit_event(
            DISPATCH_EVENT,
            component="voice",
            operation="resync",
            outcome="asked",
            count=worker.resyncs_missed,
            index=int(worker.index),
            incarnation=worker.incarnation,
        )
        worker.control.submit(Intent("resync", None, {})).add_done_callback(
            partial(self._resync_answered, worker)
        )

    def _resync_answered(self, worker: _Worker, reply: asyncio.Future[Frame]) -> None:
        """An answer that is no snapshot is a missed one: its deadline went with it.

        A stream that ended fails the ask, and that is T14's, not a resync's.
        """
        if reply.cancelled() or reply.exception() is not None:
            return
        if reply.result().header["type"] != "snapshot":
            self._guarded("resync", self._snapshot_missed, worker)

    def _snapshot_missed(self, worker: _Worker) -> None:
        """Asked again after a pause, longer each time: a worker is DEAD only per LD10."""
        if not worker.control.resync_pending or worker.resync_timer is not None:
            return
        backoff = _RESYNC_BACKOFF_S
        pause = backoff[min(worker.resyncs_missed, len(backoff) - 1)]
        worker.resyncs_missed += 1
        emit_event(
            DISPATCH_EVENT,
            severity=logging.WARNING,
            component="voice",
            operation="resync",
            outcome="missed",
            count=worker.resyncs_missed,
            duration_ms=round(pause * 1000, 3),
            index=int(worker.index),
            incarnation=worker.incarnation,
        )
        worker.resync_timer = asyncio.get_running_loop().call_later(
            pause, lambda: self._guarded("resync", self._resync, worker)
        )

    @staticmethod
    def _stop_resyncing(worker: _Worker) -> None:
        if worker.resync_timer is not None:
            worker.resync_timer.cancel()
            worker.resync_timer = None

    def _adopt_snapshot(self, worker: _Worker, snapshot: Frame) -> None:
        """§3: what the worker holds is what main holds there, with nothing inferred.

        A slot main has that the worker does not is over, except one still RESERVED,
        whose `negotiate` its own reply settles. A slot main never knew is cancelled.
        The rest keep their state and take the version reported: a departure is
        `departure_started`'s to apply, and like every obligation it is replayed
        behind this, so the ledger hears it from the obligation alone (LD21). A
        commit whose reply was lost is the exception: no obligation replays it, so a
        slot past it is committed here, before its departure if it has one (R13).
        Each slot's foreground is the snapshot's too: `activity` and holds are never
        replayed (§6.6).
        """
        self._stop_resyncing(worker)
        worker.resyncs_missed = 0
        entries = cast(list[Mapping[str, object]], _body(snapshot)["slots"])
        reported = {_slot_of(entry): entry for entry in entries}
        foregrounds: list[RestoredForeground] = []
        tombstoned = 0
        for slot in self._state.slots_on(worker.index, worker.incarnation):
            entry = reported.pop(slot.id, None)
            if entry is None:
                if slot.state is not SlotState.RESERVED:
                    self._retired(slot.id)
                    tombstoned += 1
                continue
            version = cast(int, entry["v"])
            self._commit_reported(slot.id, cast(str, entry["state"]), version)
            session = entry["session_id"]
            self._state.adopt(
                slot.id,
                v=version,
                session=None if session is None else SessionId(cast(str, session)),
            )
            if entry["state"] == "DEPARTING":
                self._disarm(slot.id)
                self._state.departure_started(slot.id, version)
            restored = self._foreground_of(worker, slot.id, entry)
            if restored is not None:
                foregrounds.append(restored)
        self._arbiter.snapshot_restored(tuple(foregrounds))
        for slot_id, entry in reported.items():
            worker.control.submit(
                Intent(
                    "cancel",
                    cast(str, entry["account"]),
                    {"slot": str(slot_id), "expect_state": "non_terminal"},
                )
            )
        emit_event(
            DISPATCH_EVENT,
            component="voice",
            operation="resync",
            outcome="adopted",
            count=len(entries),
            index=int(worker.index),
            incarnation=worker.incarnation,
            reason=f"tombstoned={tombstoned} cancelled={len(reported)}",
        )

    def _commit_reported(self, slot_id: SlotId, state: str, v: int) -> None:
        """R13 for T5b: a report shows a commit main never heard answered has landed."""
        slot = self._state.slot(slot_id)
        if slot is None or slot.pending_lease_g is None or state not in _COMMIT_LANDED:
            return
        self._note_commit_round_trip(slot_id)
        self._committed(slot_id, v)

    def _foreground_of(
        self, worker: _Worker, slot_id: SlotId, entry: Mapping[str, object]
    ) -> RestoredForeground | None:
        """§6.6 past a gap: the slot's turns and holds as its worker last reported."""
        slot = self._state.slot(slot_id)
        if slot is None:
            return None
        foreground = cast(Mapping[str, object], entry["foreground"])
        holds = cast(list[Mapping[str, object]], foreground["holds"])
        return RestoredForeground(
            ArbitrationKey(
                account=slot.account,
                session=slot.session,
                slot=slot_id,
                generation=slot.g,
                incarnation=worker.incarnation,
            ),
            owed=tuple(cast(list[str], foreground["owed"])),
            holds={
                HoldId(cast(str, hold["hold_id"])): (
                    cast(str, hold["kind"]),
                    cast(int, hold["ttl_ms"]),
                )
                for hold in holds
            },
        )

    @staticmethod
    def _read_after_its_death(worker: _Worker, frame: Frame) -> None:
        """T14 ended this incarnation's stream; what it said before it died stays unsaid."""
        emit_event(
            DISPATCH_EVENT,
            component="voice",
            operation="ingress",
            outcome="stale",
            artifact=cast(str, frame.header["type"]),
            index=int(worker.index),
            incarnation=worker.incarnation,
        )

    @staticmethod
    def _replayed_again(frame: Frame) -> None:
        """An obligation main applied when it first came, sent again (LD21)."""
        emit_event(
            DISPATCH_EVENT,
            component="voice",
            operation="replay",
            outcome="duplicate",
            artifact=cast(str, frame.header["type"]),
            count=cast(list[int], frame.header["event_id"])[1],
        )

    def _reply(self, worker: _Worker, frame: Frame) -> None:
        """A command's answer as it is read, however late (`on_reply`, §3)."""
        kind = frame.header["type"]
        body = _body(frame)
        if kind == "snapshot":
            self._adopt_snapshot(worker, frame)
        elif kind == "answer":
            self._answered(frame)
        elif kind == "committed":
            self._note_commit_round_trip(_slot_of(body))
            self._committed(_slot_of(body), cast(int, body["v"]))
        elif kind == "retired":
            self._retired(_slot_of(body))
        elif kind in ("stale", "slot_state"):
            self._adopt(frame)
        elif kind == "error" and "slot" in body:
            self._offer_refused(frame)

    def _answered(self, frame: Frame) -> None:
        body = _body(frame)
        slot = _slot_of(body)
        self._perform(
            self._state.answered(
                slot, PcId(cast(str, body["pc_id"])), cast(int, body["v"])
            )
        )
        self._arm(slot, _PENDING_BACKSTOP_S, self._reap_pending)
        in_flight = self._offers.pop(slot, None)
        if in_flight is not None and not in_flight.answered.done():
            in_flight.answered.set_result(frame)

    def _offer_refused(self, frame: Frame) -> None:
        """The slot is over whether or not anyone still waits on the offer (R21).

        A refused candidate names its slot too: only an offer goes before its answer.
        """
        slot_id = _slot_of(_body(frame))
        slot = self._state.slot(slot_id)
        if slot is None or slot.pc_id is None:
            self._retired(slot_id)
            self._refuse_offer(slot_id, _refused_by_worker(frame))

    def _note_commit_round_trip(self, slot: SlotId) -> None:
        """`built` to `committed`: all of it inside AC-12's `dc_open→listening` budget."""
        built_at = self._built_at.pop(slot, None)
        elapsed = None if built_at is None else app_clock.measure(built_at)
        if elapsed is None:
            return
        state = self._state.slot(slot)
        emit_event(
            "voice.peer_promotion",
            component="voice",
            operation="commit_round_trip",
            outcome="success",
            duration_ms=round(elapsed * 1000, 3),
            pc_id=None if state is None else state.pc_id,
        )

    def _adopt(self, frame: Frame) -> None:
        """§3: main adopts what a worker reports of a slot (R13)."""
        body = _body(frame)
        slot = _slot_of(body)
        state = cast(str, body["state"])
        self._commit_reported(slot, state, cast(int, body["v"]))
        if state == "RETIRED":
            self._offer_refused(frame)
            self._retired(slot)
        elif state == "DEPARTING":
            self._state.departure_started(slot, cast(int, body["v"]))

    def _committed(self, slot_id: SlotId, v: int) -> None:
        """T5b or T5d, and with either the end of whatever was closing that session
        (LD16): a commit that only departs reopened the session all the same."""
        self._perform(self._state.committed(slot_id, v))
        slot = self._state.slot(slot_id)
        if slot is None or not slot.session:
            return
        departs = slot.deferred_owner_left and slot.state is SlotState.DEPARTING
        if slot.state is SlotState.LIVE or departs:
            self._closings.committed(slot.account, slot.session)
            bound = self._bound.get((slot.account, slot.session))
            if bound is not None:
                # Taken over: the next end starts its own window.
                bound.ended_at = None
                bound.ended_by_death = False
        if slot.state is SlotState.LIVE:
            # One authority: work no recovery job has started on is this one's now.
            self._recoveries.committed(slot.account, slot.session)

    def _retired(self, slot_id: SlotId) -> None:
        slot = self._state.slot(slot_id)
        self._disarm(slot_id)
        self._perform(self._state.retired(slot_id, now=self._clock()))
        self._ledger.ended(str(slot_id))
        if self._recoveries.is_job(slot_id):
            self._recoveries.job_ended(slot_id, died=False)
        if slot is not None:
            self._session_ended(slot)

    def _session_ended(self, slot: Slot) -> None:
        """A session's last slot starts its grace: a resume may still name it.

        A conversation asked for its closing before this (`finalize_request`). An
        attempt has nobody to ask for it: §6.3's re-arming, whatever ended it and
        whether or not it built, since a build beside it, now gone, may have reopened
        the session (R26). A slot T14 took cannot ask either, and owes the closing
        whatever is left beside it: a departure there may have asked already, and a
        commit since taken that ask with it (R26). Whatever ended it, what the session
        holds now is read: the store, not this slot's word, says what is owed (C3).
        """
        session = slot.session
        if session is None:
            return
        if slot.state is SlotState.DEAD:
            self._closings.worker_died(slot, session)
        if self._state.session_slots(slot.account, session):
            return
        bound = self._bound.get((slot.account, session))
        if bound is not None and self._past_grace(bound):
            # Its lifetime is over: a reservation that never bound does not re-arm it.
            del self._bound[slot.account, session]
        elif bound is not None and not bound.ended_by_death:
            bound.ended_at = self._clock()
            bound.ended_by_death = slot.state is SlotState.DEAD
        if slot.state in _ENDS_AN_ATTEMPT:
            self._closings.attempt_ended(slot, session)
        self._recoveries.vacated(slot.account, session)

    def _event(self, worker: _Worker, frame: Frame) -> None:
        """A worker's event, in `seq` order (`on_event`)."""
        kind = cast(str, frame.header["type"])
        body = _body(frame)
        if kind == "peer_connected":
            self._perform(
                self._state.peer_connected(_slot_of(body), cast(int, body["v"]))
            )
        elif kind == "built":
            effects = self._state.built(
                _slot_of(body),
                g=cast(int, body["g"]),
                v=cast(int, body["v"]),
                lease_g=self._leases.mint(),
            )
            # Only a build that goes on to commit has a round trip: a replay main has
            # moved past (R28) commits nothing and leaves no clock behind.
            if any(isinstance(effect, Commit) for effect in effects):
                self._built_at[_slot_of(body)] = app_clock.now()
            self._perform(effects)
        elif kind == "promote_failed":
            self._built_at.pop(_slot_of(body), None)
            self._disarm(_slot_of(body))
            self._perform(
                self._state.promote_failed(_slot_of(body), g=cast(int, body["g"]))
            )
        elif kind == "session_bound":
            self._session_bound(frame, body)
        elif kind == "answer_landed":
            self._landed(frame, body)
        elif kind == "answer_shown":
            self._ledger.shown(
                cast(str, body["landing_id"]), by=cast(str, body["slot"])
            )
        elif kind == "departure_started":
            self._departure_started(body)
        elif kind == "departure_complete":
            self._departure_complete(body)
        elif kind == "peer_terminal":
            self._reported_quiet(body)
        elif kind == "owner_left_applied":
            self._owner_left_applied(body)
        elif kind == "pipeline_ended":
            self._retired(_slot_of(body))
        elif kind == "intake_foreign":
            self._wake_owner(frame, body)
        elif kind == "intake_dispatched":
            slot_id = _slot_of(body)
            turns = tuple(cast("list[str]", body["turn_ids"]))
            self._state.intake_dispatched(slot_id, turns)
            slot = self._state.slot(slot_id)
            if (
                slot is not None and slot.pc_id is not None and slot.session == body["session_id"]
                and slot.worker == worker.index and slot.incarnation == worker.incarnation
            ):
                emit_event(
                    "voice.intake_claimed", component="voice", operation="dispatch",
                    outcome="claimed", session_id=slot.session, pc_id=slot.pc_id,
                    turn_ids=turns, index=worker.index, incarnation=worker.incarnation,
                )
        elif kind in _FOREGROUND:
            self._foreground(worker, frame, body)
        elif kind == "admission_request":
            self._arbiter.admission_requested(
                JobId(cast(str, body["job_id"])),
                cast(str, body["kind"]),
                by=self._arbitration_key(worker, frame, body),
            )
        elif kind == "admission_release":
            self._arbiter.admission_released(
                JobId(cast(str, body["job_id"])),
                by=self._arbitration_key(worker, frame, body),
            )
        elif kind == "finalize_request":
            self._arbiter.conversation_ended(self._arbitration_key(worker, frame, body))
            self._closings.requested(
                AccountId(cast(str, frame.header["account_id"])),
                SessionId(cast(str, body["session_id"])),
                self._requester(worker, frame, body),
            )
        elif kind == "finalize_done":
            self._closings.finished(
                AccountId(cast(str, frame.header["account_id"])),
                SessionId(cast(str, body["session_id"])),
                cast(str, body["outcome"]),
                self._requester(worker, frame, body),
            )

    def _arbitration_key(
        self, worker: _Worker, frame: Frame, body: Mapping[str, object]
    ) -> ArbitrationKey:
        """LD22's key: what main knows of the slot, which may be over by now."""
        slot_id = _slot_of(body)
        slot = self._state.slot(slot_id)
        return ArbitrationKey(
            account=AccountId(cast(str, frame.header["account_id"])),
            session=None if slot is None else slot.session,
            slot=slot_id,
            generation=None if slot is None else slot.g,
            incarnation=worker.incarnation,
        )

    def _foreground(
        self, worker: _Worker, frame: Frame, body: Mapping[str, object]
    ) -> None:
        """A slot `DispatchState` has lost has no foreground left to report."""
        if self._state.slot(_slot_of(body)) is None:
            return
        key = self._arbitration_key(worker, frame, body)
        kind = frame.header["type"]
        if kind == "activity":
            self._arbiter.activity(
                key, cast(str, body["kind"]), cast("str | None", body.get("turn_id"))
            )
        elif kind == "hold_acquire":
            self._arbiter.hold_acquired(
                key,
                HoldId(cast(str, body["hold_id"])),
                kind=cast(str, body["kind"]),
                ttl_ms=cast(int, body["ttl_ms"]),
            )
        else:
            self._arbiter.hold_released(key, HoldId(cast(str, body["hold_id"])))

    @staticmethod
    def _requester(
        worker: _Worker, frame: Frame, body: Mapping[str, object]
    ) -> SlotAddress:
        """The slot this came from, over by now as it may well be."""
        return SlotAddress(
            AccountId(cast(str, frame.header["account_id"])),
            worker.index,
            worker.incarnation,
            _slot_of(body),
        )

    def _session_bound(self, frame: Frame, body: Mapping[str, object]) -> None:
        with self.hosting_lock():
            self._bind_session(AccountId(cast(str, frame.header["account_id"])), body)

    def _bind_session(self, account: AccountId, body: Mapping[str, object]) -> None:
        session = SessionId(cast(str, body["session_id"]))
        self._state.session_bound(_slot_of(body), session)
        key = (account, session)
        bound = self._bound.get(key)
        if bound is None or self._past_grace(bound):
            # Past its grace the id is a new conversation's: nothing carries over.
            self._bound.pop(key, None)
            self._bound[key] = _BoundSession(
                persona=cast("str | None", body["persona"]),
                persisted=cast(bool, body["persisted"]),
            )
            if len(self._bound) > _BOUND_SESSIONS_KEPT:
                self._bound.popitem(last=False)
            return
        if not body["persisted"]:
            # The worker found no row: an adoption of the id, which replaces what
            # an earlier, since discarded row left here. A later persistence report
            # only sets the bit.
            bound.persona = cast("str | None", body["persona"])
            bound.persisted = False
        else:
            bound.persisted = True
        # A death's window holds until a reconnect commits: one that binds and fails
        # took nothing over (review-613a662 #6).
        if not bound.ended_by_death:
            bound.ended_at = None

    def _landed(self, frame: Frame, body: Mapping[str, object]) -> None:
        """§5.4: who attends the session decides, and each page that acks is shown it."""
        landing = Landing(
            slot=cast(str, body["slot"]),
            sequence=cast(int, body["sequence"]),
            session_id=cast(str, body["session_id"]),
            assistant_turn_ids=tuple(cast("list[int]", body["assistant_turn_ids"])),
            turn_ids=tuple(cast("list[str]", body["client_turn_ids"])),
            minted_id=cast(str, body["landing_id"]),
            provisional=cast(bool, body.get("provisional", False)),
        )
        self._state.turns_answered(_slot_of(body), landing.turn_ids)
        self._land(
            AccountId(cast(str, frame.header["account_id"])),
            landing,
            age_s=cast(int, body.get("presentation_age_ms", 0)) / 1000,
        )

    def _published_found(self, publication: PushEligibleReply) -> None:
        """Main found an answer whole in the store (C3 R4 §1): landed as a report's
        would be, keyed by its stored assistant turn, with the age the store gave it.
        Only this boot's are read, so its account is the deployment's."""
        account = AccountId(DEFAULT_ACCOUNT_ID)
        route = (
            None
            if publication.publisher is None
            else self._state.route(account, PcId(publication.publisher))
        )
        publisher_slot = PUBLICATION_SCAN_SLOT if route is None else str(route.slot)
        landing = Landing(
            slot=publisher_slot,
            sequence=publication.assistant_turn_id,
            session_id=publication.session_id,
            assistant_turn_ids=(publication.assistant_turn_id,),
            turn_ids=publication.client_turn_ids,
            minted_id=f"{PUBLICATION_SCAN_SLOT}:{publication.assistant_turn_id}",
        )
        eligible_at = datetime.fromisoformat(publication.eligible_at)
        age_s = (datetime.now(UTC) - eligible_at).total_seconds()
        self._land(account, landing, age_s=age_s)

    def _land(
        self, account: AccountId, landing: Landing, *, age_s: float = 0.0
    ) -> None:
        """Who attends the session decides, and each page that acks is shown it."""
        landing = replace(landing, account_id=account)
        attending = self._state.attending(account, SessionId(landing.session_id))
        showing = tuple(slot for slot in attending if slot.shows_ack)
        attendance = Attendance(
            legacy=tuple(str(slot.id) for slot in attending if not slot.shows_ack),
            showing=tuple(str(slot.id) for slot in showing),
        )
        if self._ledger.land(
            landing,
            attendance,
            age_s=age_s,
            show_returning_owner=partial(self._show_returning_owner, account),
        ):
            for slot in showing:
                self._show(slot, landing)

    def _show_returning_owner(
        self, account: AccountId, landing: Landing, already_shown: frozenset[str]
    ) -> str | None:
        owner = self._state.session_owner(account, SessionId(landing.session_id))
        slot = None if owner is None else self._state.slot(owner)
        if (
            slot is not None
            and slot.state is SlotState.LIVE
            and not slot.page_left
            and slot.shows_ack
            and str(slot.id) not in already_shown
            and self._show(slot, landing)
        ):
            return str(slot.id)
        return None

    def _show(self, slot: Slot, landing: Landing) -> bool:
        """`show`: one that never arrives is never acked, so the deadline pushes.

        `cross_slot` when another conversation of the session made the landing: that
        page never streamed it, and acks it only once perceivable (R34 c).
        """
        worker = self._attached(slot.address)
        if worker is None or slot.pc_id is None:
            return False
        worker.control.submit(
            Intent(
                "show",
                slot.account,
                {
                    "slot": str(slot.id),
                    "expect_v": slot.v,
                    "landing_id": landing.landing_id,
                    "session_id": landing.session_id,
                    "client_turn_ids": list(landing.turn_ids),
                    "assistant_turn_ids": list(landing.assistant_turn_ids),
                    "cross_slot": landing.slot != str(slot.id),
                },
            )
        )
        return True

    def _departure_started(self, body: Mapping[str, object]) -> None:
        """R3: `departing`, now that the conversation can say whether it is quiet."""
        slot = _slot_of(body)
        self._disarm(slot)
        self._departing.add(slot)
        self._ledger.departing(cast(str, body["slot"]), quiet=cast(bool, body["quiet"]))
        self._state.departure_started(slot, cast(int, body["v"]))

    def _departure_complete(self, body: Mapping[str, object]) -> None:
        """R3, T13."""
        slot = _slot_of(body)
        if slot in self._departing:
            self._departing.discard(slot)
            self._ledger.departed(cast(str, body["slot"]))
        self._retired(slot)

    def _reported_quiet(self, body: Mapping[str, object]) -> None:
        """R3: no departure to wait out, so `departing` and `departed` in one."""
        slot = _slot_of(body)
        if slot not in self._departing:
            wire = cast(str, body["slot"])
            self._ledger.departing(wire, quiet=cast(bool, body["quiet"]))
            self._ledger.departed(wire)

    def _owner_left_applied(self, body: Mapping[str, object]) -> None:
        slot = _slot_of(body)
        outcome = body["outcome"]
        if outcome == "soft":
            self._state.owner_left_softly(slot, cast(int, body["v"]))
            self._arm(slot, SOFT_OWNER_LEFT_S, self._soft_timeout)
        elif outcome == "stopped":
            self._reported_quiet(body)
        if outcome in _AWAITS_AN_ANSWER:
            # The worker's word with no departure in it: answers are still owed.
            self._ledger.reported(cast(str, body["slot"]), quiet=False)

    def _wake_owner(self, frame: Frame, body: Mapping[str, object]) -> None:
        """A resent turn was admitted beside its session: its owner answers it (spec:424)."""
        self.wake_intake_owner(
            SessionId(cast(str, body["owner_session_id"])),
            AccountId(cast(str, frame.header["account_id"])),
        )

    def wake_intake_owner(
        self, session: SessionId, account: AccountId | None = None
    ) -> None:
        """Work accepted for `session` is taken up by its owner, else by a recovery job."""
        account = AccountId(DEFAULT_ACCOUNT_ID) if account is None else account
        owner = self._state.session_owner(account, session)
        slots = self._state.session_slots(account, session)
        if not slots:
            # Nobody hosts it: its work is a recovery job's (C3 Part 5).
            self._request_recovery(account, session)
            return
        targets = [slot for slot in slots if slot.id == owner] or list(slots)
        for slot in targets:
            worker = self._attached(slot.address)
            if worker is not None and slot.pc_id is not None:
                worker.control.submit(
                    Intent(
                        "wake_intake",
                        account,
                        {"slot": str(slot.id), "expect_v": slot.v},
                    )
                )

    def _swept(self, session: SessionId, work: RecoveryPlacement | None) -> None:
        """Place discoverable work; only a fenced phase may bypass an incumbent."""
        account = AccountId(DEFAULT_ACCOUNT_ID)
        if (str(account), str(session)) in self._external_resident_sessions:
            return
        if any(
            slot.state in _ATTEMPTS
            for slot in self._state.session_slots(account, session)
        ):
            return
        self._closings.work_admitted(account, session)
        self._recoveries.observed(account, session, work)

    def _request_recovery(
        self, account: AccountId, session: SessionId,
    ) -> None:
        """Work in a session nobody hosts: its closing, if under way, gives way first."""
        self._closings.work_admitted(account, session)
        self._recoveries.requested(account, session)

    def _in_background(self, work: Coroutine[object, object, None], name: str) -> None:
        task = asyncio.create_task(work, name=f"voice-dispatch-{name}")
        self._background.add(task)
        task.add_done_callback(self._background.discard)


def _owner_left_outcome(standing: PageStanding, *, reached: bool) -> str:
    """`voice.owner_left`'s outcome in main: whom a page's leaving reached (§5.2)."""
    if standing is PageStanding.UNKNOWN:
        return "unknown_page"
    if not reached:
        return "explicit_signal_no_peer"
    return "page_resolved" if standing is PageStanding.KNOWN else "account_resolved"


def _refusal(reason: Refusal) -> Exception:
    """T1's refusal as the gateway's own failures (§4)."""
    if reason is Refusal.WARMING:
        return VoiceWarming("No conversation worker is warm yet")
    if reason is Refusal.FULL:
        return VoiceFull("Every conversation place is taken")
    if reason is Refusal.SHUTTING_DOWN:
        return VoiceUnavailable("Voice runtime is shutting down")
    if reason is Refusal.STALE_ATTEMPT:
        return ConnectionConflict("Offer belongs to an older connection attempt")
    return ConnectionConflict("WebRTC connection is closing or closed")


def _answer_from(frame: Frame) -> WebRTCAnswer:
    body = _body(frame)
    return WebRTCAnswer(
        sdp=cast(str, body["sdp"]),
        type="answer",
        pc_id=cast(str, body["pc_id"]),
    )


def _refused_by_worker(frame: Frame) -> Exception:
    """What a worker said instead of an answer, as the route's failures."""
    kind = _body(frame).get("kind")
    if kind == "conflict":
        return ConnectionConflict("WebRTC offer conflicts with the active connection")
    if kind == "invalid":
        return InvalidOffer("The offer could not be negotiated")
    return VoiceUnavailable("Voice signaling request failed")
