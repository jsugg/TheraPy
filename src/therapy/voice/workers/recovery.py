"""Main's authority over a session's accepted work once whoever held it has ended (C3).

A conversation that ends leaves the turns it accepted in the store, under the claims
it took. One whose process died (T14) never gives them back, and one that ended
beside a live conversation of its session leaves its turns to that one (§5.5). Main
owes each such session two things, in order: the ended claimant's claims back in the
store, then someone to take the work up. This is that debt, kept per account and
session until it is paid.

The store decides what is owed: accepted voice work a claimer could take up now,
unclaimed or under a claim that expired (`owes_work`, the question a recovery job's
end asks too). Events say when to ask: a claimant's end, a session's last slot
ending, a request, a commit. None of them pays the debt; only a read taken after the
last of them that finds nothing owed does. A sweep of the store backs the events up
(`OwedWorkSweep`), so a lost one costs a sweep's cadence, not the answer.

- **Claims back** (Part 4): released by claimant prefix, off the loop, again after a
  pause that doubles to a cap for as long as the store refuses; nothing waits out a
  claim's lease (`VOICE_INTAKE_CLAIM_LEASE_S`, 60 s). Only an ended claimant's claims
  are ever released, so a living conversation's stay its own. A job's end owes them
  too, died or not: its own teardown's release may have failed (review-613a662 #3).
- **Someone to take it up**: the session's live conversation if it has one, woken to
  claim it now and read again until it has. Otherwise a recovery job (Part 5): a
  logical claimant run by a warm worker, with no peer and no lane, that finishes the
  work unattended and lands it for main to push. A job that ends with work still owed
  is started again after a backoff; one that keeps ending with nothing taken up is
  started ever more slowly, never dropped.

One authority: a reconnect that commits takes the work a queued job would have, and a
running job is never revoked (R34); the store's claim fences keep the two apart.
While a session is owed here its closing is owed too, never started (LD20).
Confined to main's event loop, as the slots it decides on are (R11).
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from collections.abc import Callable, Collection, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import islice
from typing import Final, Protocol

from therapy.memory.store import PushEligibleReply, RecoveryPlacement
from therapy.observability.logging import emit_event
from therapy.observability.model import WorkloadClass
from therapy.observability.telemetry import run_in_thread
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.workers.dispatch_state import (
    AccountId,
    PcId,
    SessionId,
    SlotAddress,
    SlotId,
)

#: One session's recovery in main's own log; never what was said.
RECOVERY_EVENT: Final = "voice.recovery"
type ReleaseClaims = Callable[[str], tuple[str, ...]]
#: The same two, in an invited account's own store; blocking.
type MemberReleaseClaims = Callable[[AccountId, str], tuple[str, ...]]
type MemberOwesWork = Callable[[AccountId, str], Collection[str] | RecoveryPlacement]
#: A refused release, or a refused read of what is owed, is tried again this soon,
#: then twice as late each time, up to the cap. A live conversation woken to claim
#: the work is read after again on the same schedule.
_RETRY_FIRST_S: Final = 0.1
_RETRY_MAX_S: Final = 5.0
#: A job that died or left work owed is started again after this, doubling, capped:
#: a worker that dies on the work is not handed it again at once.
_RESTART_FIRST_S: Final = 1.0
_RESTART_MAX_S: Final = 30.0
#: Jobs one session's work is given in a row with nothing of it taken up. Past that,
#: each further job is an ERROR and waits `_STALLED_RESTART_S`: a turn that kills
#: every worker it reaches costs at most one worker per pool warm-up (40-54 s
#: measured, test-harness "Warmth"), and is still never left unanswered.
_JOBS_PER_SESSION: Final = 5
_STALLED_RESTART_S: Final = 60.0
#: Sessions owed at once; past it the oldest debt with nothing under way is let go
#: (`_let_one_go`). That loses no work: it stays in the store, where the sweep finds
#: what this boot accepted, and a page's return what an earlier boot did.
_SESSIONS_KEPT: Final = 64
#: The sweep's cadence: what recovery from a lost event costs at most, the same 1 s
#: that a live conversation's own scheduler poll bounds a lost wake to
#: (`pipeline._run_intake_scheduler`). One indexed read of this boot's intakes.
SWEEP_EVERY_S: Final = 1.0
#: Sessions one sweep reads; the next sweep goes on from the last of them.
_SWEEP_PAGE: Final = 64
#: Answers one publication sweep reads; a full page is followed by the next at once.
_PUBLICATION_PAGE: Final = 64
#: Failed hand-offs retained in memory; durable scanning waits rather than evicting.
_PUBLICATION_RETRY_CAP: Final = 256

type _Key = tuple[AccountId, SessionId]
#: The store's claimable owed work of one session, by turn id; blocking.
type OwesWork = Callable[[str], Collection[str] | RecoveryPlacement]
type ObserveWork = Callable[[Sequence[str]], Mapping[str, RecoveryPlacement]]
#: One page of sessions holding owed work accepted since a moment, and work a
#: claimer could take up now whenever accepted, in id order after a session id;
#: blocking.
type OwingSessions = Callable[[datetime, str | None, int], Sequence[str]]
#: One page of the answers made whole in the store after a cursor; blocking.
type EligiblePublications = Callable[
    [tuple[str, int] | None, int], Sequence[PushEligibleReply]
]


@dataclass(slots=True)
class _PublicationRetry:
    publication: PushEligibleReply
    due_at: float
    pause_s: float


@dataclass(frozen=True, slots=True)
class RecoveryJob:
    """A recovery job as main minted it: its slot, and the claimant it claims under."""

    slot: SlotAddress
    claimant: PcId


class RecoveryWorkers(Protocol):
    """What the authority asks of the dispatcher, which has the slots and the streams."""

    def live_conversation(
        self, account: AccountId, session: SessionId
    ) -> SlotAddress | None:
        """The session's committed conversation, in an incarnation still warm."""
        ...

    def wake(self, to: SlotAddress) -> bool:
        """`wake_intake`; False when nobody can be told."""
        ...

    def start_recovery(
        self, account: AccountId, session: SessionId, *, fenced_epochs: tuple[str, ...] | None = None,
    ) -> RecoveryJob | None:
        """A job in a warm worker, or None while no worker can take one."""
        ...


@dataclass(eq=False, slots=True)
class _Release:
    """One ended claimant whose claims are still owed back to the store."""

    account: AccountId
    claimant: PcId
    worker_died: bool
    pause_s: float = _RETRY_FIRST_S
    task: asyncio.Task[None] | None = None
    timer: asyncio.TimerHandle | None = None


@dataclass(eq=False, slots=True)
class _Recovery:
    """One session's debt, from the first word that its work may want a claimer to a
    read, taken after the last such word, that finds none it could want."""

    account: AccountId
    session: SessionId
    owed: set[PcId] = field(default_factory=set[PcId])
    job: RecoveryJob | None = None
    #: Jobs started since any of the session's work was last taken up.
    jobs: int = 0
    #: The store says work is owed and nobody live took it: a job is wanted.
    wanted: bool = False
    observed: RecoveryPlacement | None = None
    #: Every word about the session counts here, so a read can tell it is stale.
    heard: int = 0
    reading: bool = False
    read_pause_s: float = _RETRY_FIRST_S
    not_before: float = 0.0
    #: What the last read found claimable: anything gone from it since was taken up.
    claimable: frozenset[str] = frozenset()
    #: A read owed later: after a pause for the store, or for a woken conversation.
    timer: asyncio.TimerHandle | None = None


class SessionRecoveries:
    """Every session owed a recovery, each releasing, reading, queued or running."""

    def __init__(
        self,
        *,
        release_claims: ReleaseClaims,
        owes_work: OwesWork,
        workers: RecoveryWorkers,
        changed: Callable[[], None],
        report: Callable[[str, Exception], None],
        member_release_claims: MemberReleaseClaims | None = None,
        member_owes_work: MemberOwesWork | None = None,
    ) -> None:
        self._release_claims = release_claims
        self._owes_work = owes_work
        self._member_release_claims = member_release_claims
        self._member_owes_work = member_owes_work
        self._workers = workers
        self._changed = changed
        self._report = report
        self._recoveries: OrderedDict[_Key, _Recovery] = OrderedDict()
        self._releases: dict[PcId, _Release] = {}
        #: Every running job, kept whatever becomes of its session's debt: its end
        #: owes its claims back regardless.
        self._jobs: dict[SlotId, tuple[_Key, RecoveryJob]] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._wake_timer: asyncio.TimerHandle | None = None
        self._closed = False

    # Queries.

    def holds(self, account: AccountId, session: SessionId) -> bool:
        """The session's accepted work may be owed a claimer: its closing waits (LD20)."""
        return (account, session) in self._recoveries

    @property
    def pending_count(self) -> int:
        """Active recoveries, claim releases, running jobs, and store reads."""
        return (
            len(self._recoveries)
            + len(self._releases)
            + len(self._jobs)
            + len(self._tasks)
        )

    @property
    def pending_sessions(self) -> frozenset[tuple[str, str]]:
        """`(account_id, session_id)` for every active or queued recovery."""
        return frozenset((str(acc), str(sid)) for acc, sid in self._recoveries)

    def is_job(self, slot: SlotId) -> bool:
        return slot in self._jobs

    # What main learns: each is a reason to read the store again, none pays a debt.

    def claimant_ended(
        self, account: AccountId, session: SessionId | None, claimant: PcId | None,
        *, died: bool = False,
    ) -> None:
        """A claimant ended with work that may be its session's: its claims go back,
        then the session's work is placed. With no session, only the claims go back."""
        if self._closed:
            return
        recovery = None if session is None else self._recovery(account, session)
        if claimant is not None:
            if recovery is not None:
                recovery.owed.add(claimant)
            self._owe_release(account, claimant, died=died)
        if recovery is not None:
            self._heard(recovery)

    def requested(self, account: AccountId, session: SessionId) -> None:
        """Work was admitted to a session nobody hosts (a resend into it), or the sweep
        found work a claimer could take up in one."""
        if self._closed:
            return
        self._heard(self._recovery(account, session))

    def observed(
        self, account: AccountId, session: SessionId, work: RecoveryPlacement | None,
    ) -> None:
        """Forward changes in a sweep's work, not repeat observations of one debt."""
        if self._closed:
            return
        recovery = self._recoveries.get((account, session))
        if recovery is not None and recovery.observed == work:
            return
        recovery = self._recovery(account, session)
        recovery.observed = work
        self._heard(recovery)

    def vacated(self, account: AccountId, session: SessionId) -> None:
        """The session's last slot ended, DEAD or RETIRED: what it left is read."""
        self.requested(account, session)

    def committed(self, account: AccountId, session: SessionId) -> None:
        """A conversation took the session: work no job has started on is its now."""
        recovery = self._recoveries.get((account, session))
        if recovery is not None:
            self._heard(recovery)

    def job_ended(self, slot: SlotId, *, died: bool) -> None:
        """A job's slot ended. Died or not, its claims go back before anything else."""
        ended = self._jobs.pop(slot, None)
        if ended is None:
            return
        (account, session), job = ended
        recovery = self._recoveries.get((account, session))
        if recovery is not None and recovery.job is job:
            recovery.job = None
            recovery.not_before = self._now() + _restart_pause(recovery.jobs)
            self._note(
                "job", "died" if died else "ended", recovery, claimant=job.claimant
            )
        self.claimant_ended(account, session, job.claimant, died=died)

    def serve(self) -> None:
        """Re-read each debt eligible for a new placement opportunity."""
        if self._closed:
            return
        now = self._now()
        later: list[float] = []
        for recovery in tuple(self._recoveries.values()):
            if not recovery.wanted or recovery.job is not None or recovery.owed:
                continue
            if now < recovery.not_before:
                later.append(recovery.not_before)
                continue
            self._read_now(recovery)
        self._arm_wake(min(later, default=None))

    def _assign(
        self, recovery: _Recovery, live: SlotAddress | None, epochs: tuple[str, ...],
    ) -> None:
        """Use this read once. A failed capacity probe keeps the debt, not its permission."""
        account, session = recovery.account, recovery.session
        job = (
            self._workers.start_recovery(account, session) if live is None else
            self._workers.start_recovery(account, session, fenced_epochs=epochs)
        )
        if job is None:
            return
        recovery.wanted = False
        recovery.job = job
        recovery.jobs += 1
        self._jobs[job.slot.slot] = ((account, session), job)
        if recovery.jobs > _JOBS_PER_SESSION:
            self._note("job", "stalled", recovery, severity=logging.ERROR)
        self._note("job", "started", recovery, claimant=job.claimant)

    def close(self) -> None:
        """Shutdown: the next boot can recover what remains owed in the store."""
        self._closed = True
        for release in self._releases.values():
            if release.timer is not None:
                release.timer.cancel()
        for recovery in self._recoveries.values():
            self._cancel_timer(recovery)
        for task in self._tasks:
            task.cancel()
        if self._wake_timer is not None:
            self._wake_timer.cancel()
        self._recoveries.clear()
        self._jobs.clear()

    # Internals.

    @staticmethod
    def _now() -> float:
        return asyncio.get_running_loop().time()

    def _recovery(self, account: AccountId, session: SessionId) -> _Recovery:
        key = (account, session)
        recovery = self._recoveries.get(key)
        if recovery is None:
            recovery = _Recovery(account, session)
            self._recoveries[key] = recovery
            if len(self._recoveries) > _SESSIONS_KEPT:
                self._let_one_go(recovery)
            self._changed()
        return recovery

    def _let_one_go(self, newest: _Recovery) -> None:
        """Past `_SESSIONS_KEPT`, the oldest debt with nothing under way goes, never
        `newest`: debts are kept in the order they were opened, and one goes only with
        no running job and no jobs counted. A running job's must stay, or `holds()`
        lets a second job start beside it; one between jobs keeps the count its
        stalled cadence comes from. With none to let go, all are kept: an ERROR."""
        oldest = next(
            (
                recovery
                for recovery in self._recoveries.values()
                if recovery is not newest
                and recovery.job is None
                and recovery.jobs == 0
            ),
            None,
        )
        if oldest is None:
            self._note("queue", "overflow", newest, severity=logging.ERROR)
            return
        self._note("queue", "dropped", oldest, severity=logging.ERROR)
        self._finish(oldest)

    def _current(self, recovery: _Recovery) -> bool:
        return self._recoveries.get((recovery.account, recovery.session)) is recovery

    def _heard(self, recovery: _Recovery) -> None:
        recovery.heard += 1
        self._place(recovery)

    def _owe_release(self, account: AccountId, claimant: PcId, *, died: bool) -> None:
        if claimant in self._releases:
            return
        release = _Release(account, claimant, worker_died=died)
        self._releases[claimant] = release
        self._start_release(release)

    def _start_release(self, release: _Release) -> None:
        release.timer = None
        if self._closed:
            return
        release.task = self._spawn(self._release(release))

    async def _release(self, release: _Release) -> None:
        try:
            affected = await run_in_thread(
                WorkloadClass.REALTIME, self._released, release.account, release.claimant
            )
        except Exception as exc:
            self._report("release_claims", exc)
            emit_event(
                RECOVERY_EVENT,
                severity=logging.WARNING,
                component="voice",
                operation="release",
                outcome="retrying",
                pc_id=release.claimant,
                duration_ms=round(release.pause_s * 1000, 3),
                error_type=type(exc).__name__,
            )
            release.timer = asyncio.get_running_loop().call_later(
                release.pause_s, self._start_release, release
            )
            release.pause_s = min(release.pause_s * 2, _RETRY_MAX_S)
            return
        del self._releases[release.claimant]
        if release.worker_died and affected:
            emit_event(
                RECOVERY_EVENT,
                component="voice",
                operation="death_release",
                outcome="released",
                pc_id=release.claimant,
                turn_ids=affected,
            )
        emit_event(
            RECOVERY_EVENT,
            component="voice",
            operation="release",
            outcome="released",
            pc_id=release.claimant,
        )
        for recovery in tuple(self._recoveries.values()):
            if release.claimant in recovery.owed:
                recovery.owed.discard(release.claimant)
                self._heard(recovery)

    def _released(self, account: AccountId, claimant: PcId) -> tuple[str, ...]:
        """In the claimant's account's store; never the owner's for anyone else."""
        if account == DEFAULT_ACCOUNT_ID:
            return self._release_claims(claimant)
        if self._member_release_claims is None:
            return ()
        return self._member_release_claims(account, claimant)

    def _owed(
        self, account: AccountId, session: SessionId
    ) -> Collection[str] | RecoveryPlacement:
        if account == DEFAULT_ACCOUNT_ID:
            return self._owes_work(session)
        if self._member_owes_work is None:
            return ()
        return self._member_owes_work(account, session)

    def _place(self, recovery: _Recovery) -> None:
        """Who takes the session's work up now: its running job, else its live
        conversation, woken and read after, else whoever the store's answer says."""
        if not self._current(recovery) or recovery.owed:
            return
        self._cancel_timer(recovery)
        if recovery.job is not None:
            # Its end is read; until then it takes whatever is admitted.
            self._workers.wake(recovery.job.slot)
            return
        self._read_now(recovery)

    def _read_now(self, recovery: _Recovery) -> None:
        # One read at a time: one in flight is read again if it turns out stale.
        if not recovery.reading:
            recovery.reading = True
            self._spawn(self._read(recovery))

    def _read_later(self, recovery: _Recovery) -> None:
        self._cancel_timer(recovery)
        pause, recovery.read_pause_s = (
            recovery.read_pause_s,
            min(recovery.read_pause_s * 2, _RETRY_MAX_S),
        )
        recovery.timer = asyncio.get_running_loop().call_later(
            pause, self._read_now, recovery
        )

    async def _read(self, recovery: _Recovery) -> None:
        heard = recovery.heard
        live = self._workers.live_conversation(recovery.account, recovery.session)
        try:
            found = await run_in_thread(
                WorkloadClass.REALTIME, self._owed, recovery.account, recovery.session
            )
        except Exception as exc:
            self._report("owes_work", exc)
            recovery.reading = False
            if self._current(recovery):
                self._read_later(recovery)
            return
        recovery.reading = False
        if not self._current(recovery):
            return
        if (
            recovery.heard != heard or recovery.owed or recovery.job is not None
            or live != self._workers.live_conversation(recovery.account, recovery.session)
        ):
            # Something happened while it read: its answer may predate that.
            self._place(recovery)
            return
        epochs: tuple[str, ...] = ()
        if isinstance(found, RecoveryPlacement):
            claimable = found.turns
            epochs = found.retired_epochs
        else:
            claimable = frozenset(found)
        if recovery.claimable - claimable:
            # Some of the work was taken up since: the jobs count afresh.
            recovery.jobs = 0
            recovery.not_before = 0.0
        recovery.claimable = claimable
        if not claimable:
            self._note("place", "nothing_owed", recovery)
            self._finish(recovery)
            return
        if live is not None:
            if not epochs or len(epochs) != len(claimable):
                self._workers.wake(live)
                self._note("place", "woken", recovery)
            if not epochs:
                recovery.wanted = False
                self._read_later(recovery)
                return
        recovery.read_pause_s = _RETRY_FIRST_S
        if not recovery.wanted:
            recovery.wanted = True
            self._note("place", "queued", recovery)
        if self._now() < recovery.not_before:
            self.serve()
        else:
            self._assign(recovery, live, epochs)

    def _finish(self, recovery: _Recovery) -> None:
        key = (recovery.account, recovery.session)
        if self._recoveries.get(key) is recovery:
            del self._recoveries[key]
            self._cancel_timer(recovery)
            self._changed()

    @staticmethod
    def _cancel_timer(recovery: _Recovery) -> None:
        if recovery.timer is not None:
            recovery.timer.cancel()
            recovery.timer = None

    def _arm_wake(self, at: float | None) -> None:
        if self._wake_timer is not None:
            self._wake_timer.cancel()
            self._wake_timer = None
        if at is not None and not self._closed:
            loop = asyncio.get_running_loop()
            self._wake_timer = loop.call_at(at, self.serve)

    def _spawn(self, work: Coroutine[object, object, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(work, name="voice-recovery")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    @staticmethod
    def _note(
        operation: str,
        outcome: str,
        recovery: _Recovery,
        *,
        claimant: PcId | None = None,
        severity: int = logging.INFO,
    ) -> None:
        emit_event(
            RECOVERY_EVENT,
            severity=severity,
            component="voice",
            operation=operation,
            outcome=outcome,
            session_id=recovery.session,
            pc_id=claimant,
            count=recovery.jobs,
        )


class OwedWorkSweep:
    """Reconcile unfinished work from every boot and discover claimable sessions.

    Every `every_s`, one page of them, off the loop, each handed to `found`; the next
    sweep goes on after the last. A read the store refuses, or a hand-off that
    raises, is reported, and the sweep goes on.
    """

    def __init__(
        self,
        *,
        owing_sessions: OwingSessions,
        accepted_since: datetime,
        every_s: float,
        found: Callable[[SessionId, RecoveryPlacement | None], None],
        report: Callable[[str, Exception], None],
        observe_work: ObserveWork | None = None,
    ) -> None:
        if every_s <= 0:
            raise ValueError("every_s must be positive")
        self._owing_sessions = owing_sessions
        self._accepted_since = accepted_since
        self._every_s = every_s
        self._found = found
        self._observe_work = observe_work
        self._report = report
        self._after: str | None = None
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    def start(self) -> None:
        """On main's loop, once: a repeat is harmless."""
        if self._task is None and not self._closed:
            self._task = asyncio.create_task(self._sweep(), name="voice-recovery-sweep")

    def pause(self) -> None:
        """Stop polling without closing permanently so `resume()` can restart."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()

    def resume(self) -> None:
        if not self._closed and self._task is None:
            self.start()

    def close(self) -> None:
        self._closed = True
        if self._task is not None:
            self._task.cancel()

    async def _sweep(self) -> None:
        while True:
            await asyncio.sleep(self._every_s)
            try:
                page, observed = await run_in_thread(
                    WorkloadClass.REALTIME,
                    self._read_page,
                )
            except Exception as exc:
                self._report("owing_sessions", exc)
                continue
            self._after = page[-1] if len(page) == _SWEEP_PAGE else None
            for session in page:
                try:
                    self._found(SessionId(session), observed.get(session))
                except Exception as exc:
                    self._report("found", exc)

    def _read_page(self) -> tuple[Sequence[str], Mapping[str, RecoveryPlacement]]:
        page = self._owing_sessions(self._accepted_since, self._after, _SWEEP_PAGE)
        observed: Mapping[str, RecoveryPlacement] = (
            {} if self._observe_work is None else self._observe_work(page)
        )
        return page, observed


class PublicationSweep:
    """Main finds the answers its conversations made whole in the store (C3 R4 §1),
    whether or not a report of one ever reaches it, and hands each to the existing
    attendance and push path, which keys it by its stored assistant turn.

    One bounded page at a time, read off the loop. A full page is followed by the next
    at once; otherwise the next read waits `every_s`, at most 1 s, so an answer made
    whole is found within it and well inside AC-8's 30 s. The cursor only advances, from
    `after` (this main's start: work published before it is today's boot behaviour,
    a C3 non-goal), so nothing is found twice by the scan and a repeat renews nothing;
    a report racing the scan is resolved by the ledger. A failed read costs one pass.
    Below the fixed retry capacity, a failed hand-off advances the scan and retries
    independently with capped backoff. At capacity, the cursor waits before the first
    failure it cannot retain; draining retries then rediscovers that row and its suffix.
    """

    def __init__(
        self,
        *,
        publications: EligiblePublications,
        every_s: float,
        found: Callable[[PushEligibleReply], None],
        report: Callable[[str, Exception], None],
        after: tuple[str, int] | None = None,
        page_size: int = _PUBLICATION_PAGE,
    ) -> None:
        if not 0 < every_s <= 1.0:
            raise ValueError("every_s must be in (0, 1]")
        if not 1 <= page_size <= 256:
            raise ValueError("page_size must be between 1 and 256")
        self._publications = publications
        self._every_s = every_s
        self._found = found
        self._report = report
        self._page_size = page_size
        self._after = after
        self._retries: dict[tuple[str, int], _PublicationRetry] = {}
        self._deferred: dict[tuple[str, int], PushEligibleReply] = {}
        self._defer_predicate: Callable[[PushEligibleReply], bool] | None = None
        self._retry_cap_report_at = 0.0
        self._retry_cap_pause_s = _RETRY_FIRST_S
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def cursor(self) -> tuple[str, int] | None:
        return self._after

    def set_cursor(self, after: tuple[str, int] | None) -> None:
        self._after = after

    def set_defer_predicate(
        self, predicate: Callable[[PushEligibleReply], bool] | None
    ) -> None:
        """Park matching publications in `_deferred` instead of dropping them."""
        self._defer_predicate = predicate

    def start(self) -> None:
        """Start on main's loop once; repeats are harmless."""
        if self._task is None and not self._closed:
            self._task = asyncio.create_task(
                self._sweep(), name="voice-publication-sweep"
            )

    def pause(self) -> None:
        """Pause discovery without closing permanently so `resume()` can restart."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()

    def resume(self) -> None:
        if not self._closed and self._task is None:
            self.start()

    def close(self) -> None:
        """Stop discovery; what the ledger holds already is the ledger's."""
        self._closed = True
        if self._task is not None:
            self._task.cancel()

    async def _sweep(self) -> None:
        full = False
        while True:
            if not full:
                await asyncio.sleep(self._every_s)
            full = False
            now = asyncio.get_running_loop().time()
            defer = self._defer_predicate
            for cursor, pending in tuple(self._deferred.items()):
                if defer is not None and defer(pending):
                    continue
                del self._deferred[cursor]
                try:
                    self._found(pending)
                except Exception as exc:
                    self._report("found", exc)
                    self._retries.setdefault(
                        cursor,
                        _PublicationRetry(
                            publication=pending,
                            due_at=now + _RETRY_FIRST_S,
                            pause_s=_RETRY_FIRST_S,
                        ),
                    )
            for cursor, retry in tuple(
                islice(self._retries.items(), _PUBLICATION_RETRY_CAP)
            ):
                if retry.due_at > now:
                    continue
                if defer is not None and defer(retry.publication):
                    continue
                try:
                    self._found(retry.publication)
                except Exception as exc:
                    self._report("found", exc)
                    retry.pause_s = min(retry.pause_s * 2.0, _RETRY_MAX_S)
                    retry.due_at = now + retry.pause_s
                else:
                    del self._retries[cursor]
            if len(self._retries) < _PUBLICATION_RETRY_CAP:
                self._retry_cap_report_at = 0.0
                self._retry_cap_pause_s = _RETRY_FIRST_S
            try:
                page = await run_in_thread(
                    WorkloadClass.REALTIME,
                    self._publications,
                    self._after,
                    self._page_size,
                )
            except Exception as exc:
                self._report("publications", exc)
                continue
            if page:
                full = len(page) >= self._page_size
            for publication in page:
                if defer is not None and defer(publication):
                    if len(self._deferred) < _PUBLICATION_RETRY_CAP:
                        self._deferred[publication.cursor] = publication
                        self._after = publication.cursor
                        continue
                    full = False
                    break
                try:
                    self._found(publication)
                except Exception as exc:
                    self._report("found", exc)
                    if (
                        publication.cursor not in self._retries
                        and len(self._retries) >= _PUBLICATION_RETRY_CAP
                    ):
                        if now >= self._retry_cap_report_at:
                            self._report(
                                "publication_retry_capacity",
                                RuntimeError(
                                    "publication retry capacity reached; scan paused"
                                ),
                            )
                            self._retry_cap_report_at = now + self._retry_cap_pause_s
                            self._retry_cap_pause_s = min(
                                self._retry_cap_pause_s * 2.0, _RETRY_MAX_S
                            )
                        full = False
                        break
                    self._retries.setdefault(
                        publication.cursor,
                        _PublicationRetry(
                            publication=publication,
                            due_at=asyncio.get_running_loop().time()
                            + _RETRY_FIRST_S,
                            pause_s=_RETRY_FIRST_S,
                        ),
                    )
                self._after = publication.cursor


def _restart_pause(jobs: int) -> float:
    """How long after a job's end the next may start, given the jobs started since
    any of the session's work was last taken up."""
    if jobs >= _JOBS_PER_SESSION:
        return _STALLED_RESTART_S
    return min(_RESTART_FIRST_S * 2 ** max(jobs - 1, 0), _RESTART_MAX_S)
