"""Main's finalizer schedule: when a session closes, and who closes it (C2 §6.3).

A conversation ending asks (`finalize_request`) and main arms the grace timer. A
resume's T1 leaves the timer, and its commit ends it, or revokes a finalizer already
running, wherever that runs. So nothing about a session's closing depends on which
worker the next conversation lands in (LD11, LD16).

Past the grace, with nothing of the session non-terminal (LD20) and none of its
accepted work still owed a claimer (C3 Part 4), `finalize_start` goes to the worker
that asked, under the lease read from the store at that moment
(R17). A worker that has gone leaves the session to main, as catch-up does. A row
that same read finds closed is owed nothing, as manual finalize and catch-up hold.

A closing is a record here from the request to `finalize_done`, and that record is
§6.5's "finalizing": restore, delete and manual finalize read it (LD15). One asked for
while another conversation holds the session is owed instead, outside the record, and
is asked for when nothing else holds it: the slot that asked cannot ask twice, and the
holder may die before its own end asks (R26). Confined to main's event loop, as the
slots it is decided on are (R11).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Protocol

from therapy.memory.finalizer import FINALIZE_LEASE_REVOKED
from therapy.memory.lease import SessionStanding
from therapy.observability.logging import emit_event
from therapy.observability.model import WorkloadClass
from therapy.observability.telemetry import run_in_thread
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    SessionId,
    Slot,
    SlotAddress,
    SlotState,
    WorkerIndex,
)

#: One closing's life in main's own log; never the session's content.
CLOSING_EVENT: Final = "voice.session_closing"
_HELD_BY_A_CONVERSATION: Final = frozenset({SlotState.LIVE, SlotState.SOFT_LEFT})

type _Key = tuple[AccountId, SessionId]


class FinalizerHome(Protocol):
    """What the schedule needs of main's own process (`finalizer.FinalizesHere`)."""

    def session_standing(self, session_id: str) -> SessionStanding:
        """The store's lease now (R17), and whether the row is open; blocking."""
        ...

    def start(self, session_id: str, done: Callable[[], None]) -> None:
        """Finalize here, as catch-up does, and call `done` when that is over."""
        ...

    def cancel(self, session_id: str) -> bool:
        """Stop this process's finalization of the session, if it has one."""
        ...


#: An invited account's `FinalizerHome`, over its own store; blocking.
type MemberFinalizer = Callable[[AccountId], FinalizerHome]


class ClosingWorkers(Protocol):
    """What the schedule asks of the dispatcher, which has the slots and the streams."""

    def session_slots(
        self, account: AccountId, session: SessionId
    ) -> tuple[Slot, ...]: ...

    def finalize_start(
        self, to: SlotAddress, session: SessionId, lease_g: int
    ) -> bool: ...

    def finalize_revoke(self, to: SlotAddress, session: SessionId) -> None: ...

    def recovering(self, account: AccountId, session: SessionId) -> bool:
        """Accepted work of the session is still owed a claimer (C3 Part 4)."""
        ...


@dataclass(eq=False, slots=True)
class _Closing:
    """One session owed its closing, from the ask to the finalizer's end."""

    account: AccountId
    session: SessionId
    #: Where `finalize_start` goes: the worker that asked, if it still lives.
    requester: SlotAddress | None
    timer: asyncio.TimerHandle | None = None
    #: The worker running it; None until it starts, and while main does.
    runner: SlotAddress | None = None
    #: Past the timer: the lease read or the finalizer is under way.
    started: bool = False
    #: Asked for again meanwhile: the session reopened behind what is running.
    again: bool = False
    ended_by_death: bool = False


class SessionClosings:
    """Every session's closing, each armed, started or ending (§6.3, §6.5)."""

    def __init__(
        self,
        *,
        grace_s: float,
        home: FinalizerHome,
        workers: ClosingWorkers,
        report: Callable[[str, Exception], None],
        member_home: MemberFinalizer | None = None,
    ) -> None:
        self._grace_s = grace_s
        self._home = home
        self._member_home = member_home
        self._workers = workers
        self._report = report
        self._closings: dict[_Key, _Closing] = {}
        #: Asked for while another conversation held the session: who asked (R26).
        self._owed: dict[_Key, SlotAddress | None] = {}
        self._reads: set[asyncio.Task[None]] = set()
        self._closed = False
        #: Accounts switched off: none of their sessions is closed here again.
        self._off: set[AccountId] = set()

    def holds(self, account: AccountId, session: SessionId) -> bool:
        """§6.5's "finalizing": an armed timer or a granted `finalize_start`."""
        return (account, session) in self._closings

    def holds_any(self) -> bool:
        return bool(self._closings)

    @property
    def pending_count(self) -> int:
        """Active closing timers, granted finalizers, owed closings, and store reads."""
        return len(self._closings) + len(self._owed) + len(self._reads)

    @property
    def pending_sessions(self) -> frozenset[tuple[str, str]]:
        """`(account_id, session_id)` for every armed, running, or owed closing."""
        keys = set(self._closings.keys()) | set(self._owed.keys())
        return frozenset((str(acc), str(sid)) for acc, sid in keys)

    def requested(
        self, account: AccountId, session: SessionId, requester: SlotAddress
    ) -> None:
        """`finalize_request`; beside a live conversation, owed until that one goes."""
        self._ask_unless_held(account, session, requester)

    def serve_owed(self) -> None:
        """After any change to the slots: each owed closing nothing holds back now."""
        for (account, session), requester in tuple(self._owed.items()):
            if not self._held_by_another(account, session, requester):
                self._ask(account, session, requester)

    def attempt_ended(self, slot: Slot, session: SessionId) -> None:
        """§6.3's re-arming: the session's last attempt ended without committing (R26)."""
        self._ask(slot.account, session, slot.address)

    def worker_died(self, slot: Slot, session: SessionId) -> None:
        """T14: its slot cannot ask, so its end does, beside other slots too (R26).

        Owed while a conversation holds the session, whose own end asks; else armed,
        re-armed at expiry while any slot is left (LD20). A death names nobody to run
        it, so whoever asked before it still does.
        """
        key = (slot.account, session)
        closing = self._closings.get(key)
        asker = self._owed.get(key) if closing is None else closing.requester
        self._ask_unless_held(slot.account, session, asker)
        closing = self._closings.get(key)
        if closing is not None:
            closing.ended_by_death = True

    def committed(self, account: AccountId, session: SessionId) -> None:
        """T5b: the session is a conversation's again, and its end asks (LD16)."""
        self._off.discard(account)
        self._home.cancel(session)
        self._owed.pop((account, session), None)
        closing = self._closings.get((account, session))
        if closing is None:
            return
        if closing.runner is None:
            self._forget(closing)
        else:
            # Kept until it says it stopped: until then a write of it may still land.
            self._workers.finalize_revoke(closing.runner, session)

    def work_admitted(self, account: AccountId, session: SessionId) -> None:
        """Accepted work came into the session with nobody hosting it (C3).

        A closing past its checks would write the session's artifacts without that
        work's exchange (review-613a662 #4), so one under way is revoked as a commit's
        is, wherever it runs, and is owed again: its next expiry waits out the
        recovery the work opened. One still armed reads that recovery when it expires.
        """
        closing = self._closings.get((account, session))
        if closing is None or not closing.started:
            return
        closing.again = True
        if closing.runner is not None:
            self._workers.finalize_revoke(closing.runner, session)
        else:
            self._home.cancel(session)

    def finished(
        self, account: AccountId, session: SessionId, outcome: str, by: SlotAddress
    ) -> None:
        """`finalize_done`: the record ends, and goes again if the session is owed it.

        `lease_revoked` says a transaction landed, and any start behind it that gave
        up left nobody else to try again (R17).
        """
        closing = self._closings.get((account, session))
        if closing is None or closing.runner != by:
            return
        self._forget(closing)
        if closing.again or outcome == FINALIZE_LEASE_REVOKED:
            self._rearm_unless_held(closing)

    def incarnation_gone(self, worker: WorkerIndex, incarnation: Incarnation) -> None:
        """T14 ends whatever it was running: `finalize_done` will not come."""
        for closing in tuple(self._closings.values()):
            runner = closing.runner
            if (
                runner is not None
                and runner.worker == worker
                and runner.incarnation == incarnation
            ):
                self._forget(closing)
                closing.requester = None
                self._rearm_unless_held(closing)

    def account_off(self, account: AccountId) -> None:
        """Drop what is armed or owed for an account switched off, and refuse its asks.

        A closing already under way ends as it would; its account's root refuses it.
        """
        self._off.add(account)
        for key in [key for key in self._owed if key[0] == account]:
            del self._owed[key]
        for closing in tuple(self._closings.values()):
            if closing.account == account and not closing.started:
                self._forget(closing)

    def account_on(self, account: AccountId) -> None:
        """Allow session closings again for an account switched back on."""
        self._off.discard(account)

    def close(self) -> None:
        """Shutdown: what is owed stays owed, and the next boot's catch-up finds it."""
        self._closed = True
        self._owed.clear()
        for closing in tuple(self._closings.values()):
            self._forget(closing)
        for read in self._reads:
            read.cancel()

    # Internals.

    def _held_by_another(
        self, account: AccountId, session: SessionId, requester: SlotAddress | None
    ) -> bool:
        """A conversation holds it whose own end will ask; never the one that asked."""
        return any(
            slot.state in _HELD_BY_A_CONVERSATION
            and (requester is None or slot.id != requester.slot)
            for slot in self._workers.session_slots(account, session)
        )

    def _ask_unless_held(
        self, account: AccountId, session: SessionId, requester: SlotAddress | None
    ) -> None:
        if self._closed or account in self._off:
            return
        if self._held_by_another(account, session, requester):
            self._owed[(account, session)] = requester
        else:
            self._ask(account, session, requester)

    def _ask(
        self, account: AccountId, session: SessionId, requester: SlotAddress | None
    ) -> None:
        """Arm a fresh grace, or leave what is running a note that it was not the end."""
        if self._closed or account in self._off:
            return
        self._owed.pop((account, session), None)
        closing = self._closings.get((account, session))
        if closing is None:
            closing = _Closing(account, session, requester)
            self._closings[(account, session)] = closing
        closing.requester = requester
        if closing.started:
            closing.again = True
        else:
            self._note("armed", closing)
            self._arm(closing)

    def _arm(self, closing: _Closing) -> None:
        if closing.timer is not None:
            closing.timer.cancel()
        closing.timer = asyncio.get_running_loop().call_later(
            self._grace_s, self._expired, closing
        )

    def _rearm_unless_held(self, closing: _Closing) -> None:
        """Anew, or owed while a conversation other than the asker holds the session."""
        self._ask_unless_held(closing.account, closing.session, closing.requester)

    def _forget(self, closing: _Closing) -> None:
        if closing.timer is not None:
            closing.timer.cancel()
            closing.timer = None
        key = (closing.account, closing.session)
        if self._closings.get(key) is closing:
            del self._closings[key]

    def _expired(self, closing: _Closing) -> None:
        closing.timer = None
        closing.started = True
        read = asyncio.create_task(
            self._read_then_start(closing), name="voice-session-closing"
        )
        self._reads.add(read)
        read.add_done_callback(self._reads.discard)

    async def _read_then_start(self, closing: _Closing) -> None:
        """LD20: never started beside a slot, nor ahead of accepted work still owed a
        claimer (C3 Part 4); a timer that finds either goes round again.

        Off the loop, so T1 can land during the read: the slots are asked after it, and
        a slot exists from T1, before any reopen. A row the read found closed is owed
        nothing (C1b), unless an ask came during the read: that read may predate it.
        """
        try:
            read = await run_in_thread(WorkloadClass.BACKGROUND, self._standing, closing)
        except Exception as exc:
            # The row still reads open, so the next boot's catch-up finds it.
            self._report("session_standing", exc)
            self._forget(closing)
            return
        if read is None:
            # No store of this account here: its next boot's catch-up closes it.
            self._forget(closing)
            return
        home, standing = read
        if self._closings.get((closing.account, closing.session)) is not closing:
            return
        if closing.account in self._off:
            self._forget(closing)
            return
        if (
            self._workers.session_slots(closing.account, closing.session)
            or self._workers.recovering(closing.account, closing.session)
            or (closing.again and not standing.is_open)
        ):
            closing.started = closing.again = False
            self._note("rearmed", closing)
            self._arm(closing)
            return
        if not standing.is_open and (standing.is_stored or closing.ended_by_death):
            self._note("already_closed", closing)
            self._forget(closing)
            return
        lease_g = standing.lease_g
        requester = closing.requester
        if requester is not None and self._workers.finalize_start(
            requester, closing.session, lease_g
        ):
            closing.runner = requester
            self._note("started", closing)
            return
        self._note("started_here", closing)
        try:
            home.start(closing.session, lambda: self._ended_here(closing))
        except Exception as exc:
            self._report("finalize_here", exc)
            self._forget(closing)

    def _standing(
        self, closing: _Closing
    ) -> tuple[FinalizerHome, SessionStanding] | None:
        """The closing's own account's home and its row there; never the owner's for
        anyone else."""
        if closing.account == DEFAULT_ACCOUNT_ID:
            home = self._home
        elif self._member_home is None:
            return None
        else:
            home = self._member_home(closing.account)
        return home, home.session_standing(closing.session)

    def _ended_here(self, closing: _Closing) -> None:
        self._forget(closing)
        if closing.again:
            self._rearm_unless_held(closing)

    @staticmethod
    def _note(outcome: str, closing: _Closing) -> None:
        emit_event(
            CLOSING_EVENT,
            severity=logging.INFO,
            component="voice",
            operation="finalize",
            outcome=outcome,
            session_id=closing.session,
        )
