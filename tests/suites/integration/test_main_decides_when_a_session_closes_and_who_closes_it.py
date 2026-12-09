"""Main's grace timer owns a session's closing; a worker only carries it out (C2 §6.3).

The real dispatcher, control stream, worker host and finalizer on a real store, with
the pipeline reduced to what main can see of it (`hosted_workers`). One process, so a
finalizer that ran on a worker's own clock and one run on main's word would close the
same row: each test reads the word itself, off the wire, or the state main holds.

Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
from collections.abc import Callable, Coroutine, Iterator, Mapping
from pathlib import Path
from typing import cast

import pytest

from tests.suites.integration.test_pipecat_runtime import FakePeerEmits
from tests.utils.hosted_workers import (
    ACCOUNT_B,
    Conversation,
    HostedWorker,
    Rig,
    heard,
    hosted_workers,
    said,
    state_of,
    until,
)
from therapy.knowledge import distill as knowledge_distill
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore, finalizer
from therapy.memory.lease import LeaseClock, SessionStanding
from therapy.voice import attention, lifecycle_seams, live
from therapy.voice.contracts import WebRTCAnswer
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.workers import finalization
from therapy.voice.workers.dispatch_state import AccountId, SessionId
from therapy.voice.workers.service import Admission, Reply

pytestmark = [pytest.mark.integration, pytest.mark.raw_metrics]

#: Short enough to wait out, in a test that waits for the timer.
_GRACE_S = 0.05
#: Never reached inside a test: the timer stays armed for it to look at.
_LONG_GRACE_S = 60.0
_PAGE_B = "page-b"

type _Scenario = Callable[[Rig], Coroutine[object, object, None]]


@pytest.fixture(autouse=True)
def test_mode_finalization(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real finalizer, on the script test mode gives it."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")


@pytest.fixture(autouse=True)
def fresh_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lifecycle_seams, "SEAMS", lifecycle_seams.LifecycleSeams())
    monkeypatch.setenv(lifecycle_seams.LIFECYCLE_FAULT_ENV, "1")


@pytest.fixture(autouse=True)
def nothing_left_connecting() -> Iterator[None]:
    yield
    attention.the_owner_is_connected()


def _run(data_dir: Path, scenario: _Scenario, *, grace_s: float = _GRACE_S) -> None:
    async def run() -> None:
        async with hosted_workers(data_dir, grace_s=grace_s) as rig:
            await scenario(rig)

    asyncio.run(run())


def _a_stored_session(store: MemoryStore) -> str:
    session_id = store.create_session()
    store.add_turn(session_id, "user", "voice", "en", "i had a long day")
    store.add_turn(session_id, "assistant", "voice", "en", "tell me about it")
    return session_id


def _ended_at(store: MemoryStore, session_id: str) -> object:
    session = store.session(session_id)
    assert session is not None
    return session["ended_at"]


def _artifacts(store: MemoryStore, session_id: str) -> tuple[object, ...]:
    session = store.session(session_id)
    assert session is not None
    return tuple(session[key] for key in ("ended_at", "summary", "title", "recap"))


def _closing_notes(log: io.StringIO, session_id: str) -> list[object]:
    """Each `voice.session_closing` outcome main noted for this session, in order."""
    return [
        record.get("outcome")
        for record in map(json.loads, log.getvalue().splitlines())
        if record.get("event.name") == finalization.CLOSING_EVENT
        and record.get("session_id") == session_id
    ]


def _closing(rig: Rig, session_id: str) -> bool:
    return rig.dispatcher.closes_session(DEFAULT_ACCOUNT_ID, session_id)


async def _ended(rig: Rig, conversation: Conversation) -> None:
    """The peer goes, and with it the slot, as a plain disconnect has it."""
    pc_id = conversation.connection.pc_id
    assert await rig.dispatcher.disconnect(pc_id)
    await until(lambda: state_of(rig, pc_id) is None, "its slot ended")


def _connect(rig: Rig, answer: WebRTCAnswer) -> None:
    worker = rig.hosting(answer.pc_id)
    cast(FakePeerEmits, worker.handler.connections[answer.pc_id].pc).connect()


def _heard_starts(rig: Rig) -> dict[int, list[Mapping[str, object]]]:
    return {
        worker.index: heard(worker, "finalize_start") for worker in rig.workers.values()
    }


def _started(heard: dict[int, list[Mapping[str, object]]]) -> int:
    return sum(len(bodies) for bodies in heard.values())


def _rearmed_events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each time a timer found the session still held, by main's own record."""
    rearmed: list[str] = []
    real = finalization.emit_event

    def noted(event_name: str, **fields: object) -> None:
        if fields.get("outcome") == "rearmed":
            rearmed.append(cast(str, fields["session_id"]))
        real(event_name, **fields)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(finalization, "emit_event", noted)
    return rearmed


def _hold_the_finalizer(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[asyncio.Event, asyncio.Event]:
    """Held at its first model call, past every check, under the lease it was given."""
    reached, released = asyncio.Event(), asyncio.Event()
    real = knowledge_distill.distill_session

    async def held(*args: object, **kwargs: object) -> knowledge_distill.DistillResult:
        if not reached.is_set():
            reached.set()
            await released.wait()
        return await real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(knowledge_distill, "distill_session", held)
    return reached, released


async def _lane_taken_by_another_account(rig: Rig, worker: HostedWorker) -> None:
    """Rule 2 cannot enter it, so a resume lands in the other worker."""
    other = await rig.live("other", account=ACCOUNT_B, page="page-other")
    assert rig.hosting(other.connection.pc_id).index == worker.index


# The timer, and what it starts (§6.3).


def test_a_conversation_that_ends_is_closed_by_its_worker_when_mains_timer_fires(
    data_dir: Path,
) -> None:
    """Mutation: no timer in main -> no `finalize_start` -> RED. Mutation: the worker
    closes on its own clock -> the row closes, and no word was ever heard -> RED."""

    async def scenario(rig: Rig) -> None:
        heard = _heard_starts(rig)
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        worker = rig.hosting(a.connection.pc_id)
        await _ended(rig, a)
        await until(lambda: _ended_at(rig.store, session) is not None, "it closed")
        assert [body["session_id"] for body in heard[worker.index]] == [session]
        assert heard[worker.index][0]["lease_g"] == rig.store.session_lease(session)
        await until(lambda: not _closing(rig, session), "main heard it finished")

    _run(data_dir, scenario)


def test_no_worker_keeps_a_grace_or_a_claim_of_its_own_once_a_conversation_ends(
    data_dir: Path,
) -> None:
    """Preflight table 3, row 2: nothing local behind a pipeline's end, and no stale
    owner. Mutation: restore the local grace -> `_finalizers` holds it -> RED. Mutation:
    no release -> `live` keeps the session, so a later failed start owes nothing -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        home = rig.hosting(a.connection.pc_id).index
        await _ended(rig, a)
        await until(lambda: a.task.done(), "its pipeline unwound")
        assert not finalizer.session_finalizing(session)
        with rig.inside(home):
            assert not live.is_active(session)
        assert _closing(rig, session)

    _run(data_dir, scenario, grace_s=_LONG_GRACE_S)


def test_a_sessions_closing_is_on_mains_schedule_before_its_last_slot_ends(
    data_dir: Path,
) -> None:
    """Brief: `retired` answers while the pipeline still unwinds, for seconds with a
    real turn. No window with neither a slot nor a record. Mutation: only the pipeline's
    teardown asks -> main holds nothing here, and delete and restore pass -> RED."""

    async def scenario(rig: Rig) -> None:
        rig.builds.unwinding = asyncio.Event()
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        try:
            await _ended(rig, a)
            assert not a.task.done(), "this test needs the pipeline still unwinding"
            assert _closing(rig, session)
        finally:
            rig.builds.unwinding.set()

    _run(data_dir, scenario, grace_s=_LONG_GRACE_S)


def test_a_departures_closing_is_on_mains_schedule_before_its_slot_ends(
    data_dir: Path,
) -> None:
    """The same order for T13. Mutation: `departure_complete` goes first -> RED."""

    async def scenario(rig: Rig) -> None:
        rig.builds.unwinding = asyncio.Event()
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await rig.dispatcher.disconnect(None, owner_left=True)
        pc_id = a.connection.pc_id
        try:
            await until(lambda: state_of(rig, pc_id) is None, "the departure ended")
            assert not a.task.done(), "this test needs the pipeline still unwinding"
            assert _closing(rig, session)
        finally:
            rig.builds.unwinding.set()

    _run(data_dir, scenario, grace_s=_LONG_GRACE_S)


def test_a_commit_replacing_a_conversation_of_one_session_arms_nothing(
    data_dir: Path,
) -> None:
    """A's request lands after B took the session: B owes it now, and T5b armed nothing
    for A. Mutation: arm on any request -> a timer ticks for a live session -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        b = await rig.live("b", session=session, sequence=2)
        pc_a = a.connection.pc_id
        await until(lambda: state_of(rig, pc_a) is None, "A retired")
        await until(lambda: a.task.done(), "A's pipeline unwound")
        assert state_of(rig, b.connection.pc_id) == "live"
        assert not _closing(rig, session)

    _run(data_dir, scenario, grace_s=_LONG_GRACE_S)


def test_a_resumes_t1_leaves_the_timer_and_its_commit_cancels_it(
    data_dir: Path,
) -> None:
    """LD16, spec's two-account list. Mutation: T1 cancels -> a failed resume leaves
    the session open -> RED. Mutation: the commit leaves it -> the timer closes a live
    conversation, LD20 aside -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await _ended(rig, a)
        assert _closing(rig, session), "no timer at the conversation's end"
        b = await rig.offered("b", session=session, sequence=2)
        assert _closing(rig, session), "the resume's T1 took the timer"
        _connect(rig, b)
        await until(lambda: state_of(rig, b.pc_id) == "live", "B committed")
        assert not _closing(rig, session), "the commit left the timer running"

    _run(data_dir, scenario, grace_s=_LONG_GRACE_S)


def test_the_timer_is_armed_afresh_when_the_resuming_attempt_fails(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§6.3, re-arming. The session stays closed to no one, and is closed once B has
    gone. Mutation: no re-arm -> open until the next boot -> RED."""

    async def scenario(rig: Rig) -> None:
        heard = _heard_starts(rig)
        rearmed = _rearmed_events(monkeypatch)
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        rig.builds.held = asyncio.Event()
        await _ended(rig, a)
        await rig.seam("fail_promotion", "arm", page=_PAGE_B, deadline_s=10.0)
        b = await rig.offered("b", session=session, sequence=2, page=_PAGE_B)
        await until(lambda: bool(rearmed), "the timer met the attempt")
        assert _started(heard) == 0, "finalization started beside an attempt"
        rig.builds.held.set()
        _connect(rig, b)
        await until(lambda: state_of(rig, b.pc_id) is None, "the attempt failed")
        await until(lambda: _ended_at(rig.store, session) is not None, "it closed")
        assert _started(heard) == 1

    _run(data_dir, scenario, grace_s=0.1)


def test_a_failed_attempt_on_a_session_with_no_timer_arms_one(data_dir: Path) -> None:
    """A closed session, a resume that reopens it at its build, and dies before its
    commit: nobody else would ever close it. Mutation: re-arm only an armed timer -> the
    session stays open until the next boot -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await _ended(rig, a)
        await until(lambda: _ended_at(rig.store, session) is not None, "closed once")
        await until(lambda: not _closing(rig, session), "finished once")
        rig.builds.held = asyncio.Event()
        b = await rig.offered("b", session=session, sequence=2, page=_PAGE_B)
        _connect(rig, b)
        await until(lambda: state_of(rig, b.pc_id) == "promoting", "B is building")
        await until(lambda: b.pc_id in rig.hosting(b.pc_id).conversations, "built")
        assert _ended_at(rig.store, session) is None, "the build did not reopen it"
        rig.hosting(b.pc_id).conversations[b.pc_id].task.cancel()
        await until(lambda: state_of(rig, b.pc_id) is None, "the attempt ended")
        await until(lambda: _ended_at(rig.store, session) is not None, "closed again")

    _run(data_dir, scenario)


def test_a_closing_that_finds_its_session_closed_starts_nothing(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """C1b: R26 arms at a never-built attempt's end, and the read at expiry finds the row
    closed, so nothing is owed: no `finalize_start`, nothing run by main, and the row as
    the first closing left it. Window (G-17): from B's end to the `already_closed` note,
    `WITHIN_S` against a 0.05 s grace and one read; the counts are read after it. RED if
    no `already_closed` is noted. Mutation: skip the open-ness check -> RED."""

    async def scenario(rig: Rig) -> None:
        heard = _heard_starts(rig)
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await _ended(rig, a)
        await until(lambda: _ended_at(rig.store, session) is not None, "closed once")
        await until(lambda: not _closing(rig, session), "finished once")
        closed = _artifacts(rig.store, session)
        b = await rig.offered("b", session=session, sequence=2)
        assert await rig.dispatcher.disconnect(b.pc_id)
        await until(lambda: state_of(rig, b.pc_id) is None, "the offer ended")
        await until(
            lambda: "already_closed" in _closing_notes(broad_log, session),
            "the closing found the row closed",
        )
        notes = _closing_notes(broad_log, session)
        print(f"[c1b] notes={notes} starts={_started(heard)}")
        assert _started(heard) == 1, "a closed session was given to a worker again"
        assert "started_here" not in notes, "main closed a closed session again"
        assert not _closing(rig, session), "the record outlived a closing owed nothing"
        assert _artifacts(rig.store, session) == closed, "the closed row was rewritten"

    _run(data_dir, scenario)


def test_a_session_a_superseded_build_reopened_closes_once_the_last_attempt_ends(
    data_dir: Path,
) -> None:
    """R26 (a), S7g cold review 1: B's build reopens a closed session, a reload's C
    supersedes B, so B ends beside C; C is abandoned before T4. Window (G-17): from C's
    end, `WITHIN_S` against a 0.05 s grace. RED if `ended_at` stays None: no slot, no
    record. Mutation: re-arm only for an attempt that built -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await _ended(rig, a)
        await until(lambda: _ended_at(rig.store, session) is not None, "closed once")
        await until(lambda: not _closing(rig, session), "finished once")
        rig.builds.held = asyncio.Event()
        b = await rig.offered("b", session=session, sequence=2, page=_PAGE_B)
        _connect(rig, b)
        await until(lambda: b.pc_id in rig.hosting(b.pc_id).conversations, "building")
        assert _ended_at(rig.store, session) is None, "B's build did not reopen it"
        c = await rig.offered("c", session=session, sequence=3, page=_PAGE_B)
        await until(lambda: state_of(rig, b.pc_id) is None, "B ended beside C")
        assert state_of(rig, c.pc_id) == "pending"
        assert await rig.dispatcher.disconnect(c.pc_id)
        await until(lambda: state_of(rig, c.pc_id) is None, "C was abandoned")
        await until(lambda: _ended_at(rig.store, session) is not None, "closed again")

    _run(data_dir, scenario)


@pytest.mark.parametrize("ended_by", ["abandoned", "its_worker_gone"])
def test_a_session_whose_worker_died_closes_once_the_attempt_beside_it_ends(
    data_dir: Path, ended_by: str
) -> None:
    """R26 (b), S7g cold review 1: A is live in w1 and a reload's C pending in w2, since
    w1 is being recycled (R22). W1 dies, so A's end finds C beside it; C ends before T4,
    abandoned or with its own worker. Window (G-17): from C's end, `WITHIN_S` against a
    0.05 s grace. RED if `ended_at` stays None. Mutation: re-arm only for a slot that
    held a generation -> RED, in both."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        first = rig.hosting(a.connection.pc_id)
        rig.dispatcher.worker_retiring(first.index, first.incarnation)
        c = await rig.offered("c", session=session, sequence=2)
        second = rig.hosting(c.pc_id)
        assert second.index != first.index
        rig.dispatcher.worker_gone(first.index, first.incarnation)
        assert state_of(rig, a.connection.pc_id) is None
        assert state_of(rig, c.pc_id) == "pending"
        if ended_by == "abandoned":
            assert await rig.dispatcher.disconnect(c.pc_id)
        else:
            rig.dispatcher.worker_gone(second.index, second.incarnation)
        await until(lambda: state_of(rig, c.pc_id) is None, "C ended")
        await until(lambda: _ended_at(rig.store, session) is not None, "it closed")

    _run(data_dir, scenario)


def test_a_timer_expiring_between_t4_and_the_commit_arms_again_and_does_not_start(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LD20, T4 to commit: B's build reopened the session. Mutation: expiry ignores the
    slots -> `finalize_start` reaches a worker beside B's commit -> RED."""

    async def scenario(rig: Rig) -> None:
        heard = _heard_starts(rig)
        rearmed = _rearmed_events(monkeypatch)
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        rig.builds.held = asyncio.Event()
        await _ended(rig, a)
        b = await rig.offered("b", session=session, sequence=2)
        _connect(rig, b)
        await until(lambda: state_of(rig, b.pc_id) == "promoting", "B is building")
        await until(lambda: len(rearmed) >= 2, "the timer ran out beside B, twice")
        assert _started(heard) == 0, "finalization started beside an attempt"
        rig.builds.held.set()
        await until(lambda: state_of(rig, b.pc_id) == "live", "B committed")
        assert not _closing(rig, session)
        assert _ended_at(rig.store, session) is None

    _run(data_dir, scenario, grace_s=0.05)


def test_an_offer_landing_during_the_lease_read_stops_the_start(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LD20: the read is off the loop, so T1 can land inside it. Mutation: start on the
    check before the read -> `finalize_start` goes out beside the attempt -> RED."""
    entered, let_go = threading.Event(), threading.Event()
    real = finalizer.FinalizesHere.session_standing

    def held(home: finalizer.FinalizesHere, session_id: str) -> SessionStanding:
        entered.set()
        assert let_go.wait(5.0), "the test never let the read go"
        return real(home, session_id)

    monkeypatch.setattr(finalizer.FinalizesHere, "session_standing", held)

    async def scenario(rig: Rig) -> None:
        heard = _heard_starts(rig)
        rearmed = _rearmed_events(monkeypatch)
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await _ended(rig, a)
        assert await asyncio.to_thread(entered.wait, 5.0), "the timer never read"
        b = await rig.offered("b", session=session, sequence=2)
        let_go.set()
        await until(lambda: bool(rearmed), "the read found the attempt")
        assert _started(heard) == 0
        assert state_of(rig, b.pc_id) == "pending"

    _run(data_dir, scenario)


def test_a_request_made_before_the_commit_was_answered_survives_the_commit(
    data_dir: Path,
) -> None:
    """Preflight list 1, row 5: `committed` would cancel the timer the request armed,
    and with the ask spent the session stays open. Mutation: ask from COMMITTING ->
    nothing is on the schedule when B ends -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        await rig.seam("barrier", "arm", page=_PAGE_B, deadline_s=10.0)
        b = await rig.offered("b", session=session, page=_PAGE_B)
        _connect(rig, b)
        await until(lambda: state_of(rig, b.pc_id) == "committing", "B is committing")
        conversation = rig.conversation(b.pc_id)
        conversation.reports.finalize_request(session)
        await rig.seam("barrier", "release", page=_PAGE_B)
        await until(lambda: state_of(rig, b.pc_id) == "live", "B committed")
        await _ended(rig, conversation)
        assert _closing(rig, session), "the commit took the only ask there was"

    _run(data_dir, scenario, grace_s=_LONG_GRACE_S)


# `finalize_start`'s lease (R17).


def test_finalize_start_carries_the_lease_of_a_row_created_under_none(
    data_dir: Path,
) -> None:
    """Preflight list 1, row 7: a foreign row is created under lease 0, past the slot's.
    The store is the only one that knows. Mutation: carry the slot's lease -> every
    write is refused -> the session stays open for good -> RED."""

    async def scenario(rig: Rig) -> None:
        a = await rig.live("a")
        session = a.session_id
        assert rig.store.ensure_session(session)
        rig.store.add_turn(session, "user", "voice", "en", "this row came late")
        assert rig.store.session_lease(session) == 0
        await _ended(rig, a)
        await until(lambda: _ended_at(rig.store, session) is not None, "it closed")

    _run(data_dir, scenario)


def test_a_commit_landing_before_the_worker_has_read_anything_still_fences_it(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R17: the lease is main's, read with no slot, and never the worker's: this one
    reads the commit's. Mutation: the worker reads its own -> it closes a session a
    commit took -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        worker = rig.hosting(a.connection.pc_id)
        started, let_go = asyncio.Event(), asyncio.Event()
        stores = worker.host._stores  # pyright: ignore[reportPrivateUsage]

        async def held() -> tuple[MemoryStore, UserModel]:
            started.set()
            await let_go.wait()
            return await stores()

        monkeypatch.setattr(worker.host, "_stores", held)
        await _ended(rig, a)
        await asyncio.wait_for(started.wait(), 5.0)
        lease = LeaseClock(rig.store.next_boot_epoch()).mint()
        assert rig.store.commit_session_lease(session, lease)
        let_go.set()
        await until(lambda: not finalizer.session_finalizing(session), "it stopped")
        assert _ended_at(rig.store, session) is None

    _run(data_dir, scenario)


def test_a_commit_cancelled_after_its_transaction_landed_still_gets_the_session_closed(
    data_dir: Path,
) -> None:
    """R17: main learns of no lease from a commit that gave up, and needs not, for it
    reads the store. Mutation: `finalize_start` carries a lease from commit replies ->
    every write refused -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        landed = rig.store.commit_session_lease(
            session, LeaseClock(rig.store.next_boot_epoch()).mint()
        )
        assert landed
        await _ended(rig, a)
        await until(lambda: _ended_at(rig.store, session) is not None, "it closed")

    _run(data_dir, scenario)


# Revoke (§6.3, R6, R23).


def test_a_finalizer_revoked_after_start_writes_no_artifact(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec's two-account list, across workers. Started in w1, the session resumed in
    w2: the commit revokes it where it runs. Mutation: main sends no revoke -> w1's
    finalizer is still running at the commit -> RED. Mutation: the handler cancels
    nothing -> RED."""
    reached, released = _hold_the_finalizer(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        before = _artifacts(rig.store, session)
        a = await rig.live("a", session=session)
        first = rig.hosting(a.connection.pc_id)
        revokes = heard(first, "finalize_revoke")
        await _ended(rig, a)
        await asyncio.wait_for(reached.wait(), 5.0)
        await _lane_taken_by_another_account(rig, first)
        b = await rig.live("b", session=session, sequence=2)
        assert rig.hosting(b.connection.pc_id).index != first.index
        await until(lambda: bool(revokes), "w1 heard the revoke")
        assert [body["session_id"] for body in revokes] == [session]
        await until(lambda: not finalizer.session_finalizing(session), "it stopped")
        released.set()
        await until(lambda: not _closing(rig, session), "main heard it stopped")
        assert _artifacts(rig.store, session) == before
        assert UserModel(data_dir).nodes() == []

    _run(data_dir, scenario)


def test_a_commit_leaves_a_finalizer_to_mains_word(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6: `finalize_revoke`'s handler is the only caller in a worker, for a commit in
    this worker and in another alike. Held from it here, the finalizer runs on past the
    commit. Mutation: the commit cancels it itself -> it stopped with no word -> RED."""
    reached, released = _hold_the_finalizer(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        worker = rig.hosting(a.connection.pc_id)
        real_revoke = worker.host._finalize_revoke  # pyright: ignore[reportPrivateUsage]
        words: list[Mapping[str, object]] = []

        def held_back(header: Mapping[str, object]) -> Admission:
            words.append(header)
            return Admission(reply=Reply("accepted"))

        worker.service.executor.register("finalize_revoke", held_back)
        await _ended(rig, a)
        await asyncio.wait_for(reached.wait(), 5.0)
        b = await rig.live("b", session=session, sequence=2)
        assert rig.hosting(b.connection.pc_id).index == worker.index
        await until(lambda: bool(words), "main said revoke")
        assert finalizer.session_finalizing(session), "it stopped on nobody's word"
        real_revoke(words[0])
        await until(lambda: not finalizer.session_finalizing(session), "it stopped")
        released.set()

    _run(data_dir, scenario)


def test_a_finalizer_refused_for_its_lease_never_reads_the_one_that_refused_it(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Brief, R23. The commit lands in another worker, its word to revoke is still on
    the way, and this finalizer's write is refused. A retry would read the new lease and
    close a live conversation. Only the store's move is modelled here: one process has
    one `live`, and in a real worker that commit is invisible to it. Mutation: retry
    under a fresh lease -> `ended_at` set -> RED."""
    reached, released = _hold_the_finalizer(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await _ended(rig, a)
        await asyncio.wait_for(reached.wait(), 5.0)
        lease = LeaseClock(rig.store.next_boot_epoch()).mint()
        assert rig.store.commit_session_lease(session, lease)
        released.set()
        await until(lambda: not finalizer.session_finalizing(session), "it stopped")
        assert _ended_at(rig.store, session) is None
        assert rig.store.session_lease(session) == lease

    _run(data_dir, scenario, grace_s=_GRACE_S)


def test_a_finalizer_refused_with_nobody_left_is_given_the_session_again(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R17 in a worker: a start whose transaction landed and gave up leaves no owner to
    retry. The retry is main's, under a lease read then. Mutation: `lease_revoked` ends
    the record -> the session stays open until the next boot -> RED."""
    reached, released = _hold_the_finalizer(monkeypatch)

    async def scenario(rig: Rig) -> None:
        heard = _heard_starts(rig)
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await _ended(rig, a)
        await asyncio.wait_for(reached.wait(), 5.0)
        lease = LeaseClock(rig.store.next_boot_epoch()).mint()
        assert rig.store.commit_session_lease(session, lease)
        released.set()
        await until(lambda: _ended_at(rig.store, session) is not None, "it closed")
        assert _started(heard) == 2

    _run(data_dir, scenario)


def test_a_start_that_reopens_and_dies_as_a_finalizer_ends_leaves_the_session_closed(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Brief, from the S7e review. A's `end_session` lands, B's build reopens the row,
    and B dies before A's finalizer is forgotten, so `abandon` sees A and owes nothing.
    Mutation: main takes no note of B's end while the finalizer runs -> open -> RED."""
    closed, let_go = threading.Event(), threading.Event()
    real_end = MemoryStore.end_session
    first_end: list[bool] = []

    def held_after_it_lands(
        store: MemoryStore,
        session_id: str,
        summary: str | None = None,
        *,
        lease_g: int | None = None,
    ) -> bool:
        wrote = real_end(store, session_id, summary, lease_g=lease_g)
        if not first_end:
            first_end.append(True)
            closed.set()
            assert let_go.wait(5.0), "the test never let the finalizer end"
        return wrote

    monkeypatch.setattr(MemoryStore, "end_session", held_after_it_lands)

    async def scenario(rig: Rig) -> None:
        heard = _heard_starts(rig)
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await _ended(rig, a)
        assert await asyncio.to_thread(closed.wait, 5.0), "A's close never landed"
        rig.builds.held = asyncio.Event()
        b = await rig.offered("b", session=session, sequence=2, page=_PAGE_B)
        _connect(rig, b)
        await until(lambda: b.pc_id in rig.hosting(b.pc_id).conversations, "building")
        assert _ended_at(rig.store, session) is None, "B's build did not reopen it"
        rig.hosting(b.pc_id).conversations[b.pc_id].task.cancel()
        await until(lambda: state_of(rig, b.pc_id) is None, "B died")
        let_go.set()
        await until(lambda: _ended_at(rig.store, session) is not None, "closed again")
        assert _started(heard) == 2

    _run(data_dir, scenario)


# A closing asked for while the session is held stays owed (R26).


def test_a_closing_asked_for_while_a_revoked_pass_ends_is_served_after_its_asker(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R26, S7g cold review 2: B's commit revokes A's running pass, and the record stays;
    B's conversation asks while main still reads it LIVE, so its one ask is the record's
    `again`, and `finalize_done` lands before B's end. One worker, so the stream orders
    it. Window (G-17): from B's end, `WITHIN_S` against a 0.05 s grace. RED if `ended_at`
    stays None. Mutation: a re-ask beside a live slot is dropped -> RED."""
    reached, _released = _hold_the_finalizer(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        worker = rig.hosting(a.connection.pc_id)
        real_revoke = worker.host._finalize_revoke  # pyright: ignore[reportPrivateUsage]
        revokes: list[Mapping[str, object]] = []

        def held_back(header: Mapping[str, object]) -> Admission:
            revokes.append(header)
            return Admission(reply=Reply("accepted"))

        worker.service.executor.register("finalize_revoke", held_back)
        passes_ended = said(worker, "finalize_done", monkeypatch)
        await _ended(rig, a)
        await asyncio.wait_for(reached.wait(), 5.0)
        b = await rig.live("b", session=session, sequence=2)
        assert rig.hosting(b.connection.pc_id).index == worker.index
        await until(lambda: bool(revokes), "main said revoke")
        b.reports.finalize_request(session)
        real_revoke(revokes[0])
        await until(lambda: bool(passes_ended), "the revoked pass said it ended")
        await rig.caught_up()
        assert state_of(rig, b.connection.pc_id) == "live", "B ended before the done"
        await _ended(rig, b)
        await until(lambda: _ended_at(rig.store, session) is not None, "it closed")

    _run(data_dir, scenario)


def test_a_closing_asked_for_beside_a_live_conversation_is_served_once_that_one_dies(
    data_dir: Path,
) -> None:
    """R26, S7g cold review 2 (`requested`): A departs in w1, and B, a resume sent to w2
    because w1 is being recycled (R22), commits. A's ask comes while B is live, and w2
    dies while A's departure runs, so nobody asks again. Window (G-17): from A's end,
    `WITHIN_S` against a 0.05 s grace. RED if `ended_at` stays None. Mutation: an ask
    beside a live conversation is dropped -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        pc_a = a.connection.pc_id
        first = rig.hosting(pc_a)
        a.in_flight = asyncio.Event()
        await rig.dispatcher.disconnect(None, owner_left=True)
        await until(lambda: state_of(rig, pc_a) == "departing", "A departing")
        rig.dispatcher.worker_retiring(first.index, first.incarnation)
        b = await rig.live("b", session=session, sequence=2)
        second = rig.hosting(b.connection.pc_id)
        assert second.index != first.index
        a.reports.finalize_request(session)
        await rig.caught_up()
        assert not _closing(rig, session), "a timer ticks beside a live conversation"
        rig.dispatcher.worker_gone(second.index, second.incarnation)
        a.in_flight.set()
        await until(lambda: state_of(rig, pc_a) is None, "A's departure ended")
        await until(lambda: _ended_at(rig.store, session) is not None, "it closed")

    _run(data_dir, scenario)


async def _departing_after_asking(
    rig: Rig, session: str
) -> tuple[Conversation, asyncio.Event]:
    """A in w1 departs and asks at its disconnect, as a pipeline does; w1 is then
    recycled (R22), so a resume of the session lands in w2. The event ends A's answer."""
    a = await rig.live("a", session=session)
    pc_a = a.connection.pc_id
    first = rig.hosting(pc_a)
    in_flight = a.in_flight = asyncio.Event()
    await rig.dispatcher.disconnect(None, owner_left=True)
    await until(lambda: state_of(rig, pc_a) == "departing", "A departing")
    a.reports.finalize_request(session)
    await rig.caught_up()
    assert _closing(rig, session), "A's ask armed nothing"
    rig.dispatcher.worker_retiring(first.index, first.incarnation)
    return a, in_flight


def test_a_closing_a_departure_asked_for_before_a_commit_is_owed_once_that_worker_dies(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """R26 (C7a, cold review of c37e4e7): A's ask arms a record; B commits in w2 and
    takes it; w2 dies while A's departure runs, so B's end finds A beside it, and A, which
    asked once, ends asking nothing. The pipeline's own order; the test above has A ask
    after the commit. Window (G-17): from A's end, `WITHIN_S` against a 0.05 s grace. RED
    if `ended_at` stays None: no slot, no record, nothing owed. Mutation: T14 hands in its
    slot's closing only when it was the session's last -> RED."""

    async def scenario(rig: Rig) -> None:
        heard = _heard_starts(rig)
        session = _a_stored_session(rig.store)
        a, in_flight = await _departing_after_asking(rig, session)
        b = await rig.live("b", session=session, sequence=2)
        second = rig.hosting(b.connection.pc_id)
        assert second.index != rig.hosting(a.connection.pc_id).index
        assert not _closing(rig, session), "B's commit left A's record"
        rig.dispatcher.worker_gone(second.index, second.incarnation)
        in_flight.set()
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A's end")
        try:
            await until(lambda: _ended_at(rig.store, session) is not None, "it closed")
        finally:
            print(
                f"[c7a] notes={_closing_notes(broad_log, session)} "
                f"starts={_started(heard)} closing={_closing(rig, session)}"
            )

    _run(data_dir, scenario)


def test_a_worker_dying_beside_a_departure_that_asked_leaves_its_closing_to_the_asker(
    data_dir: Path,
) -> None:
    """R26 (C7a): a slot T14 took names nobody to close the session, so it keeps whoever
    asked. A asks, C (a resume, pending in w2) dies with w2 beside A's departure: the
    closing still goes to A's worker. Window (G-17): from A's end, `WITHIN_S` against a
    0.05 s grace. RED if w1 never hears `finalize_start`: main ran it itself. Mutation:
    T14 asks with nobody -> RED."""

    async def scenario(rig: Rig) -> None:
        heard = _heard_starts(rig)
        session = _a_stored_session(rig.store)
        a, in_flight = await _departing_after_asking(rig, session)
        first = rig.hosting(a.connection.pc_id)
        c = await rig.offered("c", session=session, sequence=2)
        second = rig.hosting(c.pc_id)
        assert second.index != first.index
        rig.dispatcher.worker_gone(second.index, second.incarnation)
        assert state_of(rig, c.pc_id) is None
        in_flight.set()
        await until(lambda: state_of(rig, a.connection.pc_id) is None, "A's end")
        await until(lambda: _ended_at(rig.store, session) is not None, "it closed")
        assert [body["session_id"] for body in heard[first.index]] == [session]

    _run(data_dir, scenario)


# When the worker is gone (T14, §6.3).


def test_a_dead_workers_session_is_closed_by_main_after_a_fresh_grace(
    data_dir: Path,
) -> None:
    """Brief: a dead worker owes nothing it can pay. Mutation: T14 arms nothing -> the
    session stays open until the next boot -> RED. Mutation: `finalize_start` to the
    corpse -> RED."""

    async def scenario(rig: Rig) -> None:
        heard = _heard_starts(rig)
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        worker = rig.hosting(a.connection.pc_id)
        rig.dispatcher.worker_gone(worker.index, worker.incarnation)
        assert _closing(rig, session), "T14 left the session with nobody to close it"
        await until(lambda: _ended_at(rig.store, session) is not None, "main closed it")
        assert _started(heard) == 0
        await until(lambda: not _closing(rig, session), "main finished")

    _run(data_dir, scenario)


def test_a_session_armed_for_a_worker_that_then_died_is_closed_by_main(
    data_dir: Path,
) -> None:
    """§6.3: at expiry, "when that worker is gone". Mutation: `finalize_start` is taken
    as sent -> a record waits for a corpse, and the session never closes -> RED."""

    async def scenario(rig: Rig) -> None:
        heard = _heard_starts(rig)
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        worker = rig.hosting(a.connection.pc_id)
        await _ended(rig, a)
        assert _closing(rig, session)
        rig.dispatcher.worker_gone(worker.index, worker.incarnation)
        await until(lambda: _ended_at(rig.store, session) is not None, "main closed it")
        assert _started(heard) == 0
        await until(lambda: not _closing(rig, session), "main finished")

    _run(data_dir, scenario, grace_s=0.3)


def test_a_worker_that_dies_with_its_finalizer_running_leaves_the_session_to_main(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T14 ends what it was running. Mutation: the record waits for a `finalize_done`
    that cannot come -> restore is refused for good, and it never closes -> RED."""
    reached, released = _hold_the_finalizer(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        worker = rig.hosting(a.connection.pc_id)
        await _ended(rig, a)
        await asyncio.wait_for(reached.wait(), 5.0)
        # Its task goes with its process: one process here, so it is stopped by hand.
        finalizer.cancel_session_finalizer(session)
        released.set()
        rig.dispatcher.worker_gone(worker.index, worker.incarnation)
        await until(lambda: _ended_at(rig.store, session) is not None, "main closed it")

    _run(data_dir, scenario)


def test_t14_closes_the_journal_attempts_of_the_incarnation_that_died(
    data_dir: Path,
) -> None:
    """G2, §6.7: named by the incarnation that left them. Mutation: T14 does not ask ->
    attempts read `started` until the next boot's recovery -> RED."""

    async def scenario(rig: Rig) -> None:
        worker = rig.workers[1]
        rig.dispatcher.worker_gone(worker.index, worker.incarnation)
        await until(lambda: bool(rig.closed_attempts), "main closed its attempts")
        assert rig.closed_attempts == [worker.incarnation]

    _run(data_dir, scenario)


def test_a_finalize_start_refused_by_its_worker_lets_go_of_the_schedule(
    data_dir: Path,
) -> None:
    """No `finalize_done` follows a refusal, and a record kept would refuse restore for
    good. Mutation: ignore the reply -> `closes_session` stays true -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        worker = rig.hosting(a.connection.pc_id)

        def refused(_header: Mapping[str, object]) -> Admission:
            raise RuntimeError("this worker cannot run it")

        worker.service.executor.register("finalize_start", refused)
        await _ended(rig, a)
        await until(lambda: not _closing(rig, session), "main heard the refusal")

    _run(data_dir, scenario)


def test_a_finalizer_that_fails_lets_go_of_the_schedule_and_is_owed_to_the_next_boot(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Today's outcome for a failure, not a retry loop; and a record that stayed would
    refuse restore for good. Mutation: `failed` keeps the record -> RED."""

    async def fails(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("model unreachable")

    monkeypatch.setattr(knowledge_distill, "distill_session", fails)

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await _ended(rig, a)
        await until(lambda: not _closing(rig, session), "main heard it failed")
        assert _ended_at(rig.store, session) is None
        assert session in rig.store.sessions_awaiting_finalization()

    _run(data_dir, scenario)


# Main's own finalizations (§6.3).


def test_a_commit_cancels_a_finalization_main_is_running_itself(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fallback: its worker gone, main runs it, and a resume lands. Mutation: the commit
    leaves main's task running -> it holds the machine for a session that is live -> RED."""
    reached, released = _hold_the_finalizer(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        worker = rig.hosting(a.connection.pc_id)
        rig.dispatcher.worker_gone(worker.index, worker.incarnation)
        await asyncio.wait_for(reached.wait(), 5.0)
        b = await rig.live("b", session=session, sequence=2)
        await until(lambda: not finalizer.session_finalizing(session), "main stopped")
        released.set()
        assert state_of(rig, b.connection.pc_id) == "live"
        await until(lambda: not _closing(rig, session), "main's record ended")
        assert _ended_at(rig.store, session) is None

    _run(data_dir, scenario)


def test_a_commit_cancels_the_catch_up_of_that_session(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preflight list 2, row 6: catch-up ran inline, with no task to cancel. Mutation:
    it runs inline again -> the commit finds nothing -> the model keeps being asked for
    a live session's summary -> RED."""
    reached, released = _hold_the_finalizer(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        catching_up = asyncio.create_task(
            finalizer.finish_what_the_last_run_left(
                rig.store, user_model=UserModel(data_dir), test_mode=True
            )
        )
        await asyncio.wait_for(reached.wait(), 5.0)
        b = await rig.live("b", session=session)
        await until(lambda: not finalizer.session_finalizing(session), "it stopped")
        released.set()
        assert await asyncio.wait_for(catching_up, 5.0) == []
        assert state_of(rig, b.connection.pc_id) == "live"
        assert _ended_at(rig.store, session) is None

    _run(data_dir, scenario)


def test_catch_up_carries_on_past_a_session_a_commit_took(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One session's commit is that session's. Mutation: the cancel reaches the loop ->
    the next session stays open until the next boot -> RED."""
    reached, released = _hold_the_finalizer(monkeypatch)

    async def scenario(rig: Rig) -> None:
        taken = _a_stored_session(rig.store)
        next_up = _a_stored_session(rig.store)
        waiting = rig.store.sessions_awaiting_finalization()
        catching_up = asyncio.create_task(
            finalizer.finish_what_the_last_run_left(
                rig.store, user_model=UserModel(data_dir), test_mode=True
            )
        )
        await asyncio.wait_for(reached.wait(), 5.0)
        await rig.live("b", session=waiting[0])
        await until(lambda: not finalizer.session_finalizing(waiting[0]), "stopped")
        released.set()
        finished = await asyncio.wait_for(catching_up, 5.0)
        assert finished == [waiting[1]]
        assert {taken, next_up} == set(waiting)
        assert _ended_at(rig.store, waiting[1]) is not None

    _run(data_dir, scenario)


def test_catch_up_cancelled_at_shutdown_leaves_no_finalization_behind(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shutdown cancels the loop, and the session's task must go with it. Mutation: the
    task outlives its loop -> it writes through what shutdown is tearing down -> RED."""
    reached, _released = _hold_the_finalizer(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        catching_up = asyncio.create_task(
            finalizer.finish_what_the_last_run_left(
                rig.store, user_model=UserModel(data_dir), test_mode=True
            )
        )
        await asyncio.wait_for(reached.wait(), 5.0)
        catching_up.cancel()
        with pytest.raises(asyncio.CancelledError):
            await catching_up
        await until(lambda: not finalizer.session_finalizing(session), "it stopped")

    _run(data_dir, scenario)


def test_catch_up_leaves_a_session_on_mains_schedule(data_dir: Path) -> None:
    """A session that ended this boot, in the list from before: the timer has it.
    Mutation: catch-up ignores the schedule -> two finalizers of one row -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await _ended(rig, a)
        assert _closing(rig, session)

        def scheduled(session_id: str) -> bool:
            return rig.dispatcher.closes_session(DEFAULT_ACCOUNT_ID, session_id)

        finished = await finalizer.finish_what_the_last_run_left(
            rig.store,
            user_model=UserModel(data_dir),
            test_mode=True,
            is_scheduled=scheduled,
        )
        assert finished == []
        assert _ended_at(rig.store, session) is None

    _run(data_dir, scenario, grace_s=_LONG_GRACE_S)


def test_a_closing_is_keyed_by_account_and_session(data_dir: Path) -> None:
    """spec:439. Mutation: key by session alone -> B's commit takes A's timer -> RED."""

    async def scenario(rig: Rig) -> None:
        session = _a_stored_session(rig.store)
        a = await rig.live("a", session=session)
        await _ended(rig, a)
        state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
        assert state.session_slots(AccountId(ACCOUNT_B), SessionId(session)) == ()
        assert _closing(rig, session)
        assert not rig.dispatcher.closes_session(ACCOUNT_B, session)

    _run(data_dir, scenario, grace_s=_LONG_GRACE_S)
