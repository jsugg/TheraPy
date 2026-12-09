"""What a dead conversation left in the store: claims back, a claimer, then its closing.

C3 Part 4 (AC-7, AC-10; spec C2 R33, R34, §5.5, LD20). A conversation whose worker
dies (T14) leaves its accepted turns in the store under claims nobody will give back,
and one that ends beside a live conversation of its session leaves its turns to that
one (§5.5 move-on). Main owes each such session its ended claimant's claims back in
the store, then someone to take the work up, and the session's closing only after.

The real dispatcher, control streams and hosts over real sockets on a real store
(`hosted_workers`); a death is main told so (`worker_gone`), as the pool tells it. A
transient store failure is `sqlite3.OperationalError` from the store's own release,
so main's code runs unchanged.

**Observation windows (G-17)**, each bounded by `until` (5 s):
- *release*: from `worker_gone` (or the ended holder's end) until the ended
  claimant's claims are back in the store. Reddening value: one release attempt and
  the claim still the dead claimant's.
- *closing*: from `worker_gone` until either main starts the session's closing or
  the refused release has been tried four times (the positive witness that the
  window outlasted many graces). Reddening value: a `started`/`started_here` note
  while the dead conversation's accepted turn is still unanswered.
- *placement*: from the release to the live conversation's `wake_intake`, or to a
  recovery job's start. Reddening value: no wake, or a wake ahead of the release.

**RED at `fe26980`**: a release that fails is reported and never tried again, the
closing starts at its first expiry, and §5.5's wake goes out over a claim still
fenced. **Mutations (G-14)**: recovery-pending omitted from closing admission ->
`closing` RED; the wake sent whether or not the release landed -> `placement` RED.
"""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import threading
import uuid
from collections.abc import Callable, Coroutine, Mapping
from pathlib import Path
from typing import Final, cast

import pytest

from tests.utils.hosted_workers import (
    ACCOUNT_B,
    Conversation,
    Rig,
    heard,
    hosted_workers,
    until,
)
from therapy.knowledge import distill as knowledge_distill
from therapy.memory import MemoryStore, finalizer
from therapy.memory.store import RecoveryPlacement
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.workers.dispatch_state import AccountId, PcId, SessionId
from therapy.voice.workers.recovery import (
    SessionRecoveries,
    _Recovery,  # pyright: ignore[reportPrivateUsage]
)
from therapy.voice.workers.service import Admission

pytestmark = [pytest.mark.integration, pytest.mark.raw_metrics]

#: Short enough that many expire inside one window.
_GRACE_S: Final = 0.05
_PCM: Final = b"\x10\x27\xf0\xd8" * 800
#: Main's recovery sweep, kept out of a window that proves an event's own path.
_NO_SWEEP_S: Final = 3600.0

type _Scenario = Callable[[Rig], Coroutine[object, object, None]]


@pytest.fixture(autouse=True)
def test_mode_finalization(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real finalizer, on the script test mode gives it."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")


def _run(
    data_dir: Path,
    scenario: _Scenario,
    *,
    count: int = 2,
    sweep_every_s: float | None = None,
) -> None:
    async def run() -> None:
        async with hosted_workers(
            data_dir, grace_s=_GRACE_S, count=count, sweep_every_s=sweep_every_s
        ) as rig:
            await scenario(rig)

    asyncio.run(run())


def _records(log: io.StringIO) -> list[dict[str, object]]:
    return [
        cast("dict[str, object]", json.loads(line))
        for line in log.getvalue().splitlines()
        if line.strip()
    ]


def _closing_notes(log: io.StringIO, session_id: str) -> list[object]:
    return [
        record.get("outcome")
        for record in _records(log)
        if record.get("event.name") == "voice.session_closing"
        and record.get("session_id") == session_id
    ]


def _started(notes: list[object]) -> bool:
    return any(note in ("started", "started_here") for note in notes)


class _Releases:
    """The store's release, refused for one claimant while `refusing` is set."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.refusing = threading.Event()
        self.prefix: str | None = None
        self.calls: list[tuple[str, str]] = []
        real = MemoryStore.release_voice_intake_claims_with_ids

        def release(store: MemoryStore, claimant: str) -> tuple[str, ...]:
            if claimant == self.prefix and self.refusing.is_set():
                self.calls.append((claimant, "refused"))
                raise sqlite3.OperationalError("database is locked")
            released = real(store, claimant)
            self.calls.append((claimant, "released"))
            return released

        monkeypatch.setattr(
            MemoryStore, "release_voice_intake_claims_with_ids", release
        )

    def refuse(self, claimant: str) -> None:
        self.prefix = claimant
        self.refusing.set()

    def refused(self, claimant: str) -> int:
        return self.calls.count((claimant, "refused"))

    def released(self, claimant: str) -> int:
        return self.calls.count((claimant, "released"))


def _accepted_and_claimed(store: MemoryStore, session_id: str, claimant: str) -> str:
    """One recording of `session_id`, durably accepted and claimed by `claimant`."""
    turn_id = str(uuid.uuid4())
    store.accept_voice_intake(session_id, turn_id, _PCM, 16_000)
    [claimed] = store.claim_pending_voice_intakes(session_id, claimant=claimant)
    assert claimed.client_turn_id == turn_id
    return turn_id


def _claim_of(store: MemoryStore, turn_id: str) -> str | None:
    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    return intake.claim_token


def _claimed_by(store: MemoryStore, turn_id: str, claimant: str) -> bool:
    claim = _claim_of(store, turn_id)
    return claim is not None and claim.startswith(f"{claimant}:")


def _die(rig: Rig, conversation: Conversation) -> None:
    worker = rig.hosting(conversation.connection.pc_id)
    rig.dispatcher.worker_gone(worker.index, worker.incarnation)


def _jobs_started(log: io.StringIO, session_id: str) -> list[dict[str, object]]:
    return [
        record
        for record in _records(log)
        if record.get("event.name") == "voice.recovery"
        and record.get("operation") == "job"
        and record.get("outcome") == "started"
        and record.get("session_id") == session_id
    ]


def _wakes(log: io.StringIO, rig: Rig, pc_id: str) -> list[int]:
    """Each `wake_intake` main sent, by the slot it named, read from main's state."""
    state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
    route = state.route(AccountId(DEFAULT_ACCOUNT_ID), PcId(pc_id))
    slot = None if route is None else int(route.slot)
    return [
        cast(int, record.get("slot"))
        for record in _records(log)
        if record.get("event.name") == "voice.dispatch"
        and record.get("operation") == "move_on"
        and record.get("outcome") == "woken"
        and record.get("slot") == slot
    ]


def test_a_dead_workers_claims_are_released_again_until_the_store_takes_them(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """Window *release*. The canary, a living conversation of another account in the
    other worker, keeps its own claim throughout. Reddening value: the dead claimant's
    claim still held, one refused attempt and nothing after it."""
    releases = _Releases(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = rig.store.create_session()
        canary_session = rig.store.create_session()
        dead = await rig.live("dead", session=session, page="page-dead")
        canary = await rig.live(
            "canary", session=canary_session, page="page-canary", account=ACCOUNT_B
        )
        dead_pc, canary_pc = dead.connection.pc_id, canary.connection.pc_id
        assert rig.homes[dead_pc] != rig.homes[canary_pc], "one worker each"
        turn = _accepted_and_claimed(rig.store, session, dead_pc)
        canary_turn = _accepted_and_claimed(rig.store, canary_session, canary_pc)
        releases.refuse(dead_pc)
        _die(rig, dead)
        await until(lambda: releases.refused(dead_pc) >= 1, "the first release refused")
        releases.refusing.clear()
        observed = await _seen(lambda: releases.released(dead_pc) >= 1)
        print(
            f"[release retried] calls={releases.calls} claim={_claim_of(rig.store, turn)}"
            f" canary_claim={_claim_of(rig.store, canary_turn)}"
        )
        assert observed, f"the refused release was never tried again: {releases.calls}"
        assert not _claimed_by(rig.store, turn, dead_pc), "still the dead claimant's"
        assert _claimed_by(rig.store, canary_turn, canary_pc), (
            "the canary lost its claim"
        )
        assert canary_pc not in {claimant for claimant, _ in releases.calls}

    _run(data_dir, scenario)


def test_a_dead_conversations_unanswered_turn_keeps_its_session_from_closing(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """Window *closing*: the release is refused until the window is over, so nothing
    can take the turn up. Then it lands, the turn is taken up, and the closing it was
    owed starts after. Reddening value: a started closing inside the window."""
    releases = _Releases(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = rig.store.create_session()
        dead = await rig.live("dead", session=session, page="page-dead")
        dead_pc = dead.connection.pc_id
        turn = _accepted_and_claimed(rig.store, session, dead_pc)
        releases.refuse(dead_pc)
        _die(rig, dead)
        await until(
            lambda: (
                _started(_closing_notes(broad_log, session))
                or releases.refused(dead_pc) >= 4
            ),
            "a started closing or four refused releases",
        )
        notes = _closing_notes(broad_log, session)
        stored = rig.store.session(session)
        assert stored is not None
        print(
            f"[closing held] notes={notes} refused={releases.refused(dead_pc)}"
            f" ended_at={stored['ended_at']} claim={_claim_of(rig.store, turn)}"
        )
        assert not _started(notes), f"closed ahead of its accepted turn: {notes}"
        assert stored["ended_at"] is None, "the session ended with a turn unanswered"
        releases.refusing.clear()
        rig.recoveries.proceed.set()
        await until(
            lambda: _started(_closing_notes(broad_log, session)),
            "the owed closing started once the turn was taken up",
        )
        intake = rig.store.voice_intake(turn, include_pcm=False)
        assert intake is not None
        assert intake.state in ("completed", "unheard", "failed"), (
            f"closed with the turn still {intake.state}"
        )

    _run(data_dir, scenario)


def test_a_reconnect_that_commits_takes_the_dead_conversations_work(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """Window *placement*: once the dead claimant's claims are back, the session's live
    conversation, a reconnect committed meanwhile, is woken to claim them, and no job
    is started beside it (one authority). Reddening value: no wake for it."""
    releases = _Releases(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = rig.store.create_session()
        dead = await rig.live("dead", session=session, page="page-dead")
        dead_pc = dead.connection.pc_id
        turn = _accepted_and_claimed(rig.store, session, dead_pc)
        releases.refuse(dead_pc)
        _die(rig, dead)
        await until(lambda: releases.refused(dead_pc) >= 1, "the first release refused")
        back = await rig.live("back", session=session, page="page-dead", sequence=2)
        back_pc = back.connection.pc_id
        releases.refusing.clear()
        woken = await _seen(lambda: bool(_wakes(broad_log, rig, back_pc)))
        print(
            f"[reconnect takes it] woken={woken} calls={releases.calls}"
            f" jobs={_jobs_started(broad_log, session)} claim={_claim_of(rig.store, turn)}"
        )
        assert woken, "the reconnect was never woken for the dead conversation's turn"
        assert releases.released(dead_pc) >= 1
        assert not _jobs_started(broad_log, session), "a job raced the live reconnect"

    _run(data_dir, scenario)


def test_a_recovery_job_whose_worker_dies_is_started_again_elsewhere(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """With nobody live in the session, a job takes the dead conversation's turn up;
    its own worker dies with the turn claimed, and another worker's job finishes it.
    Window: from the first death to the turn's terminal state, bounded. Reddening
    value: no job, or no second one after the first one's worker dies."""

    async def scenario(rig: Rig) -> None:
        session = rig.store.create_session()
        dead = await rig.live("dead", session=session, page="page-dead")
        dead_pc = dead.connection.pc_id
        dead_index = rig.hosting(dead_pc).index
        turn = _accepted_and_claimed(rig.store, session, dead_pc)
        _die(rig, dead)
        observed = await _seen(lambda: bool(_jobs_started(broad_log, session)))
        assert observed, "no job ever took the dead conversation's turn up"
        await until(lambda: bool(rig.recoveries.running), "the first job claimed it")
        first = rig.recoveries.running[0]
        assert first.worker != dead_index
        first_worker = rig.workers[first.worker]
        # Its process ends: the job goes with it, its claim left behind.
        first.task.cancel()
        rig.dispatcher.worker_gone(first_worker.index, first_worker.incarnation)
        rig.recoveries.proceed.set()
        await until(
            lambda: len(_jobs_started(broad_log, session)) >= 2,
            "a second job after the first one's worker died",
        )
        await until(
            lambda: _settled(rig.store, turn), "the second job settled the turn"
        )
        jobs = _jobs_started(broad_log, session)
        print(f"[job restarted] jobs={jobs} ran={rig.recoveries.ran}")
        assert jobs[0].get("pc_id") != jobs[1].get("pc_id"), "one claimant for both"
        assert rig.recoveries.ran[-1].worker not in (dead_index, first.worker)

    _run(data_dir, scenario, count=3)


def test_a_failed_release_before_a_move_on_is_retried_and_the_wake_follows_it(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """§5.5 move-on (review-fe26980 #5): A ends owning U, and B, live in the session,
    is woken to claim it only once A's claims are back in the store, however many
    tries that takes. Window *placement*. Reddening value: a wake while U is still
    A's, or A's claim never released."""
    releases = _Releases(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = rig.store.create_session()
        a = await rig.live("a", session=session, page="page-a")
        a_pc = a.connection.pc_id
        turn = _accepted_and_claimed(rig.store, session, a_pc)
        home = rig.hosting(a_pc)
        with rig.inside(home.index):
            a.reports.intake_dispatched(session, (turn,))
        await rig.caught_up()
        releases.refuse(a_pc)
        claims_at_wake: list[str | None] = []
        b = await rig.live("b", session=session, page="page-b")
        b_pc = b.connection.pc_id

        def woken() -> bool:
            if _wakes(broad_log, rig, b_pc) and not claims_at_wake:
                claims_at_wake.append(_claim_of(rig.store, turn))
            return bool(claims_at_wake)

        await until(lambda: releases.refused(a_pc) >= 1, "A's release refused")
        refused_before_wake = woken()
        releases.refusing.clear()
        observed = await _seen(woken)
        print(
            f"[move-on] woken={observed} early={refused_before_wake}"
            f" claim_at_wake={claims_at_wake} calls={releases.calls}"
            f" claim_now={_claim_of(rig.store, turn)}"
        )
        assert not refused_before_wake, "B was woken while U was still A's"
        assert observed, "B was never woken for U"
        assert claims_at_wake == [None] or not str(claims_at_wake[0]).startswith(
            f"{a_pc}:"
        ), f"the wake went out over A's claim: {claims_at_wake}"

    _run(data_dir, scenario)


def _settled(store: MemoryStore, turn_id: str) -> bool:
    intake = store.voice_intake(turn_id, include_pcm=False)
    return intake is not None and intake.state in ("completed", "unheard", "failed")


async def _seen(condition: Callable[[], bool]) -> bool:
    """Whether `condition` holds within the rig's bound: a window read, not a raise."""
    try:
        await until(condition, "")
    except AssertionError:
        return False
    return True


# C3 R2 follow-through (review-613a662): the store decides what a session owes.


class _HeldRead:
    """Main's first read of what `session` owes that finds nothing, held once it has
    its answer: a read in flight whose answer predates whatever the test lets in."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.session: str | None = None
        self.answered = threading.Event()
        self.may_return = threading.Event()
        real = MemoryStore.voice_recovery_placement

        def read(store: MemoryStore, session_id: str) -> RecoveryPlacement:
            answer = real(store, session_id)
            if (
                session_id == self.session
                and not answer.turns
                and not self.answered.is_set()
            ):
                self.answered.set()
                # Bounded, so a red never leaves a thread behind the test.
                self.may_return.wait(timeout=8.0)
            return answer

        monkeypatch.setattr(MemoryStore, "voice_recovery_placement", read)


def _foreign(rig: Rig, by: Conversation, session_id: str) -> str:
    """`by` durably accepts a recording resent into `session_id` and says so, as a
    worker does once it has acked it (`intake_foreign`)."""
    turn_id = str(uuid.uuid4())
    rig.store.accept_voice_intake(session_id, turn_id, _PCM, 16_000)
    with rig.inside(rig.homes[by.connection.pc_id]):
        by.reports.intake_foreign(session_id, turn_id)
    return turn_id


def _settled_by_a_job_of(rig: Rig, session_id: str, turn_id: str) -> bool:
    return _settled(rig.store, turn_id) and any(
        run.session_id == session_id and turn_id in run.settled
        for run in rig.recoveries.ran
    )


def test_work_a_dying_worker_accepted_into_another_session_is_still_taken_up(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """Sol #1. B durably accepts U, resent into A, and its worker dies before it says
    so (`hold_before_intake_ack`, ahead of `_wake_foreign_intake_owner`): main hears
    only of B's own session. Nobody hosts A and no page will come, yet U is taken up
    in A. Window: from B's death until a job of A settles U, bounded (`until`, 5 s,
    past the sweep's cadence). Reddening value: no job of A ever takes U, as at
    `613a662`."""

    async def scenario(rig: Rig) -> None:
        rig.recoveries.proceed.set()
        session_a = rig.store.create_session()
        b = await rig.live("b", session=rig.store.create_session(), page="page-b")
        turn = str(uuid.uuid4())
        rig.store.accept_voice_intake(session_a, turn, _PCM, 16_000)
        _die(rig, b)
        observed = await _seen(lambda: _settled_by_a_job_of(rig, session_a, turn))
        print(
            f"[died before saying] observed={observed}"
            f" jobs={_jobs_started(broad_log, session_a)} ran={rig.recoveries.ran}"
        )
        assert observed, "U, accepted into A by a worker that died, was never taken up"

    _run(data_dir, scenario)


def test_work_admitted_while_main_reads_its_session_is_read_again(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """Sol #2. A job of A answers U1 and ends; main reads what A owes. While that read,
    which found nothing, is in flight, B durably accepts U2 resent into A and says so.
    The read's answer predates U2, so it cannot end A's debt. Window: from the read's
    release until a job of A settles U2, bounded (`until`, 5 s). Reddening value: no
    job of A ever takes U2 (the stale read ended the debt, as at `613a662`)."""
    held = _HeldRead(monkeypatch)

    async def scenario(rig: Rig) -> None:
        rig.recoveries.proceed.set()
        session_a = rig.store.create_session()
        held.session = session_a
        b = await rig.live("b", session=rig.store.create_session(), page="page-b")
        first = _foreign(rig, b, session_a)
        await until(
            lambda: _settled_by_a_job_of(rig, session_a, first), "a job answered U1"
        )
        assert await asyncio.to_thread(held.answered.wait, 5.0), "main never read A"
        second = _foreign(rig, b, session_a)
        await rig.caught_up()
        held.may_return.set()
        observed = await _seen(lambda: _settled_by_a_job_of(rig, session_a, second))
        print(
            f"[admitted during the read] observed={observed}"
            f" jobs={_jobs_started(broad_log, session_a)} ran={rig.recoveries.ran}"
        )
        assert observed, "U2, admitted while main read A, was never taken up"

    _run(data_dir, scenario, sweep_every_s=_NO_SWEEP_S)


async def _moved_on_to_b(rig: Rig, broad_log: io.StringIO) -> tuple[str, str, str]:
    """A owned U and ended beside B, live in its session: U's claims go back and B is
    woken to claim it (§5.5). The rig's B never claims anything. (session, U, B)."""
    session = rig.store.create_session()
    a = await rig.live("a", session=session, page="page-a")
    a_pc = a.connection.pc_id
    turn = _accepted_and_claimed(rig.store, session, a_pc)
    with rig.inside(rig.homes[a_pc]):
        a.reports.intake_dispatched(session, (turn,))
    await rig.caught_up()
    b = await rig.live("b", session=session, page="page-b")
    b_pc = b.connection.pc_id
    await until(lambda: bool(_wakes(broad_log, rig, b_pc)), "B woken for U")
    assert not _claimed_by(rig.store, turn, a_pc), "U still A's"
    return session, turn, b_pc


def test_work_whose_woken_conversation_ends_before_claiming_it_is_taken_up(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """Fable P2-A. B, woken to claim U, ends before it does. A wake hands U to nobody:
    U is still the session's to answer, by a job now that nobody is live in it. Window:
    from B's end until a job of the session settles U, bounded (`until`, 5 s).
    Reddening value: no job ever takes U (the wake ended the debt, as at `613a662`)."""

    async def scenario(rig: Rig) -> None:
        rig.recoveries.proceed.set()
        session, turn, b_pc = await _moved_on_to_b(rig, broad_log)
        assert await rig.dispatcher.disconnect(b_pc)
        observed = await _seen(lambda: _settled_by_a_job_of(rig, session, turn))
        print(
            f"[woken then gone] observed={observed}"
            f" jobs={_jobs_started(broad_log, session)} claim={_claim_of(rig.store, turn)}"
        )
        assert observed, "U was left to a conversation that ended without claiming it"

    _run(data_dir, scenario, sweep_every_s=_NO_SWEEP_S)


def test_a_wake_leaves_the_debt_open_until_the_store_says_the_work_was_taken(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """A wake never pays the debt: main reads again, and while U is still unclaimed it
    wakes the live conversation again, and starts no job beside it (one authority).
    Window: from B's first wake until its second, bounded (`until`, 5 s). Reddening
    value: one wake, then nothing while U sits unclaimed (as at `613a662`), or a job."""

    async def scenario(rig: Rig) -> None:
        session, turn, b_pc = await _moved_on_to_b(rig, broad_log)
        woken_again = await _seen(lambda: len(_wakes(broad_log, rig, b_pc)) >= 2)
        print(
            f"[debt outlives the wake] wakes={len(_wakes(broad_log, rig, b_pc))}"
            f" jobs={_jobs_started(broad_log, session)} claim={_claim_of(rig.store, turn)}"
        )
        assert woken_again, "U sat unclaimed after one wake and main never looked again"
        assert not _jobs_started(broad_log, session), (
            "a job raced the live conversation"
        )

    _run(data_dir, scenario)


def test_a_job_that_ends_holding_claims_gives_them_back_to_the_store(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """Sol #3. A job ends, its worker alive, with U still claimed: its teardown's
    release failed. Main owes that claimant's claims back as it does a dead one's, so
    the next job can take U. Window: from the first job's end until a later job of the
    session settles U, bounded (`until`, 5 s). Reddening value: U still the first job's,
    every later job drained (as at `613a662`)."""

    async def scenario(rig: Rig) -> None:
        rig.recoveries.keeps_claims = 1
        rig.recoveries.proceed.set()
        session_a = rig.store.create_session()
        b = await rig.live("b", session=rig.store.create_session(), page="page-b")
        turn = _foreign(rig, b, session_a)
        await until(lambda: bool(rig.recoveries.running), "the first job claimed U")
        first = rig.recoveries.running[0]
        observed = await _seen(lambda: _settled_by_a_job_of(rig, session_a, turn))
        print(
            f"[job ended holding] observed={observed} first={first.claimant}"
            f" released={rig.released} claim={_claim_of(rig.store, turn)}"
            f" jobs={len(_jobs_started(broad_log, session_a))}"
        )
        assert observed, "U stayed the first job's after it ended"
        assert first.claimant in rig.released, "main never gave its claims back"

    _run(data_dir, scenario)


def _wake_replies(rig: Rig, index: int) -> list[str]:
    """Each `wake_intake` this worker answered, by its reply's type."""
    replies: list[str] = []
    executor = rig.workers[index].service.executor
    carry_out = executor._prefixes["wake_intake"]  # pyright: ignore[reportPrivateUsage]

    def prefix(header: Mapping[str, object]) -> Admission:
        admission = carry_out(header)
        replies.append("none" if admission.reply is None else admission.reply.type)
        return admission

    executor.register("wake_intake", prefix)
    return replies


def test_a_wake_reaches_a_running_recovery_job(
    data_dir: Path, broad_log: io.StringIO
) -> None:
    """Fable P3-v. A job is running for A when another recording is admitted into it;
    main wakes the job, which must take the wake (`accepted`), not refuse it as stale:
    main and the worker agree on the job slot's version. Window: from U2's admission
    until the job's worker answers the wake, bounded (`until`, 5 s). Reddening value:
    `stale`, as at `613a662` (main minted the slot at v=0, the worker at v=1)."""

    async def scenario(rig: Rig) -> None:
        session_a = rig.store.create_session()
        b = await rig.live("b", session=rig.store.create_session(), page="page-b")
        _foreign(rig, b, session_a)
        await until(lambda: bool(rig.recoveries.running), "a job running for A")
        job = rig.recoveries.running[0]
        replies = _wake_replies(rig, job.worker)
        _foreign(rig, b, session_a)
        await until(lambda: bool(replies), "the job's worker answered the wake")
        rig.recoveries.proceed.set()
        print(f"[wake to a job] replies={replies} job={job.claimant}")
        assert replies == ["accepted"], f"the job refused main's wake: {replies}"

    _run(data_dir, scenario)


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


def _ended_at(store: MemoryStore, session_id: str) -> object:
    session = store.session(session_id)
    assert session is not None
    return session["ended_at"]


def test_work_admitted_into_a_session_being_closed_revokes_its_closing(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """Sol #4. A's closing is running in its worker, past every check, when B admits U
    resent into A. The closing would write A's artifacts without U's exchange, so the
    work's arrival revokes it, as a commit does, and it is owed again once U is taken
    up. Window: from the finalizer's release until A reads closed, or the revoked
    finalizer has stopped, bounded (`until`, 5 s); then until A closes after U settled.
    Reddening value: A closed while U, accepted into it, was still being answered."""
    reached, released = _hold_the_finalizer(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session_a = rig.store.create_session()
        rig.store.add_turn(session_a, "user", "voice", "en", "i had a long day")
        rig.store.add_turn(session_a, "assistant", "voice", "en", "tell me about it")
        a = await rig.live("a", session=session_a, page="page-a")
        revokes = heard(rig.hosting(a.connection.pc_id), "finalize_revoke")
        assert await rig.dispatcher.disconnect(a.connection.pc_id)
        await asyncio.wait_for(reached.wait(), 5.0)
        b = await rig.live("b", session=rig.store.create_session(), page="page-b")
        turn = _foreign(rig, b, session_a)
        await until(lambda: bool(rig.recoveries.running), "a job took U up")
        released.set()
        await until(
            lambda: (
                _ended_at(rig.store, session_a) is not None
                or (bool(revokes) and not finalizer.session_finalizing(session_a))
            ),
            "A closed, or its closing revoked and stopped",
        )
        closed_early = _ended_at(rig.store, session_a)
        settled_then = _settled(rig.store, turn)
        rig.recoveries.proceed.set()
        await until(lambda: _settled(rig.store, turn), "the job settled U")
        closed_after = await _seen(lambda: _ended_at(rig.store, session_a) is not None)
        print(
            f"[closing revoked] closed_early={closed_early} settled_then={settled_then}"
            f" revokes={revokes} closed_after={closed_after}"
            f" notes={_closing_notes(broad_log, session_a)}"
        )
        assert closed_early is None, (
            "A closed while U, accepted into it, was unanswered"
        )
        assert revokes, "the running closing was never revoked"
        assert closed_after, "A's closing was not owed again once U was taken up"

    _run(data_dir, scenario)


# C3 R2 review fixes (review-8d42c90): one authority across a job's restart backoff.


class _Serves:
    """The loop time each `serve()` of main's recoveries began at, once it returned."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.began: list[float] = []
        real = SessionRecoveries.serve

        def serve(recoveries: SessionRecoveries) -> None:
            began = asyncio.get_running_loop().time()
            real(recoveries)
            self.began.append(began)

        monkeypatch.setattr(SessionRecoveries, "serve", serve)


def _debt(rig: Rig, session_id: str) -> _Recovery | None:
    """Main's recovery debt for the session, as its authority keeps it."""
    recoveries = rig.dispatcher._recoveries  # pyright: ignore[reportPrivateUsage]
    debts = recoveries._recoveries  # pyright: ignore[reportPrivateUsage]
    return debts.get((AccountId(DEFAULT_ACCOUNT_ID), SessionId(session_id)))


def _queued_in_its_backoff(rig: Rig, session_id: str) -> bool:
    debt = _debt(rig, session_id)
    return (
        debt is not None
        and debt.wanted
        and debt.job is None
        and not debt.owed
        and asyncio.get_running_loop().time() < debt.not_before
    )


def test_a_reconnect_inside_a_jobs_restart_backoff_takes_the_work_from_it(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """Sol #2 / Fable P2. Job 1 takes U up and its worker dies; its replacement is
    queued behind a restart pause. A reconnect commits inside that pause, so U is the
    live conversation's (one authority, R34): no second job may start when the pause
    ends. The test claims U for the reconnect, standing in for the intake scheduler
    the rig's conversations do not run.

    Window: from the reconnect's commit, inside job 1's backoff (precondition), until
    A's debt ends, bounded (`until`, 5 s); the binding moment is the first `serve()`
    at or after the backoff's end. Reddening value: a second `job started` for A
    there, which claims U ahead of the reconnect, as at `8d42c90`."""
    serves = _Serves(monkeypatch)

    async def scenario(rig: Rig) -> None:
        session = rig.store.create_session()
        dead = await rig.live("dead", session=session, page="page-dead")
        turn = _accepted_and_claimed(rig.store, session, dead.connection.pc_id)
        _die(rig, dead)
        await until(lambda: bool(rig.recoveries.running), "job 1 claimed U")
        first = rig.recoveries.running[0]
        first_worker = rig.workers[first.worker]
        first.task.cancel()
        rig.dispatcher.worker_gone(first_worker.index, first_worker.incarnation)
        await until(
            lambda: _queued_in_its_backoff(rig, session),
            "precondition: job 1's replacement queued behind its restart pause",
        )
        debt = _debt(rig, session)
        assert debt is not None
        backoff_ends = debt.not_before
        back = await rig.live("back", session=session, page="page-dead", sequence=2)
        back_pc = back.connection.pc_id
        committed_at = asyncio.get_running_loop().time()
        assert committed_at < backoff_ends, (
            f"precondition: the reconnect committed at {committed_at:.3f},"
            f" past job 1's backoff ({backoff_ends:.3f})"
        )
        await until(
            lambda: any(began >= backoff_ends for began in serves.began),
            "a serve() at the backoff's end",
        )
        jobs_at_its_end = len(_jobs_started(broad_log, session))
        claimed = rig.store.claim_pending_voice_intakes(session, claimant=back_pc)
        for intake in claimed:
            assert intake.claim_token is not None
            rig.store.finish_voice_intake(
                intake.client_turn_id, "unheard", claim_token=intake.claim_token
            )
        ended = await _seen(
            lambda: (
                not rig.dispatcher.recovering(
                    AccountId(DEFAULT_ACCOUNT_ID), SessionId(session)
                )
            )
        )
        jobs = _jobs_started(broad_log, session)
        print(
            f"[reconnect in the backoff] jobs_at_its_end={jobs_at_its_end}"
            f" jobs={len(jobs)} claimed={[c.client_turn_id for c in claimed]}"
            f" wakes={len(_wakes(broad_log, rig, back_pc))} ended={ended}"
            f" committed_at={committed_at:.3f} backoff_ends={backoff_ends:.3f}"
        )
        assert len(jobs) == 1, f"a job started beside the live reconnect: {jobs}"
        assert [c.client_turn_id for c in claimed] == [turn], (
            "U was not left for the live reconnect to claim"
        )
        assert _wakes(broad_log, rig, back_pc), "the reconnect was never woken for U"
        assert ended, "A's debt outlived the reconnect answering U"

    _run(data_dir, scenario, count=3)
