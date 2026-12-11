"""A start takes its session only after its commit transaction lands (C2 R1, LD20).

`built`, then commit or cancel, then the transaction, then one step with no await
in it that moves the session in memory. A transaction that raises or loses its
compare-and-set moved nothing, so the session's holder never noticed; a start cut
short while its transaction runs moves nothing either, and whoever waits for the
outcome still hears it.

The real `_PipelineStart` and a real store; `run_bot` itself is not built here.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import uuid
from collections.abc import Coroutine, Iterator
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest

from tests.utils.type_contracts import MetricCall
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory.finalizer import (
    finalize_owned_session,
    register_session_finalizer,
)
from therapy.memory.lease import LeaseClock
from therapy.memory.store import RowDict
from therapy.observability.context import current_trace_context
from therapy.voice import live

_WITHIN_S = 5.0


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path)


@pytest.fixture
def stored_session(store: MemoryStore) -> Iterator[str]:
    """A stored session held by another pipeline, whose entry goes with the test."""
    session_id = store.create_session()
    token = live.claim(session_id)
    yield session_id
    live.release(session_id, token)


#: Each test's starts: `live` outlives a test, and a restore refuses while it holds any.
_starts: list[pipeline._PipelineStart] = []  # pyright: ignore[reportPrivateUsage]


@pytest.fixture(autouse=True)
def no_start_left_holding_a_session() -> Iterator[None]:
    yield
    while _starts:
        start = _starts.pop()
        live.release(start.session_id, start.token)


def _registered(session_id: str) -> pipeline._PipelineStart:  # pyright: ignore[reportPrivateUsage]
    start = pipeline._PipelineStart()  # pyright: ignore[reportPrivateUsage]
    _starts.append(start)
    start.register(
        session_id,
        persona=None,
        allow_materialization=False,
        materialization_parent=None,
    )
    return start


def _held_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Event, threading.Event]:
    """The transaction waits in its executor thread until it is let go."""
    entered, let_go = threading.Event(), threading.Event()
    real_commit = MemoryStore.commit_session_lease

    def held(self: MemoryStore, session_id: str, lease_g: int) -> bool:
        entered.set()
        assert let_go.wait(_WITHIN_S), "the test never let the transaction go"
        return real_commit(self, session_id, lease_g)

    monkeypatch.setattr(MemoryStore, "commit_session_lease", held)
    return entered, let_go


def test_nothing_moves_in_memory_while_the_transaction_is_in_its_thread(
    monkeypatch: pytest.MonkeyPatch, store: MemoryStore, stored_session: str
) -> None:
    """Mutation: take ownership before the transaction -> B owns an open question."""
    entered, let_go = _held_transaction(monkeypatch)
    start = _registered(stored_session)
    owner_before = live._owners[stored_session].token  # pyright: ignore[reportPrivateUsage]

    async def the_owners_finalization() -> None:
        await asyncio.Event().wait()

    async def scenario() -> tuple[object, bool, bool, bool, object]:
        queued = register_session_finalizer(
            stored_session, owner_before, the_owners_finalization()
        )
        committing = asyncio.create_task(
            start.commit(store, LeaseClock(store.next_boot_epoch()))
        )
        assert await asyncio.to_thread(entered.wait, _WITHIN_S)
        during = (
            live._owners[stored_session].token,  # pyright: ignore[reportPrivateUsage]
            start.committed,
            queued.cancelled(),
            start.may_start_finalization,
        )
        let_go.set()
        await asyncio.wait_for(committing, _WITHIN_S)
        # Cancelled, then given its turn to end, by the step after the transaction.
        await asyncio.wait({queued}, timeout=_WITHIN_S)
        return *during, live._owners[stored_session].token  # pyright: ignore[reportPrivateUsage]

    owner_during, committed, cancelled, may_finalize, owner_after = asyncio.run(
        scenario()
    )

    print(
        f"[during] same_owner={owner_during is owner_before} committed={committed} "
        f"cancelled={cancelled} may_finalize={may_finalize}"
    )
    assert owner_during is owner_before, "ownership moved before the transaction"
    assert (committed, cancelled, may_finalize) == (False, False, False)
    assert owner_after is start.token, "the commit never took the session"
    assert start.lease_g > 0
    assert store.session_lease(stored_session) == start.lease_g


def test_a_commit_makes_its_scheduler_the_one_a_foreign_admission_wakes(
    store: MemoryStore, stored_session: str
) -> None:
    """The owner move at the commit, for intake: only the newest commit is woken.

    Mutation: delete `_commit_voice_intake_scheduler` -> nobody is the owner, so
    every scheduler of the conversation wakes.
    """
    first, second = _registered(stored_session), _registered(stored_session)
    woken = {first: asyncio.Event(), second: asyncio.Event()}

    async def scenario() -> None:
        leases = LeaseClock(store.next_boot_epoch())
        for start, wakeup in woken.items():
            pipeline._register_voice_intake_scheduler(  # pyright: ignore[reportPrivateUsage]
                stored_session, start.token, wakeup
            )
            await start.commit(store, leases)

    asyncio.run(scenario())
    assert pipeline._wake_voice_intake_owner(stored_session)  # pyright: ignore[reportPrivateUsage]
    for start in woken:
        pipeline._unregister_voice_intake_scheduler(stored_session, start.token)  # pyright: ignore[reportPrivateUsage]

    assert [wakeup.is_set() for wakeup in woken.values()] == [False, True]


def test_a_transaction_that_raises_moves_nothing(
    monkeypatch: pytest.MonkeyPatch, store: MemoryStore, stored_session: str
) -> None:
    def locked(self: MemoryStore, session_id: str, lease_g: int) -> bool:
        del self, session_id, lease_g
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(MemoryStore, "commit_session_lease", locked)
    start = _registered(stored_session)
    owner_before = live._owners[stored_session].token  # pyright: ignore[reportPrivateUsage]

    async def scenario() -> None:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            await start.commit(store, LeaseClock(store.next_boot_epoch()))
        await start.commit_landed()

    asyncio.run(scenario())

    assert start.committed is False
    assert start.lease_g == 0, "a failed commit left its lease for later rows"
    assert live._owners[stored_session].token is owner_before  # pyright: ignore[reportPrivateUsage]
    assert start.decide() is False, "a failed start closed a session somebody holds"


def test_a_lost_compare_and_set_is_a_failed_commit(
    store: MemoryStore, stored_session: str
) -> None:
    """Mutation: treat a lost compare-and-set as success -> B owns what it lost."""
    from therapy.voice.promotion import SessionCommitLost

    leases = LeaseClock(store.next_boot_epoch())
    older, newer = leases.mint(), leases.mint()
    assert store.commit_session_lease(stored_session, newer)
    start = _registered(stored_session)
    owner_before = live._owners[stored_session].token  # pyright: ignore[reportPrivateUsage]

    class _Older:
        def mint(self) -> int:
            return older

    async def scenario() -> None:
        with pytest.raises(SessionCommitLost):
            await start.commit(store, _Older())
        await start.commit_landed()

    asyncio.run(scenario())

    print(f"[lost] committed={start.committed} lease={start.lease_g}")
    assert start.committed is False
    assert start.lease_g == 0
    assert live._owners[stored_session].token is owner_before  # pyright: ignore[reportPrivateUsage]
    assert store.session_lease(stored_session) == newer
    assert start.decide() is False


def test_a_session_not_stored_yet_is_no_lost_commit(store: MemoryStore) -> None:
    """A fresh conversation has no row until its first turn, so nothing took a lease.

    The transaction says False here too, and only one of the two is a loss. Read
    alike, every new conversation fails to commit.
    """
    session_id = uuid.uuid4().hex
    start = _registered(session_id)

    async def scenario() -> None:
        await start.commit(store, LeaseClock(store.next_boot_epoch()))

    asyncio.run(scenario())
    try:
        assert start.committed is True
        assert start.lease_g > 0, "the row this start creates needs its lease"
        assert store.session_lease(session_id) == 0
    finally:
        live.release(session_id, start.token)


@pytest.mark.parametrize("nobody_else_holds", [False, True])
def test_a_commit_cut_short_moves_nothing_and_its_outcome_is_waited_for(
    monkeypatch: pytest.MonkeyPatch, store: MemoryStore, nobody_else_holds: bool
) -> None:
    """Cancelled in its transaction, which lands anyway (preflight list 1, row 4).

    The cancelled start takes nothing, so a holder keeps the session. With nobody
    holding it the start is abandoned into closing what it reopened, under the
    lease it finds. Either way nothing is decided before the thread has ended.
    """
    session_id = store.create_session()
    holder = None if nobody_else_holds else live.claim(session_id)
    entered, let_go = _held_transaction(monkeypatch)
    start = _registered(session_id)

    async def scenario() -> tuple[bool, bool, bool]:
        committing = asyncio.create_task(
            start.commit(store, LeaseClock(store.next_boot_epoch()))
        )
        assert await asyncio.to_thread(entered.wait, _WITHIN_S)
        committing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await committing
        landing = asyncio.create_task(start.commit_landed())
        await asyncio.wait({landing}, timeout=0.05)
        waited, may_finalize = not landing.done(), start.may_start_finalization
        let_go.set()
        await asyncio.wait_for(landing, _WITHIN_S)
        return waited, may_finalize, start.decide()

    try:
        waited, may_finalize, finalizes = asyncio.run(scenario())
    finally:
        live.release(session_id, holder if holder is not None else start.token)

    print(f"[cut-short] waited={waited} may={may_finalize} finalizes={finalizes}")
    assert waited is True, "the outcome was not waited for"
    assert may_finalize is False, "a finalization could start with the outcome unknown"
    assert start.committed is False
    assert finalizes is nobody_else_holds
    assert store.session_lease(session_id) > 0, "the transaction was stopped after all"


def test_a_commit_waits_for_its_word_and_runs_under_the_lease_it_is_given(
    monkeypatch: pytest.MonkeyPatch, store: MemoryStore, stored_session: str
) -> None:
    """Main's lease, verbatim, and no epoch of this process's own (row 6)."""
    from therapy.memory.lease import GrantedLease
    from therapy.voice.promotion import Promotion

    def no_clock(_data_dir: Path | None) -> LeaseClock:
        raise AssertionError("a worker takes no durable epoch of its own")

    monkeypatch.setattr(pipeline, "_lease_clock_for", no_clock)
    start = _registered(stored_session)
    promotion = Promotion()
    lease_g = LeaseClock(store.next_boot_epoch()).mint()

    async def scenario() -> tuple[bool, str | None]:
        promoted = asyncio.create_task(
            pipeline._take_the_session_when_told(start, store, promotion)  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.wait_for(promotion.until_built(), _WITHIN_S)
        told_yet = start.durable_commit is not None
        promotion.commit(GrantedLease(lease_g))
        settled = await asyncio.wait_for(promotion.until_settled(), _WITHIN_S)
        await promoted
        return told_yet, settled

    told_yet, failure = asyncio.run(scenario())

    assert told_yet is False, "the transaction ran before main's word"
    assert failure is None
    assert start.committed is True
    assert store.session_lease(stored_session) == lease_g


def test_a_cancelled_promotion_runs_no_transaction(
    store: MemoryStore, stored_session: str
) -> None:
    from therapy.voice.promotion import Promotion, PromotionCancelled

    start = _registered(stored_session)
    promotion = Promotion()

    async def scenario() -> None:
        promoted = asyncio.create_task(
            pipeline._take_the_session_when_told(start, store, promotion)  # pyright: ignore[reportPrivateUsage]
        )
        await asyncio.wait_for(promotion.until_built(), _WITHIN_S)
        promotion.cancel()
        with pytest.raises(PromotionCancelled):
            await promoted

    asyncio.run(scenario())

    assert start.durable_commit is None
    assert store.session_lease(stored_session) == 0
    assert start.decide() is False


def _a_session_a_finalizer_owes(store: MemoryStore) -> tuple[str, object]:
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "I slept badly again.")
    store.add_turn(session_id, "assistant", "text", "en", "That sounds draining.")
    return session_id, live.claim(session_id)


def _finalization(
    store: MemoryStore, tmp_path: Path, session_id: str, owner: object
) -> Coroutine[object, object, None]:
    parent = current_trace_context()
    return finalize_owned_session(
        session_id,
        store=store,
        user_model=UserModel(tmp_path),
        owner=owner,
        test_mode=True,
        parent_trace_id=parent.trace_id,
        parent_span_id=parent.span_id,
    )


async def _b_lands_and_gives_up(
    store: MemoryStore,
    start: pipeline._PipelineStart,  # pyright: ignore[reportPrivateUsage]
) -> None:
    """Its transaction lands, its peer has gone, and it leaves the session to A."""
    from therapy.voice.promotion import PromotionCancelled

    with pytest.raises(PromotionCancelled):
        await start.commit(
            store,
            LeaseClock(store.next_boot_epoch()),
            may_take_ownership=lambda: False,
        )
    await start.commit_landed()
    assert start.decide() is False


def test_an_owners_finalizer_closes_the_session_a_given_up_start_left_it(
    store: MemoryStore, tmp_path: Path
) -> None:
    """Audit F1. A stands aside for B; B's transaction lands; B gives up; A closes.

    A's lease has to be read once B is out of the way, or every write it makes is
    refused and the session stays open until the next boot, owned by nobody who
    will close it. Mutation: read the lease before the wait.
    """
    session_id, owner = _a_session_a_finalizer_owes(store)
    start = _registered(session_id)

    async def scenario() -> None:
        finalizing = register_session_finalizer(
            session_id, owner, _finalization(store, tmp_path, session_id, owner)
        )
        # Long enough to reach its stand-aside; nothing here depends on less.
        await asyncio.sleep(0.2)
        await _b_lands_and_gives_up(store, start)
        await asyncio.wait_for(asyncio.shield(finalizing), _WITHIN_S)

    try:
        asyncio.run(scenario())
    finally:
        live.release(session_id, owner)

    session = store.session(session_id)
    assert session is not None
    print(
        f"[f1] ended_at={session['ended_at']} lease={store.session_lease(session_id)}"
    )
    assert session["ended_at"] is not None, "open, with nobody left to close it"


def test_a_start_that_comes_and_goes_around_the_lease_read_is_not_missed(
    monkeypatch: pytest.MonkeyPatch, store: MemoryStore, tmp_path: Path
) -> None:
    """B registers before A's read returns, and has given up before A looks again.

    It is no longer in flight when A checks, so asking only who is in flight now
    reads as nobody, and A writes under the lease B revoked. Mutation: ask that.
    """
    session_id, owner = _a_session_a_finalizer_owes(store)
    real_read = MemoryStore.session_lease
    reads = 0

    async def scenario() -> None:
        loop = asyncio.get_running_loop()

        def read_then_b_comes_and_goes(self: MemoryStore, read_id: str) -> int:
            nonlocal reads
            lease = real_read(self, read_id)
            reads += 1
            if reads == 1:
                start = _registered(session_id)
                asyncio.run_coroutine_threadsafe(
                    _b_lands_and_gives_up(store, start), loop
                ).result(_WITHIN_S)
            return lease

        monkeypatch.setattr(MemoryStore, "session_lease", read_then_b_comes_and_goes)
        finalizing = register_session_finalizer(
            session_id, owner, _finalization(store, tmp_path, session_id, owner)
        )
        await asyncio.wait_for(asyncio.shield(finalizing), _WITHIN_S)

    try:
        asyncio.run(scenario())
    finally:
        monkeypatch.setattr(MemoryStore, "session_lease", real_read)
        live.release(session_id, owner)

    session = store.session(session_id)
    assert session is not None
    print(f"[f1-window] ended_at={session['ended_at']} reads={reads}")
    assert session["ended_at"] is not None, "A wrote under the lease B had revoked"


def _held_turns_read(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Event, threading.Event]:
    """A's first read of the turns waits: it is past validation, into its artifacts."""
    entered, let_go = threading.Event(), threading.Event()
    real_turns = MemoryStore.session_turns
    reads = 0

    def held(self: MemoryStore, session_id: str) -> list[RowDict]:
        nonlocal reads
        reads += 1
        if reads == 1:
            entered.set()
            assert let_go.wait(_WITHIN_S), "the test never let the read go"
        return real_turns(self, session_id)

    monkeypatch.setattr(MemoryStore, "session_turns", held)
    return entered, let_go


def test_a_finalizer_refused_for_its_lease_starts_over_and_closes_the_session(
    monkeypatch: pytest.MonkeyPatch, store: MemoryStore, tmp_path: Path
) -> None:
    """Sol's sequence 1. A is past every check, in its artifacts, when B lands and goes.

    Nothing guards this window except the refusal itself: A's writes are refused,
    and A, still the owner, starts over under the lease the session has now.
    Mutation: stop at the refusal -> open, ownerless, no finalizer.
    """
    session_id, owner = _a_session_a_finalizer_owes(store)
    entered, let_go = _held_turns_read(monkeypatch)

    async def scenario() -> None:
        finalizing = register_session_finalizer(
            session_id, owner, _finalization(store, tmp_path, session_id, owner)
        )
        assert await asyncio.to_thread(entered.wait, _WITHIN_S)
        start = _registered(session_id)
        await _b_lands_and_gives_up(store, start)
        let_go.set()
        await asyncio.wait_for(asyncio.shield(finalizing), _WITHIN_S)

    try:
        asyncio.run(scenario())
    finally:
        live.release(session_id, owner)

    session = store.session(session_id)
    assert session is not None
    print(f"[seq1] ended_at={session['ended_at']} summary={session['summary']}")
    assert session["ended_at"] is not None, "open, with nobody left to close it"
    assert session["summary"], "the closing write lost the summary it was refused with"


def test_a_retry_stands_aside_for_a_start_in_flight_and_never_uses_its_lease(
    monkeypatch: pytest.MonkeyPatch, store: MemoryStore, tmp_path: Path
) -> None:
    """A is refused with B landed and still in flight: A owns nothing to act on yet.

    A read of the session then returns B's lease, so a write under it would land
    while B may yet take the session. A stands aside again, and closes only once B
    has gone. Mutation: retry at once -> closed under an attempt's lease.
    """
    from therapy.voice.promotion import PromotionCancelled

    session_id, owner = _a_session_a_finalizer_owes(store)
    entered, let_go = _held_turns_read(monkeypatch)

    async def scenario() -> str | None:
        finalizing = register_session_finalizer(
            session_id, owner, _finalization(store, tmp_path, session_id, owner)
        )
        assert await asyncio.to_thread(entered.wait, _WITHIN_S)
        late = _registered(session_id)
        # It lands and gives up in `commit`; until its teardown decides, it is in flight.
        committing = asyncio.create_task(
            late.commit(
                store,
                LeaseClock(store.next_boot_epoch()),
                may_take_ownership=lambda: False,
            )
        )
        await asyncio.wait({committing}, timeout=_WITHIN_S)
        let_go.set()
        await asyncio.wait({finalizing}, timeout=0.3)
        while_in_flight = store.session(session_id)
        assert while_in_flight is not None
        with pytest.raises(PromotionCancelled):
            await committing
        await late.commit_landed()
        assert late.decide() is False
        await asyncio.wait_for(asyncio.shield(finalizing), _WITHIN_S)
        return cast("str | None", while_in_flight["ended_at"])

    try:
        ended_while_in_flight = asyncio.run(scenario())
    finally:
        live.release(session_id, owner)

    session = store.session(session_id)
    assert session is not None
    print(
        f"[retry] while_in_flight={ended_while_in_flight} ended={session['ended_at']}"
    )
    assert ended_while_in_flight is None, "A wrote under a lease a start still held"
    assert session["ended_at"] is not None, "open, with nobody left to close it"


def test_a_finalizer_whose_session_was_taken_stops_at_its_refusal(
    monkeypatch: pytest.MonkeyPatch, store: MemoryStore, tmp_path: Path
) -> None:
    """B has the session and A is left to run on: A's refusal is final.

    B's commit cancels A in the usual run, so this keeps it from reaching A, as a
    write past its ownership check does. Starting over would fight the new owner.
    Mutation: retry whoever holds it now.
    """
    session_id, owner = _a_session_a_finalizer_owes(store)
    entered, let_go = _held_turns_read(monkeypatch)

    async def scenario() -> None:
        finalizing = register_session_finalizer(
            session_id, owner, _finalization(store, tmp_path, session_id, owner)
        )
        assert await asyncio.to_thread(entered.wait, _WITHIN_S)
        start = _registered(session_id)
        leases = LeaseClock(store.next_boot_epoch())
        assert store.commit_session_lease(session_id, leases.mint())
        live.commit(session_id, start.token)
        let_go.set()
        await asyncio.wait_for(asyncio.shield(finalizing), _WITHIN_S)

    asyncio.run(scenario())

    session = store.session(session_id)
    assert session is not None
    print(f"[taken] ended_at={session['ended_at']}")
    assert session["ended_at"] is None, "A closed a session B had taken"


def test_a_retried_finalization_repeats_its_writes_without_doubling_anything(
    monkeypatch: pytest.MonkeyPatch, store: MemoryStore, tmp_path: Path
) -> None:
    """The refused pass may have got anywhere. What a retry repeats lands once.

    Distillation goes first in that pass, so it lands under the old lease only in a
    run that was not refused; a run refused there wrote nothing and goes again.
    """
    session_id, owner = _a_session_a_finalizer_owes(store)
    model = UserModel(tmp_path)
    entered, let_go = _held_turns_read(monkeypatch)

    def counts() -> tuple[int, int]:
        with sqlite3.connect(tmp_path / "therapy-v2.db") as connection:
            runs = connection.execute(
                "SELECT COUNT(*) FROM distillation_runs WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            succeeded = connection.execute(
                "SELECT COUNT(*) FROM distillation_runs "
                "WHERE session_id = ? AND state = 'succeeded'",
                (session_id,),
            ).fetchone()
        return int(runs[0]), int(succeeded[0])

    async def scenario() -> None:
        finalizing = register_session_finalizer(
            session_id, owner, _finalization(store, tmp_path, session_id, owner)
        )
        assert await asyncio.to_thread(entered.wait, _WITHIN_S)
        start = _registered(session_id)
        await _b_lands_and_gives_up(store, start)
        let_go.set()
        await asyncio.wait_for(asyncio.shield(finalizing), _WITHIN_S)

    try:
        asyncio.run(scenario())
    finally:
        live.release(session_id, owner)

    session = store.session(session_id)
    assert session is not None
    runs, succeeded = counts()
    print(
        f"[repeat] runs={runs} succeeded={succeeded} title={session['title']} "
        f"recap={session['recap']} ended={session['ended_at'] is not None} "
        f"nodes={len(model.nodes())}"
    )
    assert (runs, succeeded) == (1, 1), "the retry doubled the distillation"
    assert session["title"] == "Acceptance conversation"
    assert session["recap"] == "You reflected on: I slept badly again."
    assert session["ended_at"] is not None


def test_a_pass_refused_only_at_its_close_repeats_nothing_it_already_landed(
    monkeypatch: pytest.MonkeyPatch,
    store: MemoryStore,
    tmp_path: Path,
    metric_calls: list[MetricCall],
) -> None:
    """B lands after A's distillation, so that landed and the close was refused.

    The retry finds the run succeeded and applies nothing; the recap fills once; the
    title is rewritten with what it already says. Only the close is new work.
    """
    session_id, owner = _a_session_a_finalizer_owes(store)
    real_end = MemoryStore.end_session
    closes: list[bool] = []

    async def scenario() -> None:
        loop = asyncio.get_running_loop()

        def b_lands_first(
            self: MemoryStore,
            closed_id: str,
            summary: str | None = None,
            **lease: int | None,
        ) -> bool:
            if not closes:
                asyncio.run_coroutine_threadsafe(
                    _b_lands_and_gives_up(store, _registered(session_id)), loop
                ).result(_WITHIN_S)
            closed = real_end(self, closed_id, summary, **lease)
            closes.append(closed)
            return closed

        monkeypatch.setattr(MemoryStore, "end_session", b_lands_first)
        finalizing = register_session_finalizer(
            session_id, owner, _finalization(store, tmp_path, session_id, owner)
        )
        await asyncio.wait_for(asyncio.shield(finalizing), _WITHIN_S)

    try:
        asyncio.run(scenario())
    finally:
        live.release(session_id, owner)

    session = store.session(session_id)
    assert session is not None
    with closing(sqlite3.connect(tmp_path / "therapy-v2.db")) as connection:
        run = connection.execute(
            "SELECT state, attempt_count FROM distillation_runs WHERE session_id = ?",
            (session_id,),
        ).fetchall()
    revoked = [
        attrs.get("outcome")
        for name, _value, attrs in metric_calls
        if name == "therapy_session_finalizations_total"
        and attrs.get("artifact") == "session"
    ]
    print(f"[repeat-close] closes={closes} run={run} session_metric={revoked}")
    assert closes == [False, True]
    assert run == [("succeeded", 1)], "the retry applied the distillation again"
    assert session["title"] == "Acceptance conversation"
    assert session["recap"] == "You reflected on: I slept badly again."
    assert session["ended_at"] is not None
    assert revoked == ["lease_revoked"], "each refused pass is counted, once"
