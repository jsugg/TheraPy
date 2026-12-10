from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest

from tests.utils.hosted_session import NoFinalizer
from therapy.memory.lease import LeaseClock
from therapy.observability.model import WorkloadClass
from therapy.voice import push
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.push import Landing, PushLedger
from therapy.voice.workers.dispatch_state import (
    AccountId,
    DispatchState,
    Incarnation,
    Offer,
    PcId,
    PromoteGrant,
    Reserved,
    SessionId,
    Slot,
    WorkerIndex,
)
from therapy.voice.workers.dispatcher import WorkerDispatcher

_ACCOUNT = AccountId(DEFAULT_ACCOUNT_ID)
_SESSION = SessionId("conversation")


def _commit(state: DispatchState, session: SessionId) -> Slot:
    offer = state.offer(
        Offer(
            account=_ACCOUNT, session=session, pc_id=None,
            ordering=None, shows_ack=True, now=0,
        )
    )
    assert isinstance(offer, Reserved)
    assert state.answered(offer.slot, PcId(f"pc-{offer.slot}"), v=1) == ()
    (grant,) = state.peer_connected(offer.slot, v=2)
    assert isinstance(grant, PromoteGrant)
    state.built(offer.slot, g=grant.g, v=3, lease_g=7)
    state.committed(offer.slot, v=4)
    slot = state.slot(offer.slot)
    assert slot is not None
    return slot


@pytest.mark.parametrize("window", ["before_send", "executor_queue"])
@pytest.mark.parametrize("outcome", ["shown", "unseen", "partial", "other_session", "budget_spent"])
def test_a_queued_push_gives_the_returning_owner_one_show_window(
    monkeypatch: pytest.MonkeyPatch, window: str, outcome: str
) -> None:
    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        waiting = asyncio.Event()
        release = asyncio.Event()
        sends: list[str] = []
        shows: list[tuple[str, str]] = []
        now = 100.0

        def notify(session: str) -> int:
            sends.append(session)
            return 1

        async def hold(_landing: Landing) -> None:
            waiting.set()
            await release.wait()

        async def queued(
            workload: WorkloadClass, send: Callable[[str], int | None], session: str
        ) -> int | None:
            assert workload is WorkloadClass.BACKGROUND
            waiting.set()
            await release.wait()
            return await asyncio.to_thread(send, session)

        def show(_main: WorkerDispatcher, slot: Slot, landing: Landing) -> bool:
            assert asyncio.get_running_loop() is loop
            shows.append((str(slot.id), landing.landing_id))
            if outcome in {"shown", "partial"} and landing.sequence == 1:
                loop.call_soon(lambda: ledger.shown(landing.landing_id, by=str(slot.id)))
            return True

        ledger = PushLedger(
            notify,
            clock=lambda: now,
            before_send=hold if window == "before_send" else None,
            show_within_s=0.05,
        )
        if window == "executor_queue":
            monkeypatch.setattr(push, "run_in_thread", queued)
        monkeypatch.setattr(WorkerDispatcher, "_show", show)
        main = WorkerDispatcher(
            worker_count=1, leases=LeaseClock(1), ledger=ledger,
            resume_grace_s=5.0, release_claims=lambda _: (), owes_work=lambda _: (),
            owing_sessions=lambda _after, _cursor, _limit: (), close_attempts=lambda _: 0,
            finalizer=NoFinalizer(),
        )
        state = main._state  # pyright: ignore[reportPrivateUsage]
        state.worker_warm(WorkerIndex(1), Incarnation("worker"))
        old = _commit(state, _SESSION)
        left = state.owner_left(_ACCOUNT, page=None, pc_id=old.pc_id, named_turn_ids=())
        assert left.targets == (old.id,)
        landings = [Landing(str(old.id), 1, _SESSION, assistant_turn_ids=(7,))]
        if outcome == "partial":
            landings.append(Landing(str(old.id), 2, _SESSION, assistant_turn_ids=(8,)))
        for landing in landings:
            main._land(_ACCOUNT, landing)  # pyright: ignore[reportPrivateUsage]

        await asyncio.wait_for(waiting.wait(), 2.0)
        assert all(record.pushed for record in ledger.landings(str(old.id)))
        assert sends == []
        returned = _commit(
            state, SessionId("different conversation") if outcome == "other_session" else _SESSION
        )
        if outcome == "budget_spent":
            now += push.HELD_PUSH_DEADLINE_S

        release.set()
        await asyncio.wait_for(ledger.settled(str(old.id)), 2.0)

        expected_shows = (
            [] if outcome in {"other_session", "budget_spent"}
            else [(str(returned.id), landing.landing_id) for landing in landings]
        )
        assert (shows, sends) == (expected_shows, [] if outcome == "shown" else [_SESSION])
        ledger.departing(str(old.id), quiet=True)
        await asyncio.wait_for(ledger.settled(str(old.id)), 2.0)
        assert sends == ([] if outcome == "shown" else [_SESSION])

    asyncio.run(scenario())
