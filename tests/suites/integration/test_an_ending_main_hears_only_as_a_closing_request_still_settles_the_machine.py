"""An ending main hears only as a closing request still settles the machine (C2 §6.6, D1).

A conversation's end reaches main twice: as its `conversation_ended` activity, and as
the `finalize_request` its closing asks with. The activity is a slot's foreground, so
main drops it once `DispatchState` has lost that slot. The request is never dropped,
and main marks the settle on it too: that mark is the backstop which keeps the 30 s
settle when the slot went first.

Main here is the real dispatcher, arbiter and table, over two real worker hosts on
real sockets (`hosted_workers`). B is live in one of them and main retires it; then
that worker's executor says, on its real stream, what B's pipeline says as it ends,
for a slot main no longer holds. The other worker asks for housekeeping the same way,
and keeps the grant main sends it.

**Observation windows (G-17).** The settle's opens just before B's end is sent, a
lower bound on when main heard it, and closes at the grant, bounded by `until`. A
grant's delivery is read at once after `grant` returns, and its arrival bounded.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Final, cast

import pytest

from tests.utils.hosted_workers import (
    HostedWorker,
    Rig,
    hosted_workers,
    state_of,
    until,
)
from therapy.voice import attention, lifecycle_seams
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.workers.arbitration import ArbitrationBounds, ArbitrationKey, JobId
from therapy.voice.workers.dispatch_state import AccountId, Incarnation, PcId, SlotId

pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]

#: Long enough to tell from the steps around it, inside `until`'s bound.
_SETTLE_S: Final = 2.0
#: Every other wait out of the way of the settle.
_BOUNDS: Final = ArbitrationBounds(
    connecting_s=0.2, settle_s=_SETTLE_S, quiet_s=0.2, wait_s=300.0, queue_s=300.0
)
#: A closing grace past the end of the test, so no closing asks for the machine here.
_GRACE_S: Final = 600.0
#: A slot no worker hosts: housekeeping's request is answered whatever its slot.
_HOUSEKEEPING_SLOT: Final = "9000"


@pytest.fixture(autouse=True)
def nothing_left_connecting() -> Iterator[None]:
    yield
    attention.the_owner_is_connected()


@pytest.fixture(autouse=True)
def fresh_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lifecycle_seams, "SEAMS", lifecycle_seams.LifecycleSeams())


def _slot_of(rig: Rig, pc_id: str) -> str:
    """B's slot as the wire names it."""
    state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
    route = state.route(AccountId(DEFAULT_ACCOUNT_ID), PcId(pc_id))
    assert route is not None
    return str(route.slot)


def _main_holds(rig: Rig, slot: str) -> bool:
    """Whether `DispatchState` still has the slot, in any state, as `_foreground` asks."""
    state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
    return state.slot(SlotId(int(slot))) is not None


def _grants_heard(worker: HostedWorker) -> list[tuple[str, float]]:
    """Each `admission_grant` that reaches this worker, and when, in place of its mirror."""
    heard: list[tuple[str, float]] = []

    def grant_heard(header: Mapping[str, object]) -> None:
        body = cast("Mapping[str, object]", header["body"])
        heard.append((cast(str, body["job_id"]), time.monotonic()))

    worker.service.executor.register_notice("admission_grant", grant_heard)
    return heard


def test_a_closing_request_for_a_slot_main_has_lost_still_settles_the_machine(
    data_dir: Path,
) -> None:
    """RED if main marks the settle on the activity alone: the grant comes at once."""

    async def scenario() -> tuple[float, float]:
        async with hosted_workers(
            data_dir, grace_s=_GRACE_S, arbitration=_BOUNDS
        ) as rig:
            b = await rig.live("b")
            pc_id = b.connection.pc_id
            slot = _slot_of(rig, pc_id)
            ending = rig.hosting(pc_id)
            asking = next(
                worker for worker in rig.workers.values() if worker is not ending
            )
            heard = _grants_heard(asking)
            assert await rig.dispatcher.disconnect(pc_id)
            await until(lambda: state_of(rig, pc_id) is None, "B retired")
            await until(lambda: not _main_holds(rig, slot), "main lost B's slot")
            ended = time.monotonic()
            ending.service.executor.emit(
                "activity",
                account_id=DEFAULT_ACCOUNT_ID,
                body={"slot": slot, "v": 0, "kind": "conversation_ended"},
            )
            ending.service.executor.emit(
                "finalize_request",
                account_id=DEFAULT_ACCOUNT_ID,
                body={"slot": slot, "v": 0, "session_id": b.session_id},
            )
            # Applied, then acked (LD21): main has heard the end before anyone asks.
            await until(
                lambda: not ending.service.executor.unacked(slot),
                "main applied B's closing request",
            )
            job = uuid.uuid4().hex
            asking.service.executor.emit(
                "admission_request",
                account_id=DEFAULT_ACCOUNT_ID,
                body={
                    "slot": _HOUSEKEEPING_SLOT,
                    "v": 0,
                    "job_id": job,
                    "kind": "summary",
                },
            )
            await until(lambda: bool(heard), "the housekeeping granted")
            assert heard[0][0] == job
            return ended, heard[0][1]

    ended, granted = asyncio.run(scenario())
    print(
        f"[backstop] settle_s={_SETTLE_S} ended={ended:.3f} granted={granted:.3f} "
        f"waited={granted - ended:.3f} red_below={_SETTLE_S}"
    )
    assert granted - ended >= _SETTLE_S, "housekeeping went inside the settle"


def test_main_says_whether_a_grant_reached_the_worker_that_asked(
    data_dir: Path,
) -> None:
    """D3's half in the dispatcher: gone, or its stream down, is a grant undelivered."""

    async def scenario() -> tuple[bool, bool, bool, list[str]]:
        async with hosted_workers(data_dir, arbitration=_BOUNDS) as rig:
            worker = rig.workers[2]
            heard = _grants_heard(worker)
            key = ArbitrationKey(
                account=AccountId(DEFAULT_ACCOUNT_ID),
                session=None,
                slot=SlotId(int(_HOUSEKEEPING_SLOT)),
                generation=None,
                incarnation=Incarnation(worker.incarnation),
            )
            live = rig.dispatcher.grant(key, JobId("job-live"))
            gone = rig.dispatcher.grant(
                replace(key, incarnation=Incarnation(uuid.uuid4().hex)),
                JobId("job-gone"),
            )
            await until(lambda: bool(heard), "the live worker heard its grant")
            await rig.dispatcher.close()
            closed = rig.dispatcher.grant(key, JobId("job-closed"))
            return live, gone, closed, [job for job, _ in heard]

    live, gone, closed, heard = asyncio.run(scenario())
    print(f"[delivery] live={live} gone={gone} closed={closed} heard={heard}")
    assert heard == ["job-live"], (
        f"the grants that arrived were not the live one's: {heard}"
    )
    assert (live, gone, closed) == (True, False, False), (
        f"delivery misreported: live={live} gone={gone} stream_closed={closed}"
    )
