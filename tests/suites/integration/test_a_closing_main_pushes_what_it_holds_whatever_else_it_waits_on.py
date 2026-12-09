"""A closing main pushes what it holds, whatever else it still waits on (LD18, R30 A).

The server's shutdown gives `WorkerDispatcher.close` `CLOSE_WITHIN_S`, and the push
ledger's drain comes last in it. So whatever precedes the drain has to leave it its
own bound, and the drain has to run however that ends: else a landing held behind an
answer in flight, whose own deadline is further off than the close, dies with the
loop unpushed.

The real dispatcher over a real worker's control socket (`served_worker`), and the
real ledger on the loop's own timers. The worker goes, and closing the journal
attempts it left blocks for good, as a store write behind a held SQLite lock does.

**Observation window (G-17).** From `close()` until it returns or its caller's bound
cuts it off, at most `CLOSE_WITHIN_S`. The held landing's own deadline,
`HELD_PUSH_DEADLINE_S` after it landed, lies past that window, so inside it only the
drain can push it.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from tests.utils.control_stream import BOOT_ID, WITHIN_S, served_worker
from tests.utils.hosted_session import NoFinalizer
from therapy.memory.lease import LeaseClock
from therapy.voice.push import (
    HELD_PUSH_DEADLINE_S,
    Attendance,
    Landing,
    LandingStanding,
    PushLedger,
)
from therapy.voice.workers.dispatcher import CLOSE_WITHIN_S, WorkerDispatcher

_SESSION: Final = "5" * 32
_SLOT: Final = "slot-a"


@dataclass(frozen=True, slots=True)
class _Closing:
    """What one close came to, as its caller saw it."""

    blocked: bool
    held: tuple[LandingStanding, ...]
    ended: str
    elapsed_s: float


def _no_claims(pc_id: str) -> tuple[str, ...]:
    del pc_id
    return ()


def _owes_nothing(session_id: str) -> frozenset[str]:
    """No voice work is ever accepted here."""
    del session_id
    return frozenset()


def _owing_nobody(accepted_since: datetime, after: str | None, limit: int) -> list[str]:
    """No voice work is ever accepted here."""
    del accepted_since, after, limit
    return []


async def _until(condition: Callable[[], bool], what: str) -> None:
    """Wait on observed state, bounded; the bound is a failure, not a pace."""
    deadline = time.monotonic() + WITHIN_S
    while not condition():
        assert time.monotonic() < deadline, f"never saw: {what}"
        await asyncio.sleep(0.01)


def test_a_closing_main_pushes_its_held_answer_while_a_background_op_never_ends() -> (
    None
):
    """A held landing is pushed by the drain, and `close` returns inside its caller's
    bound, while a background op it started never finishes. Mutation: drain only after
    an unbounded wait on the background -> the caller's bound cuts `close` off before
    the drain, and nothing is pushed -> RED."""
    assert HELD_PUSH_DEADLINE_S > CLOSE_WITHIN_S, "the window would see the deadline"
    pushes: list[str] = []
    entered = threading.Event()
    release = threading.Event()

    def notify(session_id: str) -> int:
        pushes.append(session_id)
        return 1

    def close_attempts(incarnation: str) -> int:
        del incarnation
        entered.set()
        release.wait()
        return 0

    async def scenario() -> _Closing:
        ledger = PushLedger(notify)
        dispatcher = WorkerDispatcher(
            worker_count=1,
            leases=LeaseClock(1),
            ledger=ledger,
            resume_grace_s=0.0,
            release_claims=_no_claims,
            owes_work=_owes_nothing,
            owing_sessions=_owing_nobody,
            close_attempts=close_attempts,
            finalizer=NoFinalizer(),
        )
        async with served_worker() as worker:
            incarnation = worker.envelope.incarnation
            dispatcher.worker_warm(
                1, incarnation, worker.socket_path, BOOT_ID, said_warm=True
            )
            await _until(lambda: bool(dispatcher.host_lanes()), "the worker attached")
            # Held: main's owner-left reached the slot before its word on whether an
            # answer is in flight there.
            ledger.land(
                Landing(_SLOT, 1, _SESSION, assistant_turn_ids=(1,)),
                Attendance(legacy=(_SLOT,)),
            )
            ledger.owner_left(_SLOT)
            held = ledger.landings(_SLOT)
            dispatcher.worker_gone(1, incarnation)
            try:
                blocked = await asyncio.to_thread(entered.wait, WITHIN_S)
                loop = asyncio.get_running_loop()
                started = loop.time()
                try:
                    await asyncio.wait_for(dispatcher.close(), CLOSE_WITHIN_S)
                    ended = "returned"
                except TimeoutError:
                    ended = "cut off by its caller's bound"
                return _Closing(blocked, held, ended, loop.time() - started)
            finally:
                release.set()

    closing = asyncio.run(scenario())

    print(
        f"[closing] blocked={closing.blocked} "
        f"held={[(s.held, s.pushed) for s in closing.held]} ended={closing.ended!r} "
        f"elapsed_s={closing.elapsed_s:.3f} bound_s={CLOSE_WITHIN_S} pushes={pushes}"
    )
    assert closing.blocked, "no background op of the close was blocked"
    assert [(s.held, s.pushed) for s in closing.held] == [(True, False)]
    assert pushes == [_SESSION], "the held answer was never pushed"
    assert closing.ended == "returned", "the close outran its caller's bound"
