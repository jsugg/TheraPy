"""Main's arbiter carries out what the table decides, whatever goes wrong around it.

`MainArbiter` over the real `ArbitrationTable` (C2 §6.6, LD22, I14), with a clock the
test moves and `_Workers` in place of the dispatcher: what main was asked to send,
and whether each grant reached the incarnation it was for. Each test is one of the
ways the world around the table fails: a grant nobody can hear (D3), a timer whose
work raised (D4), a worker that died while asking (D5), a shutdown with main's own
housekeeping still waiting (D6).

**Observation windows (G-17).** Every decision but a timer's is read right after the
call that makes it, on the same loop turn. A timer's is read once it fires, waited
for on observed state and bounded by `_WITHIN_S`; the clock is moved before the loop
can fire it, so what it reads is what the test set.
"""

from __future__ import annotations

import asyncio
import io
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, cast

from therapy.voice.workers.arbiter import MainArbiter
from therapy.voice.workers.arbitration import (
    ArbitrationBounds,
    ArbitrationKey,
    ArbitrationState,
    HoldId,
    JobId,
)
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    SessionId,
    SlotId,
)

_W1: Final = Incarnation("incarnation-of-1")
_W2: Final = Incarnation("incarnation-of-2")
_HOLD: Final = HoldId("hold-1")
_JOB: Final = JobId("job-1")
_OTHER_JOB: Final = JobId("job-2")
_T: Final = 1_000.0
#: Every wait long, so nothing here moves on its own unless a test says so.
_BOUNDS: Final = ArbitrationBounds(
    connecting_s=45.0, settle_s=30.0, quiet_s=90.0, wait_s=300.0, queue_s=300.0
)
_TTL_MS: Final = 600_000
#: Each of the two short holds the timer test lets expire, in ms and in s.
_FIRST_TTL_MS: Final = 50
_SECOND_TTL_MS: Final = 100
_WITHIN_S: Final = 5.0


def _key(slot: int, incarnation: Incarnation) -> ArbitrationKey:
    return ArbitrationKey(
        account=AccountId("owner"),
        session=SessionId(f"session-{slot}"),
        slot=SlotId(slot),
        generation=1,
        incarnation=incarnation,
    )


_A: Final = _key(1, _W1)
_B: Final = _key(2, _W2)


class _Broken(RuntimeError):
    """A failure the arbiter has no way to expect."""


@dataclass(eq=False)
class _Clock:
    now: float = _T

    def __call__(self) -> float:
        return self.now


@dataclass(eq=False)
class _Workers:
    """The dispatcher as the arbiter sees it: what it was asked, and what got through."""

    unreachable: set[Incarnation] = field(default_factory=set[Incarnation])
    broadcasts: list[ArbitrationState] = field(default_factory=list[ArbitrationState])
    grants: list[tuple[Incarnation, JobId]] = field(
        default_factory=list[tuple[Incarnation, JobId]]
    )
    #: How many broadcasts from now on raise, and how many did.
    breaking: int = 0
    broken: int = 0

    def broadcast(self, state: ArbitrationState) -> None:
        if self.breaking:
            self.breaking -= 1
            self.broken += 1
            raise _Broken("broadcast")
        self.broadcasts.append(state)

    def grant(self, to: ArbitrationKey, job: JobId) -> bool:
        if to.incarnation in self.unreachable:
            return False
        self.grants.append((to.incarnation, job))
        return True


def _arbiter(workers: _Workers, clock: _Clock) -> MainArbiter:
    return MainArbiter(bounds=_BOUNDS, workers=workers, clock=clock)


async def _until(condition: Callable[[], bool], what: str) -> None:
    """Wait on observed state, bounded; the bound is a failure, not a pace."""
    deadline = time.monotonic() + _WITHIN_S
    while not condition():
        assert time.monotonic() < deadline, f"never saw: {what}"
        await asyncio.sleep(0.005)


def _main_asked(broad_log: io.StringIO, kind: str) -> int:
    asked = 0
    for line in broad_log.getvalue().splitlines():
        record = cast("dict[str, object]", json.loads(line))
        if (
            record.get("event.name") == "voice.arbitration"
            and record.get("outcome") == "asked"
            and record.get("artifact") == kind
            and record.get("incarnation") is None
        ):
            asked += 1
    return asked


def test_a_grant_that_cannot_reach_its_worker_frees_the_machine_for_the_next_job() -> (
    None
):
    """D3: a lost grant is given back at once, not held for `queue_s` by nobody."""
    workers = _Workers(unreachable={_W1})

    async def scenario() -> list[tuple[Incarnation, JobId]]:
        arbiter = _arbiter(workers, _Clock())
        arbiter.hold_acquired(_B, _HOLD, kind="floor", ttl_ms=_TTL_MS)
        arbiter.admission_requested(_JOB, "summary", by=_A)
        arbiter.admission_requested(_OTHER_JOB, "distill", by=_B)
        arbiter.hold_released(_B, _HOLD)
        arbiter.close()
        return list(workers.grants)

    grants = asyncio.run(scenario())

    assert grants == [(_W2, _OTHER_JOB)], (
        f"the job behind an undeliverable grant was not granted at once: {grants}"
    )


def test_the_timer_comes_back_after_its_work_raised() -> None:
    """D4: a wake that raised still leaves the next one armed."""
    workers = _Workers()
    clock = _Clock()

    async def scenario() -> list[ArbitrationState]:
        arbiter = _arbiter(workers, clock)
        arbiter.hold_acquired(_A, HoldId("first"), kind="floor", ttl_ms=_FIRST_TTL_MS)
        arbiter.hold_acquired(_B, HoldId("second"), kind="floor", ttl_ms=_SECOND_TTL_MS)
        # Before the loop can fire the first wake, which then finds the first hold over.
        clock.now = _T + _FIRST_TTL_MS / 1000
        workers.breaking = 1
        await _until(lambda: workers.broken == 1, "the first wake's broadcast raise")
        clock.now = _T + _SECOND_TTL_MS / 1000
        await _until(
            lambda: any(not state.foreground_holds for state in workers.broadcasts),
            "the next wake let the second hold go",
        )
        arbiter.close()
        return list(workers.broadcasts)

    broadcasts = asyncio.run(scenario())

    assert broadcasts[-1].foreground_holds == (), f"timer never came back: {broadcasts}"


def test_a_dead_worker_leaves_nothing_main_noted_of_what_it_asked() -> None:
    """D5: T14 drops its jobs from the table, and main's own notes of them too."""
    workers = _Workers()

    async def scenario() -> tuple[bool, bool]:
        arbiter = _arbiter(workers, _Clock())
        arbiter.hold_acquired(_B, _HOLD, kind="floor", ttl_ms=_TTL_MS)
        arbiter.admission_requested(_JOB, "summary", by=_A)
        asked = arbiter._asked  # pyright: ignore[reportPrivateUsage]
        noted = (_A.slot, _JOB) in asked
        arbiter.incarnation_dead(_W1)
        kept = (_A.slot, _JOB) in arbiter._asked  # pyright: ignore[reportPrivateUsage]
        arbiter.close()
        return noted, kept

    noted, kept = asyncio.run(scenario())

    assert noted, "main never noted what the worker asked"
    assert not kept, "main kept its note of a dead worker's job"


def test_shutting_down_ends_mains_own_waits_at_once(broad_log: io.StringIO) -> None:
    """D6: main's housekeeping stops waiting, and stays owed, when its arbiter closes.

    Ended as a cancellation, so no artifact is written for it and the session is still
    owed to the next boot's catch-up. One asked after the close ends the same way.
    """
    workers = _Workers()

    async def mains_turn(arbiter: MainArbiter) -> None:
        async with arbiter.turn_at_the_machine("title"):
            pass

    async def scenario() -> tuple[bool, bool]:
        arbiter = _arbiter(workers, _Clock())
        arbiter.hold_acquired(_B, _HOLD, kind="floor", ttl_ms=_TTL_MS)
        waiting = asyncio.ensure_future(mains_turn(arbiter))
        await _until(lambda: _main_asked(broad_log, "title") == 1, "main asked")
        arbiter.close()
        late = asyncio.ensure_future(mains_turn(arbiter))
        await asyncio.wait({waiting, late}, timeout=_WITHIN_S)
        return waiting.done() and waiting.cancelled(), late.done() and late.cancelled()

    waiting_ended, late_ended = asyncio.run(scenario())

    assert waiting_ended, "main's own wait outlived its arbiter's close"
    assert late_ended, "main's call asked after the close still waited"
