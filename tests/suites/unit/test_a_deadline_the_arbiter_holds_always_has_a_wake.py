"""A deadline main's arbiter holds always has a wake, whatever its clock reads next.

`MainArbiter` over the real `ArbitrationTable` (C2 §6.6, LD22), on a real loop, with a
clock the test scripts and a stub for the dispatcher. The table keeps a moment until a
reading reaches it and `next_wake` arms only moments past the reading it is given, so
a decision settled at one reading and re-armed from a later one loses any deadline
between the two: neither expired nor armed, it holds the owner waiting until some
other report (C3 R2 follow-through 2, `lifecycle-fault-vues1owl`: `early_dropped
0.103 ms`, then 295 s of distill waiting).

- A timer read as early: the loop's clock judged the moment come, the arbiter's read
  it 0.1 ms short (`clock.now` across CPUs, uvloop's ms timers), and its re-arm read
  0.1 ms past it.
- A report whose re-arm reads past a deadline the report's own reading still held.

**Observation windows (G-17).** Each starts once the scripted readings are in place
(right after the call that arms the wake, or right after the report) and lasts 1 s of
loop time, polled on observed state; every reading after the script is 46, past the
deadline. The owner must stop reading waiting inside it. Reddening value: still
waiting at 1 s, with nothing armed for the deadline.

**RED at `d000fef7`:** both windows end with the owner waiting. **Mutation (G-14):**
the re-arm reads its own clock for `next_wake` -> the report's test RED.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, cast

from therapy.voice.workers.arbiter import MainArbiter
from therapy.voice.workers.arbitration import (
    ArbitrationBounds,
    ArbitrationKey,
    ArbitrationState,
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
_CONNECTING_S: Final = 45.0
_BOUNDS: Final = ArbitrationBounds(
    connecting_s=_CONNECTING_S, settle_s=30.0, quiet_s=90.0, wait_s=300.0, queue_s=300.0
)
#: The report that starts the deadline, and the arm right after it, 10 ms short.
_REPORTED_AT: Final = 0.0
_ARMED_AT: Final = 44.99
#: Either side of the deadline by 0.1 ms: one decision's two readings.
_SHORT_OF_IT: Final = 44.9999
_PAST_IT: Final = 45.0001
#: Every reading after the script.
_LATER: Final = 46.0
_WITHIN_S: Final = 1.0
_POLL_S: Final = 0.005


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


@dataclass(eq=False)
class _ScriptedClock:
    """Each read takes the next scripted reading, then `now`; every reading is kept."""

    now: float = _REPORTED_AT
    script: deque[float] = field(default_factory=deque[float])
    served: list[float] = field(default_factory=list[float])

    def __call__(self) -> float:
        reading = self.script.popleft() if self.script else self.now
        self.served.append(reading)
        return reading

    def then(self, *readings: float, after: float) -> None:
        self.script.extend(readings)
        self.now = after


@dataclass(eq=False)
class _Workers:
    broadcasts: list[ArbitrationState] = field(default_factory=list[ArbitrationState])

    def broadcast(self, state: ArbitrationState) -> None:
        self.broadcasts.append(state)

    def grant(self, to: ArbitrationKey, job: JobId) -> bool:
        del to, job
        return True


async def _within(condition: Callable[[], bool], seconds: float) -> bool:
    """Whether `condition` held within `seconds` of loop time, polled on the loop."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while not condition():
        if loop.time() >= deadline:
            return False
        await asyncio.sleep(_POLL_S)
    return True


def _armed_for(arbiter: MainArbiter) -> float | None:
    return arbiter._armed_for  # pyright: ignore[reportPrivateUsage]


def _time_passed_outcomes(broad_log: io.StringIO) -> list[tuple[object, object]]:
    outcomes: list[tuple[object, object]] = []
    for line in broad_log.getvalue().splitlines():
        record = cast("dict[str, object]", json.loads(line))
        if (
            record.get("event.name") == "voice.arbitration"
            and record.get("operation") == "time_passed"
        ):
            outcomes.append((record.get("outcome"), record.get("duration_ms")))
    return outcomes


def test_a_wake_read_short_of_its_moment_still_lets_that_moment_pass(
    broad_log: io.StringIO,
) -> None:
    """The wake for A's connecting deadline reads 0.1 ms short; its re-arm 0.1 ms past."""
    clock = _ScriptedClock()
    workers = _Workers()

    async def scenario() -> tuple[bool, bool, float | None, list[float]]:
        arbiter = MainArbiter(bounds=_BOUNDS, workers=workers, clock=clock)
        clock.then(_REPORTED_AT, after=_ARMED_AT)
        arbiter.activity(_A, "connecting", None)
        # Before the loop can fire the wake: its two readings, then later ones.
        clock.then(_SHORT_OF_IT, _PAST_IT, after=_LATER)
        fired = await _within(lambda: _SHORT_OF_IT in clock.served, _WITHIN_S)
        stopped = await _within(lambda: not arbiter.owner_waiting, _WITHIN_S)
        armed_for = _armed_for(arbiter)
        arbiter.close()
        return fired, stopped, armed_for, list(clock.served)

    fired, stopped, armed_for, served = asyncio.run(scenario())

    assert fired, f"the wake never fired: readings {served}"
    assert stopped, (
        "the owner still read waiting 1 s after A's connecting deadline passed: "
        f"armed_for={armed_for}, readings {served}"
    )
    outcomes = _time_passed_outcomes(broad_log)
    assert outcomes == [("early", 0.1)], (
        f"the early wake was not reported as early and settled: {outcomes}"
    )


def test_a_report_whose_rearm_reads_past_a_held_deadline_still_wakes_for_it() -> None:
    """B's peer connects at 44.9999, when A's deadline still holds; its re-arm reads
    45.0001."""
    clock = _ScriptedClock()
    workers = _Workers()

    async def scenario() -> tuple[bool, bool, float | None, list[float]]:
        arbiter = MainArbiter(bounds=_BOUNDS, workers=workers, clock=clock)
        arbiter.activity(_A, "connecting", None)
        clock.then(_SHORT_OF_IT, _PAST_IT, after=_LATER)
        arbiter.activity(_B, "connected", None)
        read_as_scripted = not clock.script and arbiter.owner_waiting
        stopped = await _within(lambda: not arbiter.owner_waiting, _WITHIN_S)
        armed_for = _armed_for(arbiter)
        arbiter.close()
        return read_as_scripted, stopped, armed_for, list(clock.served)

    read_as_scripted, stopped, armed_for, served = asyncio.run(scenario())

    assert read_as_scripted, (
        f"B's report did not read the clock as scripted, A still held: {served}"
    )
    assert stopped, (
        "the owner still read waiting 1 s after A's connecting deadline passed: "
        f"armed_for={armed_for}, readings {served}"
    )
