"""The owed-work sweep outlives a hand-off that fails (C3, Fable P3 on `8d42c90`).

`OwedWorkSweep` is the events' backstop for the process's life: `start()` runs it
once and nothing restarts it. A session's hand-off that raises is reported, and the
sweep goes on to the next session and the next sweep. If the exception escapes, the
backstop ends silently and every later lost event costs its answer.

`OwedWorkSweep` on a real asyncio loop, the store stood in for by scripted pages.
**Observation window (G-17):** from `start()` until the third session, a later
sweep's, is handed off, bounded by `_WITHIN_S` (a failure bound, hundreds of the
sweep's 10 ms cadence). Reddening value: C never handed off, as at `8d42c90`.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Final

from therapy.memory.store import RecoveryPlacement
from therapy.voice.workers.dispatch_state import SessionId
from therapy.voice.workers.recovery import OwedWorkSweep

_EVERY_S: Final = 0.01
_WITHIN_S: Final = 5.0


class _HandOffFailed(RuntimeError):
    pass


def test_a_failing_hand_off_leaves_the_rest_of_the_sweep_and_the_next_one() -> None:
    pages: list[list[str]] = [["session-a", "session-b"], ["session-c"]]
    found: list[str] = []
    reports: list[tuple[str, Exception]] = []

    def owing(since: datetime, after: str | None, limit: int) -> list[str]:
        del since, after, limit
        return pages.pop(0) if pages else []

    async def scenario() -> None:
        reached = asyncio.Event()

        def hand_off(session: SessionId, work: RecoveryPlacement | None) -> None:
            assert work is None
            if session == "session-a":
                raise _HandOffFailed(session)
            found.append(session)
            if session == "session-c":
                reached.set()

        sweep = OwedWorkSweep(
            owing_sessions=owing,
            accepted_since=datetime.now(UTC),
            every_s=_EVERY_S,
            found=hand_off,
            report=lambda what, exc: reports.append((what, exc)),
        )
        sweep.start()
        try:
            await asyncio.wait_for(reached.wait(), _WITHIN_S)
        except TimeoutError:
            pass
        finally:
            sweep.close()

    asyncio.run(scenario())
    print(f"[hand-off failed] found={found} reports={reports}")
    assert found == ["session-b", "session-c"], (
        f"the sweep ended at a failed hand-off: found {found}"
    )
    assert [what for what, _ in reports] == ["found"], reports
    assert isinstance(reports[0][1], _HandOffFailed)
