"""A session's recovery under way is never let go to make room (C3, Sol #3 on `8d42c90`).

Main keeps at most `_SESSIONS_KEPT` sessions' debts; past that one is let go, losing
no work, since the store keeps it and the sweep finds it again. A debt whose job still
runs is the one thing that must not go: `holds()` then says nothing is owed, and the
sweep's next find starts a second job for the session beside the first. Nor may a
debt between jobs go (Fable): it comes back with no jobs counted, and its next job
skips the stalled cadence. So the oldest debt with nothing under way goes, and with
none, every debt is kept and the overflow is an ERROR.

`SessionRecoveries` at its real `_SESSIONS_KEPT`; its workers and the store's answer
are stand-ins: every session owes one turn, and a job starts only where the test says
a worker can take one.

**Observation windows (G-17)**, each bounded by `_WITHIN_S` (a failure bound): from
the debt that overflows the count, created synchronously, through the read and the
`serve()` that follow the sweep's next find of A. Reddening values: a second job for A
while its first runs; A's debt, between jobs, let go; any debt let go while all are
under way. All three as at `8d42c90`, which lets the oldest go whatever it holds.
"""

from __future__ import annotations

import asyncio
import io
import json
import time
import uuid
from collections.abc import Callable, Collection
from typing import Final, cast

from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    PcId,
    SessionId,
    SlotAddress,
    SlotId,
    WorkerIndex,
)
from therapy.voice.workers.recovery import (
    _SESSIONS_KEPT,  # pyright: ignore[reportPrivateUsage]
    RecoveryJob,
    SessionRecoveries,
)

_ACCOUNT: Final = AccountId("default")
#: Session ids as the store mints them: the log keeps only a UUID as `session_id`.
_A: Final = SessionId(uuid.uuid4().hex)
_WITHIN_S: Final = 5.0
_POLL_S: Final = 0.005


class _Workers:
    """Nobody is live; a job starts in a warm worker wherever `takes` says one can."""

    def __init__(self, takes: Callable[[SessionId], bool]) -> None:
        self._takes = takes
        self.started: list[tuple[SessionId, RecoveryJob]] = []
        self.woken: list[SlotAddress] = []

    def live_conversation(
        self, account: AccountId, session: SessionId
    ) -> SlotAddress | None:
        del account, session
        return None

    def wake(self, to: SlotAddress) -> bool:
        self.woken.append(to)
        return True

    def start_recovery(
        self, account: AccountId, session: SessionId, *, fenced_epochs: tuple[str, ...] | None = None,
    ) -> RecoveryJob | None:
        assert fenced_epochs is None
        if not self._takes(session):
            return None
        number = len(self.started) + 1
        slot = SlotAddress(
            account, WorkerIndex(1), Incarnation("incarnation-1"), SlotId(number)
        )
        job = RecoveryJob(slot, PcId(f"recovery-{number}"))
        self.started.append((session, job))
        return job

    def jobs_for(self, session: SessionId) -> list[RecoveryJob]:
        return [job for of, job in self.started if of == session]


def _owes_one_turn(session: str) -> Collection[str]:
    return frozenset({f"turn-of-{session}"})


def _recoveries(workers: _Workers, failures: list[str]) -> SessionRecoveries:
    return SessionRecoveries(
        release_claims=lambda claimant: (),
        owes_work=_owes_one_turn,
        workers=workers,
        changed=lambda: None,
        report=lambda what, exc: failures.append(f"{what}: {exc!r}"),
    )


def _others(count: int) -> list[SessionId]:
    return [SessionId(uuid.uuid4().hex) for _ in range(count)]


async def _until(condition: Callable[[], bool], what: str) -> None:
    """Wait on observed state, bounded; the bound is a failure, not a pace."""
    deadline = time.monotonic() + _WITHIN_S
    while not condition():
        assert time.monotonic() < deadline, f"never saw: {what}"
        await asyncio.sleep(_POLL_S)


def _queue_notes(
    log: io.StringIO, outcome: str, *, severity: str = "ERROR"
) -> list[object]:
    """The sessions of each such `voice.recovery` queue note, at that severity."""
    records = [
        cast("dict[str, object]", json.loads(line))
        for line in log.getvalue().splitlines()
        if line.strip()
    ]
    return [
        record.get("session_id")
        for record in records
        if record.get("event.name") == "voice.recovery"
        and record.get("operation") == "queue"
        and record.get("outcome") == outcome
        and record.get("severity") == severity
    ]


def test_a_session_whose_job_runs_keeps_its_debt_and_gets_no_second_job(
    broad_log: io.StringIO,
) -> None:
    """A's job runs when `_SESSIONS_KEPT` more sessions are owed, none of which a
    worker can take; then the sweep finds A again (its job's slot passes `_swept`'s
    filter). Reddening value: a second job for A beside its first."""
    workers = _Workers(lambda session: session == _A)
    failures: list[str] = []
    others = _others(_SESSIONS_KEPT)

    async def scenario() -> None:
        recoveries = _recoveries(workers, failures)
        try:
            recoveries.requested(_ACCOUNT, _A)
            await _until(lambda: bool(workers.jobs_for(_A)), "A's job started")
            [job] = workers.jobs_for(_A)
            for other in others:
                recoveries.requested(_ACCOUNT, other)
            woken_before = workers.woken.count(job.slot)
            recoveries.requested(_ACCOUNT, _A)
            await _until(
                lambda: (
                    workers.woken.count(job.slot) > woken_before
                    or len(workers.jobs_for(_A)) > 1
                ),
                "A's running job woken, or a second job for A",
            )
            assert recoveries.holds(_ACCOUNT, _A), "A's debt was let go"
        finally:
            recoveries.close()

    asyncio.run(scenario())
    dropped = _queue_notes(broad_log, "dropped")
    print(
        f"[job runs] jobs_for_a={len(workers.jobs_for(_A))} dropped={dropped}"
        f" failures={failures}"
    )
    assert len(workers.jobs_for(_A)) == 1, "a second job started beside A's running one"
    assert dropped == [others[0]], f"not the oldest with nothing under way: {dropped}"
    assert not failures, failures


def test_a_session_between_jobs_keeps_its_debt_and_its_count(
    broad_log: io.StringIO,
) -> None:
    """A's job died: its next waits out a restart pause, and the jobs counted decide
    when the stalled cadence starts. `_SESSIONS_KEPT` more sessions are owed.
    Reddening value: A let go, to come back with no jobs counted."""
    workers = _Workers(lambda session: session == _A)
    failures: list[str] = []
    others = _others(_SESSIONS_KEPT)

    async def scenario() -> None:
        recoveries = _recoveries(workers, failures)
        try:
            recoveries.requested(_ACCOUNT, _A)
            await _until(lambda: bool(workers.jobs_for(_A)), "A's job started")
            [job] = workers.jobs_for(_A)
            recoveries.job_ended(job.slot.slot, died=True)
            for other in others:
                recoveries.requested(_ACCOUNT, other)
            assert recoveries.holds(_ACCOUNT, _A), "A's debt, between jobs, was let go"
        finally:
            recoveries.close()

    asyncio.run(scenario())
    dropped = _queue_notes(broad_log, "dropped")
    print(f"[between jobs] dropped={dropped} failures={failures}")
    assert dropped == [others[0]], f"not the oldest with nothing under way: {dropped}"
    assert not failures, failures


def test_with_every_session_under_way_none_is_let_go_and_the_overflow_is_reported(
    broad_log: io.StringIO,
) -> None:
    """`_SESSIONS_KEPT` sessions each have a running job when one more is owed.
    Reddening value: any debt let go, or no ERROR `queue overflow` for the newcomer."""
    workers = _Workers(lambda session: True)
    failures: list[str] = []
    running = [_A, *_others(_SESSIONS_KEPT - 1)]
    newcomer = SessionId(uuid.uuid4().hex)
    held: dict[SessionId, bool] = {}

    async def scenario() -> None:
        recoveries = _recoveries(workers, failures)
        try:
            for session in running:
                recoveries.requested(_ACCOUNT, session)
                await _until(
                    lambda session=session: bool(workers.jobs_for(session)),
                    f"{session}'s job started",
                )
            recoveries.requested(_ACCOUNT, newcomer)
            for session in [*running, newcomer]:
                held[session] = recoveries.holds(_ACCOUNT, session)
        finally:
            recoveries.close()

    asyncio.run(scenario())
    dropped = _queue_notes(broad_log, "dropped")
    overflow = _queue_notes(broad_log, "overflow")
    let_go = sorted(session for session, holds in held.items() if not holds)
    print(f"[all under way] let_go={let_go} dropped={dropped} overflow={overflow}")
    assert not let_go, f"debts under way were let go: {let_go}"
    assert not dropped, dropped
    assert overflow == [newcomer], f"the overflow was not reported: {overflow}"
    assert not failures, failures
