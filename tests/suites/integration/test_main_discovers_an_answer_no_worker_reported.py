"""Main finds an answer whole in the store whether or not its worker reports it (C3 R4 §1).

A conversation's landing report is main's fast path to the answer push. The worker can
die after the answer is whole in the store and before its report reaches main, and
then only main's own scan of the store can find it. Real from the store through the
dispatcher's publication sweep to the push ledger; the notifier, which is the network
call, is the only double. The answer here is the intake deadline's note, which has no
audio and no publication row by design (L8): its binding is what makes it eligible.

Each test's observation window is bounded: the first push within `_WITHIN_S`, then
`_PASSES` more completed scan reads, counted as they happen, with no wall-clock wait.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import pytest

from tests.utils.hosted_session import NoFinalizer
from therapy.memory import MemoryStore
from therapy.memory.lease import LeaseClock
from therapy.voice.push import NOBODY, Landing, PushLedger
from therapy.voice.workers.dispatcher import WorkerDispatcher

if TYPE_CHECKING:
    from therapy.memory.store import PushEligibleReply

pytestmark = pytest.mark.integration

_PCM: Final = b"\x10\x27\xf0\xd8" * 800
_WITHIN_S: Final = 5.0
_EVERY_S: Final = 0.05
#: Scan reads after the push that must add nothing: each one re-reads past the note.
_PASSES: Final = 3


class _CountedReads:
    """The store's eligibility read, counted as each completes (any thread)."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store
        self._lock = threading.Lock()
        self.completed = 0

    def __call__(
        self, after: tuple[str, int] | None, limit: int
    ) -> Sequence[PushEligibleReply]:
        page = self._store.push_eligible_replies(after, limit)
        with self._lock:
            self.completed += 1
        return page


def _nothing(subject: str) -> int:
    del subject
    return 0


def _owes_nothing(session_id: str) -> frozenset[str]:
    del session_id
    return frozenset()


def _owing_nobody(accepted_since: datetime, after: str | None, limit: int) -> list[str]:
    del accepted_since, after, limit
    return []


def _dispatcher(ledger: PushLedger, reads: _CountedReads) -> WorkerDispatcher:
    return WorkerDispatcher(
        worker_count=1,
        leases=LeaseClock(1),
        ledger=ledger,
        resume_grace_s=0.0,
        release_claims=lambda _claimant: (),
        owes_work=_owes_nothing,
        owing_sessions=_owing_nobody,
        close_attempts=_nothing,
        finalizer=NoFinalizer(),
        sweep_every_s=_EVERY_S,
        eligible_publications=reads,
    )


def _a_note_bound_to_its_turn(store: MemoryStore) -> tuple[str, str, int]:
    """U accepted, claimed and recognized; the deadline's note given while it was, then
    bound to it: the session, U and the note's stored id."""
    session_id = uuid.uuid4().hex
    turn_id = str(uuid.uuid4())
    store.accept_voice_intake(session_id, turn_id, _PCM, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert claim.claim_token is not None
    note = store.add_turn(
        session_id, "assistant", "voice", "en", "I saved your message."
    )
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "Slow words.",
        client_turn_id=turn_id,
        voice_intake_claim=claim.claim_token,
    )
    store.answer_with_stored_reply(session_id, note, {turn_id: claim.claim_token})
    return session_id, turn_id, note


async def _until(condition: Callable[[], bool], what: str, within_s: float) -> None:
    """Poll observed state on the loop, bounded; the bound reached is the failure."""
    try:
        async with asyncio.timeout(within_s):
            while not condition():
                await asyncio.sleep(0.01)
    except TimeoutError:
        raise AssertionError(f"{what}: not within {within_s} s") from None


def _discovery(dispatcher: WorkerDispatcher) -> Callable[[], None]:
    start = getattr(dispatcher, "_start_the_sweeps", None)
    assert start is not None, "main has no durable discovery of a published answer"
    return cast(Callable[[], None], start)


def test_main_pushes_a_bound_note_no_worker_reported(tmp_path: Path) -> None:
    """The note is bound, and its worker never reports it: main pushes it once, and the
    scans that follow push nothing more.

    Reddening value: no push within `_WITHIN_S`, as at `49e2cab`, where main has no
    discovery of its own (lead's "RED first: what HEAD does for a note today").
    Mutation: periodic discovery disabled -> RED."""
    store = MemoryStore(tmp_path)
    reads = _CountedReads(store)
    sends: list[str] = []

    async def scenario() -> tuple[str, int]:
        ledger = PushLedger(lambda session_id: sends.append(session_id) or 1)
        dispatcher = _dispatcher(ledger, reads)
        try:
            _discovery(dispatcher)()
            session_id, _turn, note = await asyncio.to_thread(
                _a_note_bound_to_its_turn, store
            )
            await _until(lambda: bool(sends), "the bound note was pushed", _WITHIN_S)
            after = reads.completed
            await _until(
                lambda: reads.completed >= after + _PASSES,
                "the scan went on past the note",
                _WITHIN_S,
            )
            return session_id, note
        finally:
            await dispatcher.close()

    session_id, note = asyncio.run(scenario())

    print(
        f"[note no worker reported] note={note} sends={sends} reads={reads.completed}"
    )
    assert sends == [session_id]


@pytest.mark.parametrize("report", ["before", "after"])
def test_a_report_racing_the_scan_pushes_the_answer_once(
    tmp_path: Path, report: str
) -> None:
    """The worker's report of the same answer, replayed three times, lands before or
    after the scan finds it: one push, keyed by the stored assistant turn.

    Reddening value: a second push (report and scan each landing their own)."""
    store = MemoryStore(tmp_path)
    reads = _CountedReads(store)
    sends: list[str] = []

    async def scenario() -> str:
        ledger = PushLedger(lambda session_id: sends.append(session_id) or 1)
        dispatcher = _dispatcher(ledger, reads)
        try:
            session_id, turn_id, note = await asyncio.to_thread(
                _a_note_bound_to_its_turn, store
            )
            reported = Landing(
                "peer-a:0f1e",
                1,
                session_id,
                assistant_turn_ids=(note,),
                turn_ids=(turn_id,),
                minted_id=f"boot:incarnation:peer-a:0f1e:{note}",
            )

            def replay() -> None:
                for _replay in range(3):
                    ledger.land(reported, NOBODY)

            if report == "before":
                replay()
            _discovery(dispatcher)()
            await _until(lambda: bool(sends), "the answer was pushed", _WITHIN_S)
            after = reads.completed
            await _until(
                lambda: reads.completed >= after + _PASSES,
                "the scan went on past the answer",
                _WITHIN_S,
            )
            if report == "after":
                replay()
            await asyncio.wait_for(ledger.settled("peer-a:0f1e"), _WITHIN_S)
            return session_id
        finally:
            await dispatcher.close()

    session_id = asyncio.run(scenario())

    print(f"[report {report} scan] sends={sends} reads={reads.completed}")
    assert sends == [session_id]
