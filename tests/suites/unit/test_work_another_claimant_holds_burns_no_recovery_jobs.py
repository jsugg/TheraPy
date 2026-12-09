"""Work a living claimant holds is not owed a recovery job (C3 R2 follow-through, change 1).

Fable P2-B: main's owes-work read and a recovery job's drained check must be one
store question, accepted voice work a claimer could take up NOW: unclaimed, or under
a claim that expired. A session whose only accepted turn is claimed by another
conversation of it, one departing with that turn in hand, owes no job: a job started
for it finds nothing it can claim and drains at once. If main's read ignores claims,
every drained job reads as work still owed, the next job starts after its backoff,
and the session burns its whole job allowance on work it never could take, then is
abandoned while that conversation still answers it.

This test joins the real read scheduled by the witnessed request. The held case
requires an empty decision and no starts; the released case must request a job.
"""

from __future__ import annotations

import asyncio
import io
import json
import uuid
from pathlib import Path
from typing import Final, cast

import pytest

from therapy.memory import MemoryStore
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    PcId,
    SessionId,
    SlotAddress,
    SlotId,
    WorkerIndex,
)
from therapy.voice.workers.recovery import RecoveryJob, SessionRecoveries

_ACCOUNT: Final = AccountId("default")
_PCM: Final = b"\x10\x27\xf0\xd8" * 800


class _Workers:
    """Every job main asks for starts at once, in a warm worker; nobody is live."""

    def __init__(self) -> None:
        self.started: list[RecoveryJob] = []

    def live_conversation(
        self, account: AccountId, session: SessionId
    ) -> SlotAddress | None:
        del account, session
        return None

    def wake(self, to: SlotAddress) -> bool:
        del to
        return True

    def start_recovery(
        self, account: AccountId, session: SessionId, *, fenced_epochs: tuple[str, ...] | None = None,
    ) -> RecoveryJob | None:
        del session
        assert fenced_epochs is None
        slot = SlotAddress(
            account,
            WorkerIndex(1),
            Incarnation("incarnation-1"),
            SlotId(len(self.started) + 1),
        )
        job = RecoveryJob(slot, PcId(f"recovery-{uuid.uuid4().hex}"))
        self.started.append(job)
        return job


def _abandoned(log: io.StringIO, session_id: str) -> list[dict[str, object]]:
    records = [
        cast("dict[str, object]", json.loads(line))
        for line in log.getvalue().splitlines()
        if line.strip()
    ]
    return [
        record
        for record in records
        if record.get("event.name") == "voice.recovery"
        and record.get("outcome") == "abandoned"
        and record.get("session_id") == session_id
    ]


@pytest.mark.parametrize("release_before_read", [False, True], ids=["still-held", "released"])
def test_a_turn_a_departing_conversation_holds_is_owed_no_recovery_job(
    tmp_path: Path, broad_log: io.StringIO, release_before_read: bool,
) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    turn = str(uuid.uuid4())
    store.accept_voice_intake(session, turn, _PCM, 16_000)
    departing = "departing-conversation"
    [claimed] = store.claim_pending_voice_intakes(session, claimant=departing)
    assert claimed.client_turn_id == turn
    workers = _Workers()
    failures: list[tuple[str, Exception]] = []
    completed: list[tuple[str, frozenset[str]]] = []

    def read(session_id: str) -> frozenset[str]:
        if release_before_read:
            assert store.release_voice_intake_claims(departing) == 1
        owed = store.session_owes_voice_work(session_id)
        completed.append((session_id, owed))
        return owed

    async def scenario() -> None:
        recoveries = SessionRecoveries(
            release_claims=store.release_voice_intake_claims_with_ids,
            owes_work=read,
            workers=workers,
            changed=lambda: None,
            report=lambda what, exc: failures.append((what, exc)),
        )
        try:
            recoveries.requested(_ACCOUNT, SessionId(session))
            assert recoveries.holds(_ACCOUNT, SessionId(session)), "main never registered initial recovery debt"
            tasks = tuple(recoveries._tasks)  # pyright: ignore[reportPrivateUsage]
            assert tasks, "main never scheduled the same-session work read"
            await asyncio.gather(*tasks)
            expected: frozenset[str] = frozenset({turn}) if release_before_read else frozenset()
            assert completed == [(session, expected)], "the matching SQLite read did not complete"
            assert recoveries.holds(_ACCOUNT, SessionId(session)) == release_before_read
        finally:
            recoveries.close()

    asyncio.run(scenario())
    intake = store.voice_intake(turn, include_pcm=False)
    assert intake is not None
    abandoned = _abandoned(broad_log, session)
    assert not abandoned, "the session's accepted work was abandoned"
    if release_before_read:
        assert len(workers.started) == 1, "the released work was not assigned"
        assert intake.claim_token is None
    else:
        assert not workers.started, "a job started for a turn another claimant holds"
        assert intake.claim_token == claimed.claim_token, "the holder lost its exact claim"
        assert "nothing_owed" in broad_log.getvalue()
    assert not failures, failures


def test_a_turn_waiting_behind_one_another_claimant_holds_is_not_claimable(
    tmp_path: Path,
) -> None:
    """The store's question is what a claimer could take NOW: U2, accepted after U1,
    waits for U1 in session order, and U1 is a departing conversation's. Nothing is
    claimable until that claim goes back; then U1 is, and U2 still waits behind it.
    Window: the store's answer before and after the release. Reddening value: U2
    claimable while U1 is held (a job would start for work it can never claim)."""
    store = MemoryStore(tmp_path)
    session = store.create_session()
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    store.accept_voice_intake(session, first, _PCM, 16_000)
    store.accept_voice_intake(session, second, _PCM, 16_000)
    [claimed] = store.claim_pending_voice_intakes(session, claimant="departing")
    assert claimed.client_turn_id == first
    held = store.session_owes_voice_work(session)
    assert store.release_voice_intake_claims("departing") == 1
    released = store.session_owes_voice_work(session)
    print(f"[in session order] held={sorted(held)} released={sorted(released)}")
    assert held == frozenset(), f"claimable behind a held turn: {held}"
    assert released == frozenset({first}), f"after the release: {released}"
