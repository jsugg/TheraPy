"""Worker death is evidence only if its release actually changed this turn."""

import asyncio
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from therapy.memory import MemoryStore
from therapy.voice.workers import recovery
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    PcId,
    SessionId,
    SlotAddress,
    SlotId,
    WorkerIndex,
)


@pytest.mark.parametrize("cause", ["death", "ordinary", "already-released"])
def test_only_a_real_death_release_names_the_affected_turn(
    cause: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    account, session = AccountId("default"), SessionId(uuid4().hex)
    turn = str(uuid4())
    store.accept_voice_intake(session, turn, b"\x10\x00", 16_000)
    slot = SlotAddress(account, WorkerIndex(1), Incarnation("first"), SlotId(1))
    job = recovery.RecoveryJob(slot, PcId("recovery-first"))
    events: list[dict[str, object]] = []

    async def exercise() -> None:
        started, released = asyncio.Event(), asyncio.Event()
        workers: recovery.RecoveryWorkers = Mock(spec=recovery.RecoveryWorkers)

        def start(_account: AccountId, _session: SessionId) -> recovery.RecoveryJob:
            started.set()
            return job

        def live(_account: AccountId, _session: SessionId) -> None:
            return None

        def report(operation: str, error: Exception) -> None:
            raise AssertionError(f"recovery {operation} raised") from error

        def observe(_event: str, **fields: object) -> None:
            if fields.get("operation") == "death_release":
                events.append(fields)
            if fields.get("operation") == "release" and fields.get("outcome") == "released":
                released.set()

        monkeypatch.setattr(workers, "live_conversation", live)
        monkeypatch.setattr(workers, "start_recovery", start)
        monkeypatch.setattr(recovery, "emit_event", observe)
        authority = recovery.SessionRecoveries(
            release_claims=store.release_voice_intake_claims_with_ids,
            owes_work=store.session_owes_voice_work,
            workers=workers, changed=lambda: None, report=report,
        )
        try:
            async with asyncio.timeout(5 * recovery.SWEEP_EVERY_S):
                authority.requested(account, session)
                await started.wait()
                claimed = store.claim_voice_intake(turn, claimant=f"{job.claimant}:pipeline")
                assert claimed is not None
                if cause == "already-released":
                    assert store.release_voice_intake_claims(job.claimant) == 1
                authority.job_ended(slot.slot, died=cause != "ordinary")
                await released.wait()
        finally:
            authority.close()

    asyncio.run(exercise())
    assert [(item.get("pc_id"), item.get("turn_ids")) for item in events] == (
        [(job.claimant, (turn,))] if cause == "death" else []
    )
    row = store.voice_intake(turn)
    assert row is not None
    assert row.claim_token is None
