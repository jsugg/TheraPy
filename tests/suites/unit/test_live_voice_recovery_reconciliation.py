"""A live heartbeat is not a claim-generation progress observation."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from therapy.memory import store as memory
from therapy.memory.store import MemoryStore, StaleVoiceIntakeClaimError
from therapy.voice.recovery_policy import RecoveryProgress, voice_commit_wait_s
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    PcId,
    SessionId,
    SlotAddress,
    SlotId,
    WorkerIndex,
)
from therapy.voice.workers.recovery import SWEEP_EVERY_S, RecoveryJob, SessionRecoveries

PCM = b"\x13\x00" * 16


@pytest.mark.parametrize("involuntary", [True, False], ids=["lease-reaper-first", "voluntary-release"])
def test_reaper_provenance_controls_placement_while_incumbent_is_still_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, involuntary: bool,
) -> None:
    """The global reaper must not leave placement hostage to the old live scheduler."""
    store = MemoryStore(tmp_path)
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    account, session = AccountId("default"), SessionId(uuid4().hex)
    store.accept_voice_intake(session, "U", PCM, 16_000)
    store.accept_voice_intake(uuid4().hex, "V", PCM, 16_000)
    original = store.claim_voice_intake("U", claimant="live-a")
    assert original is not None
    now += memory.VOICE_INTAKE_CLAIM_LEASE_S if involuntary else memory.VOICE_INTAKE_CLAIM_LEASE_S / 2
    # B's scheduler performs the global reaper before main's sweep (or A moves on).
    changed = (
        store.release_expired_voice_intake_claims() if involuntary
        else store.release_voice_intake_claims("live-a")
    )
    assert changed == 1
    discovery = store.sessions_owing_voice_work(datetime.now(UTC), None, 10)
    assert session in discovery
    retired = store.sessions_with_retired_voice_claims(discovery)
    live = SlotAddress(account, WorkerIndex(0), Incarnation("A"), SlotId(1))
    spare = SlotAddress(account, WorkerIndex(1), Incarnation("B"), SlotId(2))
    placed: list[SlotAddress] = []

    async def exercise() -> None:
        decided = asyncio.Event()

        class Workers:
            def live_conversation(self, account: AccountId, session: SessionId) -> SlotAddress:
                del account, session
                return live

            def wake(self, to: SlotAddress) -> bool:
                placed.append(to)
                decided.set()
                return True

            def start_recovery(
                self, account: AccountId, session: SessionId, *,
                fenced_epochs: tuple[str, ...] | None = None,
            ) -> RecoveryJob:
                del account, session, fenced_epochs
                placed.append(spare)
                decided.set()
                return RecoveryJob(spare, PcId("recovery-spare"))

        def report(operation: str, error: Exception) -> None:
            raise AssertionError(operation) from error

        coordinator = SessionRecoveries(
            release_claims=store.release_voice_intake_claims_with_ids,
            owes_work=store.voice_recovery_placement, workers=Workers(),
            changed=lambda: None, report=report,
        )
        try:
            assert (session in retired) == involuntary
            coordinator.observed(account, session, store.voice_recovery_placements(discovery)[session])
            async with asyncio.timeout(2 * SWEEP_EVERY_S):
                await decided.wait()
        finally:
            coordinator.close()

    asyncio.run(exercise())
    assert placed == [spare if involuntary else live]
    if involuntary:
        replacement = store.claim_voice_intake("U", claimant="recovery-spare")
        assert replacement is not None
        assert replacement.claim_token != original.claim_token
        assert (replacement.pcm, replacement.attempts) == (PCM, 2)


def test_main_fences_stale_live_work_but_leaves_the_progressing_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    a, b = uuid4().hex, uuid4().hex
    store.accept_voice_intake(a, "U", PCM, 16_000)
    store.accept_voice_intake(b, "V", PCM, 16_000)
    u = store.claim_voice_intake("U", claimant="live-a")
    v = store.claim_voice_intake("V", claimant="live-b")
    assert u is not None
    assert v is not None
    assert u.claim_token is not None
    assert v.claim_token is not None
    now = 101.0
    store.record_voice_recovery_progress([
        RecoveryProgress("U", u.claim_token, "recording", 1, 101.0, 110.0),
        RecoveryProgress("V", v.claim_token, "recording", 1, 101.0, 120.0),
    ])
    now = 109.0
    assert store.renew_voice_intake_claims([u.claim_token, v.claim_token]) == 2
    store.record_voice_recovery_progress([
        RecoveryProgress("U", u.claim_token, "recording", 1, 101.0, 180.0),
        RecoveryProgress("V", v.claim_token, "request", 2, 109.0, 180.0),
    ])

    # Window: through the first main sweep after U's original phase expires.
    # RED: [ ] leaves a live but stale claim in charge, or includes B as well.
    now = 110.0 + voice_commit_wait_s(memory.CONNECT_TIMEOUT_S)
    owing = store.sessions_owing_voice_work(datetime.now(UTC), None, 10)
    assert owing == [a]
    assert store.sessions_with_retired_voice_claims(owing) == {a}
    assert not store.finish_voice_intake("U", "failed", claim_token=u.claim_token)
    assert store.live_voice_intake_claims([u.claim_token, v.claim_token]) == {v.claim_token}
    replacement = store.claim_voice_intake("U", claimant="recovery")
    assert replacement is not None
    assert replacement.attempts == 2
    assert replacement.claim_token != u.claim_token


def test_nondispatch_refunds_only_before_the_original_outage_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    store.accept_voice_intake(uuid4().hex, "U", PCM, 16_000)
    first = store.claim_voice_intake("U", claimant="first")
    assert first is not None
    assert first.claim_token is not None
    assert store.begin_voice_recovery_outage("U", claim_token=first.claim_token, deadline=110.0) == 110.0
    assert store.release_voice_intake("U", claim_token=first.claim_token, uncounted=True)
    second = store.claim_voice_intake("U", claimant="replacement")
    assert second is not None
    assert second.attempts == 1
    assert second.claim_token is not None
    now = 111.0
    # Window: the first outage through a nondispatch after its original expiry.
    # RED: a replacement can obtain a fresh horizon, or return its spent attempt.
    assert store.begin_voice_recovery_outage("U", claim_token=second.claim_token, deadline=200.0) == 110.0
    assert store.release_voice_intake("U", claim_token=second.claim_token, uncounted=True)
    latest = store.voice_intake("U")
    assert latest is not None
    assert latest.attempts == 1


def test_main_ends_work_that_never_found_a_worker_then_retry_reopens_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setenv("THERAPY_INFERENCE_WARM_TIMEOUT_S", "180")
    session = uuid4().hex
    store.accept_voice_intake(session, "U", PCM, 16_000)
    now += 180.0 + memory.VOICE_INTAKE_CLAIM_LEASE_S
    assert store.sessions_owing_voice_work(datetime.now(UTC), None, 10) == []
    failed = store.voice_intake("U")
    assert failed is not None
    assert failed.state == "failed"
    assert failed.pcm == PCM
    assert not store.delete_session_if_empty(session)
    assert store.retry_failed_voice_intake(uuid4().hex, "U", revision=failed.revision) == "missing"
    assert store.retry_failed_voice_intake(session, "U", revision=failed.revision) == "queued"
    resumed = store.voice_intake("U")
    assert resumed is not None
    assert resumed.state == "pending_transcription"
    assert resumed.revision == failed.revision + 1
    assert store.retry_failed_voice_intake(session, "U", revision=failed.revision) == "already_queued"
    assert store.voice_intake("U") == resumed


@pytest.mark.parametrize("publish_first", [True, False], ids=["publication-wins", "fence-wins"])
def test_publication_and_the_recovery_fence_have_one_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publish_first: bool,
) -> None:
    store = MemoryStore(tmp_path)
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    session = uuid4().hex
    store.accept_voice_intake(session, "U", PCM, 16_000)
    claimed = store.claim_voice_intake("U", claimant="worker")
    assert claimed is not None
    claim = claimed.claim_token
    assert claim is not None
    store.add_turn_once(session, "user", "voice", "en", "recognized",
                        client_turn_id="U", voice_intake_claim=claim)
    reply = store.commit_voice_reply(session, ["U"], {"U": claim}, "voice", "en", "answer")
    now = 101.0
    store.record_voice_recovery_progress([RecoveryProgress("U", claim, "voice", 1, 101.0, 110.0)])
    for attempt in range(1, 4):
        assert store.begin_voice_reply_synthesis(reply.turn_id, claim_token=claim) == attempt

    def publish() -> bool:
        return store.set_turn_audio(session, reply.turn_id, PCM, voice_intake_claim=claim)

    if publish_first:
        now = 111.0
        assert publish()
    now = 110.0 + voice_commit_wait_s(memory.CONNECT_TIMEOUT_S)
    store.sessions_owing_voice_work(datetime.now(UTC), None, 10)
    if not publish_first:
        with pytest.raises(StaleVoiceIntakeClaimError, match="no longer current"):
            publish()
    final = store.voice_intake("U")
    assert final is not None
    if publish_first:
        assert final.status == "completed"
        assert final.pcm == b""
        assert [item.assistant_turn_id for item in store.voice_reply_publications(session)] == [reply.turn_id]
    else:
        assert final.status == "audio_failed"
        assert final.pcm == PCM
        assert final.assistant_turn_id == reply.turn_id
        assert store.retry_failed_voice_intake(session, "U", revision=final.revision) == "queued"
        [retry] = store.claim_pending_voice_replies(session, claimant="retry")
        assert retry.assistant_turn_id == reply.turn_id
        assert retry.claim_token != claim


def test_a_restart_does_not_rebase_waiting_recovery_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setenv("THERAPY_INFERENCE_WARM_TIMEOUT_S", "180")
    session = uuid4().hex
    store.accept_voice_intake(session, "U", PCM, 16_000)
    claimed = store.claim_voice_intake("U", claimant="stopped")
    assert claimed is not None
    assert claimed.claim_token is not None
    store.add_turn_once(session, "user", "voice", "en", "recognized",
                        client_turn_id="U", voice_intake_claim=claimed.claim_token)
    assert store.release_voice_intake_claims("stopped") == 1
    deadline = now + 180.0 + memory.VOICE_INTAKE_CLAIM_LEASE_S
    now = deadline - 1.0
    MemoryStore(tmp_path).recover_voice_intakes()
    now = deadline
    # RED: the restarted main can still place the job after the original deadline.
    assert store.sessions_owing_voice_work(datetime.now(UTC), None, 10) == []
    failed = store.voice_intake("U")
    assert failed is not None
    assert failed.status == "failed"
    assert failed.pcm == PCM
