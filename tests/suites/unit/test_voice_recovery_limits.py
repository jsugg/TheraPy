"""Store-side recovery bounds hold even when a pipeline does not run its handler."""

from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

from therapy.memory.store import MemoryStore, VoiceIntakeTerminalState

PCM = b"\x11\x00" * 32


def test_repeated_death_after_claim_finishes_once_and_keeps_the_recording(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session = uuid4().hex
    store.accept_voice_intake(session, "speech", PCM, 16000)

    # Window: three acknowledged claims through the first replacement afterwards.
    # RED: the replacement gets a fourth claim instead of finding retained failure.
    for attempt in range(1, 4):
        claimant = f"worker-{attempt}"
        claimed = store.claim_voice_intake("speech", claimant=claimant)
        assert claimed is not None
        assert claimed.attempts == attempt
        assert store.release_voice_intake_claims(claimant) == 1

    assert store.claim_pending_voice_intakes(session, claimant="replacement") == []
    failed = store.voice_intake("speech")
    assert failed is not None
    assert failed.status == "failed"
    assert failed.attempts == 3
    assert failed.pcm == PCM
    assert store.claim_voice_intake("speech", claimant="later") is None
    assert store.voice_intake("speech") == failed


def test_main_discovers_unattended_work_from_before_the_current_boot(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = uuid4().hex
    accepted = store.accept_voice_intake(session, "early", PCM, 16000)
    current_boot = datetime.fromisoformat(accepted.created_at) + timedelta(seconds=1)

    # Window: the first discovery page of a boot after acceptance.
    # RED: [] leaves the accepted turn dormant until its page returns.
    assert store.sessions_owing_voice_work(current_boot, None, 10) == [session]
    first = store.claim_voice_intake("early", claimant="main-recovery")
    assert first is not None
    assert store.claim_voice_intake("early", claimant="returning-page") is None


def test_processing_failure_retains_pcm_but_unheard_does_not(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = uuid4().hex
    cases: tuple[tuple[str, VoiceIntakeTerminalState], ...] = (("broken", "failed"), ("silent", "unheard"))
    for turn_id, outcome in cases:
        store.accept_voice_intake(session, turn_id, PCM, 16000)
        claim = store.claim_voice_intake(turn_id, claimant="worker")
        assert claim is not None
        assert claim.claim_token is not None
        assert store.finish_voice_intake(turn_id, outcome, claim_token=claim.claim_token)
        terminal = store.voice_intake(turn_id)
        assert terminal is not None
        # Window: final persisted row immediately after settlement.
        # RED: a processing failure discarded the recording it could have retried.
        assert terminal.pcm == (PCM if outcome == "failed" else b"")
