"""Recognize two recordings before committing their shared reply."""

from therapy.memory.store import MemoryStore


def recognize_answer_pair(
    store: MemoryStore,
    session: str,
    first: str,
    first_claim: str,
    second: str,
    pcm: bytes,
    *,
    claimant: str,
    second_lease: float | None = None,
) -> tuple[int, dict[str, str]]:
    assert store.finish_voice_intake(first, "failed", claim_token=first_claim)
    store.accept_voice_intake(session, second, pcm, 16_000)
    peer = store.claim_voice_intake(second, claimant=claimant, lease_seconds=second_lease)
    assert peer is not None
    assert peer.claim_token is not None
    store.add_turn_once(
        session, "user", "voice", "en", second,
        client_turn_id=second, voice_intake_claim=peer.claim_token,
    )
    failed = store.voice_intake(first)
    assert failed is not None
    assert store.retry_failed_voice_intake(session, first, revision=failed.revision) == "queued"
    resumed = store.claim_voice_intake(first, claimant=first)
    assert resumed is not None
    assert resumed.claim_token is not None
    question = store.add_turn_once(
        session, "user", "voice", "en", first,
        client_turn_id=first, voice_intake_claim=resumed.claim_token,
    )
    return question.turn_id, {first: resumed.claim_token, second: peer.claim_token}
