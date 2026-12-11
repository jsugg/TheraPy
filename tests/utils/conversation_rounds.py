"""Grow a stored conversation the way the voice path does, one exchange at a time."""

from __future__ import annotations

from dataclasses import dataclass

from therapy.memory import MemoryStore

__all__ = [
    "Exchange",
    "begin_voice_exchange",
    "race_two_utterances",
    "settle_voice_reply",
    "text_exchange",
]

PCM = b"\x01\x00\x40\x00" * 800


@dataclass(frozen=True)
class Exchange:
    """One utterance and its reply, as stored."""

    client_turn_id: str
    claim_token: str
    reply_id: int


def text_exchange(store: MemoryStore, session_id: str, words: str, reply: str) -> None:
    store.add_turn(session_id, "user", "text", "en", words)
    store.add_turn(session_id, "assistant", "text", "en", reply)


def begin_voice_exchange(
    store: MemoryStore, session_id: str, client_turn_id: str, words: str, reply: str
) -> Exchange:
    """Store the words and the reply's text; the reply's voice is still owed."""
    store.accept_voice_intake(session_id, client_turn_id, PCM, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="rounds", limit=1)
    assert claim.client_turn_id == client_turn_id
    assert claim.claim_token is not None
    store.add_turn_once(
        session_id, "user", "voice", "en", words,
        client_turn_id=client_turn_id, audio=PCM, voice_intake_claim=claim.claim_token,
    )
    result = store.commit_voice_reply(
        session_id, [client_turn_id], {client_turn_id: claim.claim_token}, "voice", "en", reply,
    )
    assert result.verdict == "won"
    return Exchange(client_turn_id, claim.claim_token, result.turn_id)


def settle_voice_reply(store: MemoryStore, session_id: str, exchange: Exchange) -> None:
    """Publish the reply's voice, which completes its utterance."""
    assert store.set_turn_audio(
        session_id, exchange.reply_id, PCM, voice_intake_claim=exchange.claim_token,
    )


def race_two_utterances(store: MemoryStore, session_id: str, prefix: str) -> None:
    """Two utterances sent together, the first answered before the second is heard."""
    ids = (f"{prefix}-first", f"{prefix}-second")
    for client_turn_id in ids:
        store.accept_voice_intake(session_id, client_turn_id, PCM, 16_000)
    for client_turn_id in ids:
        [claim] = store.claim_pending_voice_intakes(session_id, claimant="rounds", limit=1)
        assert claim.client_turn_id == client_turn_id
        assert claim.claim_token is not None
        store.add_turn_once(
            session_id, "user", "voice", "en", f"{client_turn_id} words",
            client_turn_id=client_turn_id, audio=PCM, voice_intake_claim=claim.claim_token,
        )
        store.commit_voice_reply(
            session_id, [client_turn_id], {client_turn_id: claim.claim_token},
            "text", "en", f"{client_turn_id} reply",
        )
